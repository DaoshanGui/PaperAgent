"""Atomic index publication, version checks and one verified recovery snapshot."""

import json
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from sqlite3 import Connection, Row
from threading import RLock
from typing import Any
from uuid import uuid4

from corpus.indexing import IndexBuildConfig, NoUsableTextError
from domain.execution import begin_commit, checkpoint
from retrieval.config import RetrievalConfig
from retrieval.manifest import index_status, write_manifest
from retrieval.provenance import document_version
from retrieval.snapshots import cached, discard
from web.documents import DocumentProcessor
from web.library_sources import sync_sources
from web.store import ScopeUnavailable, Store, dumps


def _snapshot_rows(db: Connection) -> list[Row]:
    return db.execute(
        "SELECT id, metadata, text, original FROM papers WHERE id NOT IN (SELECT paper_id FROM catalog WHERE removed=1) ORDER BY rowid"
    ).fetchall()


def _index_report(rows: list[Row], covered: set[str], chunk_count: int) -> dict[str, Any]:
    skipped = [
        {
            "paper_id": row["id"],
            "title": json.loads(row["metadata"]).get("title") or row["id"],
            "reason": "no_chunks" if row["text"].strip() else "missing_text",
        }
        for row in rows
        if row["id"] not in covered
    ]
    message = f"索引更新完成，现可检索 {len(covered)} 篇文档。"
    if skipped:
        examples = "、".join(f"《{p['title']}》" for p in skipped[:3])
        count = f"等 {len(skipped)} 篇" if len(skipped) > 3 else ""
        message += f"{examples}{count}未加入检索，请检查正文是否缺失、重复或过短。"
    return {
        "message": message,
        "paper_count": len(covered),
        "chunk_count": chunk_count,
        "skipped_count": len(skipped),
        "skipped_papers": skipped,
    }


def _versions(rows: list[Row]) -> dict[str, dict[str, str]]:
    return {
        r["id"]: {
            "document": DocumentProcessor.identity(r).document_version,
            "text": document_version(None, r["text"]),
            **(
                {"catalog": str(rev)}
                if (rev := json.loads(r["metadata"]).get("catalog_revision"))
                else {}
            ),
        }
        for r in rows
        if r["text"].strip()
    }


class IndexManager:
    def __init__(self, store: Store, root: Path, config: RetrievalConfig) -> None:
        self.store, self.root, self.base_config = store, root, config
        self.lock = RLock()
        self.stale: set[str] = set()
        self.skipped: set[str] = set()
        self.readers: Counter[Path] = Counter()
        self.retired: set[Path] = set()
        (root / "indexes").mkdir(exist_ok=True)
        (root / "rollback").mkdir(exist_ok=True)

    @property
    def config(self) -> RetrievalConfig:
        active = self.store.setting("active_index")
        config = replace(self.base_config, corpus_dir=Path(active)) if active else self.base_config
        with self.store.connect() as db:
            unavailable = {
                r[0] for r in db.execute("SELECT paper_id FROM catalog WHERE removed OR pending")
            }
        if self.stale or unavailable:
            blocked = set(config.excluded_paper_ids) | self.stale | unavailable
            config = replace(config, excluded_paper_ids=tuple(sorted(blocked)))
        return config

    @staticmethod
    def _set_coverage(db: Connection, paper_ids: set[str]) -> None:
        rows = db.execute("SELECT id, indexed FROM papers").fetchall()
        db.executemany(
            "UPDATE papers SET indexed=? WHERE id=?",
            (
                (int(row["id"] in paper_ids), row["id"])
                for row in rows
                if bool(row["indexed"]) != (row["id"] in paper_ids)
            ),
        )

    def bootstrap(self) -> None:
        """Reconcile local sources with the actual active index on every startup."""
        health = index_status(self.config)
        indexed = set(health["paper_ids"])
        expected = health["manifest"].get("library_versions", {}) if health["ready"] else {}
        stale = set()
        with self.store.connect() as db:
            sync_sources(db, self.base_config, self.root / "originals", indexed)
            if expected:
                rows = db.execute("SELECT id, metadata, text, original FROM papers").fetchall()
                for row in rows:
                    pid = row["id"]
                    if pid not in indexed:
                        continue
                    try:
                        if _versions([row]).get(pid) != expected.get(pid):
                            stale.add(pid)
                    except OSError:
                        stale.add(pid)
                stale.update(indexed.difference(row["id"] for row in rows))
            unavailable = {r[0] for r in db.execute("SELECT paper_id FROM catalog WHERE pending")}
            self._set_coverage(db, indexed - stale - unavailable)
        self.stale = stale
        self.skipped = set(expected) - indexed

    def require_scope(self, ids: list[str], *, pinned: RetrievalConfig | None = None) -> None:
        """Check before enqueueing and check the actual snapshot again at execution."""
        config = pinned or self.config
        with self.store.connect() as db:
            ready = {
                row[0]
                for row in db.execute(
                    "SELECT id FROM papers WHERE indexed=1 AND id NOT IN (SELECT paper_id FROM catalog WHERE removed OR pending)"
                )
            }
        ready.difference_update(config.excluded_paper_ids)
        if pinned is not None:
            # Reuse the validation for unchanged files, never for a different
            # selection or index generation's database/exclusion state.
            paths = (
                pinned.manifest_path,
                pinned.chunks_path,
                pinned.papers_meta_path,
                pinned.dense_index_path,
                pinned.dense_ids_path,
                pinned.sparse_index_path,
            )
            coverage = cached(
                "verified-coverage",
                paths,
                (pinned.index_version, pinned.dense_model, pinned.random_seed),
                lambda: frozenset(index_status(pinned)["paper_ids"]),
            )
            ready.intersection_update(coverage)
        if not ids or len(set(ids)) != len(ids) or not ready.issuperset(ids):
            raise ScopeUnavailable("所选论文已不可检索，请更新索引或重新选择论文。")

    @contextmanager
    def reader(self) -> Iterator[RetrievalConfig]:
        """Pin an immutable directory for the complete turn, even across auto-import."""
        with self.lock:
            config = self.config
            path = config.corpus_dir
            self.readers[path] += 1
        try:
            yield config
        finally:
            with self.lock:
                self.readers[path] -= 1
                if not self.readers[path]:
                    del self.readers[path]
                    if path in self.retired:
                        self.retired.remove(path)
                        self._retire(path)

    def _retire(self, path: Path) -> None:
        if not re.fullmatch(r"[0-9a-f]{32}", path.name):
            return
        if path.parent not in {self.root / "indexes", self.root / "rollback"}:
            return
        if self.readers[path]:
            self.retired.add(path)
        else:
            discard(path)
            shutil.rmtree(path, ignore_errors=True)

    def _switch(
        self,
        target: Path,
        previous: str | None,
        rows: list[Row],
        covered: set[str],
        backup: str | None,
    ) -> None:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute("SELECT value FROM settings WHERE key='active_index'").fetchone()
            if (active[0] if active else None) != previous or _snapshot_rows(db) != rows:
                raise ValueError("构建期间论文库发生变化，请重新更新索引。")
            db.execute("INSERT OR REPLACE INTO settings VALUES ('active_index',?)", (str(target),))
            db.execute("INSERT OR REPLACE INTO settings VALUES ('previous_index',?)", (backup,))
            db.execute("UPDATE catalog SET pending=0 WHERE removed=0")
            self._set_coverage(db, covered)
        self.stale.clear()

    def _publish(
        self, directory: Path, previous: str | None, rows: list[Row], covered: set[str]
    ) -> None:
        with self.lock:
            prior = self.store.setting("previous_index")
            backup = prior
            copy = None
            # Only copy verified artifacts, never the user's original document tree.
            current = self.config
            health = index_status(current)
            if health["ready"] and not self.stale:
                copy = self.root / "rollback" / uuid4().hex
                copy.mkdir()
            try:
                if copy is not None:
                    for path in (
                        current.manifest_path,
                        current.dense_index_path,
                        current.sparse_index_path,
                        current.dense_ids_path,
                        current.chunks_path,
                        current.papers_meta_path,
                    ):
                        if path.is_file():
                            shutil.copy2(path, copy / path.name)
                    if not index_status(replace(current, corpus_dir=copy))["ready"]:
                        raise ValueError("无法验证上一版本的索引副本，已保留原索引。")
                    backup = str(copy)
                begin_commit("index")
                self._switch(directory, previous, rows, covered, backup)
            except Exception:
                if copy is not None:
                    shutil.rmtree(copy, ignore_errors=True)
                raise
            for path in {previous, prior} - {None, backup, str(directory)}:
                if path:
                    self._retire(Path(path))

    def rollback(self) -> dict[str, Any]:
        with self.lock:
            previous = self.store.setting("previous_index")
            if not previous:
                raise ValueError("没有可回滚的索引版本。")
            current = self.store.setting("active_index")
            config = replace(self.base_config, corpus_dir=Path(previous))
            health = index_status(config)
            if not health["ready"]:
                raise ValueError("上一版本索引校验失败，当前索引未切换。")
            with self.store.connect() as db:
                rows = _snapshot_rows(db)
            covered = set(health["paper_ids"])
            if not covered.issubset(r["id"] for r in rows):
                raise ValueError("上一版本包含已不存在的文档。")
            expected = health["manifest"].get("library_versions", {})
            try:
                versions = _versions([r for r in rows if r["id"] in covered])
            except OSError as exc:
                raise ValueError("上一版本的原文不可读，当前索引未切换。") from exc
            if any(
                (expected or "catalog" in versions.get(pid, {}))
                and expected.get(pid) != versions.get(pid)
                for pid in covered
            ):
                raise ValueError("上一版本对应的文档已变化，当前索引未切换。")
            undo = current if not self.stale and index_status(self.config)["ready"] else None
            begin_commit("rollback")
            self._switch(Path(previous), current, rows, covered, undo)
            self.skipped = set(expected) - covered
            return {
                "message": f"已切换到上一版本，可检索 {len(covered)} 篇文档。",
                "paper_count": len(covered),
            }

    def rebuild(self, build_indexes: Callable[..., object]) -> dict[str, Any]:
        """Only publish a verified snapshot built from the current library contents."""
        checkpoint()
        previous = self.store.setting("active_index")
        with self.store.connect() as db:
            # Downloads may have completed while the web application was running.
            sync_sources(db, self.base_config, self.root / "originals", set())
            rows = _snapshot_rows(db)
        if not rows:
            raise ValueError("请先导入文档。")
        documents = [DocumentProcessor.index_record(row) for row in rows if row["text"].strip()]
        if not documents:
            raise ValueError("论文库缺少可检索的正文，请先下载或导入文档。")

        directory = self.root / "indexes" / uuid4().hex
        directory.mkdir()
        config = IndexBuildConfig(
            **vars(replace(self.base_config, corpus_dir=directory)),
            reuse_from=self.config.corpus_dir,
        )
        source = directory / "documents.jsonl"
        try:
            source.write_text("\n".join(map(dumps, documents)), encoding="utf-8")
            try:
                build_indexes(config, source=source)
            except NoUsableTextError as exc:
                raise ValueError(
                    "没有生成可检索的段落，请检查正文是否过短或仅包含附录、参考文献。"
                ) from exc
            checkpoint()
            source.unlink()
            health = index_status(config)
            covered = set(health["paper_ids"])
            if not health["ready"] or not covered:
                raise ValueError("新索引不完整或校验失败，已保留原索引。")
            if not covered.issubset(doc["paper_id"] for doc in documents):
                raise ValueError("新索引包含不属于本次构建的论文，已保留原索引。")
            versions = _versions(rows)
            if any(
                versions[doc["paper_id"]]["document"] != doc["_document_version"]
                for doc in documents
            ):
                raise ValueError("构建期间原始文件发生变化，请重新更新索引。")
            write_manifest(
                {
                    **health["manifest"],
                    "library_versions": versions,
                    "metadata_sha256": document_version(config.papers_meta_path, ""),
                },
                config.manifest_path,
            )
            if not index_status(config)["ready"]:
                raise ValueError("文档版本与证据索引不匹配，已保留原索引。")
            report = _index_report(rows, covered, health["manifest"]["chunk_count"])
            for name in ("reused_vectors", "encoded_vectors"):
                if name in health["manifest"].get("dense", {}):
                    report[name] = health["manifest"]["dense"][name]
            self._publish(directory, previous, rows, covered)
            self.skipped = set(versions) - covered
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return report
