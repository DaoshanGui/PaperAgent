"""Portable, versioned local backups of user records and original files."""

import argparse
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from uuid import uuid4
import zipfile
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from web.store import Store
from web.check_sessions import inspect_workspace

# Restore data into the installed schema. Never execute SQL from an archive.
TABLES = (
    "settings",
    "sessions",
    "jobs",
    "job_traces",
    "papers",
    "paper_notes",
    "note_sources",
    "profile_fields",
    "reading_links",
    "messages",
    "research_facts",
    "memory_snapshots",
    "damaged_snapshots",
    "damaged_facts",
    "paper_organization",
    "note_labels",
    "session_flags",
    "catalog",
    "figure_notes",
    "projects",
    "project_papers",
    "project_sessions",
    "project_notes",
    "project_figures",
    "matrices",
    "api_calls",
)
PREFERENCES = {"reading_hints", "api_policy", "backup_auto"}
TARGET = re.compile(r"(auto|manual)-\d{8}-\d{6}-[a-f0-9]{8}\.zip")
ASSET = re.compile(r"originals/[a-f0-9]{64}\.(pdf|md|txt|markdown)")
SCHEMA = 1
LOG = logging.getLogger(__name__)


def _copy(stream, out=None):
    digest = hashlib.sha256()
    for data in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(data)
        if out:
            out.write(data)
    return digest.hexdigest()


def asset(root, row):
    path = Path(row["original"])
    if (
        path.is_symlink()
        or path.resolve().parent != root.resolve() / "originals"
        or not path.is_file()
    ):
        raise ValueError("原文缺失或不在工作区内。")
    name = "originals/" + hashlib.sha256(row["id"].encode()).hexdigest() + path.suffix.lower()
    if not ASSET.fullmatch(name):
        raise ValueError("未知的原文文件格式。")
    return path, name


def inspect(root):
    report = inspect_workspace(root)
    report["originals"] = 0
    with read_snapshot(root) as db:
        for row in db.execute("SELECT id,metadata,original FROM papers WHERE original IS NOT NULL"):
            try:
                path, _ = asset(root, row)
                with path.open("rb") as handle:
                    digest = _copy(handle)
                expected = json.loads(row["metadata"]).get("pdf_sha256")
                if expected and digest != expected:
                    raise ValueError()
                report["originals"] += 1
            except (OSError, ValueError):
                report["issues"].append("original:" + row["id"])
        report["notes"] = db.execute("SELECT count(*) FROM paper_notes").fetchone()[0]
        report["projects"] = db.execute("SELECT count(*) FROM projects").fetchone()[0]
    return report


@contextmanager
def read_snapshot(root):
    db = sqlite3.connect((root.resolve() / "workspace.sqlite3").as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN")
        yield db
    finally:
        db.close()


def _write(root, path):
    with read_snapshot(root) as db, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zip:
        objects = {}
        hashes = {}
        for table in TABLES:
            file = "data/" + table + ".jsonl"
            digest = hashlib.sha256()
            with zip.open(file, "w", force_zip64=True) as out:
                for record in db.execute(f"SELECT * FROM {table} ORDER BY rowid"):
                    item = dict(record)
                    if table == "settings" and item["key"] not in PREFERENCES:
                        continue
                    if table == "papers":
                        item["indexed"] = 0
                        if item["original"]:
                            original, name = asset(root, item)
                            objects[name] = (
                                original,
                                json.loads(item["metadata"]).get("pdf_sha256"),
                            )
                            item["original"] = name
                    line = (json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    digest.update(line)
                    out.write(line)
            hashes[file] = digest.hexdigest()
        for name, (source, expected) in objects.items():
            with source.open("rb") as stream, zip.open(name, "w", force_zip64=True) as out:
                hashes[name] = _copy(stream, out)
                if expected and hashes[name] != expected:
                    raise ValueError("原文版本和已保存记录不一致。")
        zip.writestr("manifest.json", json.dumps({"schema": SCHEMA, "files": hashes}))


def backup(root, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        _write(root, tmp)
        os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _contents(archive):
    members = archive.infolist()
    names = {m.filename for m in members}
    tables = {"data/" + name + ".jsonl" for name in TABLES}
    if len(members) != len(names) or not (tables | {"manifest.json"}) <= names:
        raise ValueError("备份内容不完整或存在重名项。")
    assets = names - tables - {"manifest.json"}
    if any(not ASSET.fullmatch(s) for s in assets):
        raise ValueError("不支持的备份文件。")
    if archive.getinfo("manifest.json").file_size > 16 * 1024 * 1024:
        raise ValueError("清单过大。")
    manifest = json.loads(archive.read("manifest.json"))
    hashes = manifest["files"]
    if manifest["schema"] != SCHEMA or set(hashes) != tables | assets:
        raise ValueError("清单不匹配。")
    for name, digest in hashes.items():
        with archive.open(name) as stream:
            if _copy(stream) != digest:
                raise ValueError("备份内容校验失败。")
    return assets


def restore(source, destination):
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("请选择不存在的目标目录。")
    with zipfile.ZipFile(source) as archive:
        if (
            sum(i.file_size for i in archive.infolist()) * 2
            > shutil.disk_usage(destination.parent).free
        ):
            raise ValueError("磁盘剩余空间不足。")
        assets = _contents(archive)
        destination.mkdir(mode=0o700)
        try:
            (destination / "originals").mkdir()
            store = Store(destination)
            with store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                for table in TABLES:
                    columns = [r["name"] for r in db.execute(f"PRAGMA table_info({table})")]
                    values = ",".join("?" for _ in columns)
                    with archive.open("data/" + table + ".jsonl") as lines:
                        for line in lines:
                            item = json.loads(line)
                            if set(item) != set(columns):
                                raise ValueError("字段不匹配。")
                            if table == "settings" and item["key"] not in PREFERENCES:
                                raise ValueError("不支持的设置。")
                            if table == "papers":
                                item["indexed"] = 0
                                name = item["original"]
                                if name:
                                    if name not in assets:
                                        raise ValueError("未找到原文。")
                                    assets.remove(name)
                                    with (
                                        archive.open(name) as file,
                                        (destination / name).open("xb") as out,
                                    ):
                                        _copy(file, out)
                                    item["original"] = str(destination / name)
                            db.execute(
                                f"INSERT INTO {table} VALUES({values})",
                                [item[col] for col in columns],
                            )
                if assets:
                    raise ValueError("存在未关联的原文。")
                db.execute("INSERT INTO settings VALUES('detached','yes')")
                db.execute("UPDATE api_calls SET status='interrupted' WHERE status='pending'")
            store.recover_jobs()
            report = inspect(destination)
            if report["issues"]:
                raise ValueError("恢复内容未通过完整性检查。")
            return report
        except BaseException:
            # The destination was created exclusively above and belongs to this attempt.
            shutil.rmtree(destination)
            raise


class Backups:
    def __init__(self, workspace):
        self.ws = workspace
        self.root = workspace.root
        self.directory = self.root / "backups"
        self.lock = Lock()
        self.stop = Event()
        self.error = False

    def files(self):
        if self.directory.is_symlink():
            raise ValueError("备份目录异常。")
        return sorted(
            (
                p
                for p in self.directory.glob("*.zip")
                if TARGET.fullmatch(p.name) and p.is_file() and not p.is_symlink()
            ),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )

    def save(self, auto=False):
        with self.lock:
            now = datetime.now()
            previous = self.files()
            if auto:
                if self.ws.store.setting("backup_auto") == "off":
                    return None
                if any(p.name.startswith(now.strftime("auto-%Y%m%d-")) for p in previous):
                    return None
                with self.ws.store.connect() as db:
                    if not any(
                        db.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()
                        for t in ("sessions", "papers", "projects", "profile_fields", "api_calls")
                    ):
                        return None
            name = (
                ("auto-" if auto else "manual-")
                + now.strftime("%Y%m%d-%H%M%S-")
                + uuid4().hex[:8]
                + ".zip"
            )
            path = backup(self.root, self.directory / name)
            self.error = False
            if auto:
                for old in [p for p in previous if p.name.startswith("auto-")][6:]:
                    old.unlink()
            return path

    def start(self):
        def repeat():
            while not self.stop.is_set():
                try:
                    self.save(True)
                except Exception:
                    self.error = True
                    LOG.exception("Automatic backup failed")
                if self.stop.wait(3600):
                    break

        self.stop.clear()
        self.worker = Thread(target=repeat, name="paperagent-backup", daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join()


def backup_router(backups):
    router = APIRouter(prefix="/api/backups")

    @router.get("")
    def listing():
        return dict(
            automatic=backups.ws.store.setting("backup_auto") != "off",
            failed=backups.error,
            items=[dict(name=p.name, bytes=p.stat().st_size) for p in backups.files()],
        )

    @router.put("/auto")
    def toggle(enabled: bool):
        with backups.ws.store.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES('backup_auto',?)",
                ("on" if enabled else "off",),
            )
        return {"automatic": enabled}

    @router.post("")
    def save():
        try:
            return {"name": backups.save().name}
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise HTTPException(409, "备份失败，请检查原文和磁盘空间。") from exc

    @router.post("/check")
    def health():
        return inspect(backups.root)

    def find(name):
        source = backups.directory / name
        if source not in backups.files():
            raise KeyError(name)
        return source

    @router.get("/{name}")
    def download(name: str):
        return FileResponse(find(name), filename=name, media_type="application/zip")

    @router.post("/{name}/restore")
    def recover(name: str):
        destination = backups.root.parent / ("restored-" + uuid4().hex[:12])
        source = find(name)
        try:
            report = restore(source, destination)
        except (OSError, ValueError, sqlite3.Error, zipfile.BadZipFile, KeyError, TypeError) as exc:
            raise HTTPException(409, "恢复校验失败，原工作区未更改。") from exc
        return {"directory": str(destination), "report": report}

    return router


def main():
    parser = argparse.ArgumentParser(description="从本人创建的 PaperAgent 备份迁移至新目录")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(restore(args.source, args.destination), ensure_ascii=False))


if __name__ == "__main__":
    main()
