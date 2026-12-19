"""Synchronize locally available CLI papers without replacing workspace documents."""

import hashlib
import json
import logging
import shutil
from pathlib import Path
from uuid import uuid4

from retrieval.corpus import load_local_corpus
from web.presentation import public_url
from web.store import dumps

logger = logging.getLogger(__name__)
UPLOAD_SUFFIXES = {".pdf", ".md", ".txt"}


def _metadata(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                meta = json.loads(line)
                pid = meta["paper_id"]
                if not isinstance(pid, str) or not pid.strip() or Path(pid).name != pid:
                    raise ValueError("invalid paper ID")
            except (ValueError, TypeError, KeyError) as exc:
                logger.warning(
                    "Skipping invalid paper metadata at line %d: %s", number, exc
                )
                continue
            yield pid, meta


def _original(corpus: Path, pid: str, meta: dict) -> Path | None:
    source = str(meta.get("source") or "")
    if source and not public_url(source):
        candidate = Path(source)
        if candidate.suffix.lower() in UPLOAD_SUFFIXES and candidate.is_file():
            return candidate.resolve()
    pdf = corpus / "papers" / "pdf" / f"{pid}.pdf"
    return pdf if pdf.is_file() else None


def _text(corpus: Path, pid: str, meta: dict, original: Path | None) -> str:
    text_file = corpus / "papers" / "text" / f"{pid}.txt"
    if text_file.is_file():
        text = text_file.read_text(encoding="utf-8")
        if text.strip():
            return text
    if original:
        report = load_local_corpus(original)
        if report.documents:
            return report.documents[0]["text"]
    return str(meta.get("text") or meta.get("abstract") or "")


def _own_copy(original: Path, directory: Path, pid: str) -> Path:
    name = hashlib.sha256(pid.encode()).hexdigest()[:24] + original.suffix.lower()
    destination = directory / name
    temporary = directory / (name + "." + uuid4().hex)
    try:
        shutil.copyfile(original, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def sync_sources(db, config, originals: Path, indexed: set[str]) -> None:
    """Fill absent rows or missing assets, including placeholders from older workspaces."""
    for pid, meta in _metadata(config.papers_meta_path):
        row = db.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
        owned = Path(row["original"]) if row and row["original"] else None
        if owned and not owned.is_file():
            owned = None
        text = row["text"] if row else ""
        if text.strip() and owned:
            continue
        try:
            original = owned or _original(config.corpus_dir, pid, meta)
            if not text.strip():
                text = _text(config.corpus_dir, pid, meta, original)
            if not text.strip() and not original and pid not in indexed:
                continue
            if not owned and original:
                owned = _own_copy(original, originals, pid)
        except (OSError, UnicodeError) as exc:
            logger.warning("Skipping unreadable local source for %s: %s", pid, exc)
            continue
        path = str(owned) if owned else None
        if row is None:
            db.execute(
                "INSERT INTO papers(id, metadata, original, text) VALUES (?,?,?,?)",
                (pid, dumps(meta), path, text),
            )
        elif text != row["text"] or path != row["original"]:
            # Preserve IDs, notes, and any metadata already provided by the user.
            metadata = {**meta, **json.loads(row["metadata"])}
            db.execute(
                "UPDATE papers SET metadata=?, original=?, text=? WHERE id=?",
                (dumps(metadata), path, text, pid),
            )
