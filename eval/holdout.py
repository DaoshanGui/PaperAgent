"""Build and score a paper-disjoint, opt-in test corpus. No implicit downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.datasets import read_jsonl, write_jsonl
from eval.evidence import catalogue, targets

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "holdout_v1"
ENTITY_SHA256 = "fbdcb8306e0b8c5e06178705cd935b156d14f072247ec17504b79a10aeb16819"
MANIFEST_SHA256 = "5b4ed8b236dbf3bef5ce838add1302711bb177f10c83beb69040ba3a9c8e88cc"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def validate_split(sources, questions, old_papers, old_questions):
    """Do not allow aliases of earlier papers, reused questions or unlabelled targets."""
    titles = {normalized(p["title"]) for p in old_papers}
    papers = {normalized(p["paper_id"]) for p in old_papers}
    numbers = set(re.findall(r"\b\d{4}\.\d{4,5}", json.dumps(old_papers)))
    allowed = set()
    for paper in sources:
        pid, title = normalized(paper["paper_id"]), normalized(paper["title"])
        arxiv = paper["arxiv"]
        if not re.fullmatch(r"\d{4}\.\d{4,5}v[1-9]\d*", arxiv):
            raise ValueError("A versioned arXiv identifier is required")
        number = arxiv.split("v")[0]
        if not pid or not title or pid in papers or title in titles or number in numbers:
            raise ValueError("Repeated or overlapping source paper")
        papers.add(pid)
        titles.add(title)
        numbers.add(number)
        allowed.add(paper["paper_id"])
    used = {
        normalized(q.get(key, ""))
        for q in old_questions
        for key in ("query", "question", "standalone_query", "user_message")
    }
    ids, covered = set(), set()
    for row in questions:
        q = normalized(row["query"])
        if not q or q in used or row["id"] in ids or not re.fullmatch(r"H-\d{3}", row["id"]):
            raise ValueError("Duplicate or invalid holdout question")
        used.add(q)
        ids.add(row["id"])
        parts = row["evidence"]
        owners = {item["paper_id"] for item in parts}
        if not owners or not owners <= allowed or len(owners) != len(parts):
            raise ValueError("Expected one independent target per named paper")
        if any(not part["claim"].strip() for part in parts):
            raise ValueError("Empty reference claim")
        covered.update(owners)
    if not questions or covered != allowed:
        raise ValueError("Holdout contains an untested paper")


def frozen_inputs(*, entity=False):
    folder = ROOT / "entity_v1" if entity else FROZEN
    expected = ENTITY_SHA256 if entity else MANIFEST_SHA256
    if sha(folder / "manifest.json") != expected:
        raise ValueError("Unexpected holdout manifest")
    manifest = json.loads((folder / "manifest.json").read_text())
    if sha(folder / "questions.jsonl") != manifest["questions_sha256"]:
        raise ValueError("Holdout questions changed. Publish a new version.")
    questions = read_jsonl(folder / "questions.jsonl")
    old = [
        r
        for name in ("B", "E", "I", "M", "R", "long_memory")
        for r in read_jsonl(ROOT / "data" / (name + ".jsonl"))
    ]
    papers = read_jsonl(ROOT.parent / "corpus/papers_meta.jsonl")
    if entity:
        previous, questions_h = frozen_inputs()
        papers.extend(previous["papers"])
        old.extend(questions_h)
        if {q["id"] for q in questions} & {q["id"] for q in questions_h}:
            raise ValueError("Overlapping holdout case IDs")
    validate_split(manifest["papers"], questions, papers, old)
    return manifest, questions


def load_questions(corpus, *, entity=False):
    manifest, rows = frozen_inputs(entity=entity)
    file = corpus / "chunks.jsonl"
    if sha(file) != manifest["chunks_sha256"]:
        raise ValueError("Wrong holdout corpus or chunking")
    chunks = catalogue(read_jsonl(file))
    if {c["paper_id"] for c in chunks.values()} != {p["paper_id"] for p in manifest["papers"]}:
        raise ValueError("Unexpected paper inventory")
    for row in rows:
        for part in row["evidence"]:
            text = chunks[part["chunk_id"]]["text"]
            start, end = part["start"], part["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError("Invalid evidence span")
            quote = text[start:end]
            if hashlib.sha256(quote.encode()).hexdigest() != part["quote_sha256"]:
                raise ValueError("Evidence span changed")
            part["quote"] = quote
        row["ground_truth_chunk_ids"] = [p["chunk_id"] for p in row["evidence"]]
        targets(row, chunks)
    return rows


def prepare(source_dir, config, *, download=False, entity=False):
    from corpus.indexing import build_indexes
    from corpus.pdf_text import extract_text_from_pdf
    from retrieval.literature import ArxivSearch

    manifest, _ = frozen_inputs(entity=entity)
    if config.corpus_dir.exists():
        raise FileExistsError("Prepare into a new corpus directory")
    if download:
        source_dir.mkdir(parents=True, exist_ok=True)
    meta, texts = [], {}
    for row in manifest["papers"]:
        pdf = source_dir / (row["paper_id"] + ".pdf")
        if download and not pdf.exists():
            with TemporaryDirectory(dir=source_dir) as folder:
                tmp = Path(folder) / "source.pdf"
                ArxivSearch().download(row["arxiv"], tmp)
                if sha(tmp) != row["pdf_sha256"]:
                    raise ValueError(f"Unexpected PDF version: {pdf.name}")
                pdf.hardlink_to(tmp)
        if sha(pdf) != row["pdf_sha256"]:
            raise ValueError(f"PDF changed: {pdf.name}")
        texts[row["paper_id"]] = extract_text_from_pdf(pdf)
        meta.append(
            {
                "paper_id": row["paper_id"],
                "title": row["title"],
                "source": "https://arxiv.org/abs/" + row["arxiv"],
            }
        )
    config.corpus_dir.mkdir(parents=True)
    text_dir = config.corpus_dir / "papers/text"
    text_dir.mkdir(parents=True)
    write_jsonl(config.papers_meta_path, meta)
    for pid, text in texts.items():
        (text_dir / (pid + ".txt")).write_text(text, encoding="utf-8")
    build_indexes(config)
    load_questions(config.corpus_dir, entity=entity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "prepare", "score"))
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--entity", action="store_true", help="Use the separate entity_v1 papers")
    args = parser.parse_args()
    manifest, questions = frozen_inputs(entity=args.entity)
    suite = "entity_v1" if args.entity else "holdout_v1"
    if args.action == "validate":
        print(
            f"Sealed {suite}: {len(questions)} queries, {len(manifest['papers'])} disjoint papers"
        )
        return
    if not args.corpus_dir:
        parser.error("Supply a separate --corpus-dir")
    from retrieval.config import RetrievalConfig

    cfg = RetrievalConfig(corpus_dir=args.corpus_dir, cache_dir=args.cache_dir, device="cpu")
    if args.action == "prepare":
        if not args.sources:
            parser.error("Specify a directory of public PDFs with --sources")
        prepare(args.sources, cfg, download=args.download, entity=args.entity)
        return
    if not args.output_dir or args.output_dir.exists():
        parser.error("A new --output-dir is required")
    from eval.run_evaluation import (
        require_index,
        retrieve_questions,
        summarize_predictions,
        write_results,
    )
    from retrieval.hybrid_search import HybridSearcher

    require_index(cfg)
    rows = load_questions(cfg.corpus_dir, entity=args.entity)
    output = retrieve_questions(rows, HybridSearcher(cfg))
    summary = summarize_predictions(output)
    run = {
        "suite": suite,
        "dataset_provenance": "paper_disjoint_pending_human_review",
        "manifest_sha256": sha(ROOT / suite / "manifest.json"),
        "retrieval_config": cfg.to_dict(),
        "index_manifest": json.loads(cfg.manifest_path.read_text()),
    }
    write_results(args.output_dir, output, summary, run)
    print(json.dumps(summary, indent=2))
    if any(r["status"] != "ok" for r in output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
