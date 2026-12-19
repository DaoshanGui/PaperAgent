"""Ranges are assigned during splitting, including ambiguous repeated passages."""

import hashlib

import pytest

from retrieval.chunking import build_chunks_for_paper, build_chunks_from_source
from retrieval.config import RetrievalConfig
from retrieval.provenance import verify_version


def chunks(pages, **options):
    return build_chunks_for_paper(
        {"paper_id": "p1", "_reader_pages": pages, "_document_version": "v1"},
        "\n".join(pages),
        **options,
    )


@pytest.mark.parametrize("strategy", ["sliding", "paragraph"])
def test_offsets_repeat_after_skipped_sections_and_overlapping_windows(strategy):
    first = "Method\n" + "a" * 170 + "\nAppendix\n" + "a" * 114
    second = "Results\n" + "a" * 170
    records = chunks([first, second], strategy=strategy, chunk_size=40, overlap=10)
    assert len(records) == 12
    for i, record in enumerate(records):
        verify_version(record)
        (span,) = record["source_spans"]
        assert span["page"] == 1 + i // 6
        assert span["start"] == (i % 6) * 30
        assert span["end"] <= len([first, second][span["page"] - 1])
    with pytest.raises(ValueError):
        verify_version({**records[1], "source_spans": records[0]["source_spans"]})


def test_unicode_hyphenation_and_cross_page_ranges_are_reader_offsets():
    pages = ["  🧪  ﬁrst  e\u0301vi-\ndence", "continues here.   "]
    (record,) = chunks(pages)
    assert record["text"] == "🧪 first évidence continues here."
    assert record["source_spans"] == [
        {"page": 1, "start": 2, "end": len(pages[0])},
        {"page": 2, "start": 0, "end": len(pages[1].rstrip())},
    ]
    (other,) = chunks([pages[0] + " ", pages[1]], strategy="paragraph")
    assert other["source_spans"][0]["end"] == len(pages[0])


@pytest.mark.parametrize("strategy", ["sliding", "paragraph"])
def test_short_tail_merge_does_not_highlight_sections_excluded_from_the_chunk(strategy):
    head = "Method\nExisting results on a long paper with some text."
    tail = "Method\nBrief addition."
    page = head + "\nAppendix\nOff-topic material.\n" + tail
    (record,) = chunks([page], min_chunk_chars=40, strategy=strategy)
    assert "Off-topic" not in record["text"]
    excerpts = [page[s["start"] : s["end"]] for s in record["source_spans"]]
    assert excerpts == [head, tail]
    verify_version(record)


def test_unrelated_original_does_not_gain_offsets_from_partial_matches():
    (row,) = build_chunks_for_paper(
        {
            "paper_id": "p",
            "_reader_pages": ["Repeated sentence. Wrong copy."],
            "_document_version": "v1",
        },
        "Repeated sentence. Right copy.",
    )
    assert row["source_spans"] == []


def test_direct_cli_build_maps_markdown_without_copying_body_into_metadata(tmp_path):
    path = tmp_path / "summary.md"
    path.write_text("# Title\n\n🧪  ﬁrst observation in the original Markdown. " * 2)
    config = RetrievalConfig(corpus_dir=tmp_path / "output")
    records, _ = build_chunks_from_source(path, config)
    (chunk,) = records
    assert chunk["document_version"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert chunk["source_spans"] == [{"page": 1, "start": 0, "end": len(path.read_text().strip())}]
    assert "observation" not in config.papers_meta_path.read_text()
    verify_version(chunk)
