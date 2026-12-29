import json
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.result_cache import CachedSearcher
from web.answer_markdown import answer_markdown
from web.presentation import answer_html
from tests.test_research import example
from tests.test_note_center import client


def test_cached_results_are_not_shared_mutable_or_cross_scope(tmp_path, monkeypatch):
    calls = []

    def run(self, *a, **kw):
        calls.append((self.paper_ids, a, kw))
        return [{"nested": [len(calls)]}]

    monkeypatch.setattr(HybridSearcher, "search", run)
    cfg = RetrievalConfig(corpus_dir=tmp_path)
    a = CachedSearcher(cfg, frozenset(["one"]))
    b = CachedSearcher(cfg, frozenset(["two"]))
    a.search("same")[0]["nested"].clear()
    assert a.search("same")[0]["nested"] == [1]
    assert b.search("same")[0]["nested"] == [2]
    a.search("same", filters={"paper_ids": ["two"]})
    a.search("same", mode="dense")
    a.search("same", sparse_query="other")
    cfg.manifest_path.write_text("new")
    assert a.search("same")[0]["nested"] == [6]
    a.reset()
    assert a.search("same")[0]["nested"] == [7]


def test_one_target_in_large_scope(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        job, result, trace = example(ws)
        trace["plan"]["tasks"] = [dict(target="A", paper_id="passages", verified=["one"])]
        with ws.store.connect() as db:
            db.execute("update job_traces set trace=?", (json.dumps(trace),))
        paper = web.get(f"/api/jobs/{job}/evidence").json()["papers"][-1]
        assert paper["outside_task"] and paper["notice"] == "本轮未涉及"


def test_markdown_includes_structure_without_hidden_attributes():
    original = "**Strong**\n\n| A | B |\n|---|---|\n| One | Two |\n\n1. [link](https://example.org)\n2. code\n\n```python\nprint('foo')\n```"
    md = answer_markdown(answer_html(original, []))
    for part in [
        "**Strong**",
        "| A | B |",
        "|---|---|",
        "1. [link](<https://example.org>)",
        "2. code",
        "print('foo')",
        "```",
    ]:
        assert part in md
    assert "private" not in answer_markdown(
        '<a href="javascript:private">ok</a><script>private</script>'
    )
