"""Batch ranking preserves coverage and confines model selections to supplied IDs."""

import json

import pytest

from pipeline.discovery import BATCH_SIZE, select_papers
from pipeline.structured import StageCompletionError, StageParseError


def papers(count):
    return [
        {
            "paper_id": f"p{i}",
            "title": f"paper {i}",
            "introduction_chunks": [{"text": "rareword" if i == count - 1 else "background"}],
        }
        for i in range(count)
    ]


class Judge:
    def __init__(self, failure=None):
        self.batches = []
        self.failure = failure

    def complete(self, stage, prompt):
        assert stage == "Reflect"
        batch = json.JSONDecoder().raw_decode(prompt.split("Catalogue: ")[1])[0]
        ids = [s["paper_id"] for s in batch]
        self.batches.append(ids)
        selected = [ids[0]]
        if len(self.batches) > 1:
            if self.failure == "exception":
                raise RuntimeError("interrupted")
            if self.failure == "foreign":
                selected = self.batches[0][:1]
        return json.dumps(
            {
                "matches": [{"paper_id": pid, "reason": "topic"} for pid in selected],
                "reason": "tested",
            }
        )


def test_large_catalogue_checks_every_paper_and_caps_merged_results():
    model = Judge()
    catalogue = papers(2 * BATCH_SIZE + 1)
    decision = select_papers(model, "rareword", catalogue, result_count=2)
    assert decision["batches"] == len(model.batches) == 3
    assert max(map(len, model.batches)) <= BATCH_SIZE
    assert sorted(sum(model.batches, [])) == sorted(item["paper_id"] for item in catalogue)
    selected = [match["paper_id"] for match in decision["matches"]]
    assert len(set(selected)) == len(selected) == 2
    assert selected[0] == catalogue[-1]["paper_id"]


@pytest.mark.parametrize(
    "failure,error", [("foreign", StageParseError), ("exception", StageCompletionError)]
)
def test_batch_failure_cannot_be_reported_as_complete(failure, error):
    with pytest.raises(error):
        select_papers(Judge(failure), "rareword", papers(BATCH_SIZE + 1))
