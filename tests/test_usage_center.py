from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import pytest
from pipeline.client import NativeProviderClient
from providers import AssistantTurn
from tests.test_note_center import client
from web.usage_center import LimitReached


def test_reserve_concurrently_and_preserve_on_error(tmp_path):
    with client(tmp_path) as web:
        usage = web.app.state.workspace.usage
        url = "/api/usage"
        assert web.put(url, json={"daily_cny": 2}).status_code == 422
        assert web.put(
            url, json={"input_rate": "1", "output_rate": "2", "daily_calls": 1}
        ).is_success
        assert web.put(url, json={"mode": "local"}).status_code == 409
        fired = []

        def request(**kwargs):
            fired.append(True)
            yield AssistantTurn("answer", [], 1000, 500)

        def read(i):
            model = NativeProviderClient({"model": "fixture"}, transport=request)
            usage.attach(model, paper="one")
            try:
                return model.complete("ReadingLink", "question")
            except LimitReached:
                return "blocked"

        with ThreadPoolExecutor(5) as pool:
            outcomes = list(pool.map(read, range(5)))
        assert outcomes.count("answer") == 1 and len(fired) == 1
        summary = web.get(url).json()["today"]
        assert summary["calls"] == summary["reading"] == 1
        assert Decimal(str(summary["cost"])) == Decimal("0.002")
        assert web.put(url, json=dict(revision=1, daily_tokens=1501)).is_success
        assert read(5) == "blocked"
        assert web.put(url, json=dict(revision=2, mode="local")).is_success
        assert read(5) == "blocked"
        assert web.put(
            url, json=dict(revision=3, daily_cny="0.001", input_rate=1, output_rate=2)
        ).is_success
        assert read(5) == "blocked"
        assert web.put(url, json=dict(revision=4, mode="economy")).is_success

        def broken(**kwargs):
            assert kwargs["config"]["max_tokens"] == 2048
            raise ConnectionError("failed")

        model = NativeProviderClient({"model": "fixture"}, transport=broken)
        usage.attach(model)
        with pytest.raises(ConnectionError):
            model.complete("NLU", "question")
        t = web.get(url).json()["total"]
        assert t["failed"] == t["missing"] == 1 and t["calls"] == 2 and t["reserved_tokens"] > 2048


def test_web_link_accounting_and_local_mode(tmp_path, monkeypatch):
    from tests.test_personal_profile import edit, upload
    from tests.support import WEB_HEADERS
    from fastapi.testclient import TestClient
    from web.app import create_app

    monkeypatch.setattr("web.app.has_api_key", lambda config: True)

    def stream(**kwargs):
        yield AssistantTurn('{"related":false}', [], 33, 7)

    monkeypatch.setattr("pipeline.client.stream", stream)
    config = {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    with TestClient(create_app(config, tmp_path / "data"), headers=WEB_HEADERS) as web:
        paper = upload(web, "Useful related studies for retrieval.")
        goal = edit(web, "question", "how?")["revision"]
        web.put("/api/profile/reading-hints", json={"enabled": True})
        path = f"/api/papers/{paper}/reading-link"
        body = {"page": 1, "start": 0, "revision": goal}
        sid = web.post("/api/sessions").json()["id"]
        assert web.put("/api/usage", json={"mode": "local"}).is_success
        assert web.post(path, json=body).status_code == 409
        assert (
            web.post("/api/sessions/" + sid + "/messages", json={"question": "how?"}).status_code
            == 409
        )
        assert not web.get("/api/usage").json()["total"]["calls"]
        assert web.put("/api/usage", json={"mode": "deep", "revision": 1}).is_success
        for _ in range(2):
            assert web.post(path, json=body).is_success
        assert web.get("/api/usage").json()["total"]["reading"] == 1
