"""Reader requests cannot silently mix original versions or expand every PDF page."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tests.support import WEB_HEADERS
from tests.test_provenance import complete, two_pages
from web.app import create_app
from web.pdf_reader import page_layout


@pytest.mark.parametrize("pdf", [True, False])
def test_manifest_and_single_page_reads(tmp_path, pdf):
    app = create_app(
        {"model": "demo", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}, tmp_path / "web"
    )
    with TestClient(app, headers=WEB_HEADERS) as client:
        data = (
            ("sample.pdf", two_pages()) if pdf else ("sample.txt", "A single page of text".encode())
        )
        pid = complete(client, "/api/papers", files={"file": data})["result"]["paper_id"]
        url = "/api/papers/" + pid
        legacy = client.get(url + "/reader").json()
        with patch("web.pdf_reader.page_layout", wraps=page_layout) as layout:
            info = client.get(url + "/reader/manifest").json()
            assert info["page_count"] == (2 if pdf else 1)
            assert info["document_version"] == legacy["document_version"]
            assert not layout.called
            assert all("characters" not in p and "text" not in p for p in info["pages"])
            version = {"version": info["document_version"]}
            last = url + f"/reader/pages/{info['page_count']}"
            assert client.get(last, params=version).json() == legacy["pages"][-1]
            assert layout.call_count == int(pdf)
            assert client.get(url + "/reader/pages/0", params=version).status_code == 404
            assert client.get(last).status_code == 422
        path = Path(app.state.workspace.library.paper(pid)["original"])
        path.write_bytes(path.read_bytes() + b" ")
        assert client.get(last, params=version).status_code == 409
        if pdf:
            assert client.get(url + "/pages/1.png", params=version).status_code == 409
