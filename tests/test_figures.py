import pymupdf
from tests.test_knowledge import import_paper
from tests.test_note_center import client


def test_figure_bound_to_verified_page(tmp_path):
    with client(tmp_path) as web:
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Chart 1")
            pdf.set_toc([[1, "Results", 1]])
            import_paper(web.app.state.workspace, "p", pdf.tobytes())
        url = "/api/papers/p"
        manifest = web.get(url + "/reader/manifest").json()
        assert manifest["outline"][0]["title"] == "Results"
        endpoint = url + "/figures"
        item = dict(
            version=manifest["document_version"],
            page=1,
            x=0.12,
            y=0.2,
            width=0.4,
            height=0.2,
            caption="我的解读",
        )
        for bad in [dict(page=2), dict(y=0.81), dict(width=-0.1), dict(caption=" ")]:
            assert web.post(endpoint, json={**item, **bad}).status_code == 422
        assert web.post(endpoint, json={**item, "version": "old"}).status_code == 409
        saved = web.post(endpoint, json=item).json()
        key = saved["id"]
        assert web.get(endpoint).json() == [{**item, **saved, "paper_id": "p"}]
        assert web.delete("/api/papers/other/figures/" + key).status_code == 404
        assert web.delete(endpoint + "/" + key).is_success
