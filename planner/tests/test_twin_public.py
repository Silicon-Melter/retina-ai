"""The public face of the twin is read-only."""
from fastapi.testclient import TestClient

from twin.public import create_app


def test_nothing_can_be_posted_and_a_missing_twin_is_a_502():
    with TestClient(create_app("http://127.0.0.1:9")) as c:  # no twin there
        assert c.post("/observations", json={"cam": "9001", "ts": "t", "view_ok": True, "objects": [], "lanes": []}).status_code in (404, 405)
        assert c.put("/scene", json={}).status_code == 405 and c.get("/scene").status_code == 502
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
        assert c.get("/").status_code == 200 and "app.js" in c.get("/").text
