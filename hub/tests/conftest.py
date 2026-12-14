"""Shared by the test files: the hub under test, its two sockets, the hub's clock, and the few helpers and constants
more than one file uses.

Every test starts a fresh hub (hub.py, store.py and trafficmap.py re-imported flat, like `python hub/hub.py`, on an
empty data dir) and talks to it with FastAPI's TestClient. The base URL's port stands in for the socket: :8001 is the
ingest socket and :8000 the public one. The tests import the plain names with `from conftest import ...`; the
fixtures need no import.
"""
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

HUB_DIR = Path(__file__).resolve().parent.parent / "hub"
TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
INGEST = "http://testserver:8001"
PUBLIC = "http://testserver:8000"
BKK = timezone(timedelta(hours=7))
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
MALFORMED = [b"", b"{", b'{"status": "draft",}', b"[1, 2", b"nul", b"\xff\xfe\x00", b"NaN", b'{"version": NaN}',
             b'{"x": Infinity}', b'{"x": -Infinity}']


# --- the hub under test ------------------------------------------------------------------------------------------

@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fresh hub module on an empty data dir."""
    monkeypatch.setenv("RETINA_INGEST_TOKEN", TOKEN)
    monkeypatch.setenv("RETINA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RETINA_INGEST_PORT", "8001")
    monkeypatch.setenv("RETINA_PUBLIC_PORT", "8000")
    monkeypatch.delenv("CASE_RETENTION_DAYS", raising=False)
    monkeypatch.syspath_prepend(str(HUB_DIR))
    for name in ("hub", "store", "trafficmap"):
        sys.modules.pop(name, None)
    import hub as module

    yield module
    for name in ("hub", "store", "trafficmap"):
        sys.modules.pop(name, None)


@pytest.fixture
def ingest(hub):
    """Client on the ingest socket. Entering it runs the app's startup, which opens cases.db."""
    with TestClient(hub.app, base_url=INGEST) as client:
        yield client


@pytest.fixture
def public(hub, ingest):
    """Client on the public socket of the same running app."""
    return TestClient(hub.app, base_url=PUBLIC)


class Clock:
    """Stands in for store.now(), the hub's clock (+07:00), moved by hand."""

    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t

    def tick(self, **delta):
        self.t += timedelta(**delta)


@pytest.fixture
def clock(hub, monkeypatch):
    import store

    clock = Clock(datetime(2026, 11, 1, 10, 0, tzinfo=BKK))
    monkeypatch.setattr(store, "now", clock)
    return clock


# --- helpers ---------------------------------------------------------------------------------------------------------

def rows(tmp_path, sql, *args):
    """Reads cases.db with a second connection (WAL lets it read while the hub runs)."""
    db = sqlite3.connect(tmp_path / "cases.db")
    try:
        return db.execute(sql, args).fetchall()
    finally:
        db.close()


def without(doc, key):
    return {k: v for k, v in doc.items() if k != key}


def case_doc(case_id="EM-104", **kw):
    """A Case as the EMS app sends it (made-up patient)."""
    doc = {
        "id": case_id, "status": "dispatched", "receivedAt": "2026-10-31T07:20:00.000Z", "operator": "#CT-102",
        "caller": {"name": "Test Caller", "phone": "000-000-0000"}, "patient": "Male, ~30 years",
        "symptoms": "ล้มจากมอเตอร์ไซค์ หมดสติ", "address": "Demo Road", "caseType": "MOI", "triage": "red",
        "hospitalId": "huachiew", "unitId": "ALS-04", "updatedAt": "2026-10-31T07:31:10.000Z", "version": 5,
    }
    doc.update(kw)
    return doc


def put_case(client, case_id="EM-104", **kw):
    r = client.put(f"/api/cases/{case_id}", json=case_doc(case_id, **kw), headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()
