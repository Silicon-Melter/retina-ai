"""H1 case record checks: cases, case events, units, GPS fixes, access log and retention on the hub's ingest socket.

Run from the repo root:  python -m pytest -q tests   (needs hub/requirements-dev.txt)
The hub under test, its two sockets and the hub's clock are fixtures in conftest.py: every test starts a fresh hub and
talks to it with FastAPI's TestClient, and the base URL's port stands in for the socket (:8001 ingest, :8000 public).
All patient data here is made up.
"""
import asyncio
import json
import re
import sqlite3
import types
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from conftest import AUTH, BKK, INGEST, MALFORMED, METHODS, TOKEN, case_doc, put_case, rows, without

MAX_BODY = 256 * 1024
UNIT_AT = "2026-10-31T07:31:10.000Z"  # the app's times are UTC; the EMS connector stamps fixes in +07:00
FIX_AT = "2026-10-31T14:32:00.000+07:00"


def counts(tmp_path):
    return {t: rows(tmp_path, f"SELECT count(*) FROM {t}")[0][0]
            for t in ("cases", "case_events", "units", "unit_positions", "access_log")}


def assert_nothing_stored(tmp_path):
    c = counts(tmp_path)
    assert (c["cases"], c["case_events"], c["units"], c["unit_positions"]) == (0, 0, 0, 0)


# --- documents the app sends (made-up patient) ----------------------------------------------------------------------

def event_doc(event_id, case_id="EM-104", **kw):
    doc = {"id": event_id, "caseId": case_id, "at": "2026-10-31T07:31:10.000Z", "type": "patient.onboard",
           "from": "at_scene", "to": "patient_onboard", "actor": {"role": "crew", "name": "ALS-04"}, "data": {}}
    doc.update(kw)
    return doc


def unit_doc(unit_id="ALS-04", **kw):
    doc = {"id": unit_id, "base": "Hua Chiew", "equipment": "ALS", "status": "busy", "note": "", "caseId": "EM-104",
           "position": {"lat": 13.7565, "lon": 100.499, "speedKmh": 40, "heading": 90, "at": UNIT_AT}}
    doc.update(kw)
    return doc


def fix(ts=FIX_AT, **kw):
    doc = {"ts": ts, "lat": 13.757, "lon": 100.4995, "speed_kmh": 41.5, "heading": 92.0, "case_id": "EM-104"}
    doc.update(kw)
    return doc


def position_of(f):
    """The unit position the hub builds from a fix (the Unit type's camelCase)."""
    return {"lat": f["lat"], "lon": f["lon"], "speedKmh": f.get("speed_kmh"), "heading": f.get("heading"), "at": f["ts"]}


def unit_position(client, unit_id="ALS-04"):
    return next(u for u in client.get("/api/units", headers=AUTH).json() if u["id"] == unit_id)["position"]


def post_fixes(client, body, unit_id="ALS-04"):
    r = client.post(f"/api/units/{unit_id}/positions", json=body, headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()


def put_unit(client, unit_id="ALS-04", **kw):
    r = client.put(f"/api/units/{unit_id}", json=unit_doc(unit_id, **kw), headers=AUTH)
    assert r.status_code == 200, r.text


def get_case(client, case_id="EM-104", events=False):
    return client.get(f"/api/cases/{case_id}" + ("?events=1" if events else ""), headers=AUTH)


def case_body_of(size):
    """A Case whose JSON is exactly `size` bytes."""
    base = len(json.dumps(case_doc(symptoms=""), separators=(",", ":")))
    body = json.dumps(case_doc(symptoms="x" * (size - base)), separators=(",", ":")).encode()
    assert len(body) == size
    return body


ROUTES = [
    pytest.param("PUT", "/api/cases/EM-104", case_doc(), id="PUT case"),
    pytest.param("POST", "/api/cases/EM-104/events", [event_doc("e1")], id="POST events"),
    pytest.param("PUT", "/api/units/ALS-04", unit_doc(), id="PUT unit"),
    pytest.param("POST", "/api/units/ALS-04/positions", fix(), id="POST positions"),
    pytest.param("GET", "/api/cases?open=1", None, id="GET open cases"),
    pytest.param("GET", "/api/cases/EM-104?events=1", None, id="GET case"),
    pytest.param("GET", "/api/units", None, id="GET units"),
]
WRITES = [r for r in ROUTES if r.values[0] in ("PUT", "POST")]
PRIVATE_PATHS = [  # every form of a private path that a wrong method or a trailing slash could use to show it exists
    "/api/cases", "/api/cases/", "/api/cases/EM-104", "/api/cases/EM-104/", "/api/cases/EM-104/events",
    "/api/units", "/api/units/", "/api/units/ALS-04", "/api/units/ALS-04/positions",
    "/api/units/ALS-04/position", "/api/plans/pl-12345678/explored", "/api/plans/by-case/EM-104/explored",
]


# --- the spec's checks -------------------------------------------------------------------------------------------------

def test_put_v2_then_v1_keeps_v2(ingest, tmp_path):
    first = ingest.put("/api/cases/EM-104", json=case_doc(status="en_route", version=2), headers=AUTH)
    assert first.status_code == 200
    assert first.json() == {"ok": True, "stored_version": 2, "applied": True}
    stale = ingest.put("/api/cases/EM-104", json=case_doc(status="dispatched", version=1), headers=AUTH)
    assert stale.status_code == 200
    assert stale.json() == {"ok": True, "stored_version": 2, "applied": False}
    same = ingest.put("/api/cases/EM-104", json=case_doc(status="at_scene", version=2), headers=AUTH)
    assert same.json() == {"ok": True, "stored_version": 2, "applied": False}
    stored = get_case(ingest).json()["case"]
    assert (stored["status"], stored["version"]) == ("en_route", 2)
    assert rows(tmp_path, "SELECT id, version, status FROM cases") == [("EM-104", 2, "en_route")]
    newer = ingest.put("/api/cases/EM-104", json=case_doc(status="at_scene", version=3), headers=AUTH)
    assert newer.json() == {"ok": True, "stored_version": 3, "applied": True}
    assert get_case(ingest).json()["case"]["status"] == "at_scene"


def test_version_zero_is_a_valid_first_write_and_millisecond_versions_work(ingest):
    assert put_case(ingest, "EM-110", version=0) == {"ok": True, "stored_version": 0, "applied": True}
    assert put_case(ingest, "EM-110", version=0)["applied"] is False
    assert put_case(ingest, "EM-110", version=1793431200014) == {
        "ok": True, "stored_version": 1793431200014, "applied": True}


def test_events_posted_twice_are_stored_once(ingest, tmp_path):
    events = [event_doc("e1"), event_doc("e2", type="er.pre_arrival")]
    first = ingest.post("/api/cases/EM-104/events", json=events, headers=AUTH)
    assert first.status_code == 200 and first.json() == {"ok": True, "inserted": 2}
    again = ingest.post("/api/cases/EM-104/events", json=events, headers=AUTH)
    assert again.json() == {"ok": True, "inserted": 0}
    mixed = ingest.post("/api/cases/EM-104/events", json=[events[1], event_doc("e3")], headers=AUTH)
    assert mixed.json() == {"ok": True, "inserted": 1}
    assert ingest.post("/api/cases/EM-104/events", json=[], headers=AUTH).json() == {"ok": True, "inserted": 0}
    assert rows(tmp_path, "SELECT id, case_id, type FROM case_events ORDER BY id") == [
        ("e1", "EM-104", "patient.onboard"), ("e2", "EM-104", "er.pre_arrival"), ("e3", "EM-104", "patient.onboard")]


def test_an_event_is_never_overwritten(ingest, tmp_path):
    ingest.post("/api/cases/EM-104/events", json=[event_doc("e1")], headers=AUTH)
    changed = ingest.post("/api/cases/EM-104/events", json=[event_doc("e1", type="case.cancelled")], headers=AUTH)
    assert changed.json() == {"ok": True, "inserted": 0}
    assert rows(tmp_path, "SELECT type FROM case_events") == [("patient.onboard",)]


@pytest.mark.parametrize("method, path, body", ROUTES)
@pytest.mark.parametrize("headers", [{}, AUTH], ids=["no token", "good token"])
def test_every_h1_route_is_404_on_the_public_socket(public, method, path, body, headers):
    r = public.request(method, path, json=body, headers=headers)
    assert r.status_code == 404


@pytest.mark.parametrize("path", PRIVATE_PATHS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("headers", [{}, AUTH], ids=["no token", "good token"])
def test_every_request_to_a_private_path_is_404_on_the_public_socket(public, method, path, headers):
    r = public.request(method, path, content=b"{}", headers=headers, follow_redirects=False)
    assert r.status_code == 404


@pytest.mark.parametrize("path", ["/api/cases/EM-104%0A", "/api/cases/%20", "/api/units/ALS-04%0A/positions"])
def test_odd_forms_of_a_private_path_are_404_on_the_public_socket_too(public, path):
    for method in METHODS:
        assert public.request(method, path, headers=AUTH, follow_redirects=False).status_code == 404, method


def test_the_public_404_for_a_private_path_is_the_same_as_for_an_unknown_path(public):
    unknown = public.get("/api/nothing-here")
    assert unknown.status_code == 404
    for method, path in (("GET", "/api/cases/EM-104"), ("DELETE", "/api/cases/EM-104"), ("GET", "/api/cases/"),
                         ("PUT", "/api/units/ALS-04/positions"), ("OPTIONS", "/api/units"), ("POST", "/api/cases")):
        r = public.request(method, path, headers=AUTH, follow_redirects=False)
        assert (r.status_code, r.content, r.headers["content-type"]) == (
            404, unknown.content, unknown.headers["content-type"]), (method, path)


def test_the_public_socket_stores_and_logs_nothing(public, tmp_path):
    for param in ROUTES:
        method, path, body = param.values
        assert public.request(method, path, json=body, headers=AUTH).status_code == 404
    assert counts(tmp_path) == {"cases": 0, "case_events": 0, "units": 0, "unit_positions": 0, "access_log": 0}


@pytest.mark.parametrize("auth", [None, "Bearer wrong", f"Basic {TOKEN}", TOKEN], ids=["none", "wrong", "scheme", "bare"])
@pytest.mark.parametrize("method, path, body", ROUTES)
def test_no_or_wrong_token_is_401(ingest, tmp_path, method, path, body, auth):
    headers = {} if auth is None else {"Authorization": auth}
    r = ingest.request(method, path, json=body, headers=headers)
    assert r.status_code == 401
    assert_nothing_stored(tmp_path)


@pytest.mark.parametrize("path", PRIVATE_PATHS)
@pytest.mark.parametrize("method", METHODS)
def test_without_a_token_every_private_path_is_401_and_logged_once(ingest, tmp_path, method, path):
    r = ingest.request(method, path, content=b"{}", follow_redirects=False)
    assert r.status_code == 401  # not 405 for a wrong method, not 307 for a trailing slash
    assert rows(tmp_path, "SELECT method, path, status, caller FROM access_log") == [(method, path, 401, None)]


def test_a_wrong_method_without_a_token_is_401_not_405_and_is_logged(ingest, tmp_path):
    r = ingest.delete("/api/cases/EM-104", headers={"X-Retina-Caller": "bridge"})
    assert r.status_code == 401
    assert rows(tmp_path, "SELECT method, path, status, caller FROM access_log") == [
        ("DELETE", "/api/cases/EM-104", 401, "bridge")]


@pytest.mark.parametrize("method, path, body", WRITES)
def test_a_300kb_body_is_413(ingest, tmp_path, method, path, body):
    big = b'{"pad": "' + b"x" * (300 * 1024) + b'"}'
    r = ingest.request(method, path, content=big, headers=AUTH)
    assert r.status_code == 413
    assert "256 KB" in r.json()["detail"]
    assert_nothing_stored(tmp_path)


def test_body_limit_is_exactly_256kb(ingest):
    assert ingest.put("/api/cases/EM-104", content=case_body_of(MAX_BODY), headers=AUTH).status_code == 200
    assert ingest.put("/api/cases/EM-104", content=case_body_of(MAX_BODY + 1), headers=AUTH).status_code == 413


def test_a_chunked_upload_over_the_limit_is_413_too(ingest):
    chunks = (b"x" * 1000 for _ in range(300))  # no Content-Length header: the cap must hold while streaming
    assert ingest.put("/api/cases/EM-104", content=chunks, headers=AUTH).status_code == 413


def test_checks_run_in_order_port_token_size_then_validation(ingest, public):
    big_and_malformed = b"{" + b"x" * (300 * 1024)
    assert public.put("/api/cases/EM-104", content=big_and_malformed, headers=AUTH).status_code == 404
    assert ingest.put("/api/cases/EM-104", content=big_and_malformed).status_code == 401
    assert ingest.put("/api/cases/EM-104", content=big_and_malformed, headers=AUTH).status_code == 413
    assert ingest.put("/api/cases/em-104", content=b"{", headers=AUTH).status_code == 400
    # an oversized body is refused before the path id is looked at
    assert ingest.put("/api/cases/em-104", content=big_and_malformed, headers=AUTH).status_code == 413
    assert public.get("/api/cases/em-104", headers=AUTH).status_code == 404


# --- validation: 400 with a readable message -----------------------------------------------------------------------

def bad(name, method, path, body, fragment):
    return pytest.param(method, path, body, fragment, id=name)


BAD_REQUESTS = [
    bad("case id too short", "PUT", "/api/cases/EM-12", case_doc("EM-12"), "case id"),
    bad("case id lowercase", "PUT", "/api/cases/em-104", case_doc("em-104"), "case id"),
    bad("case id too long", "PUT", "/api/cases/EM-1234567", case_doc("EM-1234567"), "case id"),
    bad("case id with other digits", "PUT", "/api/cases/EM-١٢٣", case_doc("EM-١٢٣"), "case id"),
    bad("case id in events path", "POST", "/api/cases/EM-12/events", [event_doc("e1", "EM-12")], "case id"),
    bad("case id in GET", "GET", "/api/cases/EM-12", None, "case id"),
    bad("case id in GET with events", "GET", "/api/cases/104?events=1", None, "case id"),
    bad("body id is another case", "PUT", "/api/cases/EM-104", case_doc("EM-105"), "does not match"),
    bad("body id is null", "PUT", "/api/cases/EM-104", case_doc(id=None), "does not match"),
    bad("status not in the set", "PUT", "/api/cases/EM-104", case_doc(status="open"), "status"),
    bad("status null", "PUT", "/api/cases/EM-104", case_doc(status=None), "status"),
    bad("status missing", "PUT", "/api/cases/EM-104", without(case_doc(), "status"), "status"),
    bad("version negative", "PUT", "/api/cases/EM-104", case_doc(version=-1), "version"),
    bad("version bool", "PUT", "/api/cases/EM-104", case_doc(version=True), "version"),
    bad("version float", "PUT", "/api/cases/EM-104", case_doc(version=1.5), "version"),
    bad("version text", "PUT", "/api/cases/EM-104", case_doc(version="3"), "version"),
    bad("version missing", "PUT", "/api/cases/EM-104", without(case_doc(), "version"), "version"),
    bad("version beyond 64 bits", "PUT", "/api/cases/EM-104", case_doc(version=2**63), "version"),
    bad("case body a list", "PUT", "/api/cases/EM-104", [case_doc()], "JSON object"),
    bad("events not a list", "POST", "/api/cases/EM-104/events", event_doc("e1"), "list"),
    bad("event not an object", "POST", "/api/cases/EM-104/events", ["e1"], "events[0]"),
    bad("event id with a space", "POST", "/api/cases/EM-104/events", [event_doc("has space")], "events[0].id"),
    bad("event id too long", "POST", "/api/cases/EM-104/events", [event_doc("x" * 65)], "events[0].id"),
    bad("event id empty", "POST", "/api/cases/EM-104/events", [event_doc("")], "events[0].id"),
    bad("event id a number", "POST", "/api/cases/EM-104/events", [event_doc(5)], "events[0].id"),
    bad("event id missing", "POST", "/api/cases/EM-104/events", [without(event_doc("e1"), "id")], "events[0].id"),
    bad("second event bad", "POST", "/api/cases/EM-104/events", [event_doc("ok-1"), event_doc("bad id")], "events[1].id"),
    bad("event of another case", "POST", "/api/cases/EM-104/events", [event_doc("e1", "EM-105")], "events[0].caseId"),
    bad("event without caseId", "POST", "/api/cases/EM-104/events", [without(event_doc("e1"), "caseId")], "events[0].caseId"),
    bad("event without at", "POST", "/api/cases/EM-104/events", [without(event_doc("e1"), "at")], "events[0].at"),
    bad("event without type", "POST", "/api/cases/EM-104/events", [without(event_doc("e1"), "type")], "events[0].type"),
    bad("unit id lowercase", "PUT", "/api/units/als-04", unit_doc("als-04"), "unit id"),
    bad("unit id one digit", "PUT", "/api/units/ALS-4", unit_doc("ALS-4"), "unit id"),
    bad("unit id in positions path", "POST", "/api/units/ALS-4/positions", fix(), "unit id"),
    bad("body id is another unit", "PUT", "/api/units/ALS-04", unit_doc("BLS-11"), "does not match"),
    bad("unit status not in the set", "PUT", "/api/units/ALS-04", unit_doc(status="sleeping"), "status"),
    bad("unit status missing", "PUT", "/api/units/ALS-04", without(unit_doc(), "status"), "status"),
    bad("unit body a string", "PUT", "/api/units/ALS-04", "ALS-04", "JSON object"),
    bad("lat below the range", "POST", "/api/units/ALS-04/positions", fix(lat=12.99), "position.lat"),
    bad("lat above the range", "POST", "/api/units/ALS-04/positions", fix(lat=14.51), "position.lat"),
    bad("lon below the range", "POST", "/api/units/ALS-04/positions", fix(lon=99.99), "position.lon"),
    bad("lon above the range", "POST", "/api/units/ALS-04/positions", fix(lon=101.51), "position.lon"),
    bad("lat text", "POST", "/api/units/ALS-04/positions", fix(lat="13.75"), "position.lat"),
    bad("lat missing", "POST", "/api/units/ALS-04/positions", without(fix(), "lat"), "position.lat"),
    bad("lon null", "POST", "/api/units/ALS-04/positions", fix(lon=None), "position.lon"),
    bad("ts missing", "POST", "/api/units/ALS-04/positions", without(fix(), "ts"), "position.ts"),
    bad("ts not a time", "POST", "/api/units/ALS-04/positions", fix("yesterday"), "position.ts"),
    bad("ts a number", "POST", "/api/units/ALS-04/positions", fix(5), "position.ts"),
    bad("speed text", "POST", "/api/units/ALS-04/positions", fix(speed_kmh="fast"), "position.speed_kmh"),
    bad("heading bool", "POST", "/api/units/ALS-04/positions", fix(heading=True), "position.heading"),
    bad("fix case id malformed", "POST", "/api/units/ALS-04/positions", fix(case_id="EM104"), "position.case_id"),
    bad("second fix bad", "POST", "/api/units/ALS-04/positions", [fix(), fix(lat=10)], "positions[1].lat"),
    bad("fix not an object", "POST", "/api/units/ALS-04/positions", [5], "positions[0]"),
    bad("positions body a number", "POST", "/api/units/ALS-04/positions", 5, "position"),
]


@pytest.mark.parametrize("method, path, body, fragment", BAD_REQUESTS)
def test_bad_input_is_400_with_a_readable_message(ingest, tmp_path, method, path, body, fragment):
    r = ingest.request(method, path, json=body, headers=AUTH)
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert isinstance(detail, str) and fragment in detail
    assert_nothing_stored(tmp_path)


@pytest.mark.parametrize("method, path, body", WRITES)
@pytest.mark.parametrize("raw", MALFORMED)
def test_malformed_json_is_400(ingest, tmp_path, method, path, body, raw):
    r = ingest.request(method, path, content=raw, headers=AUTH)
    assert r.status_code == 400
    assert "JSON" in r.json()["detail"]
    assert_nothing_stored(tmp_path)


def test_a_number_too_big_for_json_is_400(ingest, tmp_path):
    r = ingest.put("/api/cases/EM-104", content=b'{"status": "draft", "version": 0, "x": 1e999}', headers=AUTH)
    assert r.status_code == 400 and "JSON" in r.json()["detail"]
    assert_nothing_stored(tmp_path)


def test_a_batch_with_one_bad_item_stores_nothing(ingest, tmp_path):
    r = ingest.post("/api/cases/EM-104/events", json=[event_doc("e1"), event_doc("bad id")], headers=AUTH)
    assert r.status_code == 400
    r = ingest.post("/api/units/ALS-04/positions", json=[fix(), fix(lat=10)], headers=AUTH)
    assert r.status_code == 400
    assert_nothing_stored(tmp_path)


@pytest.mark.parametrize("lat, lon", [(13.0, 100.0), (14.5, 101.5), (13.0, 101.5), (14.5, 100.0)])
def test_the_position_bounds_are_inclusive(ingest, lat, lon):
    r = ingest.post("/api/units/ALS-04/positions", json=fix(lat=lat, lon=lon), headers=AUTH)
    assert r.status_code == 200 and r.json() == {"ok": True, "inserted": 1}


def test_sql_in_a_field_is_stored_as_text(ingest, tmp_path):
    nasty = "x'); DROP TABLE cases; --"
    ingest.post("/api/cases/EM-104/events", json=[event_doc("e1", type=nasty)], headers=AUTH)
    put_case(ingest)
    assert rows(tmp_path, "SELECT type FROM case_events") == [(nasty,)]
    assert counts(tmp_path)["cases"] == 1


# --- reading cases ---------------------------------------------------------------------------------------------------

def test_open_cases_newest_first(ingest, clock):
    statuses = [("EM-101", "draft"), ("EM-102", "awaiting_triage"), ("EM-103", "closed_no_unit"), ("EM-104", "en_route"),
                ("EM-105", "handed_over"), ("EM-106", "at_hospital"), ("EM-107", "unit_declined"),
                ("EM-108", "cancelled"), ("EM-109", "closed_no_transport"), ("EM-110", "patient_onboard"),
                ("EM-111", "dispatched"), ("EM-112", "at_scene")]
    for case_id, status in statuses:
        put_case(ingest, case_id, status=status)
        clock.tick(seconds=1)
    open_ids = lambda: [c["id"] for c in ingest.get("/api/cases?open=1", headers=AUTH).json()]  # noqa: E731
    assert open_ids() == ["EM-112", "EM-111", "EM-110", "EM-107", "EM-106", "EM-104", "EM-102"]
    # a change moves the case to the top; a stale write (not applied) does not
    put_case(ingest, "EM-102", status="dispatched", version=6)
    assert open_ids()[0] == "EM-102"
    clock.tick(seconds=1)
    assert put_case(ingest, "EM-104", status="at_scene", version=1)["applied"] is False
    assert open_ids() == ["EM-102", "EM-112", "EM-111", "EM-110", "EM-107", "EM-106", "EM-104"]
    # closing a case takes it off the list
    put_case(ingest, "EM-102", status="handed_over", version=7)
    assert "EM-102" not in open_ids()
    # without the filter, every case is listed, newest first
    everything = ingest.get("/api/cases", headers=AUTH).json()
    assert len(everything) == 12 and everything[0]["id"] == "EM-102"


def test_case_round_trips_exactly_and_events_come_oldest_first(ingest):
    case = case_doc(version=7)
    put_case(ingest, version=7)
    events = [event_doc("e3", at="2026-10-31T07:33:00.000Z"), event_doc("e1", at="2026-10-31T07:31:00.000Z"),
              event_doc("e2", at="2026-10-31T07:32:00.000Z"), event_doc("e5", at="2026-10-31T07:34:00.000Z"),
              event_doc("e4", at="2026-10-31T07:34:00.000Z")]
    ingest.post("/api/cases/EM-104/events", json=events, headers=AUTH)
    ingest.post("/api/cases/EM-105/events", json=[event_doc("other", "EM-105")], headers=AUTH)
    r = get_case(ingest, events=True)
    assert r.status_code == 200
    body = r.json()
    assert body["case"] == case  # Thai text and nested objects come back as sent
    assert [e["id"] for e in body["events"]] == ["e1", "e2", "e3", "e5", "e4"]  # by time, ties in arrival order
    assert body["events"][0] == events[1]
    plain = get_case(ingest).json()
    assert plain["case"] == case and "events" not in plain
    no_events = get_case(ingest, "EM-105", events=True)
    assert no_events.status_code == 404


def test_a_case_with_no_events_has_an_empty_list(ingest):
    put_case(ingest)
    assert get_case(ingest, events=True).json()["events"] == []


def test_unknown_case_is_404(ingest):
    r = get_case(ingest, "EM-999", events=True)
    assert r.status_code == 404 and isinstance(r.json()["detail"], str)


def test_a_case_without_an_id_in_the_body_gets_the_path_id(ingest):
    r = ingest.put("/api/cases/EM-150", json={"status": "draft", "version": 0}, headers=AUTH)
    assert r.json() == {"ok": True, "stored_version": 0, "applied": True}
    assert get_case(ingest, "EM-150").json()["case"]["id"] == "EM-150"


def test_cases_survive_a_restart(hub):
    with TestClient(hub.app, base_url=INGEST) as client:
        put_case(client)
    with TestClient(hub.app, base_url=INGEST) as client:
        assert get_case(client).json()["case"]["version"] == 5


# --- units and GPS fixes ------------------------------------------------------------------------------------------------

def test_put_unit_replaces_the_doc_and_get_units_lists_them(ingest, tmp_path):
    assert ingest.get("/api/units", headers=AUTH).json() == []
    assert ingest.put("/api/units/BLS-11", json=unit_doc("BLS-11", equipment="BLS", status="available", caseId=None),
                      headers=AUTH).json() == {"ok": True}
    assert ingest.put("/api/units/ALS-04", json=unit_doc(), headers=AUTH).json() == {"ok": True}
    units = ingest.get("/api/units", headers=AUTH)
    assert units.status_code == 200
    assert [u["id"] for u in units.json()] == ["ALS-04", "BLS-11"]
    assert units.json()[0] == unit_doc()
    assert ingest.put("/api/units/ALS-04", json=unit_doc(status="available", caseId=None), headers=AUTH).status_code == 200
    assert ingest.get("/api/units", headers=AUTH).json()[0] == unit_doc(status="available", caseId=None)
    assert rows(tmp_path, "SELECT id, status, case_id FROM units ORDER BY id") == [
        ("ALS-04", "available", None), ("BLS-11", "available", None)]


def test_a_unit_put_with_no_fixes_keeps_the_docs_position(ingest):
    put_unit(ingest)
    assert unit_position(ingest) == unit_doc()["position"]
    put_unit(ingest, position={"lat": 13.8, "lon": 100.6, "speedKmh": 10, "heading": 270, "at": "2026-10-31T08:00:00.000Z"})
    assert unit_position(ingest)["lat"] == 13.8


def test_the_first_fix_replaces_the_apps_position_whatever_its_time(ingest):
    put_unit(ingest)  # the app's position is stamped 07:31:10Z by the browser's clock
    early = fix("2026-10-31T14:20:00.000+07:00", lat=13.7001)  # 07:20Z: earlier than that
    assert post_fixes(ingest, early) == {"ok": True, "inserted": 1}
    assert unit_position(ingest) == position_of(early)


def test_a_unit_put_keeps_the_position_of_the_newest_fix(ingest):
    put_unit(ingest)
    newest = fix("2026-10-31T14:32:00.000+07:00", lat=13.7571, speed_kmh=33.0, heading=181.0)
    post_fixes(ingest, newest)
    for at in ("2026-10-31T08:59:00.000Z", "1999-01-01T00:00:00Z", "2099-01-01T00:00:00.000Z"):  # after, before, far after
        elsewhere = {"lat": 13.9, "lon": 100.9, "speedKmh": 5, "heading": 1, "at": at}
        put_unit(ingest, status="available", caseId=None, position=elsewhere)
        r = ingest.get("/api/units", headers=AUTH).json()[0]
        assert r["position"] == position_of(newest), at
        assert (r["status"], r["caseId"]) == ("available", None)  # the rest of the doc is the new one
    put_unit(ingest, position=None)
    assert unit_position(ingest) == position_of(newest)
    ingest.put("/api/units/ALS-04", json=without(unit_doc(), "position"), headers=AUTH)
    assert unit_position(ingest) == position_of(newest)


def test_fixes_that_came_before_the_unit_set_its_position_on_the_first_put(ingest):
    older, newer = fix("2026-10-31T14:33:00.000+07:00", lat=13.71), fix("2026-10-31T14:35:00.000+07:00", lat=13.73)
    post_fixes(ingest, [newer, older])
    assert ingest.get("/api/units", headers=AUTH).json() == []
    put_unit(ingest)  # the app's position is stamped 07:31:10Z, earlier than both fixes
    assert unit_position(ingest) == position_of(newer)
    put_unit(ingest, position={"lat": 13.0, "lon": 100.0, "speedKmh": 0, "heading": 0, "at": "2099-01-01T00:00:00.000Z"})
    assert unit_position(ingest) == position_of(newer)


def test_fixes_posted_out_of_order_keep_the_newest_ts(ingest, tmp_path):
    put_unit(ingest)
    sequence = [  # ts, latitude, does it move the unit's position?
        ("2026-10-31T14:35:00.000+07:00", 13.71, True),  # the first fix
        ("2026-10-31T14:33:00.000+07:00", 13.72, False),  # older
        ("2026-10-31T14:36:00.000+07:00", 13.73, True),
        ("2026-10-31T07:37:00.000Z", 13.74, True),  # 14:37 in +07:00: newer, though "07:37" sorts before "14:36"
        ("2026-10-31T14:36:30.000+07:00", 13.75, False),  # older than 07:37Z, though "14:36" sorts after "07:37"
        ("2026-10-31T14:37:00.000+07:00", 13.76, False),  # the same instant as 07:37Z: not newer
        ("2026-10-31T07:37:00.001Z", 13.77, True),  # a millisecond later
    ]
    lat = None
    for ts, latitude, moves in sequence:
        post_fixes(ingest, fix(ts, lat=latitude))
        lat = latitude if moves else lat
        assert unit_position(ingest)["lat"] == lat, ts
    assert unit_position(ingest)["at"] == "2026-10-31T07:37:00.001Z"
    assert counts(tmp_path)["unit_positions"] == len(sequence)  # every fix is kept, whether or not it moved the unit


def test_a_browser_clock_far_in_the_future_does_not_stop_fixes_moving_the_position(ingest):
    far = {"lat": 13.7, "lon": 100.5, "speedKmh": 0, "heading": 0, "at": "2099-01-01T00:00:00.000Z"}
    put_unit(ingest, position=far)
    first, second = fix("2026-10-31T14:32:00.000+07:00", lat=13.71), fix("2026-10-31T14:32:03.000+07:00", lat=13.72)
    post_fixes(ingest, first)
    assert unit_position(ingest) == position_of(first)
    post_fixes(ingest, second)
    assert unit_position(ingest) == position_of(second)
    put_unit(ingest, position=far)  # the app's copy comes round again
    assert unit_position(ingest) == position_of(second)


def test_the_newest_fix_is_remembered_across_a_restart(hub, clock):
    clock.t = datetime(2026, 10, 31, 15, 0, tzinfo=BKK)  # the fixes are 25 min old, inside the 30-day retention
    newest, older = fix("2026-10-31T14:35:00.000+07:00", lat=13.73), fix("2026-10-31T14:33:00.000+07:00", lat=13.71)
    with TestClient(hub.app, base_url=INGEST) as client:
        put_unit(client)
        post_fixes(client, newest)
    with TestClient(hub.app, base_url=INGEST) as client:
        post_fixes(client, older)
        assert unit_position(client) == position_of(newest)
        put_unit(client, position={"lat": 13.0, "lon": 100.0, "speedKmh": 0, "heading": 0, "at": "2099-01-01T00:00:00Z"})
        assert unit_position(client) == position_of(newest)


def test_once_every_fix_is_pruned_the_apps_position_counts_again(ingest, hub, clock):
    put_unit(ingest)
    clock.t = datetime(2026, 9, 20, 10, 0, tzinfo=BKK)
    old = fix("2026-09-20T10:00:05.000+07:00", lat=13.7001)
    post_fixes(ingest, old)
    assert unit_position(ingest) == position_of(old)
    clock.t = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)
    hub.store.prune(30)  # the only fix is 42 days old
    elsewhere = {"lat": 13.8, "lon": 100.6, "speedKmh": 10, "heading": 270, "at": "2026-11-01T02:59:00.000Z"}
    put_unit(ingest, position=elsewhere)
    assert unit_position(ingest) == elsewhere


def test_a_list_of_fixes_is_appended_and_the_newest_wins(ingest, tmp_path):
    ingest.put("/api/units/ALS-04", json=unit_doc(), headers=AUTH)
    fixes = [fix("2026-10-31T14:33:00.000+07:00", lat=13.71), fix("2026-10-31T14:35:00.000+07:00", lat=13.73),
             fix("2026-10-31T14:34:00.000+07:00", lat=13.72)]
    r = ingest.post("/api/units/ALS-04/positions", json=fixes, headers=AUTH)
    assert r.json() == {"ok": True, "inserted": 3}
    position = ingest.get("/api/units", headers=AUTH).json()[0]["position"]
    assert (position["lat"], position["at"]) == (13.73, "2026-10-31T14:35:00.000+07:00")
    assert counts(tmp_path)["unit_positions"] == 3
    assert ingest.post("/api/units/ALS-04/positions", json=[], headers=AUTH).json() == {"ok": True, "inserted": 0}


def test_a_fix_stores_every_field_and_accepts_nulls_and_missing_keys(ingest, tmp_path):
    ingest.put("/api/units/ALS-04", json=unit_doc(), headers=AUTH)
    ingest.post("/api/units/ALS-04/positions", json=fix(), headers=AUTH)
    # what the EMS connector sends when speed, heading and case are unknown
    nulls = fix("2026-10-31T14:33:00.000+07:00", speed_kmh=None, heading=None, case_id=None)
    assert ingest.post("/api/units/ALS-04/positions", json=nulls, headers=AUTH).status_code == 200
    bare = {"ts": "2026-10-31T14:34:00.000+07:00", "lat": 13.76, "lon": 100.5}
    assert ingest.post("/api/units/ALS-04/positions", json=bare, headers=AUTH).status_code == 200
    assert rows(tmp_path, "SELECT unit_id, ts, lat, lon, speed_kmh, heading, case_id FROM unit_positions ORDER BY rowid") == [
        ("ALS-04", FIX_AT, 13.757, 100.4995, 41.5, 92.0, "EM-104"),
        ("ALS-04", "2026-10-31T14:33:00.000+07:00", 13.757, 100.4995, None, None, None),
        ("ALS-04", "2026-10-31T14:34:00.000+07:00", 13.76, 100.5, None, None, None)]
    assert ingest.get("/api/units", headers=AUTH).json()[0]["position"] == {
        "lat": 13.76, "lon": 100.5, "speedKmh": None, "heading": None, "at": "2026-10-31T14:34:00.000+07:00"}


def test_a_fix_for_an_unknown_unit_is_kept_without_making_a_unit(ingest, tmp_path):
    r = ingest.post("/api/units/BLS-11/positions", json=fix(), headers=AUTH)
    assert r.status_code == 200 and r.json() == {"ok": True, "inserted": 1}
    assert ingest.get("/api/units", headers=AUTH).json() == []
    assert rows(tmp_path, "SELECT unit_id FROM unit_positions") == [("BLS-11",)]


# --- access log ---------------------------------------------------------------------------------------------------------

def test_access_log_has_one_row_per_call(ingest, tmp_path):
    bridge = {**AUTH, "X-Retina-Caller": "bridge"}
    planner = {**AUTH, "X-Retina-Caller": "planner"}
    calls = [  # method, path, kwargs, headers, expected status, expected caller
        ("PUT", "/api/cases/EM-104", {"json": case_doc()}, bridge, 200, "bridge"),
        ("POST", "/api/cases/EM-104/events", {"json": [event_doc("e1")]}, bridge, 200, "bridge"),
        ("PUT", "/api/units/ALS-04", {"json": unit_doc()}, bridge, 200, "bridge"),
        ("POST", "/api/units/ALS-04/positions", {"json": fix()}, bridge, 200, "bridge"),
        ("GET", "/api/units", {}, planner, 200, "planner"),
        ("GET", "/api/cases?open=1", {}, {**AUTH, "X-Retina-Caller": "mallory"}, 200, None),
        ("GET", "/api/cases/EM-104?events=1", {}, AUTH, 200, None),
        ("GET", "/api/cases/EM-999", {}, planner, 404, "planner"),
        ("PUT", "/api/cases/EM-104", {"json": case_doc(status="open")}, bridge, 400, "bridge"),
        ("PUT", "/api/cases/EM-104", {"content": b"{"}, AUTH, 400, None),
        ("PUT", "/api/cases/EM-104", {"content": b"x" * (300 * 1024)}, bridge, 413, "bridge"),
        ("GET", "/api/units", {}, {"X-Retina-Caller": "planner"}, 401, "planner"),
        ("GET", "/api/units", {}, {"Authorization": "Bearer wrong"}, 401, None),
        ("DELETE", "/api/cases/EM-104", {}, AUTH, 405, None),
        ("OPTIONS", "/api/units", {}, AUTH, 405, None),
        ("GET", "/api/cases/", {"follow_redirects": False}, AUTH, 307, None),
        ("GET", "/api/cases/EM-104/nothing-here", {}, AUTH, 404, None),
    ]
    for method, path, kw, headers, status, _ in calls:
        assert ingest.request(method, path, headers=headers, **kw).status_code == status
    expected = [(method, path.split("?")[0], status, caller) for method, path, _, _, status, caller in calls]
    assert rows(tmp_path, "SELECT method, path, status, caller FROM access_log ORDER BY rowid") == expected
    stamps = [ts for (ts,) in rows(tmp_path, "SELECT ts FROM access_log")]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+07:00", ts) for ts in stamps)


def test_the_router_dependency_still_guards_when_the_middleware_lets_a_path_through(hub, ingest, public, monkeypatch):
    monkeypatch.setattr(hub.store, "GUARDED", re.compile(r"(?!)"))  # matches nothing: the middleware steps aside
    assert public.put("/api/cases/EM-104", json=case_doc(), headers=AUTH).status_code == 404
    assert public.get("/api/units", headers=AUTH).status_code == 404
    assert ingest.put("/api/cases/EM-104", json=case_doc()).status_code == 401
    assert ingest.get("/api/units").status_code == 401
    assert ingest.get("/api/units", headers=AUTH).status_code == 200


def test_guarded_and_logged_list_every_route_of_the_store_router_and_nothing_public(hub):
    for route in hub.store.router.routes:
        path = re.sub(r"\{[^}]+\}", "x", route.path)
        assert hub.store.GUARDED.fullmatch(path) and hub.store.LOGGED.fullmatch(path), route.path
    for path in ("/api/ingest", "/api/latest", "/api/lanes", "/api/events", "/api/logs", "/api/logs/cam1/x.jsonl", "/ws",
                 "/", "/static/index.html", "/api/casesx", "/api/cases-old", "/api/unit"):
        assert not hub.store.GUARDED.fullmatch(path) and not hub.store.LOGGED.fullmatch(path), path


def test_the_ems_server_is_a_known_caller_and_nobody_else_is(ingest, tmp_path):
    """Q19: the header tells the truth; any other value is logged as NULL."""
    for caller in ("ems-server", "ems-server-x", "EMS-SERVER", "ems-server ", "bridge", "planner", "mallory", ""):
        assert ingest.get("/api/cases", headers={**AUTH, "X-Retina-Caller": caller}).status_code == 200
    assert ingest.get("/api/units", headers=AUTH).status_code == 200
    assert [c for (c,) in rows(tmp_path, "SELECT caller FROM access_log ORDER BY rowid")] == [
        "ems-server", None, None, None, "bridge", "planner", None, None, None]


def test_access_log_uses_the_hub_clock(ingest, clock, tmp_path):
    clock.t = datetime(2026, 11, 1, 3, 4, 5, 678000, tzinfo=BKK)
    ingest.get("/api/units", headers=AUTH)
    assert rows(tmp_path, "SELECT ts FROM access_log") == [("2026-11-01T03:04:05.678+07:00",)]


def test_events_and_cases_have_no_update_or_delete_endpoint(ingest, tmp_path):
    put_case(ingest)
    ingest.post("/api/cases/EM-104/events", json=[event_doc("e1")], headers=AUTH)
    for method, path in (("DELETE", "/api/cases/EM-104"), ("DELETE", "/api/cases/EM-104/events"),
                         ("PUT", "/api/cases/EM-104/events"), ("PATCH", "/api/cases/EM-104"),
                         ("DELETE", "/api/units/ALS-04"), ("PUT", "/api/units/ALS-04/positions"),
                         ("DELETE", "/api/cases"), ("POST", "/api/cases"), ("POST", "/api/units")):
        assert ingest.request(method, path, headers=AUTH).status_code == 405, (method, path)
    assert counts(tmp_path)["cases"] == counts(tmp_path)["case_events"] == 1


# --- retention -----------------------------------------------------------------------------------------------------------

def test_prune_deletes_old_closed_cases_with_events_and_old_positions(ingest, hub, clock, tmp_path):
    now = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)
    ingest.put("/api/units/ALS-04", json=unit_doc(), headers=AUTH)

    def write(case_id, status, age_days):
        clock.t = now - timedelta(days=age_days)
        put_case(ingest, case_id, status=status)
        ingest.post(f"/api/cases/{case_id}/events", json=[event_doc(f"{case_id}-a", case_id),
                                                          event_doc(f"{case_id}-b", case_id)], headers=AUTH)

    write("EM-201", "handed_over", 42)  # closed long ago: goes
    write("EM-202", "cancelled", 31)
    write("EM-203", "closed_no_unit", 35)
    write("EM-204", "closed_no_transport", 40)
    write("EM-205", "en_route", 60)  # open, however old: stays
    write("EM-206", "at_hospital", 45)
    write("EM-207", "handed_over", 29)  # closed inside the 30 days: stays
    write("EM-208", "handed_over", 1)
    for ts in ("2026-09-20T10:00:05.000+07:00", "2026-10-01T09:59:00.000+07:00", "2026-10-01T02:00:00.000Z"):
        ingest.post("/api/units/ALS-04/positions", json=fix(ts), headers=AUTH)  # all older than 30 days
    for ts in ("2026-10-03T10:00:00.000+07:00", "2026-10-31T09:00:00.000+07:00", "2026-11-01T09:59:00.000+07:00"):
        ingest.post("/api/units/ALS-04/positions", json=fix(ts), headers=AUTH)  # newer than 30 days
    clock.t = now
    hub.store.prune(30)
    assert [c for (c,) in rows(tmp_path, "SELECT id FROM cases ORDER BY id")] == [
        "EM-205", "EM-206", "EM-207", "EM-208"]
    assert {c for (c,) in rows(tmp_path, "SELECT DISTINCT case_id FROM case_events")} == {
        "EM-205", "EM-206", "EM-207", "EM-208"}
    assert counts(tmp_path)["case_events"] == 8
    assert [ts for (ts,) in rows(tmp_path, "SELECT ts FROM unit_positions ORDER BY ts")] == [
        "2026-10-03T10:00:00.000+07:00", "2026-10-31T09:00:00.000+07:00", "2026-11-01T09:59:00.000+07:00"]
    assert counts(tmp_path)["units"] == 1  # the unit itself is not retention's business
    assert get_case(ingest, "EM-201").status_code == 404
    assert get_case(ingest, "EM-205", events=True).json()["events"] != []
    hub.store.prune(30)  # nothing more to delete
    assert counts(tmp_path)["cases"] == 4


def test_prune_deletes_access_log_rows_older_than_a_year_whatever_the_case_retention(ingest, hub, clock, tmp_path):
    now = datetime(2026, 11, 2, 10, 0, tzinfo=BKK)
    assert hub.store.ACCESS_LOG_DAYS == 365
    for age in (400, 366, 364, 1):
        clock.t = now - timedelta(days=age)
        ingest.get("/api/units", headers=AUTH)
    clock.t = now
    hub.store.prune(7)  # a short case retention doesn't shorten the log's
    assert [ts for (ts,) in rows(tmp_path, "SELECT ts FROM access_log ORDER BY ts")] == [
        "2025-11-03T10:00:00.000+07:00", "2026-11-01T10:00:00.000+07:00"]  # the 364 and the 1 day old
    hub.store.prune(10_000)  # a long one doesn't lengthen it either
    assert counts(tmp_path)["access_log"] == 2
    clock.tick(days=2)
    hub.store.prune(30)  # now the 364 day old row is 366 days old
    assert [ts for (ts,) in rows(tmp_path, "SELECT ts FROM access_log")] == ["2026-11-01T10:00:00.000+07:00"]


def test_prune_keeps_everything_that_is_not_old_enough(ingest, hub, clock, tmp_path):
    put_case(ingest, "EM-201", status="handed_over")
    clock.tick(days=29, hours=23)
    hub.store.prune(30)
    assert counts(tmp_path)["cases"] == 1
    clock.tick(hours=2)
    hub.store.prune(30)
    assert counts(tmp_path)["cases"] == 0
    # a shorter retention takes more
    put_case(ingest, "EM-202", status="cancelled")
    clock.tick(days=8)
    hub.store.prune(30)
    assert counts(tmp_path)["cases"] == 1
    hub.store.prune(7)
    assert counts(tmp_path)["cases"] == 0


def test_the_prune_loop_prunes_cases_with_the_default_30_days(ingest, hub, clock, monkeypatch, tmp_path):
    assert hub.CASE_RETENTION_DAYS == 30
    put_case(ingest, "EM-201", status="handed_over")
    clock.tick(days=2)
    put_case(ingest, "EM-202", status="cancelled")
    clock.tick(days=29)  # EM-201 closed 31 days ago, EM-202 29 days ago

    class Stop(Exception):
        pass

    async def stop(seconds):
        assert seconds == 6 * 3600
        raise Stop

    monkeypatch.setattr(hub, "asyncio", types.SimpleNamespace(sleep=stop))
    with pytest.raises(Stop):
        asyncio.run(hub.prune_loop())  # one round: prune, then sleep
    assert [c for (c,) in rows(tmp_path, "SELECT id FROM cases")] == ["EM-202"]


def test_a_failing_prune_is_reported_and_does_not_raise(ingest, hub, monkeypatch, capsys):
    class Locked:  # stands in for a connection whose write lock another process holds
        def __enter__(self):
            raise sqlite3.OperationalError("database is locked")

        def __exit__(self, *exc):
            return False

    with monkeypatch.context() as patch:  # undone before the app shuts down and closes the real connection
        patch.setattr(hub.store, "db", Locked())
        hub.store.prune(30)  # the prune loop must live on, so this does not raise
    assert "database is locked" in capsys.readouterr().out


def test_case_retention_days_comes_from_the_env(hub, monkeypatch):
    import importlib

    assert hub.CASE_RETENTION_DAYS == 30
    monkeypatch.setenv("CASE_RETENTION_DAYS", "7")
    importlib.reload(hub)
    assert hub.CASE_RETENTION_DAYS == 7


# --- storage -----------------------------------------------------------------------------------------------------------------

def test_cases_db_is_in_the_data_dir_in_wal_mode_with_the_spec_schema(ingest, tmp_path):
    assert (tmp_path / "cases.db").is_file()
    assert rows(tmp_path, "PRAGMA journal_mode") == [("wal",)]
    schema = dict(rows(tmp_path, "SELECT name, type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    assert schema == {"cases": "table", "case_events": "table", "units": "table", "unit_positions": "table",
                      "access_log": "table", "unit_positions_unit_ts": "index", "plans": "table",
                      "plans_case_stage": "index", "plan_explored": "table"}
    columns = lambda table: [c[1] for c in rows(tmp_path, f"PRAGMA table_info({table})")]  # noqa: E731
    assert columns("cases") == ["id", "version", "status", "updated_at", "doc"]
    assert columns("case_events") == ["id", "case_id", "at", "type", "doc"]
    assert columns("units") == ["id", "status", "case_id", "updated_at", "doc"]
    assert columns("unit_positions") == ["unit_id", "ts", "lat", "lon", "speed_kmh", "heading", "case_id",
                                       "source"]
    assert columns("plan_explored") == ["plan_id", "version", "doc", "updated_at"]
    assert columns("access_log") == ["ts", "method", "path", "status", "caller"]
    assert columns("plans") == ["id", "case_id", "unit_id", "stage", "clear", "state", "created_at", "updated_at",
                                "request", "plan"]
    assert [c[2] for c in rows(tmp_path, "PRAGMA index_info(plans_case_stage)")] == ["case_id", "stage"]
    assert [i[2] for i in rows(tmp_path, "PRAGMA index_list(plans)") if i[1] == "plans_case_stage"] == [1]  # unique
    assert [c[2] for c in rows(tmp_path, "PRAGMA index_info(unit_positions_unit_ts)")] == ["unit_id", "ts"]


def test_cases_rows_hold_the_doc_and_the_hub_write_time(ingest, clock, tmp_path):
    put_case(ingest, version=9)
    ingest.put("/api/units/ALS-04", json=unit_doc(), headers=AUTH)
    (case,) = rows(tmp_path, "SELECT id, version, status, updated_at, doc FROM cases")
    assert case[:4] == ("EM-104", 9, "dispatched", "2026-11-01T10:00:00.000+07:00")
    assert json.loads(case[4]) == case_doc(version=9)
    (unit,) = rows(tmp_path, "SELECT updated_at, doc FROM units")
    assert unit[0] == "2026-11-01T10:00:00.000+07:00" and json.loads(unit[1]) == unit_doc()


# --- the rest of the hub is unchanged ---------------------------------------------------------------------------------------

def test_the_existing_ingest_endpoint_still_works(ingest, public, tmp_path):
    record = {"timestamp": "2026-10-31T14:20:00.000+07:00", "source": "cam1", "event": "snapshot",
              "traffic": {"total_vehicles": 3}}
    ok = ingest.post("/api/ingest", json=record, headers=AUTH)
    assert ok.status_code == 200 and ok.json() == {"ok": True, "received": 1}
    assert (tmp_path / "logs" / "cam1" / "2026-10-31.jsonl").is_file()
    assert public.post("/api/ingest", json=record, headers=AUTH).status_code == 404
    assert ingest.post("/api/ingest", json=record).status_code == 401
    assert ingest.post("/api/ingest", json=record, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert ingest.post("/api/ingest", json=[{"event": "snapshot"}], headers=AUTH).status_code == 400
    assert public.get("/api/latest").json()["cam1"]["record"]["traffic"]["total_vehicles"] == 3
    assert counts(tmp_path)["access_log"] == 0  # /api/ingest is not a case-record route: no audit rows for it


def test_the_websocket_and_static_files_still_work_behind_the_middleware(public):
    with public.websocket_connect("/ws"):
        pass
    assert public.get("/static/index.html").status_code == 200
    assert public.get("/").status_code == 200


def test_patient_data_never_reaches_the_public_api_or_the_logs(ingest, public, tmp_path):
    put_case(ingest, patient="PATIENT-SECRET-123", caller={"name": "CALLER-SECRET-456", "phone": "000"})
    ingest.post("/api/cases/EM-104/events", json=[event_doc("e1", data={"note": "EVENT-SECRET-789"})], headers=AUTH)
    ingest.post("/api/ingest", json={"source": "cam1", "event": "snapshot", "timestamp": "2026-10-31T14:20:00+07:00"},
                headers=AUTH)
    for path in ("/api/latest", "/api/lanes", "/api/events", "/api/logs", "/", "/api/logs/cam1/2026-10-31.jsonl"):
        r = public.get(path)
        assert r.status_code == 200, path
        assert "SECRET" not in r.text, path
    assert not any(b"SECRET" in p.read_bytes() for p in tmp_path.rglob("*.jsonl"))
