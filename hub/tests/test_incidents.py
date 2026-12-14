"""Q24 checks: GET /api/incidents derives anonymous incident records from finished cases. All patient data here is
made up."""
import pytest

from conftest import AUTH, INGEST, PUBLIC, case_doc, put_case, rows

CALL = "2026-10-31T07:20:00.000Z"
KEYS = {"id", "source", "at", "lat", "lon", "district", "triage", "kind", "what", "dispatchS", "travelS", "responseS",
        "transportS", "outcome"}
LOC = {"lat": 13.7565, "lon": 100.4995}


def finished(client, case_id="EM-104", status="handed_over", **kw):
    kw.setdefault("location", dict(LOC))
    return put_case(client, case_id, status=status, **kw)


def add_events(client, case_id, *events):
    """events: (event id, type, at)."""
    body = [{"id": i, "caseId": case_id, "at": at, "type": t, "data": {}} for i, t, at in events]
    r = client.post(f"/api/cases/{case_id}/events", json=body, headers=AUTH)
    assert r.status_code == 200, r.text


def incidents(client, query=""):
    r = client.get("/api/incidents" + query, headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()


def test_record_for_a_handed_over_case(ingest):
    finished(ingest, chips=["Motorcycle crash", "Fall"], receivedAt=CALL)
    add_events(ingest, "EM-104", ("e1", "unit.dispatched", "2026-10-31T07:20:30.000Z"),
               ("e2", "arrival.scene", "2026-10-31T07:30:30.000Z"), ("e3", "arrival.hospital", "2026-10-31T07:50:30.000Z"))
    assert incidents(ingest) == [{
        "id": "EM-104-1793431200000", "source": "live", "at": CALL, "lat": 13.757, "lon": 100.5, "district": None,
        "triage": "red", "kind": "MOI", "what": "Motorcycle crash", "dispatchS": 30, "travelS": 600, "responseS": 630,
        "transportS": 1200, "outcome": "transported"}]
    assert set(incidents(ingest)[0]) == KEYS


@pytest.mark.parametrize("status,outcome", [("handed_over", "transported"), ("closed_no_transport", "no_transport"),
                                            ("closed_no_unit", "no_unit")])
def test_outcomes(ingest, status, outcome):
    finished(ingest, status=status)
    r = incidents(ingest)
    assert [x["outcome"] for x in r] == [outcome]
    assert r[0]["what"] is None and r[0]["dispatchS"] is None  # no chips, no events


def test_non_terminal_and_cancelled_cases_excluded(ingest):
    for i, status in enumerate(["draft", "awaiting_triage", "dispatched", "en_route", "at_scene", "patient_onboard",
                                "cancelled"]):
        finished(ingest, f"EM-{200 + i}", status=status)
    assert incidents(ingest) == []


def test_missing_location_excluded(ingest):
    finished(ingest, "EM-301", location={"lat": None, "lon": 100.5})
    finished(ingest, "EM-302", location={"lat": 13.7})
    finished(ingest, "EM-303", location=None)
    put_case(ingest, "EM-304", status="handed_over")  # no location key at all
    finished(ingest, "EM-305", location={"lat": 13.7, "lon": None})
    finished(ingest, "EM-306")
    assert [x["id"].split("-")[0:2] for x in incidents(ingest)] == [["EM", "306"]]


def test_events_before_the_call_ignored(ingest):
    """A reused demo id: the old run's events are older than receivedAt and don't count."""
    finished(ingest, receivedAt="2026-10-31T08:00:00.000Z")
    add_events(ingest, "EM-104", ("old1", "unit.dispatched", "2026-10-31T07:00:10.000Z"),
               ("old2", "arrival.scene", "2026-10-31T07:05:00.000Z"),
               ("new1", "arrival.scene", "2026-10-31T08:09:00.000Z"),
               ("new2", "arrival.scene", "2026-10-31T08:15:00.000Z"))
    r = incidents(ingest)[0]
    assert r["responseS"] == 540 and r["dispatchS"] is None and r["travelS"] is None  # the first new scene event


def test_missing_event_gives_null(ingest):
    finished(ingest, receivedAt=CALL)
    add_events(ingest, "EM-104", ("e1", "unit.dispatched", "2026-10-31T07:21:00.000Z"))
    r = incidents(ingest)[0]
    assert (r["dispatchS"], r["travelS"], r["responseS"], r["transportS"]) == (60, None, None, None)


def test_b_before_a_gives_null(ingest):
    finished(ingest, receivedAt=CALL)
    add_events(ingest, "EM-104", ("e1", "unit.dispatched", "2026-10-31T07:30:00.000Z"),
               ("e2", "arrival.scene", "2026-10-31T07:25:00.000Z"), ("e3", "arrival.hospital", "2026-10-31T07:24:00.000Z"))
    r = incidents(ingest)[0]
    assert (r["dispatchS"], r["travelS"], r["responseS"], r["transportS"]) == (600, None, 300, None)


def test_event_times_in_other_zones_compare_by_instant(ingest):
    finished(ingest, receivedAt=CALL)  # 07:20Z = 14:20+07:00
    add_events(ingest, "EM-104", ("e1", "unit.dispatched", "2026-10-31T14:21:00.000+07:00"),
               ("e2", "arrival.scene", "2026-10-31T14:10:00.000+07:00"))  # 10 min before the call: ignored
    r = incidents(ingest)[0]
    assert (r["dispatchS"], r["responseS"]) == (60, None)


def test_since_filters_by_instant(ingest):
    finished(ingest, "EM-401", receivedAt="2026-10-31T07:00:00.000Z")
    finished(ingest, "EM-402", receivedAt="2026-10-31T07:30:00.000Z")
    ids = lambda q: [x["id"].split("-")[1] for x in incidents(ingest, q)]
    assert ids("") == ["401", "402"]
    assert ids("?since=2026-10-31T07:30:00.000Z") == ["402"]  # >= since
    assert ids("?since=2026-10-31T14:30:00%2B07:00") == ["402"]  # same instant, another zone
    assert ids("?since=2026-10-31T14:29:59%2B07:00") == ["402"]
    assert ids("?since=2026-10-31T14:00:00%2B07:00") == ["401", "402"]
    assert ids("?since=2026-11-01T00:00:00Z") == []


@pytest.mark.parametrize("since", ["yesterday", "", "2026-13-45", "123"])
def test_bad_since_is_400(ingest, since):
    assert ingest.get("/api/incidents", params={"since": since}, headers=AUTH).status_code == 400


def test_rounding(ingest):
    finished(ingest, "EM-501", receivedAt=CALL, location={"lat": 13.7565, "lon": 100.4995})
    finished(ingest, "EM-502", receivedAt="2026-10-31T07:21:00.000Z", location={"lat": 13.75649, "lon": 100.49949})
    finished(ingest, "EM-503", receivedAt="2026-10-31T07:22:00.000Z", location={"lat": 13.0005, "lon": 100.0005})
    r = incidents(ingest)
    assert [(x["lat"], x["lon"]) for x in r] == [(13.757, 100.5), (13.756, 100.499), (13.001, 100.001)]


def test_half_second_rounds_up(ingest):
    finished(ingest, receivedAt="2026-10-31T07:20:00.000Z")
    add_events(ingest, "EM-104", ("e1", "unit.dispatched", "2026-10-31T07:20:00.500Z"),
               ("e2", "arrival.scene", "2026-10-31T07:20:02.499Z"), ("e3", "arrival.hospital", "2026-10-31T07:20:03.500Z"))
    r = incidents(ingest)[0]
    assert (r["dispatchS"], r["travelS"], r["responseS"], r["transportS"]) == (1, 2, 2, 1)


def test_id_uses_epoch_ms_of_the_stored_time(ingest):
    finished(ingest, receivedAt="2026-10-31T14:20:00.123+07:00")
    r = incidents(ingest)[0]
    assert r["id"] == "EM-104-1793431200123" and r["at"] == "2026-10-31T14:20:00.123+07:00"


def test_no_patient_fields(ingest):
    finished(ingest, chips=["Chest pain"], symptoms="secret symptoms", address="1 Secret Road")
    r = incidents(ingest)
    text = str(r)
    for key in ("patient", "caller", "address", "symptoms", "operator"):
        assert key not in r[0] and key not in text
    for secret in ("secret", "Test Caller", "000-000-0000", "#CT-102", "Male"):
        assert secret not in text


def test_sorted_by_call_time_then_id(ingest):
    finished(ingest, "EM-602", receivedAt="2026-10-31T07:30:00.000Z")
    finished(ingest, "EM-601", receivedAt="2026-10-31T07:30:00.000Z")
    finished(ingest, "EM-603", receivedAt="2026-10-31T07:10:00.000Z")
    assert [x["id"].split("-")[1] for x in incidents(ingest)] == ["603", "601", "602"]


def test_cap_keeps_the_newest(hub, ingest, monkeypatch):
    monkeypatch.setattr(hub.store, "MAX_INCIDENTS", 2)
    for i in range(4):
        finished(ingest, f"EM-70{i}", receivedAt=f"2026-10-31T07:0{i}:00.000Z")
    assert [x["id"].split("-")[1] for x in incidents(ingest)] == ["702", "703"]


@pytest.mark.parametrize("path", ["/api/incidents", "/api/incidents/"])
def test_public_socket_404(public, path):
    r = public.get(path, headers=AUTH)
    assert r.status_code == 404
    assert public.get(path).status_code == 404


def test_ingest_without_token_401(ingest):
    assert ingest.get("/api/incidents").status_code == 401
    assert ingest.get("/api/incidents", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_access_log_row(ingest, tmp_path):
    incidents(ingest)
    assert ingest.get("/api/incidents?since=nope", headers=AUTH).status_code == 400
    assert rows(tmp_path, "SELECT method, path, status FROM access_log ORDER BY rowid") == [
        ("GET", "/api/incidents", 200), ("GET", "/api/incidents", 400)]
