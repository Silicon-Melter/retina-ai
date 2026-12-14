"""H2 route plans checks: the EMS connector (caller "bridge") asks for the route of a mission leg, the planner
answers, on the ingest socket.

Same setup as test_store.py (a fresh hub per test, FastAPI's TestClient, the base URL's port picks the socket); the
fixtures are in conftest.py. The stub planner (scripts/stub_planner.py) is run against the TestClient too.
Run from the repo root:  python -m pytest -q tests
"""
import re
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import AUTH, BKK, INGEST, MALFORMED, METHODS, TOKEN, put_case, rows, without

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
BRIDGE = {**AUTH, "X-Retina-Caller": "bridge"}
PLANNER = {**AUTH, "X-Retina-Caller": "planner"}
SCENE = (13.75712, 100.49471)
HOSPITAL = (13.75001, 100.51551)  # Hua Chiew Hospital


# --- documents ------------------------------------------------------------------------------------------------------

def request_doc(**kw):
    """What the EMS app's connector (caller "bridge") posts as a plan request."""
    doc = {"case_id": "EM-104", "unit_id": "ALS-04", "stage": "to_hospital", "clear": False,
           "position": {"lat": SCENE[0], "lon": SCENE[1]},
           "destination": {"name": "Hua Chiew Hospital", "lat": HOSPITAL[0], "lon": HOSPITAL[1]}, "triage": "red"}
    doc.update(kw)
    return doc


ROUTE = {"polyline": [[13.75712, 100.49471], [13.75735, 100.49905], [13.7486, 100.5172]],
         "steps": [{"name": "Ratchadamnoen Klang Road", "turn": "straight", "at_m": 0},
                   {"name": "Maha Chai Road", "turn": "right", "at_m": 1213}],
         "distance_m": 2522, "eta_s": 328, "baseline_eta_s": 499}


def plan_doc(version=3, state="planned", **kw):
    """What the planner puts (the integration plan's example)."""
    doc = {"state": state, "version": version, "route": ROUTE,
           "actions": [{"type": "early_green", "junction": "CP2", "at_s": 85},
                       {"type": "hold_cross", "junction": "CP3", "at_s": 140}]}
    doc.update(kw)
    return doc


def route_with(**kw):
    return plan_doc(route={**ROUTE, **kw})


def post_plan(client, **kw):
    r = client.post("/api/plans", json=request_doc(**kw), headers=BRIDGE)
    assert r.status_code == 200, r.text
    return r.json()


def put_plan(client, plan_id, plan=None):
    return client.put(f"/api/plans/{plan_id}", json=plan_doc() if plan is None else plan, headers=PLANNER)


def by_case(client, case_id="EM-104"):
    return client.get(f"/api/plans/by-case/{case_id}", headers=BRIDGE)


def pending(client):
    r = client.get("/api/plans", params={"state": "pending"}, headers=PLANNER)
    assert r.status_code == 200, r.text
    return r.json()


def plan_count(tmp_path):
    return rows(tmp_path, "SELECT count(*) FROM plans")[0][0]


# --- the spec's checks ------------------------------------------------------------------------------------------------

def test_post_twice_for_the_same_leg_is_one_row_and_returns_the_same_id(ingest, tmp_path):
    first = post_plan(ingest)
    assert re.fullmatch(r"pl-[0-9a-f]{8}", first["id"])
    assert first == {"ok": True, "id": first["id"], "state": "pending"}
    again = post_plan(ingest, position={"lat": 13.7575, "lon": 100.495})
    assert again == first
    assert rows(tmp_path, "SELECT id, case_id, unit_id, stage, clear, state FROM plans") == [
        (first["id"], "EM-104", "ALS-04", "to_hospital", 0, "pending")]
    assert pending(ingest)[0]["position"] == {"lat": 13.7575, "lon": 100.495}  # the newer request is the one stored
    other_leg, other_case = post_plan(ingest, stage="to_scene"), post_plan(ingest, case_id="EM-105")
    assert len({first["id"], other_leg["id"], other_case["id"]}) == 3
    assert plan_count(tmp_path) == 3


def test_a_clear_upgrade_makes_the_row_pending_again_and_keeps_the_old_plan(ingest):
    first = post_plan(ingest)
    assert put_plan(ingest, first["id"], plan_doc(version=3, actions=[])).json() == {"ok": True, "applied": True}
    assert by_case(ingest).json()["state"] == "planned"
    assert pending(ingest) == []
    assert post_plan(ingest, clear=True) == {"ok": True, "id": first["id"], "state": "pending"}
    row = by_case(ingest).json()
    assert (row["clear"], row["state"], row["plan"]) == (1, "pending", plan_doc(version=3, actions=[]))  # route kept
    (waiting,) = pending(ingest)
    assert (waiting["id"], waiting["clear"]) == (first["id"], True)
    assert put_plan(ingest, first["id"], plan_doc(version=4)).json() == {"ok": True, "applied": True}
    row = by_case(ingest).json()
    assert (row["state"], row["plan"]["version"], len(row["plan"]["actions"])) == ("planned", 4, 2)
    assert pending(ingest) == []


def test_clear_never_goes_back_to_false_and_asking_again_is_ignored(ingest):
    first = post_plan(ingest, clear=True)
    put_plan(ingest, first["id"], plan_doc(version=3))
    again = post_plan(ingest, clear=False)  # the app asks again after a page reload: no error, no change
    assert again == {"ok": True, "id": first["id"], "state": "planned"}
    row = by_case(ingest).json()
    assert (row["clear"], row["state"]) == (1, "planned")
    assert pending(ingest) == []
    (stored,) = ingest.get("/api/plans", headers=PLANNER).json()
    assert stored["clear"] is True  # the stored request keeps asking for the road to be cleared


# Q16 (decided 2026-11-02): besides a clear upgrade, a repeated request also queues the leg again when its
# destination or unit changed, or when the stored row is done or no_route.

def finish(client, plan_id, state):
    plan = plan_doc(version=9, state=state, **({"route": None, "actions": []} if state == "no_route" else {}))
    assert put_plan(client, plan_id, plan).status_code == 200


@pytest.mark.parametrize("change", [
    {"unit_id": "BLS-11"},
    {"destination": {"name": "Chulalongkorn Hospital", "lat": HOSPITAL[0], "lon": HOSPITAL[1]}},
    {"destination": {"name": "Hua Chiew Hospital", "lat": 13.7340, "lon": HOSPITAL[1]}},
    {"destination": {"name": "Hua Chiew Hospital", "lat": HOSPITAL[0], "lon": 100.5370}},
], ids=["unit", "destination name", "destination lat", "destination lon"])
@pytest.mark.parametrize("state", ["planned", "active"])
def test_a_changed_unit_or_destination_puts_the_row_back_to_pending(ingest, clock, change, state):
    first = post_plan(ingest, clear=True)
    put_plan(ingest, first["id"], plan_doc(version=3, state=state))
    before = by_case(ingest).json()
    clock.tick(seconds=5)
    assert post_plan(ingest, clear=False, **change) == {"ok": True, "id": first["id"], "state": "pending"}
    row = by_case(ingest).json()
    assert (row["state"], row["clear"], row["plan"]) == ("pending", 1, before["plan"])  # old plan kept, clear sticky
    assert row["updated_at"] != before["updated_at"]
    (waiting,) = pending(ingest)
    assert waiting["id"] == first["id"] and all(waiting[k] == v for k, v in change.items())  # the new request is stored


def test_an_identical_repeat_of_a_planned_or_active_row_changes_nothing(ingest, clock):
    plan_id = post_plan(ingest)["id"]
    for state in ("planned", "active"):
        put_plan(ingest, plan_id, plan_doc(version=3 if state == "planned" else 4, state=state))
        before = by_case(ingest).json()
        clock.tick(seconds=5)
        assert post_plan(ingest) == {"ok": True, "id": plan_id, "state": state}
        assert by_case(ingest).json() == before  # state, plan and updated_at
        assert pending(ingest) == []


@pytest.mark.parametrize("state", ["done", "no_route"])
def test_a_repeat_of_a_done_or_no_route_row_asks_again_even_if_nothing_changed(ingest, clock, state):
    plan_id = post_plan(ingest)["id"]
    finish(ingest, plan_id, state)
    before = by_case(ingest).json()
    assert before["state"] == state and pending(ingest) == []
    clock.tick(seconds=5)
    assert post_plan(ingest) == {"ok": True, "id": plan_id, "state": "pending"}
    row = by_case(ingest).json()
    assert (row["state"], row["plan"]) == ("pending", before["plan"]) and row["updated_at"] != before["updated_at"]
    assert [r["id"] for r in pending(ingest)] == [plan_id]
    assert post_plan(ingest)["state"] == "pending"  # a second repeat while pending changes nothing more
    assert by_case(ingest).json() == row


def test_a_change_to_a_row_that_is_still_pending_keeps_its_place_and_time(ingest, clock):
    first = post_plan(ingest)["id"]
    clock.tick(seconds=1)
    second = post_plan(ingest, case_id="EM-105")["id"]
    before = by_case(ingest).json()
    clock.tick(seconds=1)
    post_plan(ingest, unit_id="BLS-11")  # pending already: nothing to queue again
    assert by_case(ingest).json() == {**before, "state": "pending"}
    assert [r["id"] for r in pending(ingest)] == [first, second]


def test_a_requeued_row_goes_to_the_end_of_the_pending_list(ingest, clock):
    ids = {}
    for n in (1, 2, 3):
        ids[n] = post_plan(ingest, case_id=f"EM-10{n}")["id"]
        clock.tick(seconds=1)
    put_plan(ingest, ids[1], plan_doc(version=3))
    put_plan(ingest, ids[2], plan_doc(version=3))
    assert [r["id"] for r in pending(ingest)] == [ids[3]]
    post_plan(ingest, case_id="EM-101", unit_id="BLS-11")  # a changed unit: queued behind the older EM-103
    clock.tick(seconds=1)
    finish(ingest, ids[2], "done")
    post_plan(ingest, case_id="EM-102")  # done: queued again, after EM-101
    assert [r["id"] for r in pending(ingest)] == [ids[3], ids[1], ids[2]]


def test_the_stub_answers_a_requeued_row_again(ingest, planner, stub):
    plan_id = post_plan(ingest)["id"]
    assert stub.run(planner, once=True) == 1
    first = by_case(ingest).json()["plan"]["version"]
    post_plan(ingest, destination={"name": "Chulalongkorn Hospital", "lat": 13.7340, "lon": 100.5370})
    assert [r["id"] for r in pending(ingest)] == [plan_id]
    assert stub.run(planner, once=True) == 1
    row = by_case(ingest).json()
    assert (row["state"], row["plan"]["route"]["steps"][0]["name"]) == ("planned", "Chulalongkorn Hospital")
    assert row["plan"]["version"] > first


def test_planner_put_v2_then_v1_keeps_v2(ingest):
    plan_id = post_plan(ingest)["id"]
    put = put_plan(ingest, plan_id, plan_doc(version=2, state="active"))
    assert put.status_code == 200 and put.json() == {"ok": True, "applied": True}
    stale = put_plan(ingest, plan_id, plan_doc(version=1, state="no_route", route=None, actions=[]))
    assert stale.status_code == 200 and stale.json() == {"ok": True, "applied": False}
    row = by_case(ingest).json()
    assert (row["state"], row["plan"]) == ("active", plan_doc(version=2, state="active"))
    assert put_plan(ingest, plan_id, plan_doc(version=2, state="done")).json() == {"ok": True, "applied": False}
    assert put_plan(ingest, plan_id, plan_doc(version=3, state="done")).json() == {"ok": True, "applied": True}
    assert by_case(ingest).json()["state"] == "done"


def test_version_zero_is_a_valid_first_answer(ingest):
    plan_id = post_plan(ingest)["id"]
    assert put_plan(ingest, plan_id, plan_doc(version=0)).json()["applied"] is True
    assert put_plan(ingest, plan_id, plan_doc(version=0, state="done")).json()["applied"] is False


def test_by_case_follows_the_leg_posted_last_even_within_one_millisecond(ingest, clock):
    assert by_case(ingest).status_code == 404
    scene = post_plan(ingest, stage="to_scene")  # the clock is frozen: every POST here is in the same millisecond
    assert by_case(ingest).json()["id"] == scene["id"]
    hospital = post_plan(ingest, stage="to_hospital")
    row = by_case(ingest).json()
    assert (row["id"], row["stage"]) == (hospital["id"], "to_hospital")
    assert post_plan(ingest, stage="to_scene")["id"] == scene["id"]  # asked again: a demo reset reuses the case id
    assert by_case(ingest).json()["id"] == scene["id"]
    assert post_plan(ingest, stage="to_hospital")["id"] == hospital["id"]
    assert by_case(ingest).json()["id"] == hospital["id"]
    assert by_case(ingest, "EM-105").status_code == 404


def test_the_leg_posted_last_is_current_whatever_the_times_of_the_rows(ingest, clock):
    scene = post_plan(ingest, stage="to_scene")  # t0
    clock.tick(seconds=5)
    hospital = post_plan(ingest, stage="to_hospital")  # t0 + 5 s
    assert by_case(ingest).json()["id"] == hospital["id"]
    clock.tick(seconds=5)
    post_plan(ingest, stage="to_scene")  # t0 + 10 s, though that row is the older one
    assert by_case(ingest).json()["id"] == scene["id"]
    clock.tick(seconds=5)
    post_plan(ingest, stage="to_hospital")
    assert by_case(ingest).json()["id"] == hospital["id"]


def test_a_planner_answer_never_changes_the_current_leg(ingest, clock):
    scene = post_plan(ingest, stage="to_scene")
    clock.tick(seconds=1)
    hospital = post_plan(ingest, stage="to_hospital")
    clock.tick(seconds=5)
    assert put_plan(ingest, scene["id"], plan_doc(version=9)).json()["applied"] is True  # a late answer, newest change
    assert by_case(ingest).json()["id"] == hospital["id"]
    clock.tick(seconds=5)
    post_plan(ingest, stage="to_scene", clear=True)  # an upgrade is a POST like any other
    assert by_case(ingest).json()["id"] == scene["id"]


def test_created_at_is_when_the_row_was_first_made(ingest, clock, tmp_path):
    plan_id = post_plan(ingest)["id"]
    made = "2026-11-01T10:00:00.000+07:00"
    assert rows(tmp_path, "SELECT created_at, updated_at FROM plans") == [(made, made)]
    clock.tick(seconds=5)
    post_plan(ingest, position={"lat": 13.76, "lon": 100.5})  # a plain repeat
    clock.tick(seconds=5)
    post_plan(ingest, clear=True)  # a clear upgrade
    clock.tick(seconds=5)
    put_plan(ingest, plan_id)  # an applied answer
    assert rows(tmp_path, "SELECT created_at, updated_at FROM plans") == [(made, "2026-11-01T10:00:15.000+07:00")]
    other = post_plan(ingest, stage="to_scene")["id"]  # a new leg is a new row
    assert rows(tmp_path, "SELECT created_at FROM plans WHERE id = ?", other) == [("2026-11-01T10:00:15.000+07:00",)]


def test_by_case_row_has_the_documented_shape(ingest, clock):
    plan_id = post_plan(ingest)["id"]
    assert by_case(ingest).json() == {"id": plan_id, "stage": "to_hospital", "clear": 0, "state": "pending",
                                      "plan": None, "updated_at": "2026-11-01T10:00:00.000+07:00"}
    assert type(by_case(ingest).json()["clear"]) is int  # 0 or 1 as the EMS connector's fake hub sends it, not false or true
    assert pending(ingest)[0]["clear"] is False  # whereas a pending row carries the request's own boolean
    clock.tick(seconds=2)
    put_plan(ingest, plan_id, plan_doc(extra={"edges": ["e1"]}))
    assert by_case(ingest).json() == {"id": plan_id, "stage": "to_hospital", "clear": 0, "state": "planned",
                                      "plan": plan_doc(extra={"edges": ["e1"]}),  # stored as the planner sent it
                                      "updated_at": "2026-11-01T10:00:02.000+07:00"}


def test_the_bridges_fake_hub_scenario_against_the_real_hub(ingest):
    """The EMS connector's own fake-hub scenario: same leg, Traffic Assist, clear stays on, next leg, unknown case."""
    first = post_plan(ingest, stage="to_scene")
    assert post_plan(ingest, stage="to_scene", position={"lat": 13.7575, "lon": 100.4947}) == first
    (waiting,) = pending(ingest)  # what planner sees
    assert waiting["id"] == first["id"] and waiting["destination"]["name"] == "Hua Chiew Hospital"
    put_plan(ingest, first["id"], plan_doc(version=3, actions=[]))
    assert put_plan(ingest, first["id"], plan_doc(version=2, state="done")).json()["applied"] is False
    assert by_case(ingest).json()["plan"]["version"] == 3 and pending(ingest) == []

    assist = post_plan(ingest, stage="to_scene", clear=True)  # "Request Traffic Assist"
    assert assist == {"ok": True, "id": first["id"], "state": "pending"}
    row = by_case(ingest).json()
    assert (row["clear"], row["state"], row["plan"]["version"]) == (1, "pending", 3)
    put_plan(ingest, first["id"], plan_doc(version=4))
    row = by_case(ingest).json()
    assert (row["state"], row["plan"]["version"], len(row["plan"]["actions"])) == ("planned", 4, 2)
    assert post_plan(ingest, stage="to_scene")["state"] == "planned"  # clear stays on
    assert by_case(ingest).json()["clear"] == 1

    leg2 = post_plan(ingest, stage="to_hospital")
    assert leg2["id"] != first["id"]
    row = by_case(ingest).json()
    assert (row["id"], row["stage"], row["clear"], row["state"], row["plan"]) == (
        leg2["id"], "to_hospital", 0, "pending", None)
    assert by_case(ingest, "EM-105").status_code == 404


# --- the queue the planner reads --------------------------------------------------------------------------------------

def test_pending_rows_come_oldest_first_by_when_they_became_pending(ingest, clock):
    ids = {}
    for n in (1, 2, 3):
        ids[n] = post_plan(ingest, case_id=f"EM-10{n}")["id"]
        clock.tick(seconds=1)

    def order():
        return [r["id"] for r in pending(ingest)]

    assert order() == [ids[1], ids[2], ids[3]]
    put_plan(ingest, ids[1], plan_doc(version=3))
    assert order() == [ids[2], ids[3]]
    post_plan(ingest, case_id="EM-101", clear=True)  # pending again: it queues behind the older ones
    clock.tick(seconds=1)
    assert order() == [ids[2], ids[3], ids[1]]
    post_plan(ingest, case_id="EM-102", position={"lat": 13.76, "lon": 100.5})  # a plain repeat keeps its place
    clock.tick(seconds=1)
    assert order() == [ids[2], ids[3], ids[1]]
    post_plan(ingest, case_id="EM-103", clear=True)  # upgrading a row that is still pending keeps its place too
    assert order() == [ids[2], ids[3], ids[1]]
    assert pending(ingest)[0] == {"id": ids[2], **request_doc(case_id="EM-102", position={"lat": 13.76, "lon": 100.5})}


def test_updated_at_moves_only_when_the_state_or_the_plan_changes(ingest, clock):
    plan_id = post_plan(ingest)["id"]
    at = lambda: by_case(ingest).json()["updated_at"]  # noqa: E731
    t0 = at()
    clock.tick(seconds=1)
    post_plan(ingest, position={"lat": 13.76, "lon": 100.5})  # a plain repeat
    assert at() == t0
    clock.tick(seconds=1)
    put_plan(ingest, plan_id, plan_doc(version=3))
    t2 = at()
    assert t2 == "2026-11-01T10:00:02.000+07:00"
    clock.tick(seconds=1)
    put_plan(ingest, plan_id, plan_doc(version=2))  # not applied
    assert at() == t2
    clock.tick(seconds=1)
    post_plan(ingest, clear=True)  # pending again
    assert at() == "2026-11-01T10:00:04.000+07:00"


def test_get_plans_without_a_state_lists_every_row_and_an_unknown_state_is_400(ingest):
    answered, waiting = post_plan(ingest, case_id="EM-101"), post_plan(ingest, case_id="EM-102")
    put_plan(ingest, answered["id"])
    assert {r["id"] for r in ingest.get("/api/plans", headers=PLANNER).json()} == {answered["id"], waiting["id"]}
    planned = ingest.get("/api/plans", params={"state": "planned"}, headers=PLANNER).json()
    assert [r["id"] for r in planned] == [answered["id"]]
    r = ingest.get("/api/plans", params={"state": "sleeping"}, headers=PLANNER)
    assert r.status_code == 400 and "state" in r.json()["detail"]


def test_the_stored_request_keeps_only_the_known_fields(ingest):
    body = request_doc(patient_name="Somchai", symptoms="chest pain")
    body["position"]["accuracy"] = 5
    body["destination"]["phone"] = "000-000-0000"
    r = ingest.post("/api/plans", json=body, headers=BRIDGE)
    assert r.status_code == 200
    (row,) = pending(ingest)
    assert row == {"id": r.json()["id"], **request_doc()}


def test_a_repeat_request_replaces_the_stored_request(ingest, tmp_path):
    plan_id = post_plan(ingest)["id"]
    post_plan(ingest, unit_id="BLS-11", triage=None,
              destination={"name": "Chulalongkorn Hospital", "lat": 13.7340, "lon": 100.5370})
    (row,) = pending(ingest)
    assert row["id"] == plan_id and row["unit_id"] == "BLS-11" and row["triage"] is None
    assert row["destination"] == {"name": "Chulalongkorn Hospital", "lat": 13.734, "lon": 100.537}
    assert rows(tmp_path, "SELECT unit_id FROM plans") == [("BLS-11",)]
    post_plan(ingest)  # triage red again
    assert pending(ingest)[0]["triage"] == "red"
    r = ingest.post("/api/plans", json=without(request_doc(), "triage"), headers=BRIDGE)  # none at all: the same as null
    assert r.status_code == 200 and pending(ingest)[0]["triage"] is None


# --- bad input and unknown ids ----------------------------------------------------------------------------------------

def bad(name, body, fragment):
    return pytest.param(body, fragment, id=name)


BAD_REQUESTS = [
    bad("body a list", [request_doc()], "JSON object"),
    bad("body a string", "EM-104", "JSON object"),
    bad("case_id missing", without(request_doc(), "case_id"), "case_id"),
    bad("case_id short", request_doc(case_id="EM-12"), "case_id"),
    bad("case_id without prefix", request_doc(case_id="104"), "case_id"),
    bad("case_id a number", request_doc(case_id=104), "case_id"),
    bad("unit_id lowercase", request_doc(unit_id="als-04"), "unit_id"),
    bad("unit_id one digit", request_doc(unit_id="ALS-4"), "unit_id"),
    bad("unit_id null", request_doc(unit_id=None), "unit_id"),
    bad("stage unknown", request_doc(stage="home"), "stage"),
    bad("stage uppercase", request_doc(stage="TO_SCENE"), "stage"),
    bad("stage missing", without(request_doc(), "stage"), "stage"),
    bad("clear text", request_doc(clear="yes"), "clear"),
    bad("clear number", request_doc(clear=1), "clear"),
    bad("clear null", request_doc(clear=None), "clear"),
    bad("clear missing", without(request_doc(), "clear"), "clear"),
    bad("position missing", without(request_doc(), "position"), "position"),
    bad("position a list", request_doc(position=[13.7, 100.5]), "position"),
    bad("position lat below the range", request_doc(position={"lat": 12.9, "lon": 100.5}), "position.lat"),
    bad("position lon above the range", request_doc(position={"lat": 13.7, "lon": 101.6}), "position.lon"),
    bad("position lat text", request_doc(position={"lat": "13.7", "lon": 100.5}), "position.lat"),
    bad("position lat bool", request_doc(position={"lat": True, "lon": 100.5}), "position.lat"),
    bad("position lon missing", request_doc(position={"lat": 13.7}), "position.lon"),
    bad("destination missing", without(request_doc(), "destination"), "destination"),
    bad("destination lat above the range", request_doc(destination={"name": "H", "lat": 14.6, "lon": 100.5}),
        "destination.lat"),
    bad("destination lon text", request_doc(destination={"name": "H", "lat": 13.7, "lon": "100.5"}), "destination.lon"),
    bad("destination name missing", request_doc(destination={"lat": 13.7, "lon": 100.5}), "destination.name"),
    bad("destination name empty", request_doc(destination={"name": "", "lat": 13.7, "lon": 100.5}), "destination.name"),
    bad("destination name blank", request_doc(destination={"name": "  ", "lat": 13.7, "lon": 100.5}),
        "destination.name"),
    bad("destination name a number", request_doc(destination={"name": 5, "lat": 13.7, "lon": 100.5}),
        "destination.name"),
    bad("destination name too long", request_doc(destination={"name": "x" * 121, "lat": 13.7, "lon": 100.5}),
        "destination.name"),
    bad("triage unknown", request_doc(triage="critical"), "triage"),
    bad("triage uppercase", request_doc(triage="RED"), "triage"),
    bad("triage a number", request_doc(triage=5), "triage"),
]


@pytest.mark.parametrize("body, fragment", BAD_REQUESTS)
def test_a_bad_plan_request_is_400_with_a_readable_message(ingest, tmp_path, body, fragment):
    r = ingest.post("/api/plans", json=body, headers=BRIDGE)
    assert r.status_code == 400
    assert isinstance(r.json()["detail"], str) and fragment in r.json()["detail"]
    assert plan_count(tmp_path) == 0


def test_the_destination_name_may_be_thai_and_120_characters_long(ingest):
    name = "โรงพยาบาลหัวเฉียว" + "ก" * (120 - 17)
    assert len(name) == 120
    assert post_plan(ingest, destination={"name": name, "lat": HOSPITAL[0], "lon": HOSPITAL[1]})["state"] == "pending"
    assert pending(ingest)[0]["destination"]["name"] == name


def bad_put(name, body, fragment, plan_id="pl-12345678"):
    return pytest.param(plan_id, body, fragment, id=name)


BAD_PUTS = [
    bad_put("plan id with a dot", plan_doc(), "plan id", plan_id="pl.1"),
    bad_put("plan id too long", plan_doc(), "plan id", plan_id="p" * 65),
    bad_put("body a list", [plan_doc()], "JSON object"),
    bad_put("state missing", without(plan_doc(), "state"), "state"),
    bad_put("state null", plan_doc(state=None), "state"),
    bad_put("state pending", plan_doc(state="pending"), "state"),
    bad_put("state unknown", plan_doc(state="sleeping"), "state"),
    bad_put("version missing", without(plan_doc(), "version"), "version"),
    bad_put("version negative", plan_doc(version=-1), "version"),
    bad_put("version bool", plan_doc(version=True), "version"),
    bad_put("version float", plan_doc(version=1.5), "version"),
    bad_put("version text", plan_doc(version="3"), "version"),
    bad_put("version beyond 64 bits", plan_doc(version=2**63), "version"),
    bad_put("route a string", plan_doc(route="x"), "route"),
    bad_put("route without a polyline", plan_doc(route={"steps": []}), "route.polyline"),
    bad_put("polyline a string", route_with(polyline="x"), "route.polyline"),
    bad_put("polyline point of three", route_with(polyline=[[13.7, 100.5, 3.0], [13.8, 100.6]]), "route.polyline"),
    bad_put("polyline point with text", route_with(polyline=[["13.7", 100.5]]), "route.polyline"),
    bad_put("polyline point with a bool", route_with(polyline=[[True, 100.5]]), "route.polyline"),
    bad_put("polyline point not a list", route_with(polyline=[13.7]), "route.polyline"),
    bad_put("steps an object", route_with(steps={}), "route.steps"),
    bad_put("step a string", route_with(steps=["x"]), "route.steps"),
    bad_put("step name a number", route_with(steps=[{"name": 5, "turn": "left", "at_m": 0}]), "route.steps"),
    bad_put("step turn missing", route_with(steps=[{"name": "A", "at_m": 0}]), "route.steps"),
    bad_put("step at_m text", route_with(steps=[{"name": "A", "turn": "left", "at_m": "0"}]), "route.steps"),
    bad_put("distance text", route_with(distance_m="far"), "route.distance_m"),
    bad_put("eta bool", route_with(eta_s=True), "route.eta_s"),
    bad_put("baseline text", route_with(baseline_eta_s="499"), "route.baseline_eta_s"),
    bad_put("actions an object", plan_doc(actions={}), "actions"),
    bad_put("action a string", plan_doc(actions=["x"]), "actions"),
    bad_put("action without a type", plan_doc(actions=[{"junction": "CP2", "at_s": 1}]), "actions"),
    bad_put("action junction a number", plan_doc(actions=[{"type": "early_green", "junction": 2, "at_s": 1}]), "actions"),
    bad_put("action at_s text", plan_doc(actions=[{"type": "early_green", "junction": "CP2", "at_s": "1"}]), "actions"),
]


@pytest.mark.parametrize("plan_id, body, fragment", BAD_PUTS)
def test_a_bad_plan_is_400_with_a_readable_message_whether_or_not_the_id_exists(ingest, plan_id, body, fragment):
    r = ingest.put(f"/api/plans/{plan_id}", json=body, headers=PLANNER)
    assert r.status_code == 400
    assert isinstance(r.json()["detail"], str) and fragment in r.json()["detail"]


def test_a_bad_plan_for_a_real_row_changes_nothing(ingest):
    plan_id = post_plan(ingest)["id"]
    put_plan(ingest, plan_id, plan_doc(version=3))
    assert put_plan(ingest, plan_id, plan_doc(version=9, state="pending")).status_code == 400
    row = by_case(ingest).json()
    assert (row["state"], row["plan"]["version"]) == ("planned", 3)


def test_a_plan_may_leave_out_or_null_the_route_and_actions(ingest):
    plan_id = post_plan(ingest)["id"]
    assert put_plan(ingest, plan_id, {"state": "no_route", "version": 1, "route": None, "actions": None}).status_code == 200
    assert by_case(ingest).json()["state"] == "no_route"
    assert put_plan(ingest, plan_id, {"state": "planned", "version": 2}).status_code == 200
    assert put_plan(ingest, plan_id, plan_doc(version=3, route=route_with(baseline_eta_s=None)["route"])).status_code == 200


@pytest.mark.parametrize("method, path", [("POST", "/api/plans"), ("PUT", "/api/plans/pl-12345678")])
@pytest.mark.parametrize("raw", MALFORMED)
def test_malformed_json_is_400(ingest, tmp_path, method, path, raw):
    r = ingest.request(method, path, content=raw, headers=BRIDGE)
    assert r.status_code == 400 and "JSON" in r.json()["detail"]
    assert plan_count(tmp_path) == 0


@pytest.mark.parametrize("method, path", [("POST", "/api/plans"), ("PUT", "/api/plans/pl-12345678")])
def test_a_300kb_body_is_413(ingest, tmp_path, method, path):
    r = ingest.request(method, path, content=b'{"pad": "' + b"x" * (300 * 1024) + b'"}', headers=BRIDGE)
    assert r.status_code == 413 and "256 KB" in r.json()["detail"]
    assert plan_count(tmp_path) == 0


def test_unknown_ids_are_404(ingest):
    r = put_plan(ingest, "pl-00000000")
    assert r.status_code == 404 and isinstance(r.json()["detail"], str)
    r = by_case(ingest, "EM-999")
    assert r.status_code == 404 and isinstance(r.json()["detail"], str)
    post_plan(ingest, case_id="EM-105")
    assert by_case(ingest, "EM-104").status_code == 404
    assert by_case(ingest, "EM-12").status_code == 400  # not a case id at all


# --- the private paths, the guard and the access log -------------------------------------------------------------------

PLAN_PATHS = [
    "/api/plans", "/api/plans/", "/api/plans/pl-12345678", "/api/plans/pl-12345678/", "/api/plans/by-case",
    "/api/plans/by-case/", "/api/plans/by-case/EM-104", "/api/plans/by-case/EM-104/",
]


@pytest.mark.parametrize("path", PLAN_PATHS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("headers", [{}, BRIDGE], ids=["no token", "good token"])
def test_every_request_to_a_plan_path_is_404_on_the_public_socket(public, method, path, headers):
    r = public.request(method, path, content=b"{}", headers=headers, follow_redirects=False)
    assert r.status_code == 404
    assert r.json() == {"detail": "Not Found"}


def test_the_public_socket_stores_and_logs_nothing_for_plans(public, tmp_path):
    for method, path, body in (("POST", "/api/plans", request_doc()), ("PUT", "/api/plans/pl-12345678", plan_doc()),
                               ("GET", "/api/plans?state=pending", None), ("GET", "/api/plans/by-case/EM-104", None)):
        assert public.request(method, path, json=body, headers=BRIDGE).status_code == 404
    assert plan_count(tmp_path) == 0
    assert rows(tmp_path, "SELECT count(*) FROM access_log") == [(0,)]


@pytest.mark.parametrize("path", PLAN_PATHS)
@pytest.mark.parametrize("method", METHODS)
def test_without_a_token_every_plan_path_is_401_and_logged_once(ingest, tmp_path, method, path):
    r = ingest.request(method, path, content=b"{}", follow_redirects=False)
    assert r.status_code == 401  # not 405 for a wrong method, not 307 for a trailing slash
    assert rows(tmp_path, "SELECT method, path, status, caller FROM access_log") == [(method, path, 401, None)]
    assert plan_count(tmp_path) == 0


@pytest.mark.parametrize("auth", ["Bearer wrong", f"Basic {TOKEN}", TOKEN], ids=["wrong", "scheme", "bare"])
@pytest.mark.parametrize("method, path", [("POST", "/api/plans"), ("GET", "/api/plans"),
                                          ("PUT", "/api/plans/pl-12345678"), ("GET", "/api/plans/by-case/EM-104")])
def test_a_wrong_token_is_401_on_every_plan_route(ingest, tmp_path, method, path, auth):
    r = ingest.request(method, path, json=request_doc(), headers={"Authorization": auth})
    assert r.status_code == 401
    assert plan_count(tmp_path) == 0


def test_every_plan_call_is_logged_once_with_its_caller(ingest, tmp_path):
    plan_id = post_plan(ingest)["id"]  # the first row of the log, from the EMS connector
    calls = [  # method, path, kwargs, headers, status, caller
        ("GET", "/api/plans?state=pending", {}, PLANNER, 200, "planner"),
        ("PUT", f"/api/plans/{plan_id}", {"json": plan_doc()}, PLANNER, 200, "planner"),
        ("GET", "/api/plans/by-case/EM-104", {}, BRIDGE, 200, "bridge"),
        ("PUT", "/api/plans/pl-00000000", {"json": plan_doc()}, PLANNER, 404, "planner"),
        ("GET", "/api/plans/by-case/EM-999", {}, BRIDGE, 404, "bridge"),
        ("POST", "/api/plans", {"json": request_doc(stage="home")}, BRIDGE, 400, "bridge"),
        ("GET", "/api/plans", {}, {**AUTH, "X-Retina-Caller": "mallory"}, 200, None),
        ("GET", "/api/plans", {}, {"X-Retina-Caller": "planner"}, 401, "planner"),
        ("DELETE", f"/api/plans/{plan_id}", {}, PLANNER, 405, "planner"),
        ("GET", "/api/plans/", {"follow_redirects": False}, BRIDGE, 307, "bridge"),
    ]
    for method, path, kw, headers, status, _ in calls:
        assert ingest.request(method, path, headers=headers, **kw).status_code == status, (method, path)
    expected = [("POST", "/api/plans", 200, "bridge")] + [
        (method, path.split("?")[0], status, caller) for method, path, _, _, status, caller in calls]
    assert rows(tmp_path, "SELECT method, path, status, caller FROM access_log ORDER BY rowid") == expected


def test_plans_have_no_delete_endpoint(ingest, tmp_path):
    plan_id = post_plan(ingest)["id"]
    for method, path in (("DELETE", f"/api/plans/{plan_id}"), ("DELETE", "/api/plans"), ("PATCH", f"/api/plans/{plan_id}"),
                         ("POST", f"/api/plans/{plan_id}"), ("PUT", "/api/plans"), ("POST", "/api/plans/by-case/EM-104")):
        assert ingest.request(method, path, headers=BRIDGE).status_code == 405, (method, path)
    assert plan_count(tmp_path) == 1


# --- storage -----------------------------------------------------------------------------------------------------------

def test_the_database_itself_refuses_a_second_row_for_a_leg(ingest, tmp_path):
    post_plan(ingest)
    db = sqlite3.connect(tmp_path / "cases.db")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO plans (id, case_id, unit_id, stage, clear, state, created_at, updated_at, request) "
                       "VALUES ('pl-other', 'EM-104', 'ALS-04', 'to_hospital', 0, 'pending', 't', 't', '{}')")
    finally:
        db.close()


def test_plans_survive_a_restart(hub):
    with TestClient(hub.app, base_url=INGEST) as client:
        plan_id = post_plan(client, clear=True)["id"]
        put_plan(client, plan_id, plan_doc(version=7))
    with TestClient(hub.app, base_url=INGEST) as client:
        row = by_case(client).json()
        assert (row["id"], row["state"], row["clear"], row["plan"]["version"]) == (plan_id, "planned", 1, 7)
        assert post_plan(client)["id"] == plan_id


# --- retention: plans are patient location data, so they go with their case -----------------------------------------------

NOW = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)


def plan_ids(tmp_path):
    return {i for (i,) in rows(tmp_path, "SELECT id FROM plans")}


def test_prune_takes_the_plans_of_an_old_closed_case_with_it(ingest, hub, clock, tmp_path):
    clock.t = NOW - timedelta(days=40)
    put_case(ingest, "EM-301", status="handed_over")
    legs = [post_plan(ingest, case_id="EM-301", stage=stage)["id"] for stage in ("to_scene", "to_hospital")]
    clock.t = NOW - timedelta(days=2)
    put_plan(ingest, legs[1])  # answered long after the case closed: this plan is recent, but its case is not
    clock.t = NOW - timedelta(days=1)
    put_case(ingest, "EM-302", status="handed_over")  # closed yesterday
    kept = post_plan(ingest, case_id="EM-302")["id"]
    clock.t = NOW
    hub.store.prune(30)
    assert [c for (c,) in rows(tmp_path, "SELECT id FROM cases")] == ["EM-302"]
    assert plan_ids(tmp_path) == {kept}
    assert by_case(ingest, "EM-301").status_code == 404 and by_case(ingest, "EM-302").status_code == 200


def test_prune_keeps_the_plans_of_an_open_case_however_old(ingest, hub, clock, tmp_path):
    clock.t = NOW - timedelta(days=60)
    put_case(ingest, "EM-303", status="en_route")
    plan_id = post_plan(ingest, case_id="EM-303")["id"]
    put_plan(ingest, plan_id)
    clock.t = NOW
    hub.store.prune(30)
    assert [c for (c,) in rows(tmp_path, "SELECT id FROM cases")] == ["EM-303"]
    assert plan_ids(tmp_path) == {plan_id}


def test_prune_takes_an_old_draft_with_its_events_and_plans_and_keeps_a_fresh_one(ingest, hub, clock, tmp_path):
    clock.t = NOW - timedelta(days=31)
    put_case(ingest, "EM-311", status="draft")
    ingest.post("/api/cases/EM-311/events", json=[{"id": "EM-311-a", "caseId": "EM-311", "at": "2026-10-01T00:00:00Z",
                                                   "type": "case.created"}], headers=AUTH)
    legs = [post_plan(ingest, case_id="EM-311", stage=s)["id"] for s in ("to_scene", "to_hospital")]
    put_case(ingest, "EM-312", status="en_route")  # open: stays however old
    open_plan = post_plan(ingest, case_id="EM-312")["id"]
    clock.t = NOW - timedelta(days=29)
    put_case(ingest, "EM-313", status="draft")  # inside the 30 days: stays
    kept = post_plan(ingest, case_id="EM-313")["id"]
    clock.t = NOW
    hub.store.prune(30)
    assert [c for (c,) in rows(tmp_path, "SELECT id FROM cases ORDER BY id")] == ["EM-312", "EM-313"]
    assert rows(tmp_path, "SELECT count(*) FROM case_events") == [(0,)]
    assert plan_ids(tmp_path) == {open_plan, kept} and not set(legs) & plan_ids(tmp_path)


def test_a_draft_ages_from_its_last_write_not_its_creation(ingest, hub, clock, tmp_path):
    clock.t = NOW - timedelta(days=40)
    put_case(ingest, "EM-314", status="draft", version=1)
    clock.t = NOW - timedelta(days=10)
    put_case(ingest, "EM-314", status="draft", version=2)
    clock.t = NOW
    hub.store.prune(30)
    assert rows(tmp_path, "SELECT id FROM cases") == [("EM-314",)]


def test_prune_deletes_an_old_orphan_plan_and_keeps_a_recent_one(ingest, hub, clock, tmp_path):
    clock.t = NOW - timedelta(days=40)  # these cases are not in the hub's record
    old = post_plan(ingest, case_id="EM-304")["id"]
    answered = post_plan(ingest, case_id="EM-305")["id"]
    clock.t = NOW - timedelta(days=2)
    put_plan(ingest, answered)  # the age that counts is the last change of the plan
    recent = post_plan(ingest, case_id="EM-306")["id"]
    clock.t = NOW
    hub.store.prune(30)
    assert plan_ids(tmp_path) == {answered, recent}
    assert old not in plan_ids(tmp_path)


def test_prune_does_not_touch_plans_when_nothing_is_old(ingest, hub, clock, tmp_path):
    put_case(ingest, "EM-307", status="handed_over")
    plan_id = post_plan(ingest, case_id="EM-307")["id"]
    orphan = post_plan(ingest, case_id="EM-308")["id"]
    clock.tick(days=29)
    hub.store.prune(30)
    assert plan_ids(tmp_path) == {plan_id, orphan}


# --- the stub planner ----------------------------------------------------------------------------------------------------

@pytest.fixture
def stub(monkeypatch):
    """scripts/stub_planner.py, imported when a test asks for it."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("stub_planner", None)
    import stub_planner

    yield stub_planner
    sys.modules.pop("stub_planner", None)


@pytest.fixture
def planner(hub, ingest):
    """A client for the stub on the same running app, with the planner's headers."""
    return TestClient(hub.app, base_url=INGEST, headers=PLANNER)


def test_the_stub_answers_a_hua_chiew_request_end_to_end(ingest, planner, stub, tmp_path):
    plan_id = post_plan(ingest)["id"]  # the scene to Hua Chiew Hospital
    assert stub.run(planner, once=True) == 1
    row = by_case(ingest).json()
    assert (row["id"], row["state"]) == (plan_id, "planned")
    route = row["plan"]["route"]
    assert route["polyline"] == [[13.75712, 100.49471], [13.75001, 100.51551]]
    assert abs(route["distance_m"] - 2382) <= 1  # about 2.4 km as the crow flies
    assert (route["eta_s"], route["baseline_eta_s"]) == (286, 429)
    assert route["steps"] == [{"name": "Hua Chiew Hospital", "turn": "straight", "at_m": 0}]
    assert row["plan"]["actions"] == [] and row["plan"]["version"] > 1_700_000_000_000
    assert pending(ingest) == []
    assert stub.run(planner, once=True) == 0  # nothing left to answer
    assert rows(tmp_path, "SELECT DISTINCT caller FROM access_log WHERE method = 'PUT'") == [("planner",)]


def test_the_stub_answers_a_clear_upgrade_with_a_newer_version(ingest, planner, stub):
    plan_id = post_plan(ingest, stage="to_scene")["id"]
    stub.run(planner, once=True)
    first = by_case(ingest).json()["plan"]["version"]
    post_plan(ingest, stage="to_scene", clear=True)
    assert pending(ingest)[0]["id"] == plan_id
    assert stub.run(planner, once=True) == 1
    row = by_case(ingest).json()
    assert (row["state"], row["clear"], row["plan"]["actions"]) == ("planned", 1, [])  # the stub never clears roads
    assert row["plan"]["version"] > first


def test_answer_is_a_straight_line_at_30_kmh(stub):
    row = {"id": "pl-1", **request_doc()}
    plan = stub.answer(row, now=lambda: 1793431200.1239)
    assert plan == {
        "state": "planned", "version": 1793431200123,
        "route": {"polyline": [[13.75712, 100.49471], [13.75001, 100.51551]],
                  "steps": [{"name": "Hua Chiew Hospital", "turn": "straight", "at_m": 0}],
                  "distance_m": 2382, "eta_s": 286, "baseline_eta_s": 429},
        "actions": [],
    }
    assert stub.answer({"id": "pl-1", **request_doc(clear=True)})["actions"] == []  # it never clears roads
    assert stub.answer(row)["version"] == pytest.approx(stub.time.time() * 1000, abs=5000)  # the clock by default


def test_answer_rounds_the_polyline_to_5_decimals(stub):
    row = {"id": "pl-1", **request_doc(position={"lat": 13.7571234567, "lon": 100.4947123456},
                                       destination={"name": "H", "lat": 13.7500149, "lon": 100.5155051})}
    assert stub.answer(row)["route"]["polyline"] == [[13.75712, 100.49471], [13.75001, 100.51551]]


def test_run_polls_until_stopped_and_survives_an_unreachable_hub(ingest, planner, stub, capsys):
    post_plan(ingest)

    class Stop(Exception):
        pass

    naps = []

    def nap(seconds):
        naps.append(seconds)
        raise Stop

    with pytest.raises(Stop):
        stub.run(planner, interval=0.5, sleep=nap)  # one pass, then the sleep
    assert naps == [0.5] and by_case(ingest).json()["state"] == "planned"
    assert "pl-" in capsys.readouterr().out

    def down(request):
        raise httpx.ConnectError("connection refused", request=request)

    lost = httpx.Client(transport=httpx.MockTransport(down), base_url="http://hub.test:8001")
    naps.clear()
    with pytest.raises(Stop):
        stub.run(lost, sleep=nap)  # reported, then tried again after the sleep
    assert naps == [1.0] and "ConnectError" in capsys.readouterr().out
    with pytest.raises(httpx.ConnectError):
        stub.run(lost, once=True)  # but --once says so


def test_main_reads_the_env_sends_the_planner_header_and_never_prints_the_token(ingest, hub, stub, monkeypatch, capsys,
                                                                                tmp_path):
    post_plan(ingest)
    with pytest.raises(SystemExit):
        monkeypatch.delenv("HUB_INGEST_URL", raising=False)
        monkeypatch.delenv("RETINA_INGEST_TOKEN", raising=False)
        stub.main(["--once"])
    monkeypatch.setenv("HUB_INGEST_URL", INGEST)
    monkeypatch.setenv("RETINA_INGEST_TOKEN", TOKEN)
    made = {}

    def client(**kw):
        made.update(kw)
        return TestClient(hub.app, base_url=INGEST, headers=kw["headers"])

    monkeypatch.setattr(stub.httpx, "Client", client)
    stub.main(["--once"])
    shown = capsys.readouterr()
    assert TOKEN not in shown.out + shown.err
    assert made["base_url"] == INGEST and made["headers"]["X-Retina-Caller"] == "planner"
    assert by_case(ingest).json()["state"] == "planned"
    assert rows(tmp_path, "SELECT DISTINCT caller FROM access_log WHERE method = 'PUT'") == [("planner",)]
