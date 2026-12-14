"""H5 checks (Q22, the demo contract): the planner's explored wave, the position source of a GPS fix, and the routes
that serve them, on the ingest socket. The SUMO traffic layer is in test_trafficmap.py.

Same setup as test_store.py and test_plans.py: a fresh hub per test (conftest.py), FastAPI's TestClient, the base
URL's port picks the socket. Made-up data only.
"""
import json
import sqlite3
from datetime import datetime, timedelta

import pytest

from conftest import AUTH, BKK, METHODS, TOKEN, rows
from test_plans import BRIDGE, PLANNER, plan_doc, post_plan, put_plan
from test_store import FIX_AT, fix, post_fixes, put_unit, unit_position

EXPLORED_PATHS = ["/api/plans/pl-12345678/explored", "/api/plans/by-case/EM-104/explored",
                  "/api/units/ALS-04/position?source=sumo"]


def explored_doc(plan_id, version=1, **kw):
    """What the planner puts (Q22): the wave grown from the destination, per road edge."""
    doc = {"plan_id": plan_id, "version": version, "from": "destination", "t_max_s": 393,
           "edges": [{"line": [[13.75001, 100.51551], [13.75101, 100.51451]], "t_s": 0},
                     {"line": [[13.75101, 100.51451], [13.75301, 100.51151], [13.75401, 100.50951]], "t_s": 121.5}]}
    doc.update(kw)
    return doc


def put_explored(client, plan_id, doc=None, **kw):
    return client.put(f"/api/plans/{plan_id}/explored", json=explored_doc(plan_id, **kw) if doc is None else doc,
                      headers=PLANNER)


def get_explored(client, case_id="EM-104"):
    return client.get(f"/api/plans/by-case/{case_id}/explored", headers=BRIDGE)


def explored_rows(tmp_path):
    return rows(tmp_path, "SELECT plan_id, version FROM plan_explored ORDER BY plan_id")


# --- the new paths are as private as the old ones ------------------------------------------------------------------

@pytest.mark.parametrize("path", EXPLORED_PATHS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("headers", [{}, AUTH], ids=["no token", "good token"])
def test_the_new_routes_are_404_on_the_public_socket_for_any_method(public, tmp_path, method, path, headers):
    r = public.request(method, path, content=b"{}", headers=headers, follow_redirects=False)
    assert r.status_code == 404
    assert rows(tmp_path, "SELECT count(*) FROM access_log") == [(0,)]


@pytest.mark.parametrize("method, path", [("PUT", "/api/plans/pl-12345678/explored"),
                                          ("GET", "/api/plans/by-case/EM-104/explored"),
                                          ("GET", "/api/units/ALS-04/position?source=sumo")])
@pytest.mark.parametrize("auth", [None, "Bearer wrong", f"Basic {TOKEN}"], ids=["none", "wrong", "scheme"])
def test_the_new_routes_are_401_without_the_token_and_logged(ingest, tmp_path, method, path, auth):
    headers = {} if auth is None else {"Authorization": auth}
    assert ingest.request(method, path, json=explored_doc("pl-12345678"), headers=headers).status_code == 401
    assert [r[0] for r in rows(tmp_path, "SELECT status FROM access_log")] == [401]
    assert explored_rows(tmp_path) == []


# --- the explored wave ----------------------------------------------------------------------------------------------

def test_put_explored_then_get_by_case_returns_the_stored_doc(ingest, tmp_path):
    plan = post_plan(ingest)
    assert get_explored(ingest).status_code == 404  # none yet
    r = put_explored(ingest, plan["id"])
    assert r.status_code == 200 and r.json() == {"ok": True, "applied": True}
    got = get_explored(ingest)
    assert got.status_code == 200
    assert got.json() == explored_doc(plan["id"])
    assert explored_rows(tmp_path) == [(plan["id"], 1)]


def test_the_body_may_leave_out_plan_id_and_from_and_extra_keys_are_not_stored(ingest):
    plan = post_plan(ingest)
    doc = {k: v for k, v in explored_doc(plan["id"]).items() if k not in ("plan_id", "from")}
    assert put_explored(ingest, plan["id"], {**doc, "junk": 1}).status_code == 200
    assert get_explored(ingest).json() == {"plan_id": plan["id"], "version": 1, "t_max_s": 393, "edges": doc["edges"]}


def test_explored_is_stored_only_if_its_version_beats_the_stored_one(ingest, tmp_path):
    plan = post_plan(ingest)
    assert put_explored(ingest, plan["id"], version=5, t_max_s=500).json()["applied"] is True
    for version in (5, 4, 0):
        assert put_explored(ingest, plan["id"], version=version, t_max_s=1).json() == {"ok": True, "applied": False}
    assert get_explored(ingest).json()["t_max_s"] == 500
    assert put_explored(ingest, plan["id"], version=6, t_max_s=600).json() == {"ok": True, "applied": True}
    assert get_explored(ingest).json()["t_max_s"] == 600
    assert explored_rows(tmp_path) == [(plan["id"], 6)]


def test_version_zero_is_a_valid_first_explored(ingest):
    plan = post_plan(ingest)
    assert put_explored(ingest, plan["id"], version=0).json()["applied"] is True


def test_explored_for_an_unknown_plan_is_404_and_stores_nothing(ingest, tmp_path):
    r = put_explored(ingest, "pl-deadbeef")
    assert r.status_code == 404 and "no plan" in r.json()["detail"]
    assert explored_rows(tmp_path) == []


def test_by_case_explored_is_404_for_an_unknown_case_and_for_a_plan_without_one(ingest):
    assert get_explored(ingest, "EM-999").status_code == 404
    post_plan(ingest)
    assert get_explored(ingest).status_code == 404
    assert ingest.get("/api/plans/by-case/em-104/explored", headers=BRIDGE).status_code == 400


def test_by_case_explored_follows_the_leg_that_by_case_returns(ingest):
    scene = post_plan(ingest, stage="to_scene")
    put_explored(ingest, scene["id"], t_max_s=111)
    assert get_explored(ingest).json()["t_max_s"] == 111
    hospital = post_plan(ingest, stage="to_hospital")  # the newest POST is the current leg
    assert ingest.get("/api/plans/by-case/EM-104", headers=BRIDGE).json()["id"] == hospital["id"]
    assert get_explored(ingest).status_code == 404  # the old leg's wave is not served for the new leg
    put_explored(ingest, hospital["id"], t_max_s=222)
    assert get_explored(ingest).json()["plan_id"] == hospital["id"]
    post_plan(ingest, stage="to_scene")  # asking for the first leg again makes it current again
    assert get_explored(ingest).json()["t_max_s"] == 111


def test_explored_survives_a_repeat_post_and_a_plan_answer(ingest):
    plan = post_plan(ingest)
    put_explored(ingest, plan["id"])
    assert post_plan(ingest, clear=True)["id"] == plan["id"]  # REPLACE writes the plan row again
    assert put_plan(ingest, plan["id"], plan_doc(version=7)).json()["applied"] is True
    assert get_explored(ingest).json() == explored_doc(plan["id"])


def padded(plan_id, size):
    """An explored body of exactly `size` bytes (padding in a key the hub ignores)."""
    base = len(json.dumps({**explored_doc(plan_id), "pad": ""}, separators=(",", ":")))
    body = json.dumps({**explored_doc(plan_id), "pad": "x" * (size - base)}, separators=(",", ":")).encode()
    assert len(body) == size
    return body


def test_explored_takes_512_kb_and_413_above_while_the_other_routes_keep_256_kb(ingest, tmp_path):
    plan = post_plan(ingest)
    assert ingest.put(f"/api/plans/{plan['id']}/explored", content=padded(plan["id"], 512 * 1024),
                      headers=PLANNER).status_code == 200
    r = ingest.put(f"/api/plans/{plan['id']}/explored", content=padded(plan["id"], 512 * 1024 + 1),
                   headers=PLANNER)
    assert r.status_code == 413 and "512 KB" in r.json()["detail"]
    chunks = (b"x" * 1000 for _ in range(600))  # no Content-Length: the cap holds while streaming
    assert ingest.put(f"/api/plans/{plan['id']}/explored", content=chunks, headers=PLANNER).status_code == 413
    big = b'{"pad": "' + b"x" * (300 * 1024) + b'"}'  # 300 KB: fine for explored (then 400), 413 elsewhere
    assert ingest.put(f"/api/plans/{plan['id']}", content=big, headers=PLANNER).status_code == 413
    assert "256 KB" in ingest.put(f"/api/plans/{plan['id']}", content=big, headers=PLANNER).json()["detail"]
    assert ingest.put(f"/api/plans/{plan['id']}/explored", content=big, headers=PLANNER).status_code == 400
    assert ingest.post("/api/plans", content=big, headers=BRIDGE).status_code == 413
    assert ingest.put("/api/units/ALS-04", content=big, headers=BRIDGE).status_code == 413
    assert explored_rows(tmp_path) == [(plan["id"], 1)]  # only the 512 KB one went in


def test_a_big_wave_of_3000_edges_fits_and_3001_is_400(ingest):
    plan = post_plan(ingest)
    edge = {"line": [[13.75001, 100.51551], [13.75101, 100.51451], [13.75201, 100.51351]], "t_s": 12.5}
    assert put_explored(ingest, plan["id"], edges=[edge] * 3000).status_code == 200
    r = put_explored(ingest, plan["id"], version=2, edges=[edge] * 3001)
    assert r.status_code == 400 and "3000" in r.json()["detail"]


def bad_explored(name, change, fragment):
    return pytest.param(change, fragment, id=name)


BAD_EXPLORED = [
    bad_explored("a list", lambda d: [d], "JSON object"),
    bad_explored("another plan id", lambda d: {**d, "plan_id": "pl-00000000"}, "does not match"),
    bad_explored("no version", lambda d: {k: v for k, v in d.items() if k != "version"}, "version"),
    bad_explored("float version", lambda d: {**d, "version": 1.5}, "version"),
    bad_explored("bool version", lambda d: {**d, "version": True}, "version"),
    bad_explored("negative version", lambda d: {**d, "version": -1}, "version"),
    bad_explored("from a number", lambda d: {**d, "from": 5}, "from"),
    bad_explored("no t_max_s", lambda d: {k: v for k, v in d.items() if k != "t_max_s"}, "t_max_s"),
    bad_explored("t_max_s text", lambda d: {**d, "t_max_s": "393"}, "t_max_s"),
    bad_explored("t_max_s negative", lambda d: {**d, "t_max_s": -1}, "t_max_s"),
    bad_explored("no edges", lambda d: {k: v for k, v in d.items() if k != "edges"}, "edges"),
    bad_explored("edges an object", lambda d: {**d, "edges": {}}, "edges"),
    bad_explored("edge a list", lambda d: {**d, "edges": [[1, 2]]}, "edges[0]"),
    bad_explored("edge one point", lambda d: {**d, "edges": [{"line": [[13.75, 100.5]], "t_s": 1}]}, "edges[0].line"),
    bad_explored("edge point of 3", lambda d: {**d, "edges": [{"line": [[13.75, 100.5, 3], [13.76, 100.5]], "t_s": 1}]},
                 "edges[0].line"),
    bad_explored("edge point text", lambda d: {**d, "edges": [{"line": [["a", 100.5], [13.76, 100.5]], "t_s": 1}]},
                 "edges[0].line"),
    bad_explored("edge no t_s", lambda d: {**d, "edges": d["edges"][:1] + [{"line": d["edges"][1]["line"]}]},
                 "edges[1].t_s"),
    bad_explored("edge t_s negative", lambda d: {**d, "edges": [{**d["edges"][0], "t_s": -3}]}, "edges[0].t_s"),
]


@pytest.mark.parametrize("change, fragment", BAD_EXPLORED)
def test_bad_explored_is_400_with_a_readable_message(ingest, tmp_path, change, fragment):
    plan = post_plan(ingest)
    r = ingest.put(f"/api/plans/{plan['id']}/explored", json=change(explored_doc(plan["id"])), headers=PLANNER)
    assert r.status_code == 400
    assert isinstance(r.json()["detail"], str) and fragment in r.json()["detail"]
    assert explored_rows(tmp_path) == []


@pytest.mark.parametrize("raw", [b"", b"{", b"NaN", b'{"version": NaN}', b'{"t_max_s": Infinity}'])
def test_malformed_explored_is_400(ingest, raw):
    plan = post_plan(ingest)
    assert ingest.put(f"/api/plans/{plan['id']}/explored", content=raw, headers=PLANNER).status_code == 400


def test_validation_comes_before_the_404_for_an_unknown_plan(ingest):
    assert ingest.put("/api/plans/pl.1/explored", json=explored_doc("pl.1"), headers=PLANNER).status_code == 400
    assert ingest.put("/api/plans/pl-deadbeef/explored", json={"version": "x"}, headers=PLANNER).status_code == 400


def test_prune_takes_the_explored_wave_with_its_plan_and_keeps_an_open_cases(ingest, hub, clock, tmp_path):
    old = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)
    clock.t = old - timedelta(days=40)
    put_case_closed = ingest.put("/api/cases/EM-201", json={"status": "handed_over", "version": 1}, headers=AUTH)
    assert put_case_closed.status_code == 200
    gone = post_plan(ingest, case_id="EM-201")
    orphan = post_plan(ingest, case_id="EM-202")  # its case is not in the record and it is old: goes too
    clock.t = old - timedelta(days=1)
    put_case_open = ingest.put("/api/cases/EM-203", json={"status": "en_route", "version": 1}, headers=AUTH)
    assert put_case_open.status_code == 200
    open_plan = post_plan(ingest, case_id="EM-203")
    for plan in (gone, orphan, open_plan):
        assert put_explored(ingest, plan["id"]).status_code == 200
    assert len(explored_rows(tmp_path)) == 3
    clock.t = old
    hub.store.prune(30)
    assert explored_rows(tmp_path) == [(open_plan["id"], 1)]
    assert rows(tmp_path, "SELECT id FROM plans") == [(open_plan["id"],)]


# --- the source of a GPS fix ----------------------------------------------------------------------------------------

def stored_sources(tmp_path):
    return rows(tmp_path, "SELECT ts, source FROM unit_positions ORDER BY rowid")


def test_a_fix_without_source_is_stored_as_app_and_sumo_is_stored_as_sumo(ingest, tmp_path):
    post_fixes(ingest, fix("2026-11-01T09:59:00.000+07:00"))
    post_fixes(ingest, fix("2026-11-01T09:59:01.000+07:00", source="app"))
    post_fixes(ingest, [fix("2026-11-01T09:59:02.000+07:00", source="sumo"), fix("2026-11-01T09:59:03.000+07:00")])
    assert [s for _, s in stored_sources(tmp_path)] == ["app", "app", "sumo", "app"]


@pytest.mark.parametrize("source", ["SUMO", "gps", "", None, 1, True, ["sumo"], {"a": 1}])
def test_any_other_source_is_400_and_a_batch_with_one_stores_nothing(ingest, tmp_path, source):
    r = ingest.post("/api/units/ALS-04/positions", json=fix(source=source), headers=AUTH)
    assert r.status_code == 400 and "source" in r.json()["detail"]
    r = ingest.post("/api/units/ALS-04/positions", json=[fix(), fix(source=source)], headers=AUTH)
    assert r.status_code == 400 and "positions[1].source" in r.json()["detail"]
    assert stored_sources(tmp_path) == []


def get_position(client, source="sumo", unit_id="ALS-04"):
    return client.get(f"/api/units/{unit_id}/position", params=None if source is None else {"source": source},
                      headers=AUTH)


def test_get_position_by_source_returns_the_newest_fix_of_that_source_with_its_age(ingest, clock):
    clock.t = datetime(2026, 11, 1, 10, 0, 0, tzinfo=BKK)
    post_fixes(ingest, [fix("2026-11-01T09:59:30.000+07:00", lat=13.7501, source="sumo", speed_kmh=30.0, heading=10.0),
                        fix("2026-11-01T09:59:55.250+07:00", lat=13.7502, source="sumo", speed_kmh=44.5, heading=95.0),
                        fix("2026-11-01T09:59:40.000+07:00", lat=13.7503, source="sumo"),  # older, posted later
                        fix("2026-11-01T09:59:58.000+07:00", lat=13.7601)])  # the app's, newer than every SUMO fix
    r = get_position(ingest, "sumo")
    assert r.status_code == 200
    assert r.json() == {"ts": "2026-11-01T09:59:55.250+07:00", "lat": 13.7502, "lon": 100.4995, "speed_kmh": 44.5,
                        "heading": 95.0, "age_s": 4.8}
    app = get_position(ingest, "app").json()
    assert (app["lat"], app["age_s"]) == (13.7601, 2.0)
    clock.tick(seconds=10)
    assert get_position(ingest, "sumo").json()["age_s"] == 14.8


def test_get_position_compares_times_as_instants_and_nulls_stay_null(ingest, clock):
    clock.t = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)
    post_fixes(ingest, [fix("2026-11-01T02:59:00.000Z", lat=13.71, source="sumo"),  # 09:59:00 +07:00
                        fix("2026-11-01T09:58:30.000+07:00", lat=13.72, source="sumo", speed_kmh=None, heading=None)])
    r = get_position(ingest, "sumo").json()
    assert (r["lat"], r["speed_kmh"], r["heading"], r["age_s"]) == (13.71, 41.5, 92.0, 60.0)


def test_a_fix_stamped_ahead_of_the_hub_clock_has_age_0(ingest, clock):
    clock.t = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)
    post_fixes(ingest, fix("2026-11-01T10:00:05.000+07:00", source="sumo"))
    assert get_position(ingest, "sumo").json()["age_s"] == 0.0


def test_get_position_is_404_when_the_unit_has_no_fix_of_that_source(ingest):
    assert get_position(ingest, "sumo").status_code == 404
    post_fixes(ingest, fix())
    assert get_position(ingest, "sumo").status_code == 404
    assert get_position(ingest, "app").status_code == 200
    assert get_position(ingest, "sumo", unit_id="BLS-11").status_code == 404


@pytest.mark.parametrize("source", [None, "", "SUMO", "gps", "all"])
def test_get_position_needs_a_valid_source(ingest, source):
    post_fixes(ingest, fix(source="sumo"))
    r = get_position(ingest, source)
    assert r.status_code == 400 and "source" in r.json()["detail"]


def test_get_position_checks_the_unit_id(ingest):
    assert get_position(ingest, "sumo", unit_id="als-04").status_code == 400


def test_the_units_position_is_the_newest_fix_of_any_source(ingest):
    put_unit(ingest)
    post_fixes(ingest, fix("2026-11-01T09:59:00.000+07:00", lat=13.70))
    assert unit_position(ingest)["lat"] == 13.70
    post_fixes(ingest, fix("2026-11-01T09:59:10.000+07:00", lat=13.71, source="sumo"))  # SUMO newer: it is the position
    assert unit_position(ingest) == {"lat": 13.71, "lon": 100.4995, "speedKmh": 41.5, "heading": 92.0,
                                     "at": "2026-11-01T09:59:10.000+07:00"}
    post_fixes(ingest, fix("2026-11-01T09:59:05.000+07:00", lat=13.72))  # an older app fix changes nothing
    assert unit_position(ingest)["lat"] == 13.71
    put_unit(ingest)  # a PUT keeps the newest fix whatever the app's copy says
    assert unit_position(ingest)["lat"] == 13.71
    post_fixes(ingest, fix("2026-11-01T09:59:20.000+07:00", lat=13.73))  # the app, newer again
    assert unit_position(ingest)["lat"] == 13.73


def test_fixes_with_a_source_are_pruned_like_any_other(ingest, hub, clock, tmp_path):
    clock.t = datetime(2026, 11, 1, 10, 0, tzinfo=BKK)
    post_fixes(ingest, [fix("2026-09-01T10:00:00.000+07:00", source="sumo"), fix("2026-10-31T10:00:00.000+07:00")])
    hub.store.prune(30)
    assert stored_sources(tmp_path) == [("2026-10-31T10:00:00.000+07:00", "app")]
    assert get_position(ingest, "sumo").status_code == 404


# --- an old db is migrated -------------------------------------------------------------------------------------------

OLD_SCHEMA = """
CREATE TABLE cases (id TEXT PRIMARY KEY, version INTEGER NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL,
  doc TEXT NOT NULL);
CREATE TABLE case_events (id TEXT PRIMARY KEY, case_id TEXT NOT NULL, at TEXT NOT NULL, type TEXT NOT NULL,
  doc TEXT NOT NULL);
CREATE TABLE units (id TEXT PRIMARY KEY, status TEXT NOT NULL, case_id TEXT, updated_at TEXT NOT NULL,
  doc TEXT NOT NULL);
CREATE TABLE unit_positions (unit_id TEXT NOT NULL, ts TEXT NOT NULL, lat REAL NOT NULL, lon REAL NOT NULL,
  speed_kmh REAL, heading REAL, case_id TEXT);
CREATE INDEX unit_positions_unit_ts ON unit_positions(unit_id, ts);
CREATE TABLE access_log (ts TEXT NOT NULL, method TEXT, path TEXT, status INTEGER, caller TEXT);
CREATE TABLE plans (id TEXT PRIMARY KEY, case_id TEXT NOT NULL, unit_id TEXT NOT NULL, stage TEXT NOT NULL,
  clear INTEGER NOT NULL, state TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  request TEXT NOT NULL, plan TEXT);
CREATE UNIQUE INDEX plans_case_stage ON plans(case_id, stage);
"""


def test_a_db_from_before_q22_is_migrated_and_old_fixes_read_back_as_app(hub, tmp_path):
    path = tmp_path / "old" / "cases.db"
    path.parent.mkdir()
    old = sqlite3.connect(path)
    old.executescript(OLD_SCHEMA)
    old.execute("INSERT INTO unit_positions VALUES ('ALS-04', '2026-10-31T14:32:00.000+07:00', 13.75, 100.5, 30, 90, "
                "'EM-104')")
    old.commit()
    old.close()
    store = hub.store
    for _ in range(2):  # opening it again changes nothing
        store.open_db(path)
        columns = [c[1] for c in store.db.execute("PRAGMA table_info(unit_positions)")]
        assert columns == ["unit_id", "ts", "lat", "lon", "speed_kmh", "heading", "case_id", "source"]
        assert store.db.execute("SELECT ts, source FROM unit_positions").fetchall() == [
            ("2026-10-31T14:32:00.000+07:00", "app")]
        assert store.db.execute("SELECT count(*) FROM plan_explored").fetchone() == (0,)
        assert store.newest_fix("ALS-04")[1]["lat"] == 13.75
        store.close_db()
