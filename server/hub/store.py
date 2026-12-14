"""RETINA hub case record (H1) and route plans (H2) in SQLite (data/cases.db): cases, case events, units, ambulance GPS
fixes, and the route the planner gives each mission leg.

An EMS app (not in this repository) uses these endpoints over the ingest API. Patient data lives here (demo data only),
so hub.py puts `PrivateRoutes` in front of the app and includes `router` behind its ingest-socket guard: the public
socket answers 404 to every request to a private path. Nothing here is broadcast or written to the daily logs. Times
from the app are stored as given; times the hub makes are +07:00.

Handlers are `async def` and use the one sqlite connection without awaiting between statements, so they never overlap.
"""
import json
import math
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

BKK = timezone(timedelta(hours=7))
CASE_RE = re.compile(r"EM-\d{3,6}", re.ASCII)
UNIT_RE = re.compile(r"[A-Z]{3}-\d{2}", re.ASCII)
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")  # case event ids
OPEN_STATUSES = ("awaiting_triage", "dispatched", "unit_declined", "en_route", "at_scene", "patient_onboard",
                 "at_hospital")
CLOSED_STATUSES = ("handed_over", "closed_no_transport", "closed_no_unit", "cancelled")
CASE_STATUSES = ("draft", *OPEN_STATUSES, *CLOSED_STATUSES)
PRUNED_STATUSES = ("draft", *CLOSED_STATUSES)  # what retention deletes once it is old enough (Q13); open cases never
ACCESS_LOG_DAYS = 365  # access_log rows older than this are deleted, whatever the case retention is (Q13)
CALLERS = ("bridge", "planner", "ems-server")  # the X-Retina-Caller values the access log records; others are NULL (Q19)
UNIT_STATUSES = ("available", "assigned", "busy", "unavailable")
LAT_RANGE = (13.0, 14.5)  # Bangkok and around
LON_RANGE = (100.0, 101.5)
PLAN_STAGES = ("to_scene", "to_hospital")
PLAN_STATES = ("pending", "planned", "active", "done", "no_route")  # the planner answers with any but the first
TRIAGE_CODES = ("red", "yellow", "green", "white", "black")
MAX_DEST_NAME = 120
MAX_BODY = 256 * 1024
MAX_EXPLORED_BODY = 512 * 1024  # the planner's explored wave (PUT /api/plans/{id}/explored) is the one bigger body (Q22)
MAX_EXPLORED_EDGES = 3000
POSITION_SOURCES = ("app", "sumo")  # who made a GPS fix; the app's own fixes are "app" (Q22)
MAX_VERSION = 2**63 - 1  # the largest SQLite INTEGER
MAX_INCIDENTS = 20_000  # GET /api/incidents returns at most this many records (the newest by call time)
INCIDENT_OUTCOMES = {"handed_over": "transported", "closed_no_transport": "no_transport", "closed_no_unit": "no_unit"}
INCIDENT_EVENTS = ("unit.dispatched", "arrival.scene", "arrival.hospital")
# Every private route lives under one of these first path segments. PrivateRoutes guards every path under GUARDED
# before routing (404 on the public socket, 401 without the Bearer token) and writes an access_log row for each ingest
# call under LOGGED, which leaves out `trafficmap` (trafficmap.py's): the map is polled every second or two and holds
# no patient data. These are the two lists to extend.
GUARDED = re.compile(r"/api/(cases|units|plans|trafficmap|incidents)(/.*)?", re.DOTALL)
LOGGED = re.compile(r"/api/(cases|units|plans|incidents)(/.*)?", re.DOTALL)

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, version INTEGER NOT NULL, status TEXT NOT NULL,
  updated_at TEXT NOT NULL, doc TEXT NOT NULL);                       -- doc = Case JSON
CREATE TABLE IF NOT EXISTS case_events (id TEXT PRIMARY KEY, case_id TEXT NOT NULL, at TEXT NOT NULL,
  type TEXT NOT NULL, doc TEXT NOT NULL);                             -- append-only: no UPDATE/DELETE endpoint
CREATE TABLE IF NOT EXISTS units (id TEXT PRIMARY KEY, status TEXT NOT NULL, case_id TEXT,
  updated_at TEXT NOT NULL, doc TEXT NOT NULL);                       -- doc = Unit JSON (latest)
CREATE TABLE IF NOT EXISTS unit_positions (unit_id TEXT NOT NULL, ts TEXT NOT NULL, lat REAL NOT NULL,
  lon REAL NOT NULL, speed_kmh REAL, heading REAL, case_id TEXT, source TEXT NOT NULL DEFAULT 'app');
CREATE INDEX IF NOT EXISTS unit_positions_unit_ts ON unit_positions(unit_id, ts);
CREATE TABLE IF NOT EXISTS access_log (ts TEXT NOT NULL, method TEXT, path TEXT, status INTEGER, caller TEXT);
CREATE TABLE IF NOT EXISTS plans (id TEXT PRIMARY KEY, case_id TEXT NOT NULL, unit_id TEXT NOT NULL,
  stage TEXT NOT NULL, clear INTEGER NOT NULL, state TEXT NOT NULL, created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL, request TEXT NOT NULL, plan TEXT);       -- UNIQUE(case_id, stage)
CREATE UNIQUE INDEX IF NOT EXISTS plans_case_stage ON plans(case_id, stage);
CREATE TABLE IF NOT EXISTS plan_explored (plan_id TEXT PRIMARY KEY, version INTEGER NOT NULL, doc TEXT NOT NULL,
  updated_at TEXT NOT NULL);                                          -- the planner's wave of a plan (Q22)
"""
# A newer version replaces the case; an equal or older one changes nothing (rowcount 0).
UPSERT_CASE = """
INSERT INTO cases (id, version, status, updated_at, doc) VALUES (?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET version = excluded.version, status = excluded.status,
  updated_at = excluded.updated_at, doc = excluded.doc
WHERE excluded.version > cases.version
"""

db = None  # the open connection; hub.py's lifespan opens it before the first request


def now():
    """The hub's clock (+07:00)."""
    return datetime.now(BKK)


def stamp(t):
    return t.isoformat(timespec="milliseconds")


EARLIEST = datetime.min.replace(tzinfo=timezone.utc)
newest = {}  # unit_id -> (instant, position) of its newest stored fix, or None: a memo of unit_positions


def open_db(path):
    global db
    # check_same_thread=False only lets other threads (the tests) use it; the app uses it from the event loop alone.
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    if "source" not in [c[1] for c in db.execute("PRAGMA table_info(unit_positions)")]:  # a db from before Q22
        db.execute("ALTER TABLE unit_positions ADD COLUMN source TEXT NOT NULL DEFAULT 'app'")
        db.commit()
    newest.clear()


def close_db():
    global db
    if db is not None:
        db.close()
        db = None


def marks(items):
    return ",".join("?" * len(items))


# --- reading and checking what callers send ---------------------------------------------------------------------

def check(ok, message):
    """400 with `message` unless `ok`."""
    if not ok:
        raise HTTPException(400, message)


def check_case_id(case_id):
    check(CASE_RE.fullmatch(case_id), "case id must look like EM-104 (EM- and 3 to 6 digits)")


def check_unit_id(unit_id):
    check(UNIT_RE.fullmatch(unit_id), "unit id must look like ALS-04 (3 capital letters, -, 2 digits)")


def reject_constant(name):
    raise ValueError(f"{name} is not allowed")


async def read_json(request, limit=MAX_BODY):
    """The body as JSON: 413 when it is over `limit` (256 KB unless a route says more; checked while streaming, so a
    huge upload is never held), 400 when it isn't JSON (NaN and Infinity count as not JSON)."""
    too_big = f"body is over {limit} bytes ({limit // 1024} KB)"
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise HTTPException(413, too_big)
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, too_big)
        chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks), parse_constant=reject_constant)
    except (ValueError, RecursionError) as e:
        raise HTTPException(400, f"body is not valid JSON: {e}")


def dumps(doc):
    """The compact JSON text that is stored; 400 for a value JSON can't carry (1e999, a lone surrogate)."""
    try:
        text = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        text.encode("utf-8")
    except (ValueError, RecursionError) as e:
        raise HTTPException(400, f"body is not valid JSON: {e}")
    return text


def object_with_id(body, what, path_id):
    """The Case or Unit object, with the path's id filled in when the body has none; 400 if the ids differ."""
    check(isinstance(body, dict), f"body must be a JSON object (the {what})")
    check("id" not in body or body["id"] == path_id,
          f"id in the body ({str(body.get('id'))[:40]}) does not match the id in the path ({path_id})")
    return body if "id" in body else {"id": path_id, **body}


def parse_time(value):
    """An ISO 8601 string as an aware datetime (no zone means +07:00, as the EMS connector reads it), or None."""
    if not isinstance(value, str):
        return None
    try:
        t = datetime.fromisoformat(value)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=BKK)


def number(value):
    """value as a finite float, or None when it isn't a number (a bool is not one)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def latlon(point, what):
    """(lat, lon) of an object with lat and lon inside the Bangkok area, as floats; 400 otherwise."""
    check(isinstance(point, dict), f"{what} must be an object with lat and lon")
    lat, lon = number(point.get("lat")), number(point.get("lon"))
    check(lat is not None and LAT_RANGE[0] <= lat <= LAT_RANGE[1],
          f"{what}.lat must be a number from {LAT_RANGE[0]} to {LAT_RANGE[1]}")
    check(lon is not None and LON_RANGE[0] <= lon <= LON_RANGE[1],
          f"{what}.lon must be a number from {LON_RANGE[0]} to {LON_RANGE[1]}")
    return lat, lon


def parse_fix(unit_id, fix, what):
    """One GPS fix as (its instant, a row of unit_positions); 400 on bad input."""
    check(isinstance(fix, dict), f"{what} must be an object {{ts, lat, lon, speed_kmh?, heading?, case_id?, source?}}")
    t = parse_time(fix.get("ts"))
    check(t is not None, f"{what}.ts must be an ISO 8601 time")
    lat, lon = latlon(fix, what)
    speed, heading, case_id = fix.get("speed_kmh"), fix.get("heading"), fix.get("case_id")
    check(speed is None or number(speed) is not None, f"{what}.speed_kmh must be a number or null")
    check(heading is None or number(heading) is not None, f"{what}.heading must be a number or null")
    check(case_id is None or (isinstance(case_id, str) and CASE_RE.fullmatch(case_id)),
          f"{what}.case_id must look like EM-104 or be null")
    source = fix.get("source", "app")
    check(source in POSITION_SOURCES, f"{what}.source must be one of " + ", ".join(POSITION_SOURCES) + " (default app)")
    return t, (unit_id, fix["ts"], lat, lon, number(speed), number(heading), case_id, source)


def position_of(ts, lat, lon, speed, heading):
    """The Unit's `position` for a GPS fix."""
    return {"lat": lat, "lon": lon, "speedKmh": speed, "heading": heading, "at": ts}


def newest_fix(unit_id):
    """(instant, position) of the unit's newest stored fix, or None when it has none. Newest means the latest `ts`,
    compared as instants: that is the EMS connector's clock, the one clock the position follows. Read from the table
    once per unit, then kept up to date by post_positions and cleared by prune."""
    if unit_id not in newest:
        fixes = db.execute("SELECT ts, lat, lon, speed_kmh, heading FROM unit_positions WHERE unit_id = ?", (unit_id,))
        newest[unit_id] = max(((parse_time(f[0]) or EARLIEST, position_of(*f)) for f in fixes),
                              key=lambda f: f[0], default=None)
    return newest[unit_id]


def parse_plan_request(body):
    """The EMS connector's plan request cut down to the fields we know (nothing else is stored); 400 on bad input."""
    check(isinstance(body, dict), "body must be a JSON object (the plan request)")
    case_id, unit_id = body.get("case_id"), body.get("unit_id")
    check(isinstance(case_id, str) and CASE_RE.fullmatch(case_id),
          "case_id must look like EM-104 (EM- and 3 to 6 digits)")
    check(isinstance(unit_id, str) and UNIT_RE.fullmatch(unit_id),
          "unit_id must look like ALS-04 (3 capital letters, -, 2 digits)")
    check(body.get("stage") in PLAN_STAGES, "stage must be to_scene or to_hospital")
    check(isinstance(body.get("clear"), bool), "clear must be true or false")
    lat, lon = latlon(body.get("position"), "position")
    destination = body.get("destination")
    dest_lat, dest_lon = latlon(destination, "destination")
    name = destination.get("name")
    check(isinstance(name, str) and name.strip() and len(name) <= MAX_DEST_NAME,
          f"destination.name must be a non-empty name of at most {MAX_DEST_NAME} characters")
    triage = body.get("triage")
    check(triage is None or triage in TRIAGE_CODES, "triage must be one of " + ", ".join(TRIAGE_CODES) + " or null")
    return {"case_id": case_id, "unit_id": unit_id, "stage": body["stage"], "clear": body["clear"],
            "position": {"lat": lat, "lon": lon}, "destination": {"name": name, "lat": dest_lat, "lon": dest_lon},
            "triage": triage}


def is_point(p):
    return isinstance(p, list) and len(p) == 2 and all(number(c) is not None for c in p)


def is_step(s):
    return (isinstance(s, dict) and isinstance(s.get("name"), str) and isinstance(s.get("turn"), str)
            and number(s.get("at_m")) is not None)


def is_action(a):
    return (isinstance(a, dict) and isinstance(a.get("type"), str) and a["type"] != ""
            and isinstance(a.get("junction", ""), str) and number(a.get("at_s", 0)) is not None)


def parse_explored(body, plan_id):
    """The planner's explored wave {plan_id?, version, from?, t_max_s, edges: [{line, t_s}]}, cut down to those keys
    with `plan_id` filled in; 400 on bad input (at most MAX_EXPLORED_EDGES edges, every line 2 or more points)."""
    check(isinstance(body, dict), "body must be a JSON object (the explored wave)")
    check("plan_id" not in body or body["plan_id"] == plan_id,
          f"plan_id in the body ({str(body.get('plan_id'))[:40]}) does not match the id in the path ({plan_id})")
    version = body.get("version")
    check(type(version) is int and 0 <= version <= MAX_VERSION, f"version must be an integer from 0 to {MAX_VERSION}")
    origin = body.get("from")
    check(origin is None or (isinstance(origin, str) and len(origin) <= 64), "from must be a short string or null")
    t_max = number(body.get("t_max_s"))
    check(t_max is not None and t_max >= 0, "t_max_s must be a number of seconds, 0 or more")
    edges = body.get("edges")
    check(isinstance(edges, list) and len(edges) <= MAX_EXPLORED_EDGES,
          f"edges must be a list of at most {MAX_EXPLORED_EDGES} {{line, t_s}}")
    for i, edge in enumerate(edges):
        check(isinstance(edge, dict), f"edges[{i}] must be an object {{line, t_s}}")
        line, t = edge.get("line"), number(edge.get("t_s"))
        check(isinstance(line, list) and len(line) >= 2 and all(is_point(p) for p in line),
              f"edges[{i}].line must be a list of 2 or more [lat, lon] pairs")
        check(t is not None and t >= 0, f"edges[{i}].t_s must be a number of seconds, 0 or more")
    doc = {"plan_id": plan_id, "version": version}
    if origin is not None:
        doc["from"] = origin
    doc.update(t_max_s=body["t_max_s"], edges=[{"line": e["line"], "t_s": e["t_s"]} for e in edges])
    return doc


def parse_plan(body):
    """The planner's plan, kept as sent; 400 on bad input. `route` and `actions` may be left out or null."""
    check(isinstance(body, dict), "body must be a JSON object (the plan)")
    check(body.get("state") in PLAN_STATES[1:], "state must be one of " + ", ".join(PLAN_STATES[1:]))
    version = body.get("version")
    check(type(version) is int and 0 <= version <= MAX_VERSION, f"version must be an integer from 0 to {MAX_VERSION}")
    route, actions = body.get("route"), body.get("actions")
    if route is not None:
        check(isinstance(route, dict), "route must be an object or null")
        check(isinstance(route.get("polyline"), list) and all(is_point(p) for p in route["polyline"]),
              "route.polyline must be a list of [lat, lon] pairs")
        steps = route.get("steps")
        check(steps is None or (isinstance(steps, list) and all(is_step(x) for x in steps)),
              "route.steps must be a list of {name, turn, at_m}")
        for key in ("distance_m", "eta_s", "baseline_eta_s"):
            check(route.get(key) is None or number(route[key]) is not None, f"route.{key} must be a number or null")
    check(actions is None or (isinstance(actions, list) and all(is_action(x) for x in actions)),
          "actions must be a list of {type, junction, at_s}")
    return body


# --- routes (hub.py includes the router behind its ingest-socket guard) -------------------------------------------

router = APIRouter()


@router.put("/api/cases/{case_id}")
async def put_case(case_id: str, request: Request):
    body = await read_json(request)
    check_case_id(case_id)
    case = object_with_id(body, "Case", case_id)
    check(case.get("status") in CASE_STATUSES, "status must be one of " + ", ".join(CASE_STATUSES))
    version = case.get("version")
    check(type(version) is int and 0 <= version <= MAX_VERSION, f"version must be an integer from 0 to {MAX_VERSION}")
    doc = dumps(case)
    with db:
        applied = db.execute(UPSERT_CASE, (case_id, version, case["status"], stamp(now()), doc)).rowcount == 1
        stored = db.execute("SELECT version FROM cases WHERE id = ?", (case_id,)).fetchone()[0]
    return {"ok": True, "stored_version": stored, "applied": applied}


@router.post("/api/cases/{case_id}/events")
async def post_events(case_id: str, request: Request):
    events = await read_json(request)
    check_case_id(case_id)
    check(isinstance(events, list), "body must be a list of CaseEvents")
    new = []
    for i, event in enumerate(events):
        check(isinstance(event, dict), f"events[{i}] must be an object (a CaseEvent)")
        check(isinstance(event.get("id"), str) and ID_RE.fullmatch(event["id"]),
              f"events[{i}].id must be 1 to 64 letters, digits, _ or -")
        check(event.get("caseId") == case_id, f"events[{i}].caseId must be {case_id}, the case's id")
        check(isinstance(event.get("at"), str) and event["at"], f"events[{i}].at must be an ISO 8601 time")
        check(isinstance(event.get("type"), str) and event["type"], f"events[{i}].type must be a non-empty string")
        new.append((event["id"], case_id, event["at"], event["type"], dumps(event)))
    with db:  # all or nothing; an id that is already stored is skipped, never overwritten
        inserted = db.executemany("INSERT OR IGNORE INTO case_events (id, case_id, at, type, doc) "
                                  "VALUES (?, ?, ?, ?, ?)", new).rowcount
    return {"ok": True, "inserted": inserted}


@router.put("/api/units/{unit_id}")
async def put_unit(unit_id: str, request: Request):
    body = await read_json(request)
    check_unit_id(unit_id)
    unit = object_with_id(body, "Unit", unit_id)
    check(unit.get("status") in UNIT_STATUSES, "status must be one of " + ", ".join(UNIT_STATUSES))
    case_id = unit.get("caseId")
    fix = newest_fix(unit_id)
    if fix:  # the newest fix is the unit's position, whatever the app's copy (browser clock) says
        unit = {**unit, "position": fix[1]}
    doc = dumps(unit)
    with db:
        db.execute("INSERT OR REPLACE INTO units (id, status, case_id, updated_at, doc) VALUES (?, ?, ?, ?, ?)",
                   (unit_id, unit["status"], case_id if isinstance(case_id, str) else None, stamp(now()), doc))
    return {"ok": True}


@router.post("/api/units/{unit_id}/positions")
async def post_positions(unit_id: str, request: Request):
    body = await read_json(request)
    check_unit_id(unit_id)
    many = isinstance(body, list)
    fixes = [parse_fix(unit_id, fix, f"positions[{i}]" if many else "position")
             for i, fix in enumerate(body if many else [body])]
    top = max(fixes, key=lambda fix: fix[0], default=None)  # the newest of this batch: (instant, row)
    latest = None
    with db:
        prior = newest_fix(unit_id)  # the newest fix stored before this batch
        db.executemany("INSERT INTO unit_positions (unit_id, ts, lat, lon, speed_kmh, heading, case_id, source) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [row for _, row in fixes])
        if top and (prior is None or top[0] > prior[0]):  # newer than every stored fix: it is the unit's position now
            instant, (_, ts, lat, lon, speed, heading, _, _) = top
            latest = (instant, position_of(ts, lat, lon, speed, heading))
            unit = db.execute("SELECT doc FROM units WHERE id = ?", (unit_id,)).fetchone()
            if unit:  # a fix for a unit nobody has upserted is kept, but makes no unit
                doc = json.loads(unit[0])
                doc["position"] = latest[1]
                db.execute("UPDATE units SET doc = ?, updated_at = ? WHERE id = ?", (dumps(doc), stamp(now()), unit_id))
    if latest:
        newest[unit_id] = latest
    return {"ok": True, "inserted": len(fixes)}


@router.get("/api/units/{unit_id}/position")
async def get_position(unit_id: str, request: Request):
    """The newest fix of one source (`?source=app|sumo`, required) of a unit, by `ts` as an instant (Q22)."""
    check_unit_id(unit_id)
    source = request.query_params.get("source")
    check(source in POSITION_SOURCES, "source must be one of " + ", ".join(POSITION_SOURCES))
    fixes = db.execute("SELECT ts, lat, lon, speed_kmh, heading FROM unit_positions WHERE unit_id = ? AND source = ?",
                       (unit_id, source))
    best = max(((parse_time(f[0]) or EARLIEST, f) for f in fixes), key=lambda f: f[0], default=None)
    if best is None:
        raise HTTPException(404, f"no {source} position for {unit_id}")
    instant, (ts, lat, lon, speed, heading) = best
    age = round(max(0.0, (now() - instant).total_seconds()), 1)  # a fix stamped ahead of the hub's clock is age 0
    return {"ts": ts, "lat": lat, "lon": lon, "speed_kmh": speed, "heading": heading, "age_s": age}


@router.get("/api/cases")
async def list_cases(request: Request):
    where, args = "", ()
    if request.query_params.get("open") in ("1", "true"):
        where, args = f" WHERE status IN ({marks(OPEN_STATUSES)})", OPEN_STATUSES
    cases = db.execute("SELECT doc FROM cases" + where + " ORDER BY updated_at DESC, id DESC", args)
    return [json.loads(doc) for (doc,) in cases]


# Q24: anonymous incident records for the admin heat-map (same numbers as the app's incidentOf); no patient fields.
@router.get("/api/incidents")
async def list_incidents(request: Request):
    since = request.query_params.get("since")
    since_t = None
    if since is not None:
        since_t = parse_time(since)
        check(since_t is not None, "since must be an ISO 8601 time")
    cases = {}  # id -> (call time, doc)
    for case_id, doc in db.execute(f"SELECT id, doc FROM cases WHERE status IN ({marks(INCIDENT_OUTCOMES)})",
                                   tuple(INCIDENT_OUTCOMES)):
        doc = json.loads(doc)
        call = parse_time(doc.get("receivedAt"))
        location = doc.get("location")
        if call is None or (since_t is not None and call < since_t) or not isinstance(location, dict):
            continue
        if number(location.get("lat")) is None or number(location.get("lon")) is None:
            continue
        cases[case_id] = (call, doc)
    first = {}  # (case id, type) -> time of the earliest such event at or after the case's call
    events = db.execute(f"SELECT case_id, at, type FROM case_events WHERE type IN ({marks(INCIDENT_EVENTS)})",
                        INCIDENT_EVENTS)
    for case_id, at, kind in events:  # by parsed time, not `at` text: the app writes Z times, the hub +07:00
        t = parse_time(at)
        if case_id in cases and t is not None and t >= cases[case_id][0]:  # an older run of a reused id doesn't count
            first[case_id, kind] = min(t, first.get((case_id, kind), t))

    def r3(x):
        return math.floor(x * 1000 + 0.5) / 1000  # JS Math.round, not Python's banker's round

    def secs(a, b):
        return math.floor((b - a).total_seconds() + 0.5) if a is not None and b is not None and b >= a else None

    out = []
    for case_id, (call, doc) in cases.items():
        dispatched, scene, hospital = (first.get((case_id, k)) for k in INCIDENT_EVENTS)
        chips = doc.get("chips")
        out.append((call, {
            "id": f"{case_id}-{int(round(call.timestamp() * 1000))}", "source": "live", "at": doc["receivedAt"],
            "lat": r3(number(doc["location"]["lat"])), "lon": r3(number(doc["location"]["lon"])), "district": None,
            "triage": doc.get("triage"), "kind": doc.get("caseType"),
            "what": chips[0] if isinstance(chips, list) and chips else None,
            "dispatchS": secs(call, dispatched), "travelS": secs(dispatched, scene), "responseS": secs(call, scene),
            "transportS": secs(scene, hospital), "outcome": INCIDENT_OUTCOMES[doc["status"]]}))
    out.sort(key=lambda r: (r[0], r[1]["id"]))
    return [record for _, record in out[-MAX_INCIDENTS:]]


@router.get("/api/cases/{case_id}")
async def get_case(case_id: str, request: Request):
    check_case_id(case_id)
    row = db.execute("SELECT doc FROM cases WHERE id = ?", (case_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"no case {case_id}")
    out = {"case": json.loads(row[0])}
    if request.query_params.get("events") in ("1", "true"):
        events = db.execute("SELECT doc FROM case_events WHERE case_id = ? ORDER BY at, rowid", (case_id,))
        out["events"] = [json.loads(doc) for (doc,) in events]
    return out


@router.get("/api/units")
async def list_units():
    return [json.loads(doc) for (doc,) in db.execute("SELECT doc FROM units ORDER BY id")]


# Route plans. One row per case and leg (stage). `created_at` is when the row was first made, `updated_at` when its
# state or plan last changed: at creation, when a clear upgrade makes the row pending again, and when the planner's
# answer is applied. So the queue order is "became pending" and a plain repeat of a request doesn't re-queue it.
# A POST writes its row with REPLACE, which inserts a fresh row, and a fresh row always gets the highest rowid. So the
# newest POST of a case is its highest rowid, even when two POSTs share a millisecond: that is the leg it is on.

@router.post("/api/plans")
async def post_plan(request: Request):
    req = parse_plan_request(await read_json(request))
    t = stamp(now())
    with db:
        old = db.execute("SELECT id, clear, state, created_at, updated_at, plan, request FROM plans "
                         "WHERE case_id = ? AND stage = ?", (req["case_id"], req["stage"])).fetchone()
        if old is None:
            plan_id, state, created_at, updated_at, plan = "pl-" + secrets.token_hex(4), "pending", t, t, None
        else:
            plan_id, was_clear, state, created_at, updated_at, plan, request_json = old
            stored = json.loads(request_json)
            asks_again = (
                (req["clear"] and not was_clear)  # a clear upgrade
                or state in ("done", "no_route")  # the leg is asked for again after a run (Q16)
                or stored["unit_id"] != req["unit_id"]  # another unit
                or stored["destination"] != req["destination"])  # another place
            if asks_again and state != "pending":  # the old plan stays
                state, updated_at = "pending", t
            req["clear"] = bool(was_clear) or req["clear"]  # clear only goes from false to true
        db.execute("INSERT OR REPLACE INTO plans (id, case_id, unit_id, stage, clear, state, created_at, updated_at, "
                   "request, plan) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (plan_id, req["case_id"], req["unit_id"], req["stage"], int(req["clear"]), state, created_at,
                    updated_at, dumps(req), plan))
    return {"ok": True, "id": plan_id, "state": state}


@router.get("/api/plans")
async def list_plans(request: Request):
    state = request.query_params.get("state")
    check(state is None or state in PLAN_STATES, "state must be one of " + ", ".join(PLAN_STATES))
    where, args = ("", ()) if state is None else (" WHERE state = ?", (state,))
    plans = db.execute("SELECT id, request FROM plans" + where + " ORDER BY updated_at, rowid", args)
    return [{"id": plan_id, **json.loads(req)} for plan_id, req in plans]


@router.put("/api/plans/{plan_id}")
async def put_plan(plan_id: str, request: Request):
    body = await read_json(request)
    check(ID_RE.fullmatch(plan_id), "plan id must be 1 to 64 letters, digits, _ or -")
    plan = parse_plan(body)
    with db:
        row = db.execute("SELECT plan FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            raise HTTPException(404, f"no plan {plan_id}")
        applied = row[0] is None or plan["version"] > json.loads(row[0])["version"]
        if applied:
            db.execute("UPDATE plans SET plan = ?, state = ?, updated_at = ? WHERE id = ?",
                       (dumps(plan), plan["state"], stamp(now()), plan_id))
    return {"ok": True, "applied": applied}


@router.put("/api/plans/{plan_id}/explored")
async def put_explored(plan_id: str, request: Request):
    """The planner's wave for a plan (Q22), stored only if its `version` beats the stored one; 512 KB at most."""
    body = await read_json(request, MAX_EXPLORED_BODY)
    check(ID_RE.fullmatch(plan_id), "plan id must be 1 to 64 letters, digits, _ or -")
    explored = parse_explored(body, plan_id)
    doc = dumps(explored)
    with db:
        if db.execute("SELECT 1 FROM plans WHERE id = ?", (plan_id,)).fetchone() is None:
            raise HTTPException(404, f"no plan {plan_id}")
        applied = db.execute(
            "INSERT INTO plan_explored (plan_id, version, doc, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(plan_id) DO UPDATE SET version = excluded.version, doc = excluded.doc, "
            "updated_at = excluded.updated_at WHERE excluded.version > plan_explored.version",
            (plan_id, explored["version"], doc, stamp(now()))).rowcount == 1
    return {"ok": True, "applied": applied}


@router.get("/api/plans/by-case/{case_id}/explored")
async def explored_by_case(case_id: str):
    check_case_id(case_id)
    row = db.execute("SELECT e.doc FROM plans p LEFT JOIN plan_explored e ON e.plan_id = p.id WHERE p.case_id = ? "
                     "ORDER BY p.rowid DESC LIMIT 1", (case_id,)).fetchone()  # the leg POSTed last, as by-case
    if row is None or row[0] is None:
        raise HTTPException(404, f"no explored wave for case {case_id}")
    return json.loads(row[0])


@router.get("/api/plans/by-case/{case_id}")
async def plan_by_case(case_id: str):
    check_case_id(case_id)
    row = db.execute("SELECT id, stage, clear, state, plan, updated_at FROM plans WHERE case_id = ? "
                     "ORDER BY rowid DESC LIMIT 1", (case_id,)).fetchone()  # the leg POSTed last
    if row is None:
        raise HTTPException(404, f"no plan for case {case_id}")
    plan_id, stage, clear, state, plan, updated_at = row
    return {"id": plan_id, "stage": stage, "clear": clear, "state": state,
            "plan": json.loads(plan) if plan else None, "updated_at": updated_at}


# --- the guard in front of the router, access log and retention ------------------------------------------------------

def reply(exc):
    """The response FastAPI gives an HTTPException, byte for byte."""
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)


class PrivateRoutes:
    """ASGI middleware for every private path (GUARDED). It acts before routing, so a wrong method or a trailing
    slash can't show that a route exists (Starlette would answer 405 or 307), and it runs `guard` (hub.py's
    require_ingest, which the router's routes also keep as a dependency, a second line):
    - a request that did not come in on the ingest port gets 404 whatever its method or path form, identical to the
      404 for an unknown path. It is not logged: anyone on the internet can reach that socket, so it must not be able
      to grow the database.
    - on the ingest port, a request without the Bearer token gets 401 here, so it never sees a 405 or a 307.
    - every call on the ingest port to a LOGGED path gets one access_log row with its final status (400, 401, 404, 405,
      413, 500 too); a call to /api/trafficmap gets none."""

    def __init__(self, app, guard):
        self.app = app
        self.guard = guard

    def refusal(self, scope):
        """The HTTPException (404 or 401) the guard refuses the request with, or None."""
        try:
            self.guard(Request(scope))
        except HTTPException as e:
            return e

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not GUARDED.fullmatch(scope["path"]):
            return await self.app(scope, receive, send)
        refused = self.refusal(scope)
        if refused and refused.status_code == 404:  # not the ingest socket: the guard answers 404 only for that
            return await reply(refused)(scope, receive, send)
        status = 500  # stays 500 if the app raises before it answers

        async def note_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            if refused:
                await reply(refused)(scope, receive, note_status)
            else:
                await self.app(scope, receive, note_status)
        finally:
            if LOGGED.fullmatch(scope["path"]):
                caller = dict(scope["headers"]).get(b"x-retina-caller", b"").decode("latin-1")
                with db:
                    db.execute("INSERT INTO access_log (ts, method, path, status, caller) VALUES (?, ?, ?, ?, ?)",
                               (stamp(now()), scope["method"], scope["path"], status,
                                caller if caller in CALLERS else None))


def prune(days):
    """Deletes cases closed or left as drafts more than `days` days ago (by their last write; with their events and
    route plans), route plans older than that whose case is not in the record, and unit positions older than that.
    Open cases (and their plans) are never deleted. access_log rows older than ACCESS_LOG_DAYS go, whatever `days` is."""
    cutoff = stamp(now() - timedelta(days=days))
    closed = f"status IN ({marks(PRUNED_STATUSES)}) AND updated_at < ?"
    try:
        with db:
            events = db.execute(f"DELETE FROM case_events WHERE case_id IN (SELECT id FROM cases WHERE {closed})",
                                (*PRUNED_STATUSES, cutoff)).rowcount
            plans = db.execute(f"DELETE FROM plans WHERE case_id IN (SELECT id FROM cases WHERE {closed})",
                               (*PRUNED_STATUSES, cutoff)).rowcount
            plans += db.execute("DELETE FROM plans WHERE updated_at < ? AND case_id NOT IN (SELECT id FROM cases)",
                                (cutoff,)).rowcount
            db.execute("DELETE FROM plan_explored WHERE plan_id NOT IN (SELECT id FROM plans)")  # goes with its plan
            cases = db.execute(f"DELETE FROM cases WHERE {closed}", (*PRUNED_STATUSES, cutoff)).rowcount
            positions = db.execute("DELETE FROM unit_positions WHERE ts < ?", (cutoff,)).rowcount
            logged = db.execute("DELETE FROM access_log WHERE ts < ?",
                                (stamp(now() - timedelta(days=ACCESS_LOG_DAYS)),)).rowcount
    except sqlite3.Error as e:  # e.g. another process holds the write lock; hub.py's loop must live on
        print(f"store: prune failed ({e}); trying again in the next round", flush=True)
        return
    if positions:
        newest.clear()  # the fix a unit's position came from may be gone
    if events or cases or plans or positions or logged:
        print(f"store: pruned {cases} closed or draft cases, {events} events, {plans} plans and {positions} positions "
              f"older than {days} days, and {logged} access log rows older than {ACCESS_LOG_DAYS} days", flush=True)
