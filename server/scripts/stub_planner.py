#!/usr/bin/env python3
"""Stand-in for planner: answers every pending route request of the hub with a straight line at 30 km/h.

    HUB_INGEST_URL=http://<hub tailnet IP>:8001 RETINA_INGEST_TOKEN=<token> python scripts/stub_planner.py [--once]

Polls GET /api/plans?state=pending every second (or once with --once) and PUTs a plan for each row. The stub never
clears roads: `actions` is always empty, whatever `clear` says. It sends `X-Retina-Caller: planner` and never prints
the token. Needs httpx (hub/requirements-dev.txt).
"""
import argparse
import math
import os
import time

import httpx

SPEED_KMH = 30.0
BASELINE_RATIO = 1.5  # the ETA the planner says it would take without clearing the road


def haversine_m(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371008.8 * math.asin(min(1.0, math.sqrt(h)))


def answer(row, now=time.time):
    """The plan for one pending row (the request plus its id). The version is the millisecond clock, so it beats
    every earlier answer."""
    start, end = row["position"], row["destination"]
    distance = haversine_m((start["lat"], start["lon"]), (end["lat"], end["lon"]))
    eta = round(distance / (SPEED_KMH / 3.6))
    return {
        "state": "planned",
        "version": int(now() * 1000),
        "route": {
            "polyline": [[round(start["lat"], 5), round(start["lon"], 5)], [round(end["lat"], 5), round(end["lon"], 5)]],
            "steps": [{"name": end["name"], "turn": "straight", "at_m": 0}],
            "distance_m": round(distance),
            "eta_s": eta,
            "baseline_eta_s": round(eta * BASELINE_RATIO),
        },
        "actions": [],
    }


def answer_pending(client):
    """One pass: answers every pending row. Returns how many it answered."""
    r = client.get("/api/plans", params={"state": "pending"})
    r.raise_for_status()
    rows = r.json()
    for row in rows:
        plan = answer(row)
        client.put(f"/api/plans/{row['id']}", json=plan).raise_for_status()
        route = plan["route"]
        print(f"stub planner: {row['id']} {row['case_id']} {row['stage']} -> {route['distance_m']} m, "
              f"{route['eta_s']} s", flush=True)
    return len(rows)


def run(client, once=False, interval=1.0, sleep=time.sleep):
    """Answers pending rows until stopped, or once. Any httpx.Client works (the tests pass the TestClient)."""
    while True:
        try:
            answered = answer_pending(client)
        except httpx.HTTPError as e:
            if once:
                raise
            print(f"stub planner: the hub did not answer ({type(e).__name__}); trying again", flush=True)
            answered = 0
        if once:
            return answered
        sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--once", action="store_true", help="answer what is pending now, then stop")
    args = parser.parse_args(argv)
    url, token = os.environ.get("HUB_INGEST_URL"), os.environ.get("RETINA_INGEST_TOKEN")
    if not url or not token:
        raise SystemExit("set HUB_INGEST_URL (http://<hub tailnet IP>:8001) and RETINA_INGEST_TOKEN")
    # trust_env=False: the hub is on the tailnet, never behind an HTTP proxy
    client = httpx.Client(base_url=url, timeout=5.0, trust_env=False,
                          headers={"Authorization": f"Bearer {token}", "X-Retina-Caller": "planner"})
    try:
        run(client, once=args.once)
    except KeyboardInterrupt:
        pass
    finally:
        client.close()


if __name__ == "__main__":
    main()
