"""CloudPublisher: POSTs records to the hub's /api/ingest.

Every record is written to a spool directory before it is sent and deleted only after the hub answers 2xx, so a
4G drop or a hub restart never loses a record. ambulance_detected records are fsync'ed and always sent first.
Snapshots are capped (oldest dropped) so a long outage doesn't flood the hub when the link returns.
"""

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import requests

log = logging.getLogger("publisher")

URGENT = "0"  # ambulance_detected
ROUTINE = "1"  # snapshot


class CloudPublisher:
    def __init__(self, hub_url, token, spool_dir, batch_max=50, max_snapshots=900, timeout=3.0):
        self.url = hub_url.rstrip("/") + "/api/ingest"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.spool = Path(spool_dir)
        self.rejected = self.spool / "rejected"
        self.rejected.mkdir(parents=True, exist_ok=True)
        self.batch_max = batch_max
        self.max_snapshots = max_snapshots
        self.timeout = timeout
        self.session = requests.Session()
        self.sent = 0
        self.last_ok = None  # wall time of the last 2xx
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="publisher", daemon=True)
        self._thread.start()

    # -- producer side ------------------------------------------------------------------------------------------

    def publish(self, record):
        urgent = record.get("event") == "ambulance_detected"
        name = f"{URGENT if urgent else ROUTINE}-{time.time_ns():020d}-{uuid.uuid4().hex[:6]}.json"
        tmp = self.spool / (name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(record, f, separators=(",", ":"))
            if urgent:
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, self.spool / name)
        if urgent:
            dir_fd = os.open(self.spool, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        self._wake.set()

    def pending(self):
        return sum(1 for _ in self.spool.glob("*.json"))

    def close(self, flush_timeout=3.0):
        deadline = time.time() + flush_timeout
        while self.pending() and time.time() < deadline:
            time.sleep(0.1)
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2)

    # -- sender thread ------------------------------------------------------------------------------------------

    def _run(self):
        backoff = 0.5
        link_up = True
        batch_max = self.batch_max
        while not self._stop.is_set():
            self._wake.clear()
            files = sorted(self.spool.glob("*.json"))  # urgent first, then oldest first
            if not files:
                self._wake.wait(1.0)
                continue
            files = self._prune(files)

            batch, records = [], []
            for p in files[:batch_max]:
                try:
                    records.append(json.loads(p.read_text()))
                    batch.append(p)
                except (OSError, ValueError) as e:
                    log.error("unreadable spool file %s (%s), moving to rejected/", p.name, e)
                    self._reject(p)
            if not batch:
                continue

            try:
                r = self.session.post(self.url, json=records if len(records) > 1 else records[0],
                                      headers=self.headers, timeout=self.timeout)
            except requests.RequestException as e:
                if link_up:
                    log.warning("hub unreachable (%s); spooling records", type(e).__name__)
                    link_up = False
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 5.0)
                continue

            if r.ok:
                for p in batch:
                    p.unlink(missing_ok=True)
                self.sent += len(batch)
                self.last_ok = time.time()
                if not link_up:
                    log.info("hub reachable again; %d records still queued", len(files) - len(batch))
                    link_up = True
                backoff = 0.5
                batch_max = self.batch_max
            elif r.status_code in (400, 413, 422):
                if len(batch) > 1:
                    batch_max = 1  # find the bad record by sending one at a time
                else:
                    log.error("hub rejected %s: HTTP %d %s", batch[0].name, r.status_code, r.text[:200])
                    self._reject(batch[0])
            else:
                # 401/403 (token) or 5xx (hub trouble): keep the records and retry.
                log.warning("hub answered HTTP %d: %s", r.status_code, r.text[:200])
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 5.0)

    def _prune(self, files):
        snapshots = [p for p in files if p.name.startswith(ROUTINE)]
        excess = len(snapshots) - self.max_snapshots
        if excess <= 0:
            return files
        for p in snapshots[:excess]:
            p.unlink(missing_ok=True)
        log.warning("snapshot backlog over %d, dropped %d oldest", self.max_snapshots, excess)
        dropped = set(snapshots[:excess])
        return [p for p in files if p not in dropped]

    def _reject(self, p):
        try:
            os.replace(p, self.rejected / p.name)
        except OSError:
            p.unlink(missing_ok=True)
