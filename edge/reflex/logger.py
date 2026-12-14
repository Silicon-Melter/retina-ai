"""DetectionLogger: appends every record to a local JSONL file, one file per day."""

import json
from datetime import datetime
from pathlib import Path


class DetectionLogger:
    def __init__(self, log_dir, source):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.source = source
        self._day = None
        self._f = None

    def write(self, record):
        day = record["timestamp"][:10]
        if day != self._day:
            if self._f:
                self._f.close()
            self._f = open(self.dir / f"{self.source}-{day}.jsonl", "a", buffering=1)
            self._day = day
        self._f.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self):
        if self._f:
            self._f.close()


def now_iso(ts=None):
    """Local time with milliseconds and offset, e.g. 2026-10-18T17:30:05.123+07:00."""
    dt = datetime.fromtimestamp(ts) if ts is not None else datetime.now()
    return dt.astimezone().isoformat(timespec="milliseconds")
