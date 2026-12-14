#!/usr/bin/env bash
# Nightly: pack every finished camera-day (md5-verified, then the JPEG folder is deleted), re-check yesterday's
# Parquet files read-only, and report frames per hour. One report per night in /srv/retina/reports/<day>.log;
# its first line is the summary (OK or ATTENTION).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/miniforge3/envs/retina-recorder/bin/python
day=$(TZ=Asia/Bangkok date -d yesterday +%F)
mkdir -p /srv/retina/reports
rep=/srv/retina/reports/$day.log
{
  echo "== pack"; $PY recorder/pack_day.py --root /srv/retina/raw --delete || echo "pack_day failed"
  echo "== check $day"; $PY recorder/check_packed.py --root /srv/retina/raw --date "$day" || echo "check_packed failed"
  echo "== frames per hour"; $PY recorder/health.py --root /srv/retina/raw --hours 24
  echo "== disk"; df -h /srv/retina | tail -1
  echo "== recorders"; systemctl --user list-units 'record@*' --no-legend --no-pager
} > "$rep.tmp" 2>&1
# check_packed.py always exits 0, so judge by its lines: BAD file, UNPACKED day, pack skipped or failed
grep -qE '^BAD |^UNPACKED |skipped|failed' "$rep.tmp" && s="ATTENTION: see BAD/UNPACKED/skipped/failed lines" || s="OK"
{ echo "$day $s"; cat "$rep.tmp"; } > "$rep" && rm "$rep.tmp"
echo "$day $s" >> /srv/retina/reports/summary.log
