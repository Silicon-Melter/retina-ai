#!/usr/bin/env bash
# Measure the delay added at each hop: edge MediaMTX -> hub MediaMTX -> HLS.
# Hold a screen showing hub/static/clock.html (open http://<hub>:8000/static/clock.html on a phone)
# in front of the camera while this runs. Usage: scripts/latency.sh [seconds]   (default 20)
# Frames land in data/latency/<run>/<hop>/<epoch_ms>.jpg. They show people: never commit them (data/ is git-ignored).
# Test hook: LATENCY_TEST_SRC=<video file> replaces all three inputs with that file (looped, real-time)
# and skips .env, so the frame naming can be checked with no live source.
set -u
cd "$(dirname "$0")/.."
secs="${1:-20}"
if [ -z "${LATENCY_TEST_SRC:-}" ]; then set -a; . ./.env; set +a; fi
run="data/latency/$(date +%Y%m%d-%H%M%S)"
RTSP="-fflags nobuffer -flags low_delay -rtsp_transport tcp"  # keep ffmpeg's own buffering out of the number
declare -A URL=(
  [edge]="${EDGE_RTSP:-}"
  [hub]="rtsp://127.0.0.1:8554/live"
  [hls]="http://127.0.0.1:8888/live/index.m3u8"
)
declare -A OPTS=([edge]="$RTSP" [hub]="$RTSP" [hls]="-live_start_index -1")  # -1: start at the newest segment
if [ -n "${LATENCY_TEST_SRC:-}" ]; then
  for h in edge hub hls; do URL[$h]="$LATENCY_TEST_SRC"; OPTS[$h]="-re -stream_loop -1"; done
fi

# Name each JPEG by the wall clock (ms) at which it arrives. ffmpeg's own timestamps are stream time, not wall time,
# so we split the mjpeg pipe on the FFD8/FFD9 markers ourselves. Stdlib only.
saver() {
python3 -c '
import sys, time, os
out = sys.argv[1]; buf = b""
while True:
    chunk = os.read(0, 65536)
    if not chunk: break
    buf += chunk
    while True:
        a = buf.find(b"\xff\xd8"); b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
        if b < 0: break
        ms = time.time_ns() // 1_000_000
        open(f"{out}/{ms}.jpg", "wb").write(buf[a:b + 2])
        buf = buf[b + 2:]
' "$1"
}

# One frame per second; INT lets ffmpeg flush and exit cleanly when the time is up.
capture() { # hop
  local h="$1"; mkdir -p "$run/$h"
  # shellcheck disable=SC2086
  timeout -s INT "$secs" ffmpeg -nostdin -loglevel error ${OPTS[$h]} -i "${URL[$h]}" \
    -vf fps=1 -c:v mjpeg -q:v 3 -flush_packets 1 -f image2pipe - 2> "$run/$h.log" | saver "$run/$h"
}

echo "== capture ($secs s per hop, in parallel) -> $run"
for h in edge hub hls; do capture "$h" & done
wait
for h in edge hub hls; do printf '  %-5s %s frames\n' "$h" "$(ls "$run/$h" 2> /dev/null | wc -l)"; done

echo "== delay (file wall clock minus the clock read in the frame)"
if command -v tesseract > /dev/null; then
  for h in edge hub hls; do
    python3 - "$run/$h" "$h" << 'PY'
import sys, re, glob, os, subprocess, statistics, datetime
d, hop = sys.argv[1:3]; delays = []; unread = 0
for f in sorted(glob.glob(d + "/*.jpg")):
    ms = int(os.path.basename(f)[:-4])
    txt = subprocess.run(["tesseract", f, "stdout", "--psm", "6"], capture_output=True, text=True).stdout
    m = re.search(r"(\d\d):(\d\d):(\d\d)\.(\d{3})", txt)
    if not m: unread += 1; continue
    h, mi, s, mm = map(int, m.groups())
    t = datetime.datetime.fromtimestamp(ms / 1000)  # local time, like the clock page
    file_tod = ((t.hour * 60 + t.minute) * 60 + t.second) * 1000 + t.microsecond // 1000
    delay = (file_tod - (((h * 60 + mi) * 60 + s) * 1000 + mm)) % 86_400_000
    delays.append((delay - 86_400_000 if delay > 43_200_000 else delay) / 1000)  # midnight wrap
if delays: print(f"  {hop:5} n={len(delays)} median={statistics.median(delays):.2f}s max={max(delays):.2f}s unread={unread}")
else: print(f"  {hop:5} n=0 unread={unread}")
PY
  done
else
  echo "  tesseract not installed: building contact sheets to read by eye"
  for h in edge hub hls; do
    n="$(ls "$run/$h" 2> /dev/null | wc -l)"; [ "$n" -gt 0 ] || continue
    mkdir -p "$run/$h.lab"
    for f in "$run/$h"/*.jpg; do  # label each tile with the moment the file was written
      ms="$(basename "$f" .jpg)"
      lab="$(date -d "@${ms:0:-3}" +%H\\:%M\\:%S).${ms: -3}"
      ffmpeg -nostdin -loglevel error -y -i "$f" -vf "scale=480:-2,drawtext=text='$lab':x=8:y=8:fontsize=28:fontcolor=yellow:box=1:boxcolor=black@0.7" \
        "$run/$h.lab/$ms.jpg"
    done
    ffmpeg -nostdin -loglevel error -y -pattern_type glob -i "$run/$h.lab/*.jpg" -vf "tile=4x$(((n + 3) / 4))" -frames:v 1 "$run/${h}_sheet.jpg"
    rm -r "$run/$h.lab"
    echo "  $run/${h}_sheet.jpg  (tile label = file time; delay = label minus the clock inside the tile)"
  done
fi

echo "== stream (5 s ffprobe per hop)"
for h in edge hub hls; do
  o=""; [ "$h" != hls ] && o="-rtsp_transport tcp"
  # compact output gives key=value, so stream and packet lines can't be confused (packet flags: K = keyframe)
  # shellcheck disable=SC2086
  timeout 25 ffprobe -v error $o -select_streams v:0 -read_intervals %+5 \
    -show_entries stream=codec_name,width,height,r_frame_rate:packet=pts_time,size,flags -of compact=p=0 "${URL[$h]}" 2> /dev/null \
    | python3 -c '
import sys
hop = sys.argv[1]; info = {}; pk = []
for line in sys.stdin:
    kv = dict(x.split("=", 1) for x in line.strip().split("|") if "=" in x)
    if "pts_time" in kv and kv["pts_time"] != "N/A": pk.append((float(kv["pts_time"]), int(kv["size"]), "K" in kv["flags"]))
    elif "codec_name" in kv: info = kv
if not pk or not info: print(f"  {hop:5} no data"); sys.exit()
pk.sort(); keys = [t for t, _, k in pk if k]
span = pk[-1][0] - pk[0][0]
gop = f"{(keys[-1] - keys[0]) / (len(keys) - 1):.2f}s" if len(keys) > 1 else "n/a (<2 keyframes)"
kbps = f"{sum(s for _, s, _ in pk) * 8 / span / 1000:.0f} kbit/s" if span > 0 else "n/a"
c, w, h, r = (info[k] for k in ("codec_name", "width", "height", "r_frame_rate"))
print(f"  {hop:5} {c} {w}x{h} {r} fps, keyframe every {gop}, {kbps}")
' "$h"
done

echo "== MediaMTX drop/reconnect events, last hour"
docker compose logs --since 1h mediamtx > "$run/mediamtx.log" 2>&1
for p in "timed out" "End of file" "Connection refused" "stream is available"; do
  printf '  %-20s %s\n' "$p" "$(grep -c "$p" "$run/mediamtx.log")"
done
