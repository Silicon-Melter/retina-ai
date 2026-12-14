#!/usr/bin/env bash
# Health check of every hop: services, edge reachability, video, ingest, public URL.
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
ok() { printf '  [ok]   %s\n' "$1"; }
bad() { printf '  [FAIL] %s\n' "$1"; }

echo "== services"
if [ -n "$(docker compose ps -a --services 2> /dev/null)" ]; then
  docker compose ps -a --format '{{.Service}} {{.State}}' > /tmp/retina_ps
  for s in mediamtx hub perception; do
    [ "$s" = perception ] && ! grep -q "^$s " /tmp/retina_ps && continue
    grep -q "^$s running" /tmp/retina_ps && ok "$s running" || bad "$s not running (docker compose logs $s --tail 50)"
  done
else
  for s in retina-hub retina-mediamtx; do
    systemctl is-active -q "$s" && ok "$s running" || bad "$s not running (journalctl -u $s -n 50)"
  done
fi

echo "== tailnet"
EDGE_HOST="$(printf '%s' "$EDGE_RTSP" | sed -E 's#^[a-z]+://([^@/]*@)?([^:/]+).*#\2#')"
if tailscale status > /dev/null 2>&1; then
  ok "tailscale up, this node: $(tailscale ip -4 | head -n1)"
  if tailscale ping -c 1 --timeout 5s "$EDGE_HOST" > /tmp/retina_ping 2>&1; then
    ok "edge $EDGE_HOST reachable: $(tail -n1 /tmp/retina_ping)"
  else
    bad "edge $EDGE_HOST not reachable over the tailnet (is it on and logged in to Tailscale?)"
  fi
else
  bad "tailscale is not up"
fi

echo "== video"
if timeout 15 ffprobe -v error -rtsp_transport tcp -show_entries stream=codec_name -of csv=p=0 \
     "$EDGE_RTSP" > /tmp/retina_src 2>&1; then
  ok "edge relay $EDGE_RTSP: $(tr '\n' ' ' < /tmp/retina_src)"
else
  bad "can't read $EDGE_RTSP (MediaMTX running on the edge? is the camera feeding it?)"
fi
if timeout 15 ffprobe -v error -rtsp_transport tcp -show_entries stream=codec_name -of csv=p=0 \
     rtsp://127.0.0.1:8554/live > /tmp/retina_live 2>&1; then
  ok "hub /live (RTSP): $(tr '\n' ' ' < /tmp/retina_live)"
else
  bad "hub /live not readable (docker compose logs mediamtx --tail 50)"
fi
# `available` stays true while the placeholder plays; `online` is true only when the real source is connected.
if curl -sf -m 5 http://127.0.0.1:9997/v3/paths/get/live > /tmp/retina_path 2> /dev/null; then
  online="$(python3 -c "import json; print(json.load(open('/tmp/retina_path')).get('online'))")"
  [ "$online" = True ] && ok "live source online (the edge)" \
    || bad "live source OFFLINE: serving the placeholder (docker compose logs mediamtx --tail 50)"
else
  bad "MediaMTX API http://127.0.0.1:9997 not answering (docker compose logs mediamtx --tail 50)"
fi
code="$(curl -s -m 5 -o /dev/null -w '%{http_code}' -X OPTIONS http://127.0.0.1:8889/live/whep)"
[ "$code" = 204 ] && ok "WebRTC WHEP endpoint :8889/live/whep (OPTIONS $code)" \
  || bad "WebRTC WHEP endpoint returned $code (expected 204; docker compose logs mediamtx --tail 50)"
if timeout 20 ffprobe -v error -show_entries stream=codec_name -of csv=p=0 \
     http://127.0.0.1:8888/live/index.m3u8 > /tmp/retina_hls 2>&1; then
  ok "HLS /live (video only; HLS can't carry PCMA): $(tr '\n' ' ' < /tmp/retina_hls)"
else
  bad "HLS /live not playing (docker compose logs mediamtx --tail 50, or journalctl -u retina-mediamtx -n 50)"
fi

echo "== hub API"
code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$RETINA_PUBLIC_PORT/api/latest")"
[ "$code" = 200 ] && ok "public API (port $RETINA_PUBLIC_PORT)" || bad "public API returned $code"
code="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '[]' \
  "http://127.0.0.1:$RETINA_PUBLIC_PORT/api/ingest")"
[ "$code" = 404 ] && ok "ingest refused on the public port" || bad "ingest on the public port returned $code (expected 404)"
code="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '[]' \
  -H "Authorization: Bearer $RETINA_INGEST_TOKEN" "http://$RETINA_INGEST_HOST:$RETINA_INGEST_PORT/api/ingest")"
[ "$code" = 200 ] && ok "ingest with token (port $RETINA_INGEST_PORT)" || bad "ingest with token returned $code"
curl -s "http://127.0.0.1:$RETINA_PUBLIC_PORT/api/latest" | python3 -c "
import json, sys
d = json.load(sys.stdin)
print('  sources:', ', '.join(f'{s} ({v[\"age_s\"]} s ago)' for s, v in d.items()) or 'none yet')" \
  2>/dev/null || true

echo "== funnel"
tailscale funnel status 2>/dev/null | sed 's/^/  /' || bad "funnel not configured (./scripts/funnel.sh)"
