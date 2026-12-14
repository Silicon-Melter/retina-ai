#!/usr/bin/env bash
# Publishes the hub to the internet with Tailscale Funnel (persistent across reboots):
#   https://<hub>.<tailnet>.ts.net/       -> 127.0.0.1:8000  dashboard + read-only API + WebSocket
#   https://<hub>.<tailnet>.ts.net:8443/  -> 127.0.0.1:8888  HLS video (/live/index.m3u8)
# The ingest port (8001) is deliberately NOT funneled. Funnel only allows ports 443, 8443 and 10000.
set -euo pipefail
cd "$(dirname "$0")/.."
PUBLIC_PORT="$(grep '^RETINA_PUBLIC_PORT=' .env | cut -d= -f2)"
sudo tailscale funnel --bg "${PUBLIC_PORT:-8000}"
sudo tailscale funnel --bg --https=8443 8888
tailscale funnel status
