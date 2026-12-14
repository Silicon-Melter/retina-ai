#!/usr/bin/env bash
# Sets up the RETINA hub on Ubuntu. Safe to re-run (keeps an existing .env and its token).
# Run from anywhere as the user that should own the services:  ./scripts/install.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MTX_VERSION=v1.21.2
cd "$ROOT"

echo "== packages"
sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg python3-venv curl

echo "== python venv"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r hub/requirements.txt

echo "== MediaMTX $MTX_VERSION"
case "$(uname -m)" in
  x86_64) ARCH=amd64 ;;
  aarch64|arm64) ARCH=arm64 ;;
  armv7l) ARCH=armv7 ;;
  *) echo "unsupported CPU $(uname -m)"; exit 1 ;;
esac
if [ "$(cat mediamtx/.version 2>/dev/null)" != "$MTX_VERSION" ] || [ ! -x mediamtx/mediamtx ]; then
  tmp="$(mktemp -d)"
  curl -fL --retry 5 -o "$tmp/mediamtx.tar.gz" \
    "https://github.com/bluenviron/mediamtx/releases/download/$MTX_VERSION/mediamtx_${MTX_VERSION}_linux_${ARCH}.tar.gz"
  tar -xzf "$tmp/mediamtx.tar.gz" -C "$tmp"
  install -m 755 "$tmp/mediamtx" mediamtx/mediamtx  # only the binary: the tarball's mediamtx.yml would replace ours
  echo "$MTX_VERSION" > mediamtx/.version
  rm -rf "$tmp"
fi
chmod +x scripts/*.sh

echo "== .env"
if [ ! -f .env ]; then
  cp .env.example .env
  sed -i "s/^RETINA_INGEST_TOKEN=.*/RETINA_INGEST_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(24))')/" .env
  echo "created .env with a new ingest token"
fi
TSIP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
if [ -n "$TSIP" ]; then
  sed -i "s/^RETINA_INGEST_HOST=.*/RETINA_INGEST_HOST=$TSIP/" .env
else
  echo "WARNING: Tailscale isn't up (tailscale ip -4 failed); ingest stays on 0.0.0.0. Run 'sudo tailscale up --hostname=retina-hub' and re-run this script."
fi
chmod 600 .env
mkdir -p data

echo "== systemd services"
for unit in retina-hub retina-mediamtx; do
  sed -e "s|@ROOT@|$ROOT|g" -e "s|@USER@|$USER|g" "systemd/$unit.service" | sudo tee "/etc/systemd/system/$unit.service" > /dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable -q retina-hub retina-mediamtx
sudo systemctl restart retina-hub retina-mediamtx

echo
echo "Done. Check with ./scripts/check.sh"
echo "Detector settings (ingest URL and token):"
echo "  {\"url\": \"http://retina-hub:$(grep '^RETINA_INGEST_PORT=' .env | cut -d= -f2)\", \"token\": \"$(grep '^RETINA_INGEST_TOKEN=' .env | cut -d= -f2)\"}"
echo "Public link: run ./scripts/funnel.sh (the first time it prints a link to enable Funnel in the Tailscale admin console)."
