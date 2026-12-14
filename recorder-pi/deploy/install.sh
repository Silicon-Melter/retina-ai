#!/usr/bin/env bash
# Start (and enable across reboots) the recorder for one or more cameras: deploy/install.sh lobby gate
# Each camera needs ~/.config/retina-recorder/<name>.env containing SNAPSHOT_URL=<snapshot URL>.
# Stop one: systemctl --user disable --now record@<name>
set -euo pipefail
(( $# )) || { echo "usage: $0 <camera name> ..."; exit 1; }
mountpoint -q /srv/retina || { echo "/srv/retina (the SSD) is not mounted; refusing to record to the SD card"; exit 1; }
for cam in "$@"; do
  [[ "$cam" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad camera name: $cam"; exit 1; }
  [[ -f ~/.config/retina-recorder/$cam.env ]] || { echo "missing ~/.config/retina-recorder/$cam.env (SNAPSHOT_URL=...)"; exit 1; }
  systemctl --user enable --now "record@${cam}"
  sleep 2  # stagger the first requests
done
systemctl --user list-units 'record@*' --no-pager --no-legend
