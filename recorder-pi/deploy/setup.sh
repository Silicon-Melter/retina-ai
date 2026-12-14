#!/usr/bin/env bash
# One-time setup on the Pi 5, after the SSD is mounted at /srv/retina (see README). Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
here=$PWD
mountpoint -q /srv/retina || { echo "mount the SSD at /srv/retina first (README step 3)"; exit 1; }
[[ -w /srv/retina ]] || { echo "/srv/retina is not writable by $USER: sudo chown $USER: /srv/retina"; exit 1; }
mkdir -p /srv/retina/raw /srv/retina/reports

if [[ ! -x ~/miniforge3/bin/conda ]]; then
  curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
  bash /tmp/miniforge.sh -b -p ~/miniforge3
fi
~/miniforge3/bin/conda env update -q -n retina-recorder -f environment.yml
~/miniforge3/envs/retina-recorder/bin/python -c "import cv2, numpy, requests, pyarrow, pandas; print('env ok')"

sudo loginctl enable-linger "$USER"  # user services keep running with nobody logged in
mkdir -p ~/.config/systemd/user ~/.config/retina-recorder
for u in record@.service pack.service pack.timer; do ln -sf "$here/deploy/$u" ~/.config/systemd/user/$u; done
chmod +x deploy/*.sh
systemctl --user daemon-reload
systemctl --user enable --now pack.timer
systemctl --user list-timers pack.timer --no-pager
echo "setup done. Put each camera URL in ~/.config/retina-recorder/<name>.env (SNAPSHOT_URL=...), then: deploy/install.sh <name> ..."
