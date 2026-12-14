# roadside (the RETINA edge devices)

The RETINA edge device: a Raspberry Pi 5 (relay only) and, since 2026-12-06, an Advantech MIC-743-AT (Jetson Thor)
running `reflex`. The earlier NVIDIA laptop setup still works. Same compose file everywhere: the Pi runs only
`mediamtx`; GPU machines add `reflex` with `--profile reflex`.

```
camera ─RTSP/TCP─► mediamtx :8554/cam1 ◄── hub pulls over Tailscale ─► HLS dashboard + queue model
                    └─► reflex (YOLO11 + ByteTrack + CLIP) ── POST $HUB_URL/api/ingest (Bearer) ─► hub alerts
```

| service    | what it does |
|------------|--------------|
| `mediamtx` | Single connection to the VIGI camera, relayed as `rtsp://<edge>:8554/cam1`. RTSP over TCP only; HLS, WebRTC, RTMP, SRT, MoQ and API are off. Readable only from localhost and the tailnet (`100.64.0.0/10`). |
| `reflex`   | Compose profile `reflex`, needs an NVIDIA GPU, not run on the Pi. Reads the relay, tracks vehicles with YOLO11 + ByteTrack, scores car/bus/truck crops with zero-shot CLIP. Sends `ambulance_detected` the moment a track is confirmed and a `snapshot` every second. |

Records are exactly the hub's `DetectionLogger` format (`source: cam1`). Every record is also appended to
`logs/cam1-YYYY-MM-DD.jsonl`. The publisher writes each record to `spool/` before sending and deletes it only after the
hub answers 2xx. After a 4G drop it resends everything, ambulance records first. Snapshots are capped at 900 so a long
outage doesn't flood the hub.

## Raspberry Pi 5 (Ubuntu 24.04), relay only

The Pi only relays the camera; `reflex` is not run (no NVIDIA GPU).

1. **Base system** (Ubuntu Server 24.04 arm64):
   - Hostname: `sudo hostnamectl set-hostname retina-edge`; set `127.0.1.1 retina-edge` in `/etc/hosts`. It must
     differ from the recorder Pi (`raspberrypi.local`), and its LAN IP must too; reserve the IP on the router.
   - `sudo apt install -y openssh-server ffmpeg git avahi-daemon`.
   - **Tailscale:** `curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up --hostname=retina-edge`
     (sign in to the RETINA tailnet). Check that `tailscale ping retina-hub` answers.
   - **Docker:** `curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER`, log out and back
     in, check with `docker run --rm hello-world`. No NVIDIA toolkit.
   - **Clock:** `sudo timedatectl set-timezone Asia/Bangkok`; `timedatectl` shows `System clock synchronized: yes`.
   - **Camera link**, one of:
     - (a) camera on the same LAN switch as the Pi: use its LAN IP;
     - (b) camera cabled straight to the Pi's Ethernet while the Pi uses Wi-Fi: give the Ethernet a private address
       with no default route (step 5 under Host setup; on Ubuntu Server without NetworkManager, write the same in
       a netplan file).
2. **Repo:** `git clone <retina-ai repo URL> ~/retina-ai && cd ~/retina-ai/roadside`, then
   `cp .env.example .env && chmod 600 .env` and fill in `CAM_URL`. `HUB_URL` and `RETINA_INGEST_TOKEN` are only for
   reflex. Check the camera with `set -a; . ./.env; ffprobe -rtsp_transport tcp "$CAM_URL"`.
3. **Run:** `docker compose up -d && docker compose ps` shows only `mediamtx`. Check
   `ffprobe -rtsp_transport tcp rtsp://127.0.0.1:8554/cam1`; the hub reads `rtsp://retina-edge:8554/cam1`.
4. **Power cut / reboot fallback.** The Pi 5 powers on by itself when power returns. `docker`, `containerd`,
   `tailscaled` (`WantRunning`, hostname `retina-edge`), `ssh.socket`, `avahi-daemon` and `systemd-timesyncd` are
   enabled at boot, and `mediamtx` has `restart: unless-stopped`, so the relay comes back on its own and keeps
   retrying the camera, which boots slower. What it can't fix alone: the router giving the camera a new DHCP IP.
   - Best fix: reserve the camera's and the Pi's IPs on the router.
   - Fallback: set `CAM_MAC` in `.env` and add `scripts/cam_watchdog.sh` to `crontab -e`:
     ```
     @reboot sleep 30 && ~/retina-ai/roadside/scripts/cam_watchdog.sh
     */2 * * * * ~/retina-ai/roadside/scripts/cam_watchdog.sh
     ```
     It starts `mediamtx` if it isn't running (a running one is left alone). If the camera stops answering, it finds
     the camera by MAC on the /24, rewrites only the IP in `.env` and recreates `mediamtx`. It logs to
     `logs/cam_watchdog.log` and never prints `CAM_URL`.
   - Ubuntu's cloud-init resets the hostname at boot. Stop that once:
     `printf 'preserve_hostname: true\nmanage_etc_hosts: false\n' | sudo tee /etc/cloud/cloud.cfg.d/99-retina-hostname.cfg`.

## Host setup (once), GPU edge (laptop or Jetson)

1. **Tailscale**, same tailnet as `retina-hub`:
   `curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up --hostname=retina-edge`.
   Check that `tailscale ping retina-hub` answers.
2. **Docker:** `curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER`, then log out and back
   in. Check with `docker run --rm hello-world`.
3. **NVIDIA:** `nvidia-smi` must work. The default image needs driver ≥ 580 (CUDA 13.0). Install the Container Toolkit:
   ```
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit ffmpeg
   sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
   ```
   Check that `docker run --rm --gpus all ubuntu nvidia-smi` shows the GPU.
4. **Clock:** `timedatectl` should show `System clock synchronized: yes` and `Asia/Bangkok`. Alert delay is measured
   from record timestamps.
5. **Camera on its own cable** (optional; a camera on the same LAN switch works too). Connect the VIGI directly to the edge's Ethernet port, on a private subnet with no
   internet route:
   ```
   sudo nmcli con mod "Wired connection 1" ipv4.method manual ipv4.addresses 192.168.0.10/24 ipv4.never-default yes ipv6.method disabled
   sudo nmcli con up "Wired connection 1"
   ```
   The VIGI's factory IP when no DHCP is present is `192.168.0.60`. Set the main stream (`stream1`) to **H.264**
   in the camera's web UI: the hub copies the video untouched.
   Stream settings (set 2026-10-29 over ONVIF from the Pi with `python3 scripts/onvif_cam.py set main 1280 720 15 2048 15`;
   `show` lists them): main stream 1280x720, 15 fps, GOP 15, 2048 kbps (the camera rounds bitrate to 1024/2048 steps).
   The substream tops out at 848x480 and 1024 kbps, so the hub uses the main stream. Old values: 1920x1080, 25 fps,
   GOP 25, 8192 kbps. Bit rate type CBR (web UI, Settings > Camera > Video). Keyframes arrive every 2 s whatever GOP is
   set (7 and 15 tested); this firmware doesn't offer Smart Coding (the web UI hides the switch), so it's fixed.
   On an uplink with under ~2 Mbit/s of upload, lower the bitrate to 1024 kbps: 2048 kbps fills such a link, while at
   1024 kbps the relay sends ~1.17 Mbit/s over Tailscale.
6. **Secrets:** `cp .env.example .env && chmod 600 .env`, then fill in `CAM_URL` (camera user, password, IP) and
   `RETINA_INGEST_TOKEN` (from the hub's `.env`). `.env` is git-ignored; never commit it or paste
   it anywhere. Check with `set -a; . ./.env; ffprobe -rtsp_transport tcp "$CAM_URL"`, which should list an H.264 stream.

## First run (GPU edge, with reflex)

```
docker compose --profile reflex build
./scripts/fetch_models.sh          # downloads yolo11s.pt + CLIP into ./models (git-ignored); reflex then runs offline
docker compose --profile reflex up -d
docker compose --profile reflex ps
ffprobe -rtsp_transport tcp rtsp://127.0.0.1:8554/cam1
docker compose logs -f reflex      # every 10 s: fps, frame-to-result ms, GPU MiB, hub sent/queued
```

## Stop / update

```
docker compose down                          # stop (Pi)
git pull && docker compose up -d             # update (Pi)
docker compose --profile reflex down                         # stop (GPU edge)
git pull && docker compose --profile reflex up -d --build    # update (GPU edge)
```
Both services use `restart: unless-stopped`, so they come back after a reboot unless you stopped them.

## Tuning (`.env`)

| var | default | |
|---|---|---|
| `YOLO_MODEL` | `yolo11s.pt` | any Ultralytics detect model in `./models` (re-run `fetch_models.sh`) |
| `YOLO_IMGSZ` | `960` | lower means faster but misses small, far vehicles |
| `CLIP_MODEL` | `openai/clip-vit-base-patch16` | `openai/clip-vit-large-patch14` is more accurate and slower |
| `AMB_THRESHOLD` | `0.6` | CLIP ambulance probability needed |
| `AMB_MIN_HITS` | `2` | consecutive CLIP hits before `ambulance_detected` |
| `CLIP_EVERY` | `3` | re-score non-candidate vehicles every N frames |
| `RTSP_URL` | `rtsp://127.0.0.1:8554/cam1` | set in compose |

## Jetson Thor (JetPack 7 / L4T r39): the Advantech MIC-743-AT, `retina-thor`

Running since 2026-12-06 on the unit's factory OS (JetPack 7.2.1, CUDA 13.2, driver 595.78). The base image is NGC's
PyTorch container whose CUDA matches the host (26.03 = CUDA 13.2; 25.08 = 13.0, 26.06 = 13.3):
```
BASE=nvcr.io/nvidia/pytorch:26.03-py3   # in .env; 10.5 GB to pull, 33.9 GB on disk
docker compose --profile reflex build && ./scripts/fetch_models.sh
docker compose --profile reflex up -d
```
- The image brings torch 2.11.0a0 and torchvision 0.25.0a0 for aarch64; `pip install -r requirements.txt` leaves them
  alone (`lap`, `opencv-python` and `ultralytics` have aarch64 wheels).
- `runtime: nvidia` on the `reflex` service is needed there: the Thor's container toolkit runs in CSV mode and refuses
  the `deploy.resources` GPU request on its own.
- Measured on the Thor's GPU, 1280x720 at 15 fps, YOLO11s at 960 + CLIP: 15.0 fps (the camera's rate),
  frame-to-result 17-19 ms, 564 MiB of GPU memory, GPU power 4.8-5.8 W.
- Host rules for this unit: never `apt upgrade` / `full-upgrade` (NVIDIA's L4T apt source is enabled and would replace
  Advantech's board files), no host CUDA or `nvidia-jetpack` install, and reflash only with Advantech's BSP (wiki of
  github.com/advantech-edge-ai/MIC-AI, page "MIC-743 Series BSP"), never NVIDIA's Jetson ISO stick.
- It can run next to the Pi: `CAM_URL=rtsp://retina-edge:8554/cam1` makes its MediaMTX pull the Pi's relay.

## Jetson (JetPack 6 / L4T r36)

Same compose file and code; only the base image changes. NGC's `nvcr.io/nvidia/l4t-pytorch` stops at r35, so for r36
use the jetson-containers image that ships torch and torchvision built for L4T:
```
BASE=dustynv/l4t-pytorch:r36.4.0 docker compose build reflex
```
Or use `--build-arg BASE=nvcr.io/nvidia/l4t-jetpack:r36.4.0` after adding NVIDIA's Jetson torch and torchvision
wheels to that image (the Dockerfile refuses a base without torch, so pip can't pull an x86 build). Install
`nvidia-container-toolkit` from JetPack (`sudo apt install nvidia-jetpack`). On the Jetson, consider
`YOLO_IMGSZ=640` and exporting YOLO to TensorRT for speed.

## Rules

- Secrets live only in `.env` (mode 600).
- PDPA: frames, recordings and weights are git-ignored and never leave the edge or the hub.
