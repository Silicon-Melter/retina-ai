# RETINA hub: setup guide

This turns an Ubuntu PC into the hub that shows the RETINA camera, ambulance alerts and logs to anyone with a link, while the camera site is on 4G.

**You need:**
- The Ubuntu PC (22.04 or 24.04, always on, any internet connection).
- The camera site: the edge device in [../roadside](../roadside/README.md), or any machine that relays the camera over RTSP.
- A free Tailscale account (https://tailscale.com).

**How it works:**
- The hub and the camera site join your private Tailscale network, so nothing has to be opened on the 4G router.
- The hub pulls the video from the edge device (set `EDGE_RTSP` in `.env` to its stream) and receives the detection results.
- Tailscale Funnel gives the hub a public `https://….ts.net` address.

## 1. Camera site

Set up the edge device as in [../roadside/README.md](../roadside/README.md), joined to the same tailnet.

## 2. Hub PC (Ubuntu)

1. Copy this folder (`server/` of the RETINA repo) to the PC: `git clone` the repo, or copy the folder on a USB stick.
2. Install and log in to Tailscale:
   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up --hostname=retina-hub
   ```
   Open the link it prints and sign in with the **same account** as the camera site.
3. Install the hub:
   ```bash
   cd hub
   ./scripts/install.sh
   ```
   At the end it prints a line like `{"url": "http://retina-hub:8001", "token": "…"}`. Keep it for step 3.
4. Check everything: `./scripts/check.sh`. All lines should say `[ok]`.
5. Make it public: `./scripts/funnel.sh`. The first time it prints a link: open it, allow Funnel, then run the script again. It shows your public address, e.g. `https://<hub>.<tailnet>.ts.net`.

## 3. Connect the detector

Any detector that POSTs to `/api/ingest` on the hub's ingest address with the Bearer token from step 2.3 works, e.g. the edge's reflex ([../roadside](../roadside/README.md): `HUB_URL` and `RETINA_INGEST_TOKEN` in `roadside/.env`) or `perception/scripts/serve.py` ([../perception](../perception/README.md): `RETINA_INGEST_HOST` and `RETINA_INGEST_TOKEN`).

## 4. Watch

Open the public address on any phone or PC. It shows:
- Live video, about 2–5 s behind; tap the speaker icon for sound.
- The online badge and vehicle counts.
- A red **AMBULANCE INCOMING** banner. Press *Enable alert sound* once to also hear a beep.
- An ambulance event list and downloadable log files (one file per camera per day, JSON Lines).

## Troubleshooting

| Problem | Check |
|---|---|
| Badge says offline | The detector's log shows failed posts → is Tailscale on for both machines? Is the detector's token the one in the hub's `.env`? |
| No video | `./scripts/check.sh`. If "can't read rtsp://…", check that MediaMTX runs on the edge and the camera feeds it. Logs: `journalctl -u retina-mediamtx -n 50`. |
| Video stutters with many viewers | Funnel has limited bandwidth (proof of concept). Use the camera substream or move to a VPS. |
| After a reboot | Everything starts on its own: the services are enabled and Funnel is persistent. |
