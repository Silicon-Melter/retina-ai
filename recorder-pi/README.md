# recorder-pi

A small frame recorder for a Raspberry Pi 5. It polls any HTTP(S) URL that returns a JPEG snapshot, saves one frame per second to an SSD, and packs each finished day into a lossless Parquet file.

- **Recorder** (`recorder/record.py`): one process per camera. Frames whose decoded pixels equal the previous frame are skipped, so a stalled source does not fill the disk with copies. Anything that is not a JPEG counts as a miss. After 5 misses in a row it waits 30 s and opens a fresh session.
- **Nightly packing** (`recorder/pack_day.py`): every finished camera-day becomes one Parquet file holding the original JPEG bytes, md5-verified, then the day's JPEG folder is deleted.
- **Nightly check** (`recorder/check_packed.py`): read-only. Recomputes every frame's md5 from the Parquet files.
- **Health report** (`recorder/health.py`): frames saved per complete hour per camera, flagging hours under 3,000 (1 frame/s is 3,600).
- **Pull script** (`pc/pull.sh`): copies packed days to another machine and verifies them there.

**Privacy:** recorded frames may show people and vehicle licence plates. Keep them on storage you control, never commit them to git or upload them to cloud services, and follow the data-protection law that applies to you (for example Thailand's PDPA or the GDPR). Check that you are allowed to record the source.

## Install

You need a Raspberry Pi 5, a power supply and active cooler, a USB 3 SSD, and wired Ethernet. One camera at 1 frame/s is roughly 2.5 GB a day, depending on image size.

1. Flash Raspberry Pi OS Lite (64-bit), enable SSH, and set the time zone you want in the logs. Timestamps in the output are always Asia/Bangkok time.
2. Format the SSD (this erases it) and mount it at `/srv/retina`. The recorder refuses to run unless `/srv/retina` is a mount point, so frames never land on the SD card.

   ```bash
   lsblk -o NAME,SIZE,MODEL
   sudo mkfs.ext4 -L retina /dev/sda1     # check the device name first
   sudo mkdir -p /srv/retina
   echo 'LABEL=retina /srv/retina ext4 defaults,noatime,nofail 0 2' | sudo tee -a /etc/fstab
   sudo systemctl daemon-reload && sudo mount -a && sudo chown "$USER": /srv/retina
   ```

3. Clone the repository to `~/retina-ai` and run the setup. It installs Miniforge and a `retina-recorder` conda environment (Python 3.12, requests, numpy, opencv-headless, pandas, pyarrow), enables lingering so services run with nobody logged in, links the systemd user units, and starts the nightly pack timer.

   ```bash
   cd ~/retina-ai/recorder-pi && deploy/setup.sh
   ```

## Configure a camera

Each camera has a name (letters, digits, `_` and `-` only; it becomes a folder name) and an env file holding its snapshot URL. The URL is never written into a unit file, and credentials in it are stripped from log lines.

```bash
mkdir -p ~/.config/retina-recorder
echo 'SNAPSHOT_URL=http://camera.example/snapshot.jpg' > ~/.config/retina-recorder/lobby.env
chmod 600 ~/.config/retina-recorder/lobby.env
deploy/install.sh lobby                  # enable and start record@lobby
```

## Commands

```bash
python recorder/record.py --cam lobby --url http://camera.example/snapshot.jpg --out /srv/retina/raw   # by hand
journalctl --user -u record@lobby -f                  # one line a minute: "saved N frames in last minute" (~55-60 is healthy)
systemctl --user disable --now record@lobby           # stop one camera
python recorder/health.py --root /srv/retina/raw --hours 6
python recorder/pack_day.py --root /srv/retina/raw --delete
python recorder/check_packed.py --root /srv/retina/raw --date 2026-01-31
pc/pull.sh <pi-ssh-name> [--delete]                   # on another machine: copy packed days into data/raw and verify
pytest -q tests
```

`--url` defaults to `$SNAPSHOT_URL`. `--interval` (default 1.0 s) sets the poll rate; keep it polite to the server you poll.

## Output layout

```
/srv/retina/raw/<cam>/<YYYY-MM-DD>/<HHMMSS_mmm>.jpg    frames of the current day
/srv/retina/raw/<cam>/<YYYY-MM-DD>/index.csv           ts,file,bytes,md5
/srv/retina/raw/<cam>/<YYYY-MM-DD>.parquet             a packed day (after the nightly run)
/srv/retina/reports/<day>.log, summary.log             nightly reports
```

The recorder stops saving (and logs "skipped") when fewer than 30 GB are free.

## Pack and unpack

At 00:30 each night the `pack.timer` runs `deploy/pack_daily.sh`:

1. `pack_day.py` packs every camera-day before today into `<cam>/<day>.parquet`, with columns `ts, file, md5, jpeg` (the original JPEG bytes, bit-exact). Each frame's md5 is checked against `index.csv` and the file on disk before the day folder is deleted.
2. `check_packed.py` re-reads yesterday's Parquet files and recomputes every md5. It changes nothing.
3. `health.py` counts frames per hour, and the script adds disk use and the running recorders to a report. The first line of `/srv/retina/reports/<day>.log` is `OK` or `ATTENTION`, and `summary.log` has one line per night.

To get frames back out of a packed day:

```bash
python recorder/pack_day.py --unpack /srv/retina/raw/lobby/2026-01-31.parquet --out /tmp/lobby --from 07:00 --to 09:00
```

Packing is lossless on purpose: re-encoding to video was tested and changed the pixels enough to alter small-object detections.

## Disk

A packed day is about the same size as its raw JPEGs. Pull the packed days to a bigger machine regularly (`pc/pull.sh <pi-ssh-name> --delete` deletes only days that passed verification on the receiving machine) so the SSD does not fill.
