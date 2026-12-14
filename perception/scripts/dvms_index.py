"""Read the frame index of a Mirasys DVMS archive export (DVMSArchiveFile*.dat).

Format (reverse engineered 2026-11-23 on DS-33 / PP-03 / PN-10 exports):

DinaIndexFileConfig.dat / ...Config2.dat: 16-byte header, then 16-byte slots
  (u32 file_id or 0xdeadbeef=unused, 4-byte ascii kind, u32 n, u32 0).
  Kind b"3  1" with a real file_id points at a channel's frame-index file.

Index file (header u32 = 2): 16-byte header (2, 40, ?, 0), u32 nbytes = 24 * N
  at 0x10, then N entries of 24 bytes from 0x14:
    u64 FILETIME (100 ns since 1601-01-01, UTC)
    u16 1, u16 unknown (small values on key frames, varies by site; not a flag)
    u32 data file id (DinaDiskConfiguration.xml id -> DVMSArchiveFileXXXX.dat)
    u32 offset: the frame record starts at offset + 12 in that file
    u32 record length (64-byte header + payload) << 1 | is_keyframe

Data file (header u32 = 1): 512-aligned frame records:
  0x00 u16 64 (header size), 0x02 16 bytes (hash), 0x12 SYSTEMTIME (UTC,
  same instant as the index FILETIME), 0x24 u32 payload length,
  0x28 u16 width, u16 height, 0x2c fourcc 'H264' (key) / 'I264' (P),
  0x30 16 bytes, 0x40 payload: H.264 Annex-B access unit (key frames carry
  SPS/PPS/IDR; each payload ends with an AUD).

Stamps vs camera OSD (DS-33 10-11-69): OSD = stamp - 159..163 s (camera clock
behind the server, drifting ~4 s/day). The stamps can glitch: a forward jump,
a block of wrong stamps, then a jump back (ch58 04:08-06:02 +07: +4908 s jump
and a fast clock for 82,068 frames). retime() spreads such a block linearly
between the good stamps around it (checked against the OSD to ~2 s).
"""
import argparse
import base64
import datetime as dt
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

BKK = dt.timezone(dt.timedelta(hours=7))
EPOCH_1601 = dt.datetime(1601, 1, 1, tzinfo=dt.timezone.utc)
ENTRY = np.dtype([("ft", "<u8"), ("one", "<u2"), ("unk", "<u2"),
                  ("file", "<u4"), ("off", "<u4"), ("len2", "<u4")])
RETIMED = {}  # channel -> [(first entry, last entry, old first stamp, old last stamp)]

def _files(folder):
    root = ET.parse(os.path.join(folder, "DinaDiskConfiguration.xml")).getroot()
    return {int(f.get("id")): f.text for f in root.iter("file")}


def _channels(folder):
    """[(number, frames, name)] from the .vaf contents file."""
    txt = open(os.path.join(folder, "DVMS Archive contents.vaf"), "rb").read().decode("latin-1")
    out = []
    for m in re.finditer(r'<channel type="video" number="(\d+)" frames="(\d+)" name="([^"]*)"', txt):
        name = base64.b64decode(m.group(3)).decode("utf-8", "replace").strip()
        out.append((int(m.group(1)), int(m.group(2)), name))
    return out


def _index_files(folder):
    """{file_id: n} for every frame-index file named in the DinaIndexFileConfig*.dat files."""
    found = {}
    for cfg in ("DinaIndexFileConfig.dat", "DinaIndexFileConfig2.dat"):
        p = os.path.join(folder, cfg)
        if not os.path.exists(p):
            continue
        b = open(p, "rb").read()
        for o in range(16, len(b) - 15, 16):
            fid, kind, n, _ = struct.unpack_from("<I4sII", b, o)
            if kind == b"3  1" and fid != 0xDEADBEEF:
                found[fid] = n
    return found


def retime(ft, back_s=1.0):
    """Fix glitch blocks in a stamp array (FILETIME u8). A block ends at a backward step
    > back_s (at i) and starts after the last forward jump > 10 s (at j) with ft[j] <= ft[i+1];
    entries j+1..i get stamps spread linearly from ft[j] to ft[i+1].
    Returns (fixed copy, [(first, last, old first, old last)])."""
    ft = ft.astype(np.int64).copy()
    blocks = []
    for i in np.nonzero(np.diff(ft) < -back_s * 1e7)[0]:
        d = np.diff(ft[: i + 1])
        js = np.nonzero((d > 10e7) & (ft[:i] <= ft[i + 1]))[0]
        if not len(js):
            sys.stderr.write(f'warn: backward step at {i} without a forward jump before it; left as is\n')
            continue
        j = int(js[-1])  # last good entry before the block
        blocks.append((j + 1, int(i), int(ft[j + 1]), int(ft[i])))
        ft[j + 1: i + 1] = ft[j] + (ft[i + 1] - ft[j]) * np.arange(1, i - j + 1) // (i - j + 1)
    return ft.astype(np.uint64), blocks


def readable(e, sizes):
    """Mask of entries whose whole record lies inside its data file ({file id: bytes}). The exporter cuts each part
    at 2**31 - 1 bytes, but the index still lists the last frames past that cut (DS-33 and PP-03 exports)."""
    ids, inv = np.unique(e["file"], return_inverse=True)
    end = e["off"].astype(np.int64) + 12 + (e["len2"] >> 1)
    return end <= np.array([sizes[int(i)] for i in ids])[inv]


def raw_index(folder):
    """{channel: numpy entries (ENTRY dtype, file order, stamps retimed)}."""
    files, chans = _files(folder), _channels(folder)
    by_frames = {fr: ch for ch, fr, _ in chans}
    out = {}
    for fid, n in sorted(_index_files(folder).items(), key=lambda kv: kv[1]):
        path = os.path.join(folder, files[fid])
        with open(path, "rb") as f:
            head = f.read(20)
            magic, _, _, _, nbytes = struct.unpack("<5I", head)
            assert magic == 2, (path, magic)
            e = np.frombuffer(f.read(nbytes), ENTRY)
        # channel: match the entry count to the .vaf frame count (n is the
        # 0-based slot, observed n == channel - 1 only for DS-33).
        ch = by_frames.get(len(e))
        if ch is None:
            sys.stderr.write(f"warn: {files[fid]} has {len(e)} entries, no .vaf channel matches\n")
            ch = f"slot{n}"
        e = e.copy()
        e["ft"], RETIMED[ch] = retime(e["ft"])
        sizes = {int(i): os.path.getsize(os.path.join(folder, files[int(i)])) for i in np.unique(e["file"])}
        ok = readable(e, sizes)
        if not ok.all():
            sys.stderr.write(f"warn: channel {ch}: {int((~ok).sum())} entries past the end of their part file, dropped\n")
        out[ch] = e[ok]
    return out


def ft_to_utc(ft):
    return EPOCH_1601 + dt.timedelta(microseconds=int(ft) // 10)


def utc_to_ft(t):
    return int((t - EPOCH_1601) / dt.timedelta(microseconds=1)) * 10


def index(folder):
    """[(part file, byte offset of the 64-byte record header, channel, utc datetime, is_keyframe)]."""
    files = _files(folder)
    rows = []
    for ch, e in raw_index(folder).items():
        for r in e:
            rows.append((files[int(r["file"])], int(r["off"]) + 12, ch,
                         ft_to_utc(r["ft"]), bool(r["len2"] & 1)))
    return rows


def read_record(folder, part, offset):
    """(utc datetime from the record header, fourcc, payload bytes)."""
    with open(os.path.join(folder, part), "rb") as f:
        f.seek(offset)
        h = f.read(64)
        assert struct.unpack_from("<H", h, 0)[0] == 64, (part, offset)
        y, mo, _, d, hh, mi, s, ms = struct.unpack_from("<8H", h, 0x12)
        n = struct.unpack_from("<I", h, 0x24)[0]
        return (dt.datetime(y, mo, d, hh, mi, s, ms * 1000, tzinfo=dt.timezone.utc),
                h[0x2C:0x30].decode("latin-1"), f.read(n))


def window(folder, channel, t0, t1):
    """Index entries of `channel` from the last key frame before the first stamp in [t0, t1)
    to the last stamp in it, and how many of them (pre-roll) come before that first stamp."""
    e = raw_index(folder)[channel]
    sel = np.nonzero((e["ft"] >= utc_to_ft(t0)) & (e["ft"] < utc_to_ft(t1)))[0]
    if not len(sel):
        return e[:0], 0
    a, b = int(sel[0]), int(sel[-1]) + 1
    keys = np.nonzero(e["len2"][: a + 1] & 1)[0]
    k = int(keys[-1]) if len(keys) else a
    return e[k:b], a - k


def payloads(folder, entries):
    """Yield the Annex-B access unit of each index entry, in order."""
    files, handles = _files(folder), {}
    for r in entries:
        fid = int(r["file"])
        if fid not in handles:
            handles[fid] = open(os.path.join(folder, files[fid]), "rb")
        f = handles[fid]
        f.seek(int(r["off"]) + 12)
        h = f.read(64)
        yield f.read(struct.unpack_from("<I", h, 0x24)[0])


def cut(folder, channel, t0, t1, out, step=1):
    """Decode `channel` frames stamped in [t0, t1) to `out` (e.g. dir/%06d.jpg or x.mkv) with ffmpeg,
    keeping every `step`-th. Feeds from the preceding key frame and drops the pre-roll after decoding.
    Output frame i is window entry pre + i*step, so its stamp comes from window() (stamps are
    not always monotonic: see summary). Returns the number of entries in the window."""
    entries, pre = window(folder, channel, t0, t1)
    vf = f"select=gte(n\\,{pre})*not(mod(n-{pre}\\,{step}))"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "h264", "-i", "-",
           "-vf", vf, "-fps_mode", "passthrough", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for payload in payloads(folder, entries):
        p.stdin.write(payload)
    p.stdin.close()
    p.wait()
    return len(entries) - pre


def summary(folder, gap_s=10.0):
    names = {ch: name for ch, _, name in _channels(folder)}
    for ch, e in raw_index(folder).items():
        t = e["ft"].astype(np.int64)
        dts = np.diff(t) / 1e7
        print(f"channel {ch} ({names.get(ch, '?')}): {len(e)} frames, "
              f"{int((e['len2'] & 1).sum())} key frames, "
              f"backward steps left {int((dts < 0).sum())} (all < 1 s)")
        for a, b, o0, o1 in RETIMED[ch]:
            print(f"  retimed entries {a}-{b} ({b - a + 1}): stamped {ft_to_utc(o0).astimezone(BKK):%H:%M:%S}"
                  f"-{ft_to_utc(o1).astimezone(BKK):%H:%M:%S}, now {ft_to_utc(t[a]).astimezone(BKK):%H:%M:%S}"
                  f"-{ft_to_utc(t[b]).astimezone(BKK):%H:%M:%S} +07")
        first, last = ft_to_utc(t[0]), ft_to_utc(t[-1])
        print(f"  first {first.astimezone(BKK):%Y-%m-%d %H:%M:%S.%f}"[:-3] + " +07  "
              f"last {last.astimezone(BKK):%Y-%m-%d %H:%M:%S.%f}"[:-3] + " +07")
        gi = np.nonzero(dts > gap_s)[0]
        print(f"  gaps > {gap_s:g} s: {len(gi)}" + (f", total {dts[gi].sum():.0f} s" if len(gi) else ""))
        for i in gi[:20]:
            print(f"    {ft_to_utc(t[i]).astimezone(BKK):%H:%M:%S} -> "
                  f"{ft_to_utc(t[i + 1]).astimezone(BKK):%H:%M:%S} +07 ({dts[i]:.0f} s)")
        if len(gi) > 20:
            print("    ...")
        hb, hc = np.unique(t // 36_000_000_000, return_counts=True)
        print("  fps per Bangkok hour: " + " ".join(
            f"{ft_to_utc(int(h) * 36_000_000_000).astimezone(BKK):%H}:{c / 3600:.1f}" for h, c in zip(hb, hc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--cut", nargs=4, metavar=("CHANNEL", "FROM", "TO", "OUT"),
                    help="FROM/TO as 'YYYY-MM-DD HH:MM:SS' Bangkok time; OUT for ffmpeg")
    ap.add_argument("--step", type=int, default=1, help="with --cut: keep every N-th frame")
    a = ap.parse_args()
    if a.cut:
        ch, t0, t1, out = a.cut
        p = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BKK)
        print("frames fed:", cut(a.folder, int(ch), p(t0), p(t1), out, a.step))
    else:
        summary(a.folder)
