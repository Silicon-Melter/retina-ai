"""Record the 3D twin viewer as PNG frames, headless (Firefox + geckodriver over WebDriver; no screen, no selenium).

`Stage` drives a `planner.twin_demo --manual` twin and its viewer (`?clock=manual`) frame by frame: it steps the
simulation, places the vehicles between two sim frames, advances the overlays' clock by one video frame, sets the
camera and takes a screenshot, so the video is smooth however slow the rendering is. A shot = seconds of video, a camera
function and a speed (sim seconds per video second; 0 holds the traffic still while the camera and overlays move).
`twin/video_decision.py` is the shot list of the decision video. Firefox is a snap, so geckodriver's profiles go
under ~/snap/firefox/common. Frames are of the simulation only (no camera pixels); keep them under data/.
"""
import base64
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path

GD = "http://127.0.0.1:4444"
PROFILES = Path.home() / "snap/firefox/common/gd"


def call(method, path, body=None):
    req = urllib.request.Request(GD + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["value"]
class Browser:
    def __init__(self, w=1280, h=720):
        self.gd = subprocess.Popen(["/snap/bin/geckodriver", "--port", "4444", "--profile-root", str(PROFILES)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            try: call("GET", "/status"); break
            except Exception: time.sleep(0.2)
        s = call("POST", "/session", {"capabilities": {"alwaysMatch": {"moz:firefoxOptions": {"args": ["-headless", f"--width={w}", f"--height={h}"], "prefs": {"webgl.force-enabled": True}}}}})
        self.sid = s["sessionId"]
        call("POST", f"/session/{self.sid}/window/rect", {"width": w, "height": h})
    def go(self, url): call("POST", f"/session/{self.sid}/url", {"url": url})
    def js(self, script): return call("POST", f"/session/{self.sid}/execute/sync", {"script": script, "args": []})
    def click(self, css):
        el = call("POST", f"/session/{self.sid}/element", {"using": "css selector", "value": css})
        call("POST", f"/session/{self.sid}/element/{list(el.values())[0]}/click", {})
    def shot(self, path): Path(path).write_bytes(base64.b64decode(call("GET", f"/session/{self.sid}/screenshot")))
    def close(self):
        try: call("DELETE", f"/session/{self.sid}")
        finally: self.gd.terminate()


def ease(u):
    """Smooth 0..1 (slow start and end)."""
    return u * u * (3 - 2 * u)


def fly(a, b):
    """Camera function: from view a to view b ({lon, lat, zoom, pitch, bearing}), eased; bearing the short way."""
    db = ((b["bearing"] - a["bearing"] + 180) % 360) - 180

    def f(u, stage):
        e = ease(u)
        v = {k: a[k] + (b[k] - a[k]) * e for k in ("lon", "lat", "zoom", "pitch")}
        v["bearing"] = a["bearing"] + db * e
        return v
    return f


def chase(zoom=18.6, pitch=62, ahead_m=22.0, follow=3.0, turn=2.0, side=0.0):
    """Camera function: behind the ambulance, looking along its heading turned by side degrees (so its flank shows),
    centred ahead_m in front of it. The camera hangs on a spring instead of being fixed to the ambulance: its centre
    takes up the ambulance's speed changes at rate `follow` and its bearing follows the heading at rate `turn` (both
    per second of video; higher = tighter). Braking and corners, which a timelapse compresses, then move the ambulance
    in the frame instead of jolting the frame; at a steady speed the camera does not lag. Keeps the last view while
    there is no ambulance."""
    mem = {}

    def f(u, stage):
        amb = stage.b.js("return __twin.amb")
        if not amb:
            return mem.get("view")
        dt = 1 / stage.fps
        if not mem:
            mem.update(lon=amb["lon"], lat=amb["lat"], k=111320 * math.cos(math.radians(amb["lat"])), bearing=amb["angle"],
                       spin=0.0, vel=None)
        p = ((amb["lon"] - mem["lon"]) * mem["k"], (amb["lat"] - mem["lat"]) * 110574)  # metres east, north
        if mem["vel"] is None:                     # the first two frames: on the ambulance, at its speed
            mem["vel"] = [(a - b) / dt for a, b in zip(p, mem["p"])] if "p" in mem else None
            mem["c"] = list(p)
        else:
            for i in (0, 1):
                amb_v, coast = (p[i] - mem["p"][i]) / dt, mem["c"][i] + mem["vel"][i] * dt
                mem["vel"][i] += (follow ** 2 * (p[i] - coast) + 2 * follow * (amb_v - mem["vel"][i])) * dt
                mem["c"][i] += mem["vel"][i] * dt
        mem["p"] = p
        off = ((amb["angle"] - mem["bearing"] + 180) % 360) - 180
        mem["spin"] += (turn ** 2 * off - 2 * turn * mem["spin"]) * dt
        mem["bearing"] += mem["spin"] * dt
        h = math.radians(mem["bearing"])
        mem["view"] = {"lon": mem["lon"] + (mem["c"][0] + ahead_m * math.sin(h)) / mem["k"],
                       "lat": mem["lat"] + (mem["c"][1] + ahead_m * math.cos(h)) / 110574,
                       "zoom": zoom, "pitch": pitch, "bearing": mem["bearing"] + side}
        return mem["view"]
    return f


class Stage:
    def __init__(self, base, out, fps=24, size=(1280, 720), params=""):
        PROFILES.mkdir(parents=True, exist_ok=True)
        self.base, self.out, self.fps = base, Path(out), fps
        self.b = Browser(size[0], size[1] + 86)  # 86 px of browser chrome: the viewport is `size`
        self.ms, self.frac, self.sim = 0.0, 1.0, 0.0  # overlay clock, vehicles' place, sim seconds owed
        self.b.go(f"{base}?clock=manual&clean=1{params}")
        time.sleep(4)
        self.step(1)

    def post(self, path):
        req = urllib.request.Request(self.base + path, method="POST")
        return json.loads(urllib.request.urlopen(req, timeout=600).read())

    def step(self, n=1):
        """Advance the twin n sim seconds and wait until the viewer has that frame."""
        st = self.post(f"demo/step?n={n}")
        for _ in range(400):
            if self.b.js("return __twin.t") == st["t"]:
                return st
            time.sleep(0.02)
        raise RuntimeError(f"the viewer did not get the frame of t={st['t']}")

    def js(self, script):
        return self.b.js(script)

    def caption(self, text):
        """A caption bar at the bottom of the page (None removes it): any script, no ffmpeg text escaping."""
        self.b.js("let c = document.getElementById('cap'); if (!c) { c = document.createElement('div'); c.id = 'cap';"
                  " c.style.cssText = 'position:fixed;left:0;right:0;bottom:0;padding:14px 24px 16px;font:500 22px/1.3 "
                  "system-ui,sans-serif;color:#fff;background:rgba(0,0,0,.62);text-align:center;z-index:50';"
                  " document.body.appendChild(c); } c.textContent = " + json.dumps(text or "") + ";"
                  " c.style.display = " + json.dumps("block" if text else "none") + "; return 1")

    def frame(self, folder):
        self.b.js("window.__f0 = __twin.frames; return 1")
        while self.b.js("return __twin.frames - window.__f0") < 2:
            time.sleep(0.01)
        folder.mkdir(parents=True, exist_ok=True)
        self.b.shot(folder / f"{len(list(folder.glob('*.png'))):05d}.png")
        self.ms += 1000 / self.fps

    def shot(self, name, seconds, cam=None, speed=1.0, until=None):
        """seconds of video into out/name/: each frame sets the camera (cam(u, stage), u = 0..1; None keeps it),
        advances the sim by speed / fps seconds (whole seconds are stepped) and captures. until(state): stop early."""
        folder, frames, st = self.out / name, round(seconds * self.fps), None
        for k in range(frames):
            self.sim += speed / self.fps
            while self.sim >= 1:
                st = self.step(1)
                self.sim -= 1
            if speed:
                self.frac = self.sim
            # the clock first: the camera function reads the ambulance at it (at the last frame's clock, the camera
            # was a whole sim second ahead of the ambulance on every frame after a step)
            self.b.js(f"__twin.set({self.ms:.1f}, {self.frac:.4f}); return 1")
            v = cam(k / max(frames - 1, 1), self) if cam else None
            if v:
                self.b.js(f"__twin.cam({json.dumps(v)}); return 1")
            self.frame(folder)
            if until and st and until(st):
                break
        print(name, len(list(folder.glob("*.png"))), "frames", flush=True)

    def close(self):
        self.b.close()
