"""Title and result cards of the decision video, from the recorder's main.json / paired.json and the stored runs."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
V = Path(__file__).resolve().parents[1] / "data/video/v2"
F, FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
WHITE, GREY, CYAN, RED = (240, 240, 240), (160, 168, 178), (60, 255, 190), (255, 130, 120)

def card(path, lines, y=150, gap=18):
    im = Image.new("RGB", (1280, 720), (11, 15, 20)); d = ImageDraw.Draw(im)
    for text, size, bold, col in lines:
        f = ImageFont.truetype(FB if bold else F, size)
        d.text(((1280 - d.textlength(text, font=f)) / 2, y), text, font=f, fill=col); y += size + gap
    im.save(path)

main, paired = json.loads((V / "frames/main.json").read_text()), json.loads((V / "frames/paired.json").read_text())
stops = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
bad = main["bad"]
holds = sum(1 for t, cp, ev in paired.get("events", []) if ev == "release" and cp == bad["cp"])
card(V / "cards/title.png", [("RETINA", 64, True, CYAN),
     ("An ambulance route planner in a 3D twin of Bangkok's old town", 28, False, WHITE),
     ("SUMO simulation · signal timings measured from CCTV", 21, False, GREY)], y=250)
c, u = f"{main['trip_s']:.0f}", f"{paired['trip_s']:.0f}" if paired["trip_s"] else "no arrival"
lines = [(f"One selected trip · {main['level']} traffic · seed {main['seed']}", 22, False, GREY),
         ("Both routes driven with early greens, from the same traffic", 22, False, GREY),
         (f"Chosen route   {c} s" + (f", {stops['chosen']} stops" if "chosen" in stops else "") + f"   (estimate {main['chosen_eta_s']} s)", 34, True, CYAN),
         (f"Usual route   {u} s" + (f", {stops['usual']} stops" if "usual" in stops else "") + f"   (estimate {main['usual_eta_s']} s)", 34, True, RED)]
if holds:
    lines.append((f"On the usual route, signal {bad['cp'] + 1} held its green to the 90 s limit {holds} time{'s' if holds > 1 else ''}", 22, False, WHITE))
    lines.append(("and gave it back with the queue still standing.", 22, False, WHITE))
    lines.append((f"The planner had estimated {bad['clear_s']:.0f} s of green would flush that queue.", 22, False, WHITE))
lines += [("Across 180 such trips the planner left the usual route in 84:", 20, False, GREY),
          ("34 were 20+ s faster, 33 were 20+ s slower. Route choice is not yet reliable.", 20, False, GREY),
          ("Simulation only. Traffic volumes are below the real counts.", 20, False, GREY)]
card(V / "cards/result.png", lines, y=130)
print("holds", holds, "chosen", c, "usual", u)
