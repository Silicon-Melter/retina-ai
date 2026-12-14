"""Demo video "camera -> map -> plan": the 1654 showcase (perception, map) joined to the twin's decision video (planning).

    python scripts/pipeline_video.py
Reads data/demo/1654_showcase_2026-10-19_1720_h264.mp4 (scripts/showcase_1654.py) and the segments of
../planner/data/video/v2/seg (twin/video_decision.sh); writes data/demo/retina_pipeline_demo.mp4 (1280x720,
24 fps, no sound). The camera scenes carry a REAL CAMERA FOOTAGE banner, the twin scenes their own SIMULATION banner,
and a card between them says the camera does not feed the twin. The output holds BMA frames, so it stays under data/
(PDPA: shown from this PC, never uploaded).
"""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "data/demo/1654_showcase_2026-10-19_1720_h264.mp4"
TWIN = ROOT.parent / "planner/data/video/v2/seg"
OUT = ROOT / "data/demo/pipeline"
F, FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, WHITE, GREY, CYAN, BLUE = (11, 15, 20), (240, 240, 240), (160, 168, 178), (60, 255, 190), (36, 99, 200)  # as the twin's cards
LEGEND = [("car", (60, 200, 80)), ("motorcycle", (255, 140, 0)), ("bus", (30, 120, 230)), ("truck", (200, 40, 200))]  # showcase BGR
BANNER = "REAL CAMERA FOOTAGE · BMA camera 1654, Pradiphat junction · recorded 19 Oct 2026, about 5x speed"
ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", "-crf", "19", "-an", "-loglevel", "error", "-y"]  # as the twin's segments
TWIN_SEGS = ["01_city", "03_plan", "04_usual", "05_chosen", "06_decision", "07a_drive", "07b_drive", "09_paired", "99_result"]


def centred(d, y, text, size, bold=False, fill=WHITE):
    f = ImageFont.truetype(FB if bold else F, size)
    d.text(((1280 - d.textlength(text, font=f)) / 2, y), text, font=f, fill=fill)


def card(name, lines, y, gap=18):
    """Full-screen text card -> PNG path. lines: (text, size, bold, colour)."""
    im = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(im)
    for text, size, bold, col in lines:
        centred(d, y, text, size, bold, col)
        y += size + gap
    im.save(OUT / f"{name}.png")
    return OUT / f"{name}.png"


def backdrop(name, caption, legend=False):
    """Background of a camera scene -> PNG path: banner on top, a two-line caption below, the class legend at right."""
    im = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1280, 34), fill=BLUE)
    centred(d, 9, BANNER, 13, True)
    for i, line in enumerate(caption):
        centred(d, 648 + 30 * i, line, 21)
    if legend:
        f, small = ImageFont.truetype(F, 16), ImageFont.truetype(F, 12)
        for i, (label, col) in enumerate(LEGEND):
            d.rectangle((1092, 70 + 34 * i, 1110, 88 + 34 * i), fill=col)
            d.text((1122, 69 + 34 * i), label, font=f, fill=WHITE)
        d.rectangle((1092, 206, 1110, 224), outline=(255, 255, 0))
        d.text((1122, 205), "lane", font=f, fill=WHITE)
        for i, line in enumerate(["Shapes drawn offline", "(SAM 2.1) for this video.", "The live system uses", "the detector's boxes."]):
            d.text((1092, 262 + 18 * i), line, font=small, fill=GREY)
    im.save(OUT / f"{name}.png")
    return OUT / f"{name}.png"


def still(name, png, seconds):
    """A card held for `seconds`, faded in and out."""
    vf = f"fade=in:0:12,fade=out:st={seconds - 0.5}:d=0.5"
    subprocess.run(["ffmpeg", "-loop", "1", "-t", str(seconds), "-i", str(png), "-vf", vf, *ENC, str(OUT / f"{name}.mp4")], check=True)
    return OUT / f"{name}.mp4"


def scene(name, png, start, seconds, crop, xy):
    """`seconds` of the showcase from `start`, cropped and scaled by `crop`, placed at `xy` on the backdrop."""
    fc = f"[1:v]{crop},fps=24[v];[0:v][v]overlay={xy[0]}:{xy[1]}:shortest=1,fade=in:0:8"
    subprocess.run(["ffmpeg", "-framerate", "24", "-loop", "1", "-i", str(png), "-ss", str(start), "-t", str(seconds), "-i", str(SHOW),
                    "-filter_complex", fc, "-t", str(seconds), *ENC, str(OUT / f"{name}.mp4")], check=True)
    return OUT / f"{name}.mp4"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cam, full = "crop=1024:576:0:0,scale=1066:600", "scale=1200:600"  # the camera panel alone; the whole showcase frame
    segs = [
        still("00_title", card("title", [("RETINA", 64, True, CYAN), ("From a traffic camera to a green-light plan", 28, False, WHITE),
                                         ("1 Perception  ·  2 Map  ·  3 Planning", 21, False, GREY)], y=250), 3.5),
        scene("10_perception", backdrop("p1", ["1 · Perception: a city traffic camera, read once a second.",
                                               "The detector (D-FINE-X) finds every vehicle in view."], legend=True), 0, 7, cam, (0, 34)),
        scene("11_perception", backdrop("p2", ["Motorcycles are the hard part in Bangkok. Fine-tuning on drone footage",
                                               "lifted motorcycle detection (AP50) from 0.59 to 0.80."], legend=True), 7, 7, cam, (0, 34)),
        scene("20_map", backdrop("m1", ["2 · Map: the camera's ground calibration turns each vehicle",
                                        "into a dot on the map, lane by lane."]), 14, 8, full, (40, 34)),
        scene("21_map", backdrop("m2", ["The bars show the queue in each lane.",
                                        "Only positions and queues are sent on, not the image."]), 22, 8, full, (40, 34)),
        still("30_planning", card("planning", [
            ("3 · Planning", 44, True, CYAN),
            ("Queues like these are what the planner needs at every junction.", 24, False, WHITE),
            ("The next scenes run in a simulated twin of the streets around Hua Chiew Hospital:", 21, False, GREY),
            ("signal timings measured from camera footage, traffic simulated.", 21, False, GREY),
            ("The camera you just saw is at another junction and does not feed this twin yet.", 21, False, GREY)], y=220), 8),
    ] + [TWIN / f"{s}.mp4" for s in TWIN_SEGS]
    (OUT / "list.txt").write_text("".join(f"file '{p}'\n" for p in segs))
    out = ROOT / "data/demo/retina_pipeline_demo.mp4"
    subprocess.run(["ffmpeg", "-f", "concat", "-safe", "0", "-i", str(OUT / "list.txt"), "-c", "copy", "-loglevel", "error", "-y", str(out)],
                   check=True)
    print(out)


if __name__ == "__main__":
    main()
