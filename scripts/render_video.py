#!/usr/bin/env python3
"""Render the guide's video from the board's keypoints, the source clips and the README's
measured numbers. No filming: every picture is a recorded board run, re-drawn.

    .venv/bin/python scripts/render_video.py --out media/fall-detection-60s.mp4
    .venv/bin/python scripts/render_video.py --format 4x5 --out media/fall-detection-60s-4x5.mp4
    .venv/bin/python scripts/render_video.py --format 9x16 --short --out media/fall-detection-short.mp4
    .venv/bin/python scripts/render_video.py --format 16x9 --out media/fall-detection-60s-16x9.mp4
    .venv/bin/python scripts/render_video.py --preview 3 12 20 --out still.png [--safe]

9:16 keeps every title, caption and picture inside the Reels and Shorts safe area (220 px
clear at the top, 440 at the bottom, 60 left, 140 right); --safe draws it on the stills.

Scenes (the short drops "rule" and "numbers"):

  pipeline  the four-panel clip of results/explainers/pipeline-s06.mp4
  wall      six held-out CAUCAFall falls, lined up so every alert lands at the same moment
  wrong     the held-out miss and a kneeling false alert, side by side
  rule      the timeline plot (results/explainers/timeline-plot.png), revealed left to right
  bed       the Pexels bed exit, from sitting up to the alert
  numbers   NPU and CPU numbers from results/bench/README.md
  outro     what leaves the board, the title and the repository

Every scene is a picture with a title above it and a caption below; the three formats lay
the same pieces out differently. Silent, with a silent audio track so every platform takes
it. Needs the project's .venv (NumPy, OpenCV, Pillow, imageio-ffmpeg) and the datasets in
~/Datasets (see results/explainers/README.md).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402
from explainers import FaceBlur, chip, dim, run  # noqa: E402
from reframe import focus_track, shift_person, shift_poly, window  # noqa: E402
from render_view import Text, View  # noqa: E402
from run_rules import parse_poly  # noqa: E402

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAUCA = os.path.expanduser("~/Datasets/caucafall/h264")
STOCK = os.path.expanduser("~/Datasets/fall-stock/h264")
BOARD = os.path.join(ROOT, "results", "board")
FPS = 30
REPO = "github.com/SamuelAlexander/dragonwing-fall-detection"
# every number on screen, read from the runs by scripts/media_numbers.py
N = __import__("json").load(open(os.path.join(ROOT, "results", "media_numbers.json")))
FADE = 0.3

FORMATS = {  # size, title band, caption band, safe area (x0, y0, x1, y1) everything stays in
    "16x9": ((1920, 1080), 130, 110, (0, 0, 1920, 1080)),
    "4x3": ((1440, 1080), 118, 96, (0, 0, 1440, 1080)),
    "4x5": ((1080, 1350), 210, 190, (0, 0, 1080, 1350)),
    # Reels, Shorts and TikTok cover the top 220 px, the bottom 440, 60 on the left and 140
    # on the right with their own buttons (media skill, 2026-12-10)
    "9x16": ((1080, 1920), 150, 200, (60, 220, 940, 1480)),
}


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def font(weight, size):
    return ImageFont.truetype(T.FONT[weight], int(size))


# ------------------------------------------------------------------ source clips
class Clip:
    """A window of a clip drawn as the app's "how it works" view, frame by frame."""

    def __init__(self, video, csv, aspect, t0, t1, bed=None, label=None, hold=10.0, crop=None,
                 solid=True, blur_faces=False):
        """crop: re-compose to this width:height with a window that follows the people."""
        self.frames, self.fps = [], 20.0
        view = None
        cap = cv2.VideoCapture(video)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        poly = parse_poly(bed) if bed else None
        focus = focus_track(csv, aspect, n, self.fps) if crop else None
        blur = FaceBlur() if blur_faces else None
        i = -1
        for t, cam, people, events, mon in run(video, csv, aspect, poly):
            i += 1
            cam = blur(cam, people, t) if blur else cam
            vbed = poly
            if crop:
                x0, cw = window(focus[min(i, len(focus) - 1)], cam.shape[1], cam.shape[0], crop)
                x0f, cwf = x0 / cam.shape[1], cw / cam.shape[1]
                cam = cam[:, x0:x0 + cw]
                people = [shift_person(p, x0f, cwf) for p in people]
                vbed = shift_poly(poly, x0f, cwf)
            if view is None:
                view = View(cam.shape[1], cam.shape[0], vbed, hold, solid)
            view.bed = vbed
            img = view.render(t, people, events, mon, dim(cam, 0.8))
            if t0 <= t <= t1:
                if label:
                    chip(img, label, 0, img.shape[1] - 10 - Text().width(label, 22) - 22,
                         img.shape[0] - 52, 22, Text())
                self.frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.t0 = t0

    def at(self, t):
        i = min(len(self.frames) - 1, max(0, int(t * self.fps)))
        return self.frames[i]


def decode(path):
    p = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-"], capture_output=True, check=True)
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, h, w, 3), fps


def grid(tiles, cols, gap=10):
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3), T.BG, np.uint8)
    for k, im in enumerate(tiles):
        r, c = divmod(k, cols)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = im
    return out


# ------------------------------------------------------------------ scenes
class Scenes:
    def __init__(self, short, tall=False, area_aspect=None):
        self.tall = tall  # 9:16: stack the grids
        R = os.path.join(BOARD, "caucafall_v3")
        print("preparing clips", file=sys.stderr)
        self.pipe, self.pipe_fps = decode(os.path.join(ROOT, "results", "explainers",
                                                       "pipeline-s06.mp4"))
        # six held-out falls, each from 4.5 s before its alert to 2.5 s after
        falls = [("S06_Fallleft", "Person 6, sideways"), ("S07_Fallbackwards", "Person 7, backwards"),
                 ("S08_Fallforward", "Person 8, forwards"), ("S09_Fallright", "Person 9, sideways"),
                 ("S10_Fallleft", "Person 10, sideways"), ("S07_Fallsitting", "Person 7, from a chair")]
        self.wall = []
        for clip, label in falls:
            alert = first_alert(os.path.join(R, clip + ".csv"))
            self.wall.append(Clip(os.path.join(CAUCA, clip + ".mp4"), os.path.join(R, clip + ".csv"),
                                  1.5, alert - 4.5, alert + 2.5, label=label, solid=False))
        kneel_alert = first_alert(os.path.join(R, "S10_Kneel.csv"))
        self.wrong = [Clip(os.path.join(CAUCA, "S09_Fallforward.mp4"),
                           os.path.join(R, "S09_Fallforward.csv"), 1.5, 0.8, 7.3),
                      Clip(os.path.join(CAUCA, "S10_Kneel.mp4"), os.path.join(R, "S10_Kneel.csv"),
                           1.5, kneel_alert - 4.5, kneel_alert + 1.0)]
        self.bed = Clip(os.path.join(STOCK, "4052924.mp4"), os.path.join(BOARD, "stock", "4052924.csv"),
                        1.778, 21.0, 27.6, bed="0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1",
                        crop=area_aspect if area_aspect and area_aspect < 1.5 else None, blur_faces=True)
        # the plot alone (explainers.py timeline --plot), set on this frame's own ground
        self.chart = Image.open(os.path.join(ROOT, "results", "explainers", "timeline-plot.png")).convert("RGBA")
        order = ["pipeline", "wall", "wrong", "rule", "bed", "numbers", "outro"]
        if short:
            order = ["pipeline", "wall", "wrong", "bed", "outro"]
        lengths = {"pipeline": len(self.pipe) / self.pipe_fps, "wall": 7.0, "wrong": 6.5,
                   "rule": 6.5, "bed": 6.6, "numbers": 9.0, "outro": 7.0}
        self.order = [(n, lengths[n]) for n in order]

    # each scene returns (picture RGB, title, caption)
    def pipeline(self, t):
        i = min(len(self.pipe) - 1, int(t * self.pipe_fps))
        # the source clip's own time: drop at 4.15 s, alert at 6.65 s
        src = t
        cap = ("Detector, then pose, both on the NPU" if src < 4.15 else
               "Hips drop past the line: the app starts checking" if src < 6.65 else
               f"Down for {N['hold_s']:.1f} seconds: fall alert, sent over MQTT")
        return self.pipe[i], "A fall alert from pose alone", cap

    def wall_(self, t):
        pic = grid([c.at(t) for c in self.wall], 2 if self.tall else 3)
        cap = ("CAUCAFall people 6 to 10, kept out of the tuning" if t < 4.5 else
               f"{N['held_caught']} of their falls alerted, {N['held_latency_s']:.1f} s after the fall (median)")
        return pic, "Falls the rules never saw", cap

    def wrong_(self, t):
        a, b = self.wrong[0].at(t), self.wrong[1].at(t)
        pic = grid([a, b], 1 if self.tall else 2)
        tx = Text()
        pic = cv2.cvtColor(pic, cv2.COLOR_RGB2BGR)
        dx, dy = (0, a.shape[0] + 10) if self.tall else (a.shape[1] + 10, 0)
        chip(pic, "Missed: lost mid-fall", 0, 14, 14 + 62, 24, tx)
        chip(pic, "False alert: kneeling", 0, dx + 14, dy + 14 + 62, 24, tx)
        pic = cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)
        cap = (f"{N['held_missed']} unseen falls missed; {N['held_false']} everyday clips raised a "
               "false alert")
        return pic, "What it gets wrong", cap

    def rule(self, t):
        pic = self.chart.copy()
        w, h = pic.size
        x = int(w * ease(t / 4.0))
        al = np.asarray(pic)[:, :, 3].copy()
        al[:, x:] = (al[:, x:] * 0.15).astype(np.uint8)      # revealed left to right
        pic.putalpha(Image.fromarray(al))
        cap = ("A fall: the hips drop, the person stays down" if t < 3.0 else
               "Bending over: tips past the line too, but the legs stay straight")
        return pic, "Why bending over is not a fall", cap

    def bed_(self, t):
        src = 21.0 + t
        cap = ("The bed zone: the mattress outline" if src < 23.16 else
               "Hips leave the zone: the bed-empty clock starts" if src < 26.16 else
               f"Empty for {N['bed_exit_s']:.0f} seconds: bed exit")
        return self.bed.at(t), "Bed exit", cap

    def numbers(self, t, size):
        """Two groups of bars on the ground (brand v4): the NPU bar leads in copper, the CPU
        bar in haze; no cards, a hairline between the groups."""
        W, H = size
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        u = W / 1440 if W >= 1080 else min(W / 1000, H / 900)
        pad, x1, x2 = 44 * u, 60 * u, W - 60 * u
        rows = [("RTMDet, one frame, inference only", [("NPU", N["rtmdet_npu_ms"], T.ACCENT, T.ACCENT),
                                                     (f"CPU, {N['cpu_threads']} threads", N["rtmdet_cpu_ms"],
                                                      T.HAZE, T.TEXT)],
                 "ms", N["rtmdet_cpu_ms"], 0.3),
                ("The whole app, end to end, 1080p", [("NPU", N["app_fps"], T.ACCENT, T.ACCENT),
                                                     ("CPU baseline", N["cpu_fps"], T.HAZE, T.TEXT)],
                 "FPS", N["app_fps"], 3.0)]
        ch = (H - 3 * 30 * u) / 2
        for k, (head, bars, unit, vmax, t0) in enumerate(rows):
            a = ease((t - t0) / FADE)
            y = 30 * u + k * (ch + 30 * u)
            col = lambda c: tuple(c) + (int(255 * a),)  # noqa: E731
            if k:
                d.rectangle([x1, y - 16 * u, x2, y - 16 * u + max(1, 2 * u)], fill=col(T.LINE))
            d.text((x1, y + 56 * u), head, font=font("Bold", 38 * u), fill=col(T.TEXT), anchor="ls")
            grow = ease((t - t0 - 0.4) / 1.4)
            bx1, bx2 = x1 + 330 * u, x2 - 220 * u
            for j, (name, v, fill, tcol) in enumerate(bars):
                cy = y + 110 * u + j * 110 * u
                bh = 56 * u
                d.text((x1, cy + bh / 2), name, font=font("SemiBold", 34 * u),
                       fill=col(T.TEXT if j == 0 else T.TEXT_2), anchor="lm")
                w = (bx2 - bx1) * v / vmax * grow
                if w >= 1:
                    d.rectangle([bx1, cy, bx1 + w, cy + bh], fill=col(fill))
                if grow > 0.05:
                    d.text((bx1 + w + 20 * u, cy + bh / 2), f"{v:.1f} {unit}", font=font("Bold", 40 * u),
                           fill=col(tcol), anchor="lm")
        cap = ("CPU governor pinned; NPU at the delegate's default clock" if t < 3.0 else
               f"CPU baseline: the same models on {N['cpu_threads']} threads, person crops only, no view")
        return img, "Measured on the board", cap

    def outro(self, t, size):
        """The closing card, on the ground (brand v4): the event the board sends on an ink
        plate, the title with its key phrase in copper, the repository."""
        W, H = size
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        u = min(W / 1440, H / 880) if W >= 1440 else min(W / 1200, H / 880)
        cx = W / 2

        def put(y, s, weight, sz, c, t0):
            a = ease((t - t0) / FADE)
            d.text((cx, y), s, font=font(weight, sz * u), anchor="mm", fill=tuple(c) + (int(255 * a),))

        put(H * 0.12, "What leaves the board", "SemiBold", 34, T.TEXT_2, 0.0)
        a = ease(t / FADE)
        line = '{"event": "fall", "track": 2, "t": 6.65, "trigger": "drop", "since_drop_s": 2.5}'
        f = font("Medium", 26 * u)
        tw = f.getlength(line)
        y = H * 0.22
        d.rectangle([cx - tw / 2 - 30 * u, y - 36 * u, cx + tw / 2 + 30 * u, y + 36 * u],
                    fill=T.INK + (int(255 * a),), outline=T.LINE + (int(255 * a),), width=max(1, round(2 * u)))
        put(y, line, "Medium", 26, T.TEXT, 0.0)
        put(H * 0.33, "JSON over MQTT. No images, no camera footage kept.", "SemiBold", 32, T.TEXT_2, 0.6)
        put(H * 0.52, "Catch falls and bed exits", "ExtraBold", 72, T.TEXT, 1.4)
        put(H * 0.61, "without showing the patient", "ExtraBold", 72, T.ACCENT, 1.4)
        put(H * 0.71, "Qualcomm IMSDK on the Dragonwing IQ-9075", "SemiBold", 36, T.TEXT_2, 1.8)
        put(H * 0.82, REPO, "Bold", 34, T.TEXT, 2.2)
        # the datasets' credits: CC BY 4.0 asks for one wherever the frames are shown
        put(H * 0.90, "Footage: CAUCAFall (Eraso et al., CC BY 4.0), overlays added; Pexels", "SemiBold", 26,
            T.TEXT_2, 2.6)
        put(H * 0.945, "A demo, not a medical device. Simulated falls, no patients.", "SemiBold", 26,
            T.TEXT_2, 2.6)
        return img, None, None

    def scene(self, name, t, area):
        if name in ("numbers", "outro"):
            return getattr(self, name)(t, area)
        return getattr(self, {"wall": "wall_", "wrong": "wrong_", "bed": "bed_"}.get(name, name))(t)

    def duration(self):
        return sum(length for _, length in self.order)


def first_alert(csv):
    from keypoints import read_csv
    from rules import Monitor
    mon = Monitor()
    for _, t, ps in read_csv(csv, 1.5):
        for e in mon.update(t, ps):
            if e["event"] == "fall":
                return e["t"]
    raise SystemExit(f"no alert in {csv}")


# ------------------------------------------------------------------ layout
def compose(sc, fmt, T_):
    (W, H), top, bottom, safe = FORMATS[fmt]
    sx0, sy0, sx1, sy1 = safe
    SW, SH = sx1 - sx0, sy1 - sy0
    t = T_
    for name, length in sc.order:
        if t < length:
            break
        t -= length
    area = (SW, SH - top - bottom) if name != "outro" else (SW, SH)
    pic, title, cap = sc.scene(name, t, area)
    ground = T.ground(W, H, "low")
    img = ground.copy()
    if isinstance(pic, Image.Image):       # a card or chart drawn on transparent: onto the ground
        if name == "rule":        # the plot: fit and center in the picture area
            aw, ah = area
            k = min(aw / pic.width, ah / pic.height)
            pic = pic.resize((int(pic.width * k), int(pic.height * k)), Image.LANCZOS)
            img.paste(pic, (sx0 + (SW - pic.width) // 2, sy0 + top + (ah - pic.height) // 2), pic)
        else:
            img.paste(pic, (sx0, sy0 + (0 if name == "outro" else top)), pic)
    else:
        aw, ah = area
        ph, pw = pic.shape[:2]
        s = min(aw / pw, ah / ph)
        im = Image.fromarray(pic).resize((int(pw * s), int(ph * s)), Image.LANCZOS)
        x, y = sx0 + (SW - im.width) // 2, sy0 + top + (ah - im.height) // 2
        img.paste(im, (x, y))
        ImageDraw.Draw(img).rectangle((x - 1, y - 1, x + im.width, y + im.height), outline=T.LINE)
    d = ImageDraw.Draw(img)
    u = H / 1080 if fmt in ("16x9", "4x3") else W / 1080
    tsize = 52 if fmt in ("16x9", "4x3") else 64
    csize = 30 if fmt in ("16x9", "4x3") else 40
    if title:
        f = font("ExtraBold", tsize * u)
        while f.getlength(title) > SW - 60 * u:   # long titles shrink to fit the safe area
            f = font("ExtraBold", f.size - 2)
        d.text((sx0 + SW / 2, sy0 + top * 0.58), title, font=f, fill=T.TEXT, anchor="mm")
    if cap:
        _wrap(d, cap, SW, sy1 - bottom + bottom * 0.45, font("SemiBold", csize * u), T.TEXT,
              SW - 200 * u, sx0)      # clear of the corner mark
    out = np.asarray(img).astype(np.float32)
    fade = min(1.0, t / FADE, (length - t) / FADE)
    if fade < 1.0:          # fade through the bare ground
        g = np.asarray(ground).astype(np.float32)
        out = g + (out - g) * max(0.0, fade)
    # the mark on the ground, bottom-right of the safe area (bone at 85 %); after the fade,
    # so every frame carries it
    img = Image.fromarray(out.astype(np.uint8))
    m = round(0.03 * min(W, H))
    T.paste_mark(img, sx1 - m, sy1 - m, frame=(W, H))
    return np.asarray(img)


def safe_overlay(img, fmt):
    """The platform safe area drawn on a still, to check a frame before export."""
    (W, H), _, _, (x0, y0, x1, y1) = FORMATS[fmt]
    im = Image.fromarray(img).convert("RGBA")
    o = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(o)
    for box in ((0, 0, W, y0), (0, y1, W, H), (0, y0, x0, y1), (x1, y0, W, y1)):
        if box[2] > box[0] and box[3] > box[1]:
            d.rectangle(box, fill=T.ALERT + (70,))
    d.rectangle((x0, y0, x1 - 1, y1 - 1), outline=T.ALERT + (255,), width=3)
    return np.asarray(Image.alpha_composite(im, o).convert("RGB"))


def _wrap(d, s, W, y, f, col, maxw, x0=0):
    # a number keeps its unit on the same line: "2.5 s", "26.2 s", "4.1 px"
    s = re.sub(r"(\d) (s|px|ms|FPS|of)\b", lambda m: m.group(1) + "\x00" + m.group(2), s)
    words, lines, cur = [w.replace("\x00", " ") for w in s.split(" ")], [], ""
    for w in words:
        if f.getlength((cur + " " + w).strip()) > maxw:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    lh = f.size * 1.3
    for k, line in enumerate(lines):
        d.text((x0 + W / 2, y + (k - (len(lines) - 1) / 2) * lh), line, font=f, fill=col, anchor="mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", choices=FORMATS, default="4x3")
    ap.add_argument("--short", action="store_true", help="the cut for Shorts, Reels and TikTok")
    ap.add_argument("--preview", type=float, nargs="*", help="write PNG stills at these times instead")
    ap.add_argument("--safe", action="store_true", help="draw the platform safe area on the stills")
    a = ap.parse_args()
    (W, H), top, bottom, (x0, y0, x1, y1) = FORMATS[a.format]
    sc = Scenes(a.short, a.format == "9x16", (x1 - x0) / (y1 - y0 - top - bottom))
    (W, H), _, _, _ = FORMATS[a.format]
    if a.preview is not None:
        stem = os.path.splitext(a.out)[0]
        for T_ in a.preview:
            path = f"{stem}_{T_:04.1f}s.png"
            fr = compose(sc, a.format, T_)
            Image.fromarray(safe_overlay(fr, a.format) if a.safe else fr).save(path)
            print(path)
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    enc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r",
         str(FPS), "-i", "-", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
         "-map", "0:v", "-map", "1:a", "-shortest", "-c:v", "libx264", "-threads", "4", "-preset", "slow", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", a.out],
        stdin=subprocess.PIPE)
    n = int(sc.duration() * FPS)
    for k in range(n):
        enc.stdin.write(compose(sc, a.format, k / FPS).tobytes())
    enc.stdin.close()
    enc.wait()
    print(a.out, f"{n} frames, {n / FPS:.1f} s")


if __name__ == "__main__":
    main()
