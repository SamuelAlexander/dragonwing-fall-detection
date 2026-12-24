#!/usr/bin/env python3
"""Short explainer films mined from the datasets, every picture a recorded run re-drawn.

    .venv/bin/python scripts/media_films.py FILM [--shape 16x9 4x3 4x5 9x16] [--out media/films]
        [--preview T ...] [--safe]

FILM is one of:

  sees      what the model sees: RTMDet's boxes, the crop HRNet gets, its 17 heat maps, the
            keypoints (the same w8a8 models run on a computer, CAUCAFall subject 6)
  rules     fall or everyday move: subject 6 falling, picking something up, sitting down
            and kneeling, with the two measures and the down clock
  bed       bed exit step by step (Pexels 4052924): hips in the zone, the edge warning,
            the bed-empty clock, the exit; then getting into bed (Pexels 9057932)
  alert     what leaves the board: the privacy view beside the MQTT messages it publishes
  wall      every CAUCAFall clip, 50 falls then 50 everyday activities, with results
  gmdcsa    every GMDCSA-24 fall and everyday clip (set A), other rooms and people
  stock     the eight Pexels clips: four bed scenes with their zones, four floor activities
  failures  the misses and false alerts, one at a time, each with its cause

All keypoints are the board's (results/board/...) with the rules re-run on them, as
scripts/eval_clips.py does, except `sees`, which has to look inside the models. Every
result shown is checked against the eval CSVs before a frame is written. CAUCAFall close-ups
use the dataset's lossless PNG frames, unpacked from the zip into a cache; the walls use
the H.264 copies the board ran. 30 FPS, silent with a silent audio track, in four shapes:
16:9 1920x1080 (YouTube), 4:3 1440x1080 (README), 4:5 1080x1350 (feeds) and 9:16 1080x1920
(Reels, Shorts), each laid out again: clips re-framed on the people, grids re-laid, and on
9:16 everything inside the platforms' safe area. Output: media/films/FILM-SHAPE.mp4.
Needs the project's .venv and the datasets in ~/Datasets (results/explainers/README.md).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402
from explainers import (chip, dashed, dim, down_timer, main_person, measures,  # noqa: E402
                        skeleton)
from keypoints import NAMES, read_csv  # noqa: E402
from render_video import FFMPEG, _wrap, ease, font  # noqa: E402
from render_view import STATE_RGB, Text, View, tile_frame  # noqa: E402
from rules import BedParams, FallParams  # noqa: E402
from reframe import focus_track, shift_person, shift_poly, window  # noqa: E402
from run_rules import parse_poly  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD = os.path.join(ROOT, "results", "board")
DS = os.path.expanduser("~/Datasets")
CAUCA = os.path.join(DS, "caucafall", "h264")
CAUCA_ZIP = os.path.join(DS, "caucafall", "Dataset CAUCAFall.zip")
GMDCSA = glob.glob(os.path.join(DS, "gmdcsa24", "ekramalam-*"))
STOCK = os.path.join(DS, "fall-stock")
CACHE = os.path.expanduser("~/Library/Caches/fall-detection-films")
FPS = 30
# Every film in four shapes (media skill, 2026-12-10). Each shape: frame size, title band,
# caption band, and the safe area that titles, captions and pictures stay inside: Reels and
# Shorts cover 220 px at the top, 440 at the bottom, 60 left and 140 right with buttons.
SHAPES = {
    "16x9": ((1920, 1080), 130, 120, (0, 0, 1920, 1080)),
    "4x3": ((1440, 1080), 120, 120, (0, 0, 1440, 1080)),
    "4x5": ((1080, 1350), 170, 200, (0, 0, 1080, 1350)),
    "9x16": ((1080, 1920), 150, 220, (60, 220, 940, 1480)),
}
SHAPE = W = H = TOP = BOT = SX = SY = SW = SH = AW = AH = None
AREA = NARROW = None


def set_shape(name):
    """Set the frame globals every scene reads. NARROW: the picture's room is about square
    or taller, so clips are re-framed on the people and grids re-laid."""
    global SHAPE, W, H, TOP, BOT, SX, SY, SW, SH, AW, AH, AREA, NARROW
    (W, H), TOP, BOT, (x0, y0, x1, y1) = SHAPES[name]
    SHAPE, SX, SY, SW, SH = name, x0, y0, x1 - x0, y1 - y0
    AW, AH = SW, SH - TOP - BOT
    AREA = (AW, AH)
    NARROW = AW / AH < 1.3


set_shape("16x9")
FADE = 0.3
FP = FallParams()
ACTION = {"Fallbackwards": "Fall backwards", "Fallforward": "Fall forward", "Fallleft": "Fall left",
          "Fallright": "Fall right", "Fallsitting": "Fall sitting", "Hop": "Hop", "Kneel": "Kneel",
          "Pickupobject": "Pick up object", "Sitdown": "Sit down", "Walk": "Walk"}
BED_4052924 = "0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1"


# ------------------------------------------------------------------ sources
def cauca_png(clip):
    """CAUCAFall clip as the dataset's lossless PNG frames, re-encoded near-lossless into a
    cache (the board's H.264 copies are softer). Same frames, same order: PNG n is frame n-1."""
    out = os.path.join(CACHE, clip + ".mp4")
    if os.path.exists(out):
        return out
    subj, act = clip.split("_", 1)
    folder = f"Dataset CAUCAFall/CAUCAFall/Subject.{int(subj[1:])}/{ACTION[act]}/"
    tmp = os.path.join(CACHE, clip)
    os.makedirs(tmp, exist_ok=True)
    with zipfile.ZipFile(CAUCA_ZIP) as z:
        names = sorted(n for n in z.namelist() if n.startswith(folder) and n.endswith(".png"))
        for k, n in enumerate(names):
            with open(os.path.join(tmp, f"{k:05d}.png"), "wb") as f:
                f.write(z.read(n))
    subprocess.run([FFMPEG, "-v", "error", "-y", "-framerate", "20", "-i",
                    os.path.join(tmp, "%05d.png"), "-c:v", "libx264", "-threads", "4", "-crf", "10", "-preset", "fast",
                    "-pix_fmt", "yuv444p", out], check=True)
    for f in glob.glob(os.path.join(tmp, "*.png")):
        os.remove(f)
    os.rmdir(tmp)
    return out


def gmdcsa_video(clip):
    s, kind, n = clip.split("_")
    return os.path.join(GMDCSA[0], f"Subject {s[1:]}", kind, f"{n}.mp4")


def stock_video(clip):
    h = os.path.join(STOCK, "h264", clip + ".mp4")
    return h if os.path.exists(h) else os.path.join(STOCK, clip + ".mp4")


def eval_rows(path, key="clip"):
    with open(path, newline="") as f:
        return {r[key]: r for r in csv.DictReader(f)}


# ------------------------------------------------------------------ a clip, drawn
class Drawn:
    """Run the rules over a clip once and keep every frame drawn by `draw`, plus what the
    rules decided: the events, and for each frame the worst state."""

    def __init__(self, video, csv_path, aspect, draw, bed=None, t0=0.0, t1=1e9, size=None,
                 rules_from=0.0, crop=None, solid=False):
        """rules_from: the rules see no frame before this time, as eval_clips.py's start_s.
        solid: the alert as the one solid chip (a clip alone in the frame); False for a tile.
        crop: re-frame to this width:height with a window that follows the people (the rules
        still see the whole frame; only the drawing is shifted)."""
        self.frames, self.states, self.times, self.events = [], [], [], []
        self.fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 20.0
        if self.fps > 59:   # GMDCSA's files claim 60 FPS and hold about 30
            n = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = 30.0 if n else self.fps
        poly = parse_poly(bed) if bed else None
        view = None
        rank = {"idle": 0, "candidate": 1, "fallen": 2}
        last_t = 0.0
        if crop and crop > aspect * 0.97:
            crop = None
        focus = None
        if crop:
            n = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT))
            focus = focus_track(csv_path, aspect, max(n, 1), self.fps)
        i = -1
        for t, cam, people, events, mon in run_from(video, csv_path, aspect, poly, rules_from):
            i += 1
            self.events += events
            if crop:
                x0, cw = window(focus[min(i, len(focus) - 1)], cam.shape[1], cam.shape[0], crop)
                x0f, cwf = x0 / cam.shape[1], cw / cam.shape[1]
                cam = cam[:, x0:x0 + cw]
                people = [shift_person(p, x0f, cwf) for p in people]
                vpoly = shift_poly(poly, x0f, cwf)
            else:
                vpoly = poly
            if view is None:
                view = View(cam.shape[1], cam.shape[0], vpoly, 4.0, solid)
            view.bed = vpoly
            last_t = t
            if not t0 <= t <= t1:
                view.render(t, people, events, mon)   # keep the banner's clock running
                continue
            img = draw(t, cam, people, events, mon, view)
            if size:
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            # kept as JPEG: a few hundred full-size frames per clip would need gigabytes
            self.frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])[1])
            st = max([rank.get(mon.tracks[p.track].state, 0) for p in people
                      if p.track in mon.tracks] or [0])
            self.states.append(st)
            self.times.append(t)
        self.t0 = self.times[0] if self.times else 0.0
        self.end_t = last_t

    @property
    def length(self):
        return len(self.frames) / self.fps

    def index(self, t):
        return min(len(self.frames) - 1, max(0, int(t * self.fps)))

    def rgb(self, k):
        return cv2.cvtColor(cv2.imdecode(self.frames[k], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def at(self, t):
        return self.rgb(self.index(t))

    def first(self, kind):
        return next((e["t"] for e in self.events if e["event"] == kind), None)


def run_from(video, csv_path, aspect, bed, t_start):
    """Like explainers.run, except that the rules see no frame before t_start."""
    from rules import Monitor
    mon = Monitor(bed=BedParams(bed) if bed else None)
    by_frame = {fr: (t, ps) for fr, t, ps in read_csv(csv_path, aspect)}
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    i = -1
    while True:
        ok, cam = cap.read()
        if not ok:
            break
        i += 1
        t, people = by_frame.get(i, (i / fps, []))
        events = mon.update(t, people) if t >= t_start else []
        yield t, cam, people, events, mon
    cap.release()


def tile_draw(lw):
    """Small wall tiles: camera dimmed, skeletons only (drawn thick, the tile shrinks them)."""
    def f(t, cam, people, events, mon, view):
        im = dim(cam, 0.75)
        for p in people:
            st = mon.tracks[p.track].state if p.track in mon.tracks else "idle"
            skeleton(im, p, STATE_RGB.get(st), lw, dots=False)
        return im
    return f


# ------------------------------------------------------------------ the film
class Film:
    def __init__(self):
        self.scenes = []   # (function(t) -> (RGB picture or None, caption), length, title)

    def add(self, fn, length, title):
        self.scenes.append((fn, length, title))

    @property
    def length(self):
        return sum(s[1] for s in self.scenes)

    def frame(self, T_):
        t = T_
        for fn, length, title in self.scenes:
            if t < length:
                break
            t -= length
        pic, cap = fn(t)
        # brand v4: the `low` ground round the pictures; the end card is drawn on it
        ground = T.ground(W, H, "low")
        img = ground.copy()
        if pic is not None:
            if pic.shape[:2] == (SH, SW):     # the end card, already on the ground
                img.paste(Image.fromarray(pic), (SX, SY))
            else:
                aw, ah = AREA
                ph, pw = pic.shape[:2]
                s = min(aw / pw, ah / ph, 1.0) if max(pw, ph) > 0 else 1
                im = Image.fromarray(pic)
                if s < 1.0:
                    im = im.resize((int(pw * s), int(ph * s)), Image.LANCZOS)
                x, y = SX + (aw - im.width) // 2, SY + TOP + (ah - im.height) // 2
                img.paste(im, (x, y))
                if (im.width, im.height) != (aw, ah):      # a single picture: a 1 px hairline
                    ImageDraw.Draw(img).rectangle((x - 1, y - 1, x + im.width, y + im.height), outline=T.LINE)
        d = ImageDraw.Draw(img)
        if title:
            f = font("ExtraBold", 54)
            while f.getlength(title) > SW - 60:
                f = font("ExtraBold", f.size - 2)
            d.text((SX + SW / 2, SY + TOP * 0.56), title, font=f, fill=T.TEXT, anchor="mm")
        if cap:
            cs = 34 if W > H else 36
            _wrap(d, cap, SW, SY + SH - BOT + BOT * 0.45, font("SemiBold", cs), T.TEXT,
                  SW - 200, SX)       # clear of the corner mark
        out = np.asarray(img).astype(np.float32)
        a = min(1.0, t / FADE, (length - t) / FADE)
        if a < 1.0:       # fade through the bare ground
            g = np.asarray(ground).astype(np.float32)
            out = g + (out - g) * max(0.0, a)
        # the mark on the ground, bottom-right of the safe area (bone at 85 %); after the
        # fade, so every frame carries it
        img = Image.fromarray(out.astype(np.uint8))
        m = round(0.03 * min(W, H))
        T.paste_mark(img, SX + SW - m, SY + SH - m, frame=(W, H))
        return np.asarray(img)

    def write(self, path, preview=None, safe=False):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if preview is not None:
            stem = os.path.splitext(path)[0]
            for T_ in preview:
                p = f"{stem}_{T_:04.1f}s.png"
                fr = self.frame(T_)
                if safe:
                    fr = safe_overlay(fr)
                Image.fromarray(fr).save(p)
                print(p)
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        enc = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i",
             "anullsrc=channel_layout=stereo:sample_rate=48000", "-map", "0:v", "-map", "1:a",
             "-shortest", "-c:v", "libx264", "-threads", "4", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", path], stdin=subprocess.PIPE)
        n = int(self.length * FPS)
        for k in range(n):
            enc.stdin.write(self.frame(k / FPS).tobytes())
        enc.stdin.close()
        enc.wait()
        print(path, f"{n} frames, {n / FPS:.1f} s")


def safe_overlay(img):
    """The platform safe area drawn on a still, to check a frame before export."""
    im = Image.fromarray(img).convert("RGBA")
    o = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(o)
    x0, y0, x1, y1 = SX, SY, SX + SW, SY + SH
    for box in ((0, 0, W, y0), (0, y1, W, H), (0, y0, x0, y1), (x1, y0, W, y1)):
        if box[2] > box[0] and box[3] > box[1]:
            d.rectangle(box, fill=T.ALERT + (70,))
    d.rectangle((x0, y0, x1 - 1, y1 - 1), outline=T.ALERT + (255,), width=3)
    return np.asarray(Image.alpha_composite(im, o).convert("RGB"))


def canvas(w=None, h=None):
    """A picture's room (BGR): the frame's ground under it when it fills the room, so tiles
    sit on the ground (brand v4); ink otherwise."""
    if (w or AW, h or AH) == (AW, AH):
        g = T.ground(W, H, "low").crop((SX, SY + TOP, SX + AW, SY + TOP + AH))
        return cv2.cvtColor(np.asarray(g), cv2.COLOR_RGB2BGR)
    return np.full((h or AH, w or AW, 3), T.bgr(T.INK), np.uint8)


def fit(w_over_h, aw=None, ah=None):
    """The largest (w, h) of this aspect inside the box (the picture's room by default)."""
    aw, ah = aw or AW, ah or AH
    return (aw, int(aw / w_over_h)) if aw / ah < w_over_h else (int(ah * w_over_h), ah)


def reframed(src_aspect, aw=None, ah=None):
    """(size, crop) for one clip filling a box: re-framed on the people when the box is
    narrower than the footage, else the whole frame fitted in."""
    aw, ah = aw or AW, ah or AH
    if aw / ah < src_aspect * 0.97:
        return (aw, ah), aw / ah
    return fit(src_aspect, aw, ah), None


def paste(dst, src, x, y):
    h, w = src.shape[:2]
    dst[y:y + h, x:x + w] = src


def badge(img, text, fill, x, y, size, tx, anchor_right=False):
    """A result label on footage (brand v4): an ink plate with bone text; an alert result
    (fill ALERT_FILL) gets a small red square before its words, never a red fill."""
    if text.isupper():
        text = text.capitalize()          # sentence case (brand v4)
    if fill in (T.ALERT_FILL, T.ALERT):
        w, h = tx.plate_size([("\u25A0 " + text, "Bold", T.TEXT)], size)
        x0 = x - w if anchor_right else x
        x0, y0, w, h = tx.plate(img, x0, y, [(text, "Bold", T.TEXT)], size)
        # the swatch: re-draw the plate wider with a square in the alert red at its left
        sq = round(size * 0.62)
        pad = round(size * 0.46)
        x1 = max(0, x0 - sq - round(size * 0.3))
        cv2.rectangle(img, (x1, y0), (x0, y0 + h - 1), T.bgr(T.INK), -1)
        cy = y0 + h // 2
        cv2.rectangle(img, (x1 + pad, cy - sq // 2), (x1 + pad + sq, cy - sq // 2 + sq), T.bgr(T.ALERT), -1)
        return
    tx.plate(img, x, y, [(text, "Bold", T.TEXT)], size, right=anchor_right)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ================================================================== sees
def heat_rgb(h):
    """Heat values 0..1 to a ramp in the footage colors (brand v4): ink, deep aqua, aqua,
    bone. Never the copper accent on footage."""
    stops = np.array([0, 0.35, 0.7, 1.0], np.float32)
    cols = np.array([T.INK, (0, 150, 172), T.AQUA, T.TEXT], np.float32)
    v = np.clip(h, 0, 1)[..., None]
    out = np.zeros(h.shape + (3,), np.float32)
    for i in range(3):
        a, b = stops[i], stops[i + 1]
        w = np.clip((v - a) / (b - a), 0, 1)
        inside = (v >= a) & (v <= b) if i < 2 else (v >= a)
        seg = cols[i] + (cols[i + 1] - cols[i]) * w
        out = np.where(inside, seg, out)
    return out.astype(np.uint8)  # RGB


def over(base_rgb, heat, k=0.85):
    """Heat (0..1, any size) laid over an RGB picture, strongest where the heat is."""
    hh = cv2.resize(heat, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    col = heat_rgb(hh).astype(np.float32)
    a = np.clip(hh * 1.6, 0, 1)[..., None] * k
    return (base_rgb.astype(np.float32) * (1 - a) + col * a).astype(np.uint8)


JOINT = {n: n.replace("_", " ") for n in NAMES}


def film_sees():
    import pose_ref as P
    clip = "S06_Fallforward"
    video = cauca_png(clip)
    det, pose = P.Model(P.RTMDET), P.Model(P.HRNET)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    rows = []   # per frame: rgb, boxes, scores, (crop, heat, kps, region) of the top person
    cached = os.path.join(CACHE, clip + "_sees.pkl")
    if os.path.exists(cached):
        import pickle
        with open(cached, "rb") as f:
            rows = pickle.load(f)
        cap.release()
    fresh = not rows
    while fresh:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, scores = P.detect(det, rgb, 0.05)
        top = None
        keep = scores >= 0.25
        if keep.any():
            i = int(np.argmax(np.where(keep, scores, -1)))
            M, region = P.crop_affine(boxes[i])
            crop = cv2.warpAffine(rgb, M, (P.IN_W, P.IN_H), flags=cv2.INTER_LINEAR)
            heat = pose(crop)["heatmaps"]
            top = (i, crop, heat, P.decode(heat, region), region)
        rows.append((rgb, boxes, scores, top))
    if not os.path.exists(cached):
        import pickle
        with open(cached, "wb") as f:
            pickle.dump(rows, f)
    print(f"sees: {len(rows)} frames run through RTMDet and HRNet on the CPU", file=sys.stderr)
    tx = Text()
    # camera frames drawn at 1.6x (720x480 -> 1152x768), or as tall as the room when the
    # shape is narrow and the frame is re-framed on the person
    S = AH / 480 if NARROW else 1.6
    # where the person is, per frame, for re-framing: the pose crop's center, held and eased
    cxs = np.array([(r[3][4][0] + r[3][4][2] / 2) / 720 if r[3] else np.nan for r in rows])
    if np.isnan(cxs).all():
        cxs[:] = 0.5
    ok_ = ~np.isnan(cxs)
    cxs = np.interp(np.arange(len(cxs)), np.flatnonzero(ok_), cxs[ok_])
    k_ = max(1, int(fps))
    CX = np.convolve(np.pad(cxs, (k_, k_), mode="edge"), np.ones(2 * k_ + 1) / (2 * k_ + 1), "valid")

    def place(im, k, aw, ah):
        """A camera picture fitted into aw x ah, cut to that shape around the person first
        when the box is narrower than the frame."""
        h, w = im.shape[:2]
        if aw / ah < w / h * 0.97:
            cw = int(h * aw / ah)
            x0 = int(np.clip(CX[k] * w - cw / 2, 0, w - cw))
            im = im[:, x0:x0 + cw]
        size = fit(im.shape[1] / im.shape[0], aw, ah)
        return cv2.resize(im, size, interpolation=cv2.INTER_AREA if size[0] < im.shape[1]
                          else cv2.INTER_CUBIC)

    def cam(k, boxes_too=True, skel=False, region=False, gray=False):
        """gray: also the boxes RTMDet scored 0.10 to 0.25, which the app drops."""
        rgb, boxes, scores, top = rows[k]
        im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, fx=S, fy=S,
                        interpolation=cv2.INTER_CUBIC)
        if boxes_too:
            for b, s in zip(boxes, scores):
                x1, y1, x2, y2 = (b * S).astype(int)
                if s >= 0.25:
                    L = max(14, int(0.2 * min(x2 - x1, y2 - y1)))
                    for (x, y, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1),
                                           (x2, y2, -1, -1)):
                        cv2.line(im, (x, y), (x + dx * L, y), T.bgr(T.TEXT), 4, cv2.LINE_AA)
                        cv2.line(im, (x, y), (x, y + dy * L), T.bgr(T.TEXT), 4, cv2.LINE_AA)
                    badge(im, f"person {s:.2f}", T.CARD, x1, max(0, y1 - 44), 22, tx)
                elif gray and s >= 0.10:
                    cv2.rectangle(im, (x1, y1), (x2, y2), T.bgr(T.TEXT_2), 2, cv2.LINE_AA)
                    tx.plate(im, x1, y1, [(f"{s:.2f}", "SemiBold", T.TEXT_2)], 20)
        if region and top:
            x0, y0, w, h = (np.array(top[4]) * S).astype(int)
            cv2.rectangle(im, (x0, y0), (x0 + w, y0 + h), T.bgr(T.INK), 7)
            cv2.rectangle(im, (x0, y0), (x0 + w, y0 + h), T.bgr(T.AZURE), 5)
        if skel and top:
            from keypoints import EDGES
            k_ = top[3]
            for a, b in EDGES:
                if k_[a, 2] > 0.1 and k_[b, 2] > 0.1:
                    cv2.line(im, tuple((k_[a, :2] * S).astype(int)), tuple((k_[b, :2] * S).astype(int)),
                             T.bgr(T.SIDE_L if a % 2 and b % 2 else T.SIDE_R if not a % 2 and not b % 2
                                   else T.TEXT), 4, cv2.LINE_AA)
            for j in range(17):
                if k_[j, 2] > 0.1:
                    cv2.circle(im, tuple((k_[j, :2] * S).astype(int)), 6, T.bgr(T.TEXT), -1, cv2.LINE_AA)
        return im

    def crop_big(k, h, heat=None, peaks=False):
        top = rows[k][3]
        if not top:
            return np.full((h, int(h * 0.75), 3), T.bgr(T.PANEL), np.uint8)
        crop = cv2.resize(top[1], (int(h * 0.75), h), interpolation=cv2.INTER_NEAREST)
        if heat is not None:
            crop = over((crop.astype(np.float32) * 0.45).astype(np.uint8), heat)
        im = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        if peaks:
            hm = top[2]
            hh, hw = hm.shape[:2]
            for j in range(17):
                py, px_ = divmod(int(hm[:, :, j].argmax()), hw)
                cx, cy = int((px_ + 0.5) * im.shape[1] / hw), int((py + 0.5) * im.shape[0] / hh)
                cv2.circle(im, (cx, cy), 7, T.bgr(T.TEXT), -1, cv2.LINE_AA)
                cv2.circle(im, (cx, cy), 9, T.bgr(T.BG), 2, cv2.LINE_AA)
        return im

    # the frame the step-by-step part freezes on: standing, before the fall
    K = int(3.0 * fps)
    film = Film()

    def s1(t):
        k = min(len(rows) - 1, int(t * fps))
        c = canvas()
        im = place(cam(k, gray=True), k, AW, AH)
        paste(c, im, (AW - im.shape[1]) // 2, (AH - im.shape[0]) // 2)
        cap_ = ("RTMDet looks at the whole frame and scores every box that might be a person"
                if t < 2.5 else "Boxes scoring 0.25 or more go on to the pose model; the gray ones are dropped")
        return to_rgb(c), cap_
    film.add(s1, 5.0, "1  Find the person")

    # two panels side by side: the camera (portrait-cut when narrow) and the 3:4 crop
    GAP = 40 if NARROW else 80
    A_CAM = 0.8 if NARROW else 1.5
    PH = min(768, AH - 40, int((AW - 40 - GAP) / (A_CAM + 0.75)))

    def pair(left, right):
        c = canvas()
        x = (AW - left.shape[1] - GAP - right.shape[1]) // 2
        y = (AH - PH) // 2
        paste(c, left, x, y)
        return c, x + left.shape[1] + GAP, y

    def s2(t):
        left = place(cam(K, boxes_too=True, region=True), K, int(A_CAM * PH), PH)
        crop = crop_big(K, PH)
        c, x, y = pair(left, crop)
        a = ease((t - 0.8) / 0.6)
        if a > 0:
            c[y:y + PH, x:x + crop.shape[1]] = (crop.astype(np.float32) * a + c[
                y:y + PH, x:x + crop.shape[1]] * (1 - a)).astype(np.uint8)
            chip(c, "192 x 256 pixels", 0, x + 12, y + 12, 24, tx)
        cap_ = ("The box, padded by a quarter, is cut out of the frame..." if t < 2.5 else
                "...and scaled to 192 x 256 pixels: all the pose model ever sees of the person")
        return to_rgb(c), cap_
    film.add(s2, 5.5, "2  Cut out the person")

    def s3(t):
        c = canvas()
        top = rows[K][3]
        cols, gap, lab = (6, 10, 28) if NARROW else (9, 12, 30)
        nr = (18 + cols - 1) // cols
        tw = (AW - 60 - (cols - 1) * gap) // cols
        th = min(int(tw / 0.75), (AH - nr * (lab + gap)) // nr)
        tw = int(th * 0.75)
        lsize = 20 if tw >= 170 else 16
        x00 = (AW - cols * tw - (cols - 1) * gap) // 2
        y0 = (AH - nr * (th + lab) - (nr - 1) * gap) // 2
        base = (top[1].astype(np.float32) * 0.35).astype(np.uint8)
        for j in range(18):
            r, cc = divmod(j, cols)
            x, y = x00 + cc * (tw + gap), y0 + r * (th + lab + gap)
            if j == 0:
                im = cv2.cvtColor(cv2.resize(top[1], (tw, th), interpolation=cv2.INTER_NEAREST),
                                  cv2.COLOR_RGB2BGR)
                name = "input"
            else:
                if t < 0.4 + (j - 1) * 0.12:
                    continue
                hm = top[2][:, :, j - 1]
                im = cv2.cvtColor(over(cv2.resize(base, (tw, th), interpolation=cv2.INTER_NEAREST),
                                       hm / max(hm.max(), 1e-6)), cv2.COLOR_RGB2BGR)
                name = JOINT[NAMES[j - 1]]
            paste(c, im, x, y)
            tx.put(c, name, (x + tw // 2, y + th + 4), lsize, T.TEXT_2, "SemiBold", "ma")
        cap_ = ("HRNet answers with 17 heat maps, one per joint, each 48 x 64" if t < 3.5 else
                "Bright where the model thinks the joint is")
        return to_rgb(c), cap_
    film.add(s3, 6.5, "3  One heat map per joint")

    def s4(t):
        top = rows[K][3]
        hm = top[2].max(axis=2)
        left = crop_big(K, PH, heat=hm / max(hm.max(), 1e-6), peaks=t > 1.0)
        right = place(cam(K, boxes_too=False, skel=t > 2.0), K, int(A_CAM * PH), PH)
        c, x, y = pair(left, right)
        paste(c, right, x, y)
        cap_ = ("The peak of each map is a keypoint..." if t < 2.0 else
                "...mapped back from the crop to the frame: 17 points, joined into a skeleton")
        return to_rgb(c), cap_
    film.add(s4, 5.5, "4  Peaks become keypoints")

    # the whole clip, the three views side by side
    def s5(t):
        k = min(len(rows) - 1, int(t * fps))
        c = canvas()
        gap = 30
        # narrow: the camera cut to 3:4 beside the heat maps (the crop is under the heat)
        a_cam = 0.75 if NARROW else 1.5
        n_crops = 1 if NARROW else 2
        h = min(600 if not NARROW else 9999, AH - 120,
                int((AW - 40 - n_crops * gap) / (a_cam + 0.75 * n_crops)))
        a = place(cam(k, boxes_too=True, skel=True), k, int(h * a_cam), h)
        top = rows[k][3]
        b = crop_big(k, h)
        hm = top[2].max(axis=2) if top else None
        cc = crop_big(k, h, heat=hm / max(hm.max(), 1e-6) if top else None)
        panels = ([(a, "Camera"), (cc, "What HRNet answers")] if NARROW else
                  [(a, "Camera"), (b, "What HRNet gets"), (cc, "What HRNet answers")])
        x = (AW - sum(im.shape[1] for im, _ in panels) - (len(panels) - 1) * gap) // 2
        y = (AH - h) // 2 + 28
        for n, (im, lab) in enumerate(panels, 1):
            paste(c, im, x, y)
            chip(c, lab, 0, x, y - 56, 24, tx)
            x += im.shape[1] + gap
        tt = k / fps
        cap_ = ("Standing: one sharp peak per joint" if tt < 4.0 else
                "On the floor: the same crop and 17 maps follow the body down" if tt < 7.5 else
                "Same w8a8 models as the board, run on a computer to look inside")
        return to_rgb(c), cap_
    film.add(s5, len(rows) / fps + 1.0, "Through the fall")
    return film


# ================================================================== rules
def film_rules():
    R = os.path.join(BOARD, "caucafall_v3")
    ev = eval_rows(os.path.join(ROOT, "results", "caucafall", "eval.csv"))
    tx = Text()
    clips = [("S06_Fallforward", "Fall forward"), ("S06_Pickupobject", "Picking something up"),
             ("S06_Sitdown", "Sitting down"), ("S06_Kneel", "Kneeling")]
    th = (AH - 16) // 2
    tw = min(int(th * 1.5), (AW - 16) // 2)
    crop = tw / th if tw / th < 1.45 else None

    def draw(t, cam, people, events, mon, view):
        H_ = cam.shape[0]
        img = view.render(t, people, events, mon, dim(cam, 0.75))
        p = main_person(people, mon)
        if p:
            measures(img, p, mon, tx, H_ / 480)
        down_timer(img, mon, people, tx, H_ / 480)
        return img

    drawn = []
    for clip, label in clips:
        d = Drawn(cauca_png(clip), os.path.join(R, clip + ".csv"), 1.5, draw, size=(tw, th),
                  crop=crop, solid=True)
        alerted = d.first("fall") is not None
        want = ev[clip]["result"] == "ok" and ev[clip]["expect"] == "fall"
        assert alerted == want, (clip, alerted, ev[clip])
        drawn.append((d, label, alerted))
    film = Film()
    L = max(d.length for d, _, _ in drawn) + 1.5

    def s(t):
        c = canvas()
        x0 = (AW - 2 * tw - 16) // 2
        for n, (d, label, alerted) in enumerate(drawn):
            r, cc = divmod(n, 2)
            x, y = x0 + cc * (tw + 16), r * (th + 16)
            fr = d.at(t).copy()
            fr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            chip(fr, label, 0, 10, th - 50, 22, tx)
            if t > d.length:
                badge(fr, "ALERT" if alerted else "NO ALERT", T.ALERT_FILL if alerted else T.CARD,
                      tw - 12, th - 50, 22, tx, anchor_right=True)
            paste(c, fr, x, y)
        cap_ = ("Two measures: how far the hips dropped in 1.5 s, and how far the torso leans" if t < 3.5
                else "Past a line, the clock starts: still down after 2.5 s is a fall" if t < 7.0
                else "Bending, sitting and kneeling each start a check, then stay on their feet "
                     "or get back up: all clear again")
        return to_rgb(c), cap_
    film.add(s, L, "Fall or everyday move?")
    return film


# ================================================================== bed
def bed_panel(img, mon, t, scale, tx):
    """Top right: where the rules think the bed's occupant is, and the bed-empty clock."""
    if mon.bp is None:
        return
    bp = mon.bp
    state = {"in": "IN BED", "edge": "ON THE EDGE", "out": "OUT OF BED"}[mon.bed]
    need = bp.missing_s if mon.bed_lying else bp.exit_hold_s
    el = mon.empty.elapsed(t) if mon.bed in ("in", "edge") else 0.0
    size, pad = round(18 * scale), round(12 * scale)
    w = round(300 * scale)
    x, y = img.shape[1] - w - pad, pad + round(40 * scale)
    h = size * 2 + pad * 4 + round(8 * scale)
    cv2.rectangle(img, (x, y), (x + w, y + h), T.bgr(T.CARD), -1)
    tx.put(img, "Bed", (x + pad, y + pad), size, T.TEXT_2, "SemiBold")
    tx.put(img, state, (x + w - pad, y + pad), size, T.TEXT, "Bold", "ra")
    yy = y + pad * 2 + size
    lab = f"empty {el:.1f} of {need:.0f} s" if mon.bed in ("in", "edge") else "empty clock off"
    tx.put(img, lab, (x + pad, yy), size, T.WARN if el > 0 else T.TEXT_2, "Bold" if el > 0 else "SemiBold")
    by = yy + size + pad // 2
    bh = max(3, round(5 * scale))
    cv2.rectangle(img, (x + pad, by), (x + w - pad, by + bh), T.bgr(T.LINE), -1)
    if el > 0:
        cv2.rectangle(img, (x + pad, by), (x + pad + int((w - 2 * pad) * min(1, el / need)),
                                          by + bh), T.bgr(T.WARN), -1)


def ui_scale(cam):
    """Panel scale for one clip filling the picture: by height, a third smaller when the
    frame was cut to about square, so the panels don't cover the person."""
    return cam.shape[0] / 480 * (0.7 if cam.shape[1] < cam.shape[0] * 1.3 else 1.0)


def hips_dot(img, people, mon, scale):
    H_, W_ = img.shape[:2]
    for p in people:
        if p.hip is None or mon.bp is None:
            continue
        from analytics import point_in_polygon
        inside = point_in_polygon(getattr(p, "orig", p).hip, mon.bp.polygon)
        c = (int(p.hip[0] * W_), int(p.hip[1] * H_))
        cv2.circle(img, c, round(11 * scale), T.bgr(T.BG), -1, cv2.LINE_AA)
        cv2.circle(img, c, round(8 * scale), T.bgr(T.TEXT if inside else T.TEXT_2), -1, cv2.LINE_AA)


def film_bed():
    tx = Text()
    film = Film()

    def draw(t, cam, people, events, mon, view):
        s = ui_scale(cam)
        img = view.render(t, people, events, mon, dim(cam, 0.8))
        hips_dot(img, people, mon, s)
        bed_panel(img, mon, t, s, tx)
        return img

    st = eval_rows(os.path.join(BOARD, "stock", "eval.csv"))
    size, crop = reframed(16 / 9)
    a = Drawn(stock_video("4052924"), os.path.join(BOARD, "stock", "4052924.csv"), 16 / 9, draw,
              bed=BED_4052924, size=size, crop=crop, solid=True)
    exit_t = a.first("bed-exit")
    assert exit_t is not None and f"bed-exit@{exit_t:.1f}" in st["4052924"]["events"], (exit_t, st["4052924"])
    fps = a.fps

    def part(t0, t1):
        i0, i1 = int(t0 * fps), int(t1 * fps)
        return lambda t: a.rgb(min(i1, i0 + int(t * fps), len(a.frames) - 1))

    p1 = part(0.0, 7.0)

    def s1(t):
        cap_ = ("The bed zone is drawn once, along the top of the mattress" if t < 3.0 else
                "Hips inside the zone: in bed, and the app watches for him to leave")
        return p1(t), cap_
    film.add(s1, 7.0, "Bed exit: in bed")

    p2 = part(20.5, 28.5)

    def s2(t):
        src = 20.5 + t
        cap_ = ("He stands: his hips leave the zone, and the bed counts as empty" if src < exit_t - 2.0
                else "Empty for 3 seconds..." if src < exit_t else
                f"...BED EXIT at {exit_t:.1f} s, published over MQTT like a fall")
        return p2(t), cap_
    film.add(s2, 8.0, "Bed exit: leaving")

    b = Drawn(stock_video("9057932"), os.path.join(BOARD, "stock", "9057932.csv"), 16 / 9, draw,
              bed="0.39,0.55,1,0.55,1,1,0.26,1", size=size, crop=crop, solid=True)
    assert not b.first("bed-exit") and st["9057932"]["result"] == "ok"
    L = min(b.length, 14.0)

    def s3(t):
        cap_ = ("Getting into bed runs the other way: hips in for 5 s, then in bed" if t < L / 2 else
                "No exit, no alert")
        return b.at(t), cap_
    film.add(s3, L, "Getting into bed")
    return film


# ================================================================== alert
def film_alert():
    R = os.path.join(BOARD, "caucafall_v3")
    clip = "S06_Fallforward"
    msgs = []   # (t, topic, payload)

    def draw(t, cam, people, events, mon, view):
        msgs.append((t, "fall/room-1/tracks", json.dumps({"t": round(t, 3), "people": [
            {"track": p.track, "confidence": round(p.conf, 3),
             "box": [round(p.x, 4), round(p.y, 4), round(p.w, 4), round(p.h, 4)]} for p in people]})))
        for e in events:
            msgs.append((t, "fall/room-1/events", json.dumps(e)))
        return view.render(t, people, events, mon)   # the privacy view: no camera pixels

    # wide: the view on the left, the two topics on the right; narrow: the view on top
    PANELS = 340    # narrow: the height the two topics need under the view
    if NARROW:
        VH = min(AH - 50 - PANELS, int((AW - 20) / 1.5))
        VW = int(VH * 1.5)
    else:
        VW = min(900, AW // 2)
        VH = int(VW / 1.5)
    d = Drawn(os.path.join(CAUCA, clip + ".mp4"), os.path.join(R, clip + ".csv"), 1.5, draw,
              size=(VW, VH), solid=True)
    fall_t = d.first("fall")
    with open(os.path.join(BOARD, "mqtt", "events.jsonl")) as f:
        board_ev = json.loads(f.readline())
    assert abs(board_ev["t"] - fall_t) < 1e-6, (board_ev, fall_t)
    f_ = font("Medium", 20)
    ev_f = font("Bold", 21)
    head = font("SemiBold", 22)
    film = Film()

    def clip_line(line, ff, maxw):
        if ff.getlength(line) <= maxw:
            return line
        while ff.getlength(line + "…") > maxw:
            line = line[:-1]
        return line + "…"

    def wrap_payload(payload, ff, maxw):
        """An event on as many lines as it needs, broken after a comma."""
        out, line = [], ""
        for part in payload.split(", "):
            cand = part if not line else line + ", " + part
            if ff.getlength(cand) > maxw and line:
                out.append(line + ",")
                line = part
            else:
                line = cand
        return out + [line]

    def s(t):
        c = Image.fromarray(cv2.cvtColor(canvas(), cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(c)
        if NARROW:
            vx, vy = (AW - VW) // 2, 40
            x0, x1 = 10, AW - 10
            y0, y1 = vy + VH + 20, vy + VH + 20 + 170
            e1 = AH - 4
        else:
            vx, vy = 50, (AH - VH) // 2
            x0, x1 = 50 + VW + 40, AW - 50
            y0, y1 = vy - 50, vy + VH - 190
            e1 = vy + VH + 50
        c.paste(Image.fromarray(d.at(t)), (vx, vy))
        dr.rectangle([vx, vy, vx + VW, vy + VH], outline=T.LINE, width=2)
        dr.text((vx, vy - 40), "The privacy view the app draws", font=head, fill=T.TEXT_2)
        tt = d.times[d.index(t)]
        maxw = x1 - x0 - 48
        # every frame's message, scrolling
        dr.rectangle([x0, y0, x1, y1], fill=T.PETROL, outline=T.LINE, width=2)
        dr.text((x0 + 24, y0 + 18), "$ mosquitto_sub -t 'fall/room-1/tracks'", font=head, fill=T.TEXT_2)
        lines = [p for mt, topic, p in msgs if topic.endswith("tracks") and mt <= tt + 1e-6]
        lh = 29
        n = (y1 - y0 - 70) // lh
        y = y0 + 62
        for payload in lines[-n:]:
            dr.text((x0 + 24, y), clip_line(payload, f_, maxw), font=f_, fill=T.TEXT_2)
            y += lh
        # the events topic: empty until the fall
        e0 = y1 + 20
        dr.rectangle([x0, e0, x1, e1], fill=T.PETROL, outline=T.LINE, width=2)
        dr.text((x0 + 24, e0 + 18), "$ mosquitto_sub -t 'fall/room-1/events'", font=head, fill=T.TEXT_2)
        evs = [p for mt, topic, p in msgs if topic.endswith("events") and mt <= tt + 1e-6]
        y = e0 + 66
        for payload in evs:
            lines_ = wrap_payload(payload, ev_f, maxw)
            dr.rectangle([x0 + 14, y - 8, x1 - 14, y + 30 * len(lines_) + 6], fill=T.INK,
                         outline=T.ALERT, width=2)
            for ln in lines_:
                dr.text((x0 + 26, y), ln, font=ev_f, fill=T.TEXT)
                y += 30
            y += 20
        cap_ = ("Every frame: who is where, as a track number, a score and a box. No image" if tt < fall_t
                else f"The fall: one message on the events topic, {fall_t:.2f} s into the clip"
                if tt < fall_t + 2.5 else
                "A nurse-call system subscribes to the topic; nothing else leaves the board")
        return np.asarray(c), cap_
    film.add(s, d.length + 1.5, "What leaves the board")
    return film


# ================================================================== walls
def build_wall(items, tw, th, lw=6, crop=None):
    """items: [(key, video, csv, aspect, tile label)] -> list of (Drawn, label)."""
    out = []
    for key, video, csv_path, aspect, label in items:
        d = Drawn(video, csv_path, aspect, tile_draw(lw), size=(tw, th), crop=crop)
        out.append((key, d, label))
    return out


def wall_scene(tiles, results, cols, tw, th, row_labels=None, col_labels=None, lab_w=0,
               counter=None, gap=8):
    """A function(t) drawing the wall at time t. results[key] = (badge text, fill) at clip end."""
    tx = Text()
    rows = (len(tiles) + cols - 1) // cols
    head = 40 if col_labels else 0
    gw = lab_w + cols * tw + (cols - 1) * gap
    gh = head + rows * th + (rows - 1) * gap
    X0, Y0 = (AW - gw) // 2, (AH - gh) // 2
    bsize = max(12, th // 8)

    def f(t):
        c = canvas()
        if col_labels:
            for k, lab in enumerate(col_labels):
                tx.put(c, lab, (X0 + lab_w + k * (tw + gap) + tw // 2, Y0 + 4), 20, T.TEXT_2,
                       "SemiBold", "ma")
        if row_labels:
            for r, lab in enumerate(row_labels):
                tx.put(c, lab, (X0 + lab_w - 14, Y0 + head + r * (th + gap) + th // 2), 20, T.TEXT_2,
                       "SemiBold", "rm")
        for n, (key, d, label) in enumerate(tiles):
            r, cc = divmod(n, cols)
            x, y = X0 + lab_w + cc * (tw + gap), Y0 + head + r * (th + gap)
            k = d.index(t)
            fr = cv2.imdecode(d.frames[k], cv2.IMREAD_COLOR)
            st = d.states[k]
            fa = d.first("fall")
            if fa is not None and d.times[k] >= fa:
                st = 2   # once alerted, the tile stays red
            fw_ = max(4, th // 45)
            if label:
                tx.plate(fr, fw_ + 2, fw_ + 2, label, max(12, th // 9))
            if t >= d.length:
                text, fill = results[key]
                badge(fr, text, fill, tw - 5 - fw_, th - bsize - bsize - 5 - fw_, bsize, tx,
                      anchor_right=True)
            if st:      # the tile's state as its frame: amber (checking) or red (alerted)
                tile_frame(fr, T.WARN if st == 1 else T.ALERT, fw_)
            paste(c, fr, x, y)
        return to_rgb(c), counter(t) if counter else None
    return f


def alerted_by(tiles, t, kind="fall"):
    return sum(1 for _, d, _ in tiles if (d.first(kind) is not None and d.first(kind) - d.t0 <= t))


def film_wall(only=None):
    """only: "fall" or "none" for one kind (a film of one idea, under a minute). 16:9: 50 tiles a scene, people 1 to 10 across. Other shapes: 25 a scene, people 1 to 5
    (who tuned the rules) then 6 to 10 (never seen), so the tiles stay big enough to read."""
    R = os.path.join(BOARD, "caucafall_v3")
    ev = eval_rows(os.path.join(ROOT, "results", "caucafall", "eval.csv"))
    falls = ["Fallforward", "Fallbackwards", "Fallleft", "Fallright", "Fallsitting"]
    adl = ["Walk", "Sitdown", "Pickupobject", "Kneel", "Hop"]
    names = {"Fallforward": "Forward", "Fallbackwards": "Backwards", "Fallleft": "Left",
             "Fallright": "Right", "Fallsitting": "From a chair", "Walk": "Walk",
             "Sitdown": "Sit down", "Pickupobject": "Pick up", "Kneel": "Kneel", "Hop": "Hop"}
    split = SHAPE != "16x9"
    groups = [range(1, 6), range(6, 11)] if split else [range(1, 11)]
    cols, gap, lab_w, head = len(groups[0]), 8, (130 if NARROW else 170), 40
    tw = (AW - 40 - lab_w - (cols - 1) * gap) // cols
    th = min(int(tw / 1.5), (AH - head - 4 * gap) // 5)
    crop = tw / th if tw / th < 1.45 else None
    if not crop:
        tw = int(th * 1.5)
    film = Film()
    for acts, kind in ((falls, "fall"), (adl, "none")):
        if only and kind != only:
            continue
        for people in groups:
            items = [(f"S{s:02d}_{a}", os.path.join(CAUCA, f"S{s:02d}_{a}.mp4"),
                      os.path.join(R, f"S{s:02d}_{a}.csv"), 1.5, "") for a in acts for s in people]
            tiles = build_wall(items, tw, th, lw=10, crop=crop)
            results = {}
            for key, d, _ in tiles:
                r = ev[key]
                got = d.first("fall") is not None
                if kind == "fall":
                    assert got == (r["result"] == "ok"), (key, got, r)
                    results[key] = (("ALERT", T.ALERT_FILL) if got else
                                    ("STILL DOWN" if r["result"] == "pending at clip end" else "MISSED",
                                     T.CARD))
                else:
                    assert got == (r["result"] == "false alert"), (key, got, r)
                    results[key] = ("FALSE ALERT", T.ALERT_FILL) if got else ("OK", T.CARD)
            L = max(d.length for _, d, _ in tiles) + 2.5
            n_ok = sum(1 for k in results if results[k][0] in ("ALERT", "FALSE ALERT"))
            n = len(tiles)
            who = (f"people {people[0]} to {people[-1]}" if split else "10 people")
            tuned = "who tuned the rules" if people[0] == 1 else "never seen while tuning"
            if kind == "fall":
                title = f"{n} falls, {who}"
                if split:
                    final = f"{n_ok} of {n} falls alerted for {who}, {tuned}"
                else:
                    dev = sum(1 for k in results if results[k][0] == "ALERT" and int(k[1:3]) <= 5)
                    final = (f"{n_ok} of 50 alerted: {dev} of 25 for people 1 to 5, who tuned the "
                             f"rules; {n_ok - dev} of 25 for people 6 to 10, never seen")
                running = "Falls alerted so far"
            else:
                title = f"{n} everyday moves, {who}" if split else "50 everyday moves, same people"
                fa = [k for k in results if results[k][0] == "FALSE ALERT"]
                acts_fa = sorted({names[k.split("_", 1)[1]].lower() for k in fa})
                final = f"{n_ok} of {n} everyday clips raised a false alert"
                if n_ok == 2 and acts_fa == ["kneel"]:
                    final += ", both people kneeling"
                elif n_ok:
                    final += ": " + ", ".join(acts_fa)
                running = "False alerts so far"

            def counter(t, tiles=tiles, L=L, n=n, final=final, running=running):
                if t < L - 2.5:
                    return f"{running}: {alerted_by(tiles, t)} of {n}"
                return final
            f = wall_scene(tiles, results, cols, tw, th, [names[a] for a in acts],
                           [f"{s}" for s in people], lab_w, counter, gap)
            film.add(f, L, title)
    return film


def film_gmdcsa(only=None):
    """only: "Fall" or "ADL" for one kind. 16:9: all of a kind in one wall. Other shapes: people 1 and 2, then 3 and 4."""
    R = os.path.join(BOARD, "gmdcsa")
    ev = eval_rows(os.path.join(R, "eval.csv"))
    film = Film()
    split = SHAPE != "16x9"
    for kind, what in (("Fall", "falls"), ("ADL", "everyday clips")):
        if only and kind != only:
            continue
        allkeys = sorted(k for k in ev if f"_{kind}_" in k)
        parts = ([[k for k in allkeys if k[1] in "12"], [k for k in allkeys if k[1] in "34"]]
                 if split else [allkeys])
        for keys in parts:
            gap = 6
            cols = 6 if NARROW else (8 if split else 10)
            rows = (len(keys) + cols - 1) // cols
            tw = (AW - 40 - (cols - 1) * gap) // cols
            th = min(int(tw * 9 / 16), (AH - (rows - 1) * gap - 10) // rows)
            crop = tw / th if tw / th < 16 / 9 * 0.9 else None
            if not crop:
                tw = int(th * 16 / 9)
            items = [(k, gmdcsa_video(k), os.path.join(R, k + ".csv"), 16 / 9, f"Person {k[1]}")
                     for k in keys]
            tiles = build_wall(items, tw, th, lw=16, crop=crop)
            results = {}
            for key, d, _ in tiles:
                r = ev[key]
                got = d.first("fall") is not None
                if kind == "Fall":
                    assert got == (r["result"] == "ok"), (key, got, r)
                    results[key] = (("ALERT", T.ALERT_FILL) if got else
                                    ("STILL DOWN" if r["result"] == "pending at clip end" else "MISSED",
                                     T.CARD))
                else:
                    assert got == (r["result"] == "false alert"), (key, got, r)
                    results[key] = ("FALSE ALERT", T.ALERT_FILL) if got else ("OK", T.CARD)
            L = max(d.length for _, d, _ in tiles) + 3.0
            n = sum(1 for k in results if "ALERT" in results[k][0])
            pend = sum(1 for k in results if results[k][0] == "STILL DOWN")
            miss = sum(1 for k in results if results[k][0] == "MISSED")
            total = len(keys)
            ps = sorted({k[1] for k in keys})
            who = f", people {' and '.join(ps)}" if split else ""
            title = (f"GMDCSA-24: {total} {what}{who}" if split else
                     ("GMDCSA-24: 68 falls, 4 people, other rooms" if kind == "Fall" else
                      "GMDCSA-24: 71 everyday clips"))
            if kind == "Fall":
                final = (f"{n} of {total} alerted. {pend} clips stop before the 2.5 s hold runs out"
                         + (f"; {miss} {'fall' if miss == 1 else 'falls'} from a bed "
                            f"{'was' if miss == 1 else 'were'} missed" if miss else ""))
                running = "Falls alerted so far"
            else:
                why = {"S2_ADL_14": "sitting down on a bed", "S3_ADL_08": "lying down on the floor",
                       "S4_ADL_06": "push-ups"}
                fa = [why.get(k, k) for k in sorted(results) if results[k][0] == "FALSE ALERT"]
                final = f"{n} of {total} false alerts" + (f": {', '.join(fa)}" if fa else "")
                running = "False alerts so far"

            def counter(t, tiles=tiles, L=L, total=total, final=final, running=running):
                if t < L - 3.0:
                    return f"{running}: {alerted_by(tiles, t)} of {total}"
                return final
            film.add(wall_scene(tiles, results, cols, tw, th, counter=counter, gap=gap), L, title)
    return film


# ================================================================== stock
def film_stock():
    R = os.path.join(BOARD, "stock")
    ev = eval_rows(os.path.join(R, "eval.csv"))
    lab = eval_rows(os.path.join(ROOT, "test-data", "stock", "labels.csv"))
    tx = Text()
    film = Film()
    cw, ch = (AW - 16) // 2, (AH - 16) // 2    # one cell of the 2x2
    show = {"4052924": (19.0, 29.0), "4049556": (7.0, 17.5), "8860231": (8.0, 22.0),
            "9057932": (0.0, 12.0), "8171287": (0.0, 10.0), "7530740": (0.0, 10.0),
            "6893304": (0.0, 10.0), "8056613": (0.0, 10.0)}
    words = {"ok": "as expected", "missed": "missed"}

    def draw_for(bed):
        def f(t, cam, people, events, mon, view):
            s = cam.shape[0] / 480
            img = view.render(t, people, events, mon, dim(cam, 0.8))
            if bed:
                hips_dot(img, people, mon, s)
            return img
        return f

    for group, title in ((["4052924", "4049556", "8860231", "9057932"], "Stock clips: four bedrooms"),
                         (["8171287", "7530740", "6893304", "8056613"], "Stock clips: exercise on the floor")):
        tiles = []
        for k in group:
            a, b = (float(x) for x in lab[k]["aspect"].split(":"))
            t0, t1 = show[k]
            size, crop = reframed(a / b, cw, ch)
            d = Drawn(stock_video(k), os.path.join(R, k + ".csv"), a / b, draw_for(lab[k]["bed"]),
                      bed=lab[k]["bed"] or None, t0=t0, t1=t1, size=size,
                      rules_from=float(lab[k]["start_s"] or 0), crop=crop)
            evs = ",".join(f"{e['event']}@{e['t']:.1f}" for e in d.events
                           if e["event"] in ("fall", "bed-exit", "bed-edge"))
            assert evs == ev[k]["events"], (k, evs, ev[k]["events"])
            tiles.append((k, d))
        L = max(d.length for _, d in tiles) + 2.0

        def s(t, tiles=tiles, L=L, group=group):
            c = canvas()
            tw = max(d.at(0).shape[1] for _, d in tiles)
            th = max(d.at(0).shape[0] for _, d in tiles)
            x0, y0 = (AW - 2 * tw - 16) // 2, (AH - 2 * th - 16) // 2
            for n, (k, d) in enumerate(tiles):
                r, cc = divmod(n, 2)
                fr = cv2.cvtColor(d.at(t), cv2.COLOR_RGB2BGR)
                fh, fw = fr.shape[:2]
                e = lab[k]["expect"]
                want = {"bed-exit": "should alert: bed exit", "bed-edge": "should warn: bed edge",
                        "none": "should stay quiet"}[e]
                chip(fr, want, 0, 10, fh - 50, 20, tx)
                if t >= d.length:
                    res = ev[k]["result"]
                    badge(fr, words.get(res, res).upper(), T.CARD if res == "ok" else T.ALERT_FILL,
                          fw - 12, fh - 50, 20, tx, anchor_right=True)
                paste(c, fr, x0 + cc * (tw + 16) + (tw - fw) // 2, y0 + r * (th + 16) + (th - fh) // 2)
            if group[0] == "4052924":
                cap_ = ("Free Pexels clips, each bed outlined once" if t < L - 2.0 else
                        "Two misses: one clip ends 2 s after she leaves; his feet stay below the frame")
            else:
                cap_ = ("Yoga, bending for a mat, push-ups, a mat workout" if t < L - 2.0 else
                        "None of the four raised an alert")
            return to_rgb(c), cap_
        film.add(s, L, title)
    return film


# ================================================================== failures
def film_failures(only=None):
    """only: "Missed" (falls and bed exits it did not catch, and why) or "False alert"."""
    tx = Text()
    film = Film()
    C = os.path.join(BOARD, "caucafall_v3")
    G = os.path.join(BOARD, "gmdcsa")
    ce = eval_rows(os.path.join(ROOT, "results", "caucafall", "eval.csv"))
    ge = eval_rows(os.path.join(G, "eval.csv"))
    stock_ev = eval_rows(os.path.join(BOARD, "stock", "eval.csv"))

    def draw(t, cam, people, events, mon, view):
        s = ui_scale(cam)
        img = view.render(t, people, events, mon, dim(cam, 0.75))
        if mon.bp is not None:      # a bed clip: the bed's own state instead of the fall measures
            hips_dot(img, people, mon, s)
            bed_panel(img, mon, t, s, tx)
            return img
        p = main_person(people, mon)
        if p:
            measures(img, p, mon, tx, s)
        down_timer(img, mon, people, tx, s)
        return img

    cases = [
        # (video, csv, aspect, t0, t1, title, captions [(until, text)], check)
        (cauca_png("S09_Fallforward"), os.path.join(C, "S09_Fallforward.csv"), 1.5, 0.8, 8.0,
         "Missed: lost mid-fall",
         [(2.1, "Person 9 falls forward, and the detector loses her for a second"),
          (4.0, "She comes back 0.66 body heights away: too far to be the same track"),
          (99, "The new track was never seen upright, so no fall can start")],
         ce["S09_Fallforward"]["result"] == "missed"),
        (cauca_png("S10_Kneel"), os.path.join(C, "S10_Kneel.csv"), 1.5, 0.0, 7.5,
         "False alert: kneeling",
         [(3.5, "Person 10 kneels, then leans forward"),
          (99, "The torso tips past 55 degrees and stays there 2.5 s: that reads as a fall")],
         ce["S10_Kneel"]["result"] == "false alert"),
        (cauca_png("S06_Fallbackwards"), os.path.join(C, "S06_Fallbackwards.csv"), 1.5, 0.0, 99,
         "Still down when the clip ends",
         [(3.0, "A fall backwards: the hips drop and the clock starts"),
          (99, "The clip stops before 2.5 s are up, so no alert yet: counted as not alerted")],
         ce["S06_Fallbackwards"]["result"] == "pending at clip end"),
        (gmdcsa_video("S3_Fall_18"), os.path.join(G, "S3_Fall_18.csv"), 16 / 9, 0.0, 99,
         "Missed: sliding off the bed",
         [(4.2, "Person 3 sits on the edge of the bed, upright"),
          (99, "On the floor the tracker starts a new track, never seen upright: no fall starts")],
         ge["S3_Fall_18"]["result"] == "missed"),
        (gmdcsa_video("S4_ADL_06"), os.path.join(G, "S4_ADL_06.csv"), 16 / 9, 0.0, 99,
         "False alert: push-ups",
         [(1.0, "Person 4 walks in..."),
          (99, "...and goes straight into push-ups: a flat torso held for seconds reads as a fall")],
         ge["S4_ADL_06"]["result"] == "false alert"),
        (stock_video("4049556"), os.path.join(BOARD, "stock", "4049556.csv"), 16 / 9, 7.0, 99,
         "Missed: the clip ends too soon",
         [(8.1, "She sits up on the edge of the bed, feet on the floor"),
          (14.0, "BED EDGE at 8.1 s: the early warning fires"),
          (15.5, "She stands and walks out of the frame..."),
          (99, "...and the clip ends 2 s later, before the 3 s a bed exit needs")],
         stock_ev["4049556"]["result"] == "missed",
         "0.16,0.48,0.45,0.15,1,0.24,1,0.85,0.5,0.61,0.18,0.51"),
    ]
    for video, csv_path, aspect, t0, t1, title, caps, check, *bed in cases:
        assert check, title
        if only and not title.startswith(only) and not (only == "Missed" and title.startswith("Still")):
            continue
        bed = bed[0] if bed else None
        size, crop = reframed(aspect, AW if NARROW else AW - 120, AH)
        d = Drawn(video, csv_path, aspect, draw, bed=bed, t0=t0, t1=t1, size=size,
                  rules_from=t0 if bed else 0.0, crop=crop, solid=True)
        L = d.length + 1.0

        def s(t, d=d, caps=caps):
            tt = d.times[d.index(t)]
            cap_ = next(c for u, c in caps if tt < u)
            return d.at(t), cap_
        film.add(s, L, title)
    return film


# ================================================================== end card
REPO = "github.com/SamuelAlexander/dragonwing-fall-detection"
CREDITS = {
    "caucafall": "CAUCAFall: Eraso et al., Universidad del Cauca, CC BY 4.0",
    "gmdcsa": "GMDCSA-24: Alam et al., CC BY 4.0",
    "pexels": "Stock clips: Pexels",
}
USES = {"sees": ["caucafall"], "rules": ["caucafall"], "bed": ["pexels"], "alert": ["caucafall"],
        "wall-falls": ["caucafall"], "wall-everyday": ["caucafall"], "gmdcsa-falls": ["gmdcsa"],
        "gmdcsa-everyday": ["gmdcsa"], "stock": ["pexels"], "misses": ["caucafall", "gmdcsa", "pexels"],
        "false-alerts": ["caucafall", "gmdcsa"]}


def end_card(film, name, length=4.0):
    """The last scene: the title, the repository, the datasets' credits (their licenses ask
    for it) and the demo line, all inside the safe area. The corner mark is the frame's
    only mark (Film.frame), on the brand's ground."""
    rows = [("Catch falls and bed exits", ("ExtraBold", 72), 0.0, 18),
            ("without showing the patient", ("ExtraBold", 72), 0.0, 50),
            ("Qualcomm IMSDK on the Dragonwing IQ-9075", ("SemiBold", 36), 0.3, 50),
            (REPO, ("Bold", 34), 0.6, 80)]
    rows += [(CREDITS[c], ("SemiBold", 24), 0.9, 16) for c in USES[name]]
    rows[-1] = rows[-1][:3] + (30,)
    rows += [("A demo, not a medical device. Actors and stock footage only.", ("SemiBold", 24), 0.9, 0)]
    fonts = []
    for text, spec, _, _ in rows:
        f = font(*spec)
        while f.getlength(text) > SW - 80:
            f = font(spec[0], f.size - 1)
        fonts.append(f)
    sizes = [f.size for f in fonts]
    total = sum(sz + gap for sz, (_, _, _, gap) in zip(sizes, rows))
    y0 = (SH - total) / 2

    def f(t):
        g = T.ground(W, H, "low").crop((SX, SY, SX + SW, SY + SH))
        layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        y = y0
        for (text, _, t0, gap), ff, sz in zip(rows, fonts, sizes):
            a = ease((t - t0) / FADE)
            # copper on the key phrase only (brand v4); the rest bone and secondary
            col = T.ACCENT if text == "without showing the patient" else T.TEXT if t0 == 0.0 else T.TEXT_2
            d.text((SW / 2, y + sz / 2), text, font=ff, anchor="mm", fill=col + (round(255 * a),))
            y += sz + gap
        g.paste(layer, (0, 0), layer)
        return np.asarray(g), None
    film.add(f, length, None)


# One idea per film, each under a minute with its end card (media skill, "Length", 2026-12-10)
FILMS = {"sees": film_sees, "rules": film_rules, "bed": film_bed, "alert": film_alert,
         "wall-falls": lambda: film_wall("fall"), "wall-everyday": lambda: film_wall("none"),
         "gmdcsa-falls": lambda: film_gmdcsa("Fall"), "gmdcsa-everyday": lambda: film_gmdcsa("ADL"),
         "stock": film_stock, "misses": lambda: film_failures("Missed"),
         "false-alerts": lambda: film_failures("False alert")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("film", choices=FILMS)
    ap.add_argument("--shape", nargs="*", choices=SHAPES, default=list(SHAPES),
                    help="which shapes to render (default: all four)")
    ap.add_argument("--out", default=os.path.join(ROOT, "media", "films"))
    ap.add_argument("--preview", type=float, nargs="*")
    ap.add_argument("--safe", action="store_true", help="draw the safe area on the stills")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    for shape in a.shape:
        set_shape(shape)
        film = FILMS[a.film]()
        end_card(film, a.film)
        film.write(os.path.join(a.out, f"{a.film}-{shape}.mp4"), a.preview, a.safe)


if __name__ == "__main__":
    main()
