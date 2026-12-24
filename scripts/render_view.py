#!/usr/bin/env python3
"""Render the monitor's view from a keypoint CSV: the privacy view (skeletons on black,
the default) or the "how it works" view (the same drawing over the camera image).

    python3 scripts/render_view.py VIDEO POSE.csv OUT.mp4 [--mode privacy|how]
        [--aspect 1.5] [--bed x,y,...] [--start S --end S]

The rules run again on the CSV, so the colors show their state frame by frame (brand v4):
calm left and right limb colors while all is clear, amber while a fall is being
confirmed, red once it alerts, with one solid red chip. The privacy
view never draws a single camera pixel; the camera is read only for its frame size and
timing.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402
from keypoints import EDGES, read_csv  # noqa: E402
from rules import BedParams, Monitor  # noqa: E402
from run_rules import parse_poly  # noqa: E402

# Brand v4: calm by default, a state color only where something needs
# attention. A person in view: limbs in the left and right colors, trunk in bone (fine.py).
# A fall being checked (a timer is running): amber. A fall alert: red, with the one solid
# chip. None: the calm colors.
STATE_RGB = {"idle": None, "candidate": T.WARN, "fallen": T.ALERT}


class Text:
    def __init__(self):
        self.fonts = {}

    def font(self, size, weight="Bold"):
        key = (weight, size)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(T.FONT[weight], size)
        return self.fonts[key]

    def put(self, img, text, xy, size, rgb, weight="Bold", anchor="la"):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil).text(xy, text, font=self.font(size, weight), fill=rgb, anchor=anchor)
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def width(self, text, size, weight="Bold"):
        return int(self.font(size, weight).getlength(text))

    def plate_size(self, parts, size):
        """(w, h) of plate(): parts [(text, weight, color)] on one baseline."""
        pad, gap = round(size * 0.46), round(size * 0.42)
        w = 2 * pad + sum(self.width(t, size, wt) for t, wt, _ in parts) + gap * (len(parts) - 1)
        return w, round(size * 0.72) + 2 * round(size * 0.40)

    def plate(self, img, x, y, parts, size, fill=None, frame=None, right=False):
        """A label on footage (brand v4): an opaque ink plate with bone text, its top-left at
        (x, y), or its top-right with right=True. parts: a string (SemiBold bone) or
        [(text, weight, color)]. fill/frame: the alert chip (ALERT_FILL, a 2 px ALERT frame
        per 1600 of width). Returns (x, y, w, h)."""
        if isinstance(parts, str):
            parts = [(parts, "SemiBold", T.TEXT)]
        w, h = self.plate_size(parts, size)
        x = int(np.clip(round(x - w if right else x), 0, max(0, img.shape[1] - w)))
        y = int(np.clip(round(y), 0, max(0, img.shape[0] - h)))
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), T.bgr(fill or T.INK), -1)
        if frame:
            fw = max(2, round(size / 18))
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), T.bgr(frame), fw)
        pil = Image.fromarray(cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        cx, base = round(size * 0.46), h - round(size * 0.40)
        for t, wt, col in parts:
            d.text((cx, base), t, font=self.font(size, wt), fill=col, anchor="ls")
            cx += self.width(t, size, wt) + round(size * 0.42)
        img[y:y + h, x:x + w] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return x, y, w, h

    def alert_chip(self, img, x, y, text, size, right=False):
        """The one alert chip per frame: ALERT_FILL behind bone Bold text, a 2 px ALERT frame."""
        return self.plate(img, x, y, [(text, "Bold", T.TEXT)], size, fill=T.ALERT_FILL,
                          frame=T.ALERT, right=right)


def skeleton(img, p, state=None, lw=3, joints=True):
    """One person's skeleton (fine.py's language): limbs lw px with 1 px of ink outside,
    the person's left limbs in SIDE_L and right in SIDE_R, the trunk in bone, joints in
    their side's color; no face. state: a state color (WARN, ALERT) for every stroke."""
    H, W = img.shape[:2]
    k = p.kps
    pt = lambda j: (int(round(k[j, 0] * W)), int(round(k[j, 1] * H)))   # noqa: E731

    def col(a, b):
        if state:
            return state
        sa, sb = (a % 2, b % 2)     # COCO: odd indices are the person's left
        return (T.SIDE_L if sa else T.SIDE_R) if sa == sb else T.TEXT
    segs = [(a, b) for a, b in EDGES if a >= 5 and b >= 5 and p.seen(a) and p.seen(b)]
    for a, b in segs:
        cv2.line(img, pt(a), pt(b), T.bgr(T.INK), lw + 2, cv2.LINE_AA)
    for a, b in segs:
        cv2.line(img, pt(a), pt(b), T.bgr(col(a, b)), lw, cv2.LINE_AA)
    if joints:
        r = max(2, round(lw * 1.3))
        for j in range(5, 17):
            if p.seen(j):
                c = state or (T.SIDE_L if j % 2 else T.SIDE_R)
                cv2.circle(img, pt(j), r + 1, T.bgr(T.INK), -1, cv2.LINE_AA)
                cv2.circle(img, pt(j), r, T.bgr(c), -1, cv2.LINE_AA)


_ZONES = {}


def zone_layer(W, H, poly, scale):
    """The bed zone as fine.py draws a zone: a solid band inside its boundary, then a tint
    that fades inward. Returns (band alpha, tint alpha) as float arrays; cached."""
    key = (W, H, tuple(map(tuple, poly)), round(scale, 3))
    if key not in _ZONES:
        inner = np.zeros((H, W), np.uint8)
        cv2.fillPoly(inner, [np.array([[x * W, y * H] for x, y in poly], np.int32)], 1)
        # the frame's own edge is not a boundary
        pad = cv2.copyMakeBorder(inner, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        d = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        bw = max(3.0, 4.0 * scale)
        band = ((inner > 0) & (d <= bw)).astype(np.float32) * 0.9
        band = cv2.GaussianBlur(band, (3, 3), 0)
        fall = (1 - np.clip((d - bw) / (30 * scale), 0, 1)) ** 2
        tint = (0.06 + 0.36 * fall) * (inner > 0)
        _ZONES[key] = (band[..., None], tint[..., None].astype(np.float32))
    return _ZONES[key]


def zone(img, poly, scale, rgb=None):
    H, W = img.shape[:2]
    band, tint = zone_layer(W, H, poly, scale)
    c = np.array(T.bgr(rgb or T.AQUA), np.float32)
    f = img.astype(np.float32)
    f = f * (1 - tint) + c * tint
    f = f * (1 - band) + c * band
    img[:] = f.astype(np.uint8)


def tile_frame(img, rgb, w):
    """A wall tile's state frame (brand v4, walls and desk panels): red once its alert is
    raised, amber while a timer runs. Drawn inside the tile's edge, w px wide."""
    c = T.bgr(rgb)
    img[:w, :] = c
    img[-w:, :] = c
    img[:, :w] = c
    img[:, -w:] = c


def draw(img, people, states, bed_poly, bed_state, alert, t, text, scale, top=0, bed_rgb=None,
         bed_clock=None, clock=True, solid=True, shade=True):
    """The app's view, brand v4: the bed zone in aqua (amber while the bed-empty clock runs,
    red once it alerts), skeletons in the calm colors (amber while a fall is checked, red
    once it alerts), the status top left (All clear in green, Checking in amber, an alert as
    the one solid red chip), the clock top right, all on ink plates. shade=False: the zone is
    already on img."""
    H, W = img.shape[:2]
    lw = max(2, round(3 * scale))
    size = round(16 * scale)
    pad = round(10 * scale)
    if bed_poly:
        if shade:
            zone(img, bed_poly, scale, bed_rgb)
        x0 = max(0.0, min(x for x, _ in bed_poly)) * W
        y0 = max(0.0, min(y for _, y in bed_poly)) * H
        text.plate(img, x0 + pad, y0 + 2.4 * scale + pad // 2, "Bed", round(13 * scale))
    for p in people:
        skeleton(img, p, STATE_RGB.get(states.get(p.track, "idle")), lw)
    x, y = pad, pad + top
    if alert in ("BED EDGE",):
        text.plate(img, x, y, [("Bed edge", "Bold", T.WARN)], size)
    elif alert:
        word = alert.capitalize() if alert != "BED EXIT" else "Bed exit"
        if solid:
            text.alert_chip(img, x, y, word, round(18 * scale))
        else:       # a tile in a grid: one solid chip per frame, so a red square on the plate
            sq = round(size * 0.62)
            px, py, w, h = text.plate(img, x + sq + round(size * 0.3), y, [(word, "Bold", T.TEXT)], size)
            cv2.rectangle(img, (x, py), (px, py + h - 1), T.bgr(T.INK), -1)
            cy = py + h // 2
            cv2.rectangle(img, (x + round(size * 0.46), cy - sq // 2),
                          (x + round(size * 0.46) + sq, cy - sq // 2 + sq), T.bgr(T.ALERT), -1)
    elif any(s == "candidate" for s in states.values()):
        text.plate(img, x, y, [("Checking", "Bold", T.WARN)], size)
    elif bed_clock:
        text.plate(img, x, y, [("Bed empty", "Bold", T.WARN), (f"{bed_clock:.1f} s", "Bold", T.WARN)], size)
    else:
        text.plate(img, x, y, [("All clear", "Bold", T.OK)], size)
    if not solid:   # a tile on a wall: its state as a frame round the tile
        if alert and alert != "BED EDGE":
            tile_frame(img, T.ALERT, max(3, round(6 * scale)))
        elif any(s == "candidate" for s in states.values()) or bed_clock:
            tile_frame(img, T.WARN, max(3, round(6 * scale)))
    if clock:
        clock = f"{int(t // 60):02d}:{t % 60:04.1f}"
        text.plate(img, W - pad, pad + top, [(clock, "SemiBold", T.TEXT_2)], round(13 * scale), right=True)


class View:
    """Draws one frame of the monitor's view, keeping the alert banner up for a while.
    Shared by this script (offline, from a CSV) and fall_app.py (live, on the board)."""

    LABELS = {"fall": "FALL", "bed-exit": "BED EXIT", "bed-edge": "BED EDGE"}

    def __init__(self, width, height, bed=None, hold_alert=4.0, solid=True):
        """solid=False: the alert as a red square on an ink plate, for a tile in a grid
        (brand v4: one solid alert chip per frame)."""
        self.W, self.H, self.bed, self.hold, self.solid = width, height, bed, hold_alert, solid
        self.scale = height / 480
        self.text = Text()
        self.alert, self.until = None, -1.0
        self.grounds = {}

    def ground(self, bed_rgb):
        """The privacy view's empty frame: ink, with the bed zone shaded on it. Shading blends
        the whole frame (about 23 ms on the board), so each zone color is drawn once."""
        if bed_rgb not in self.grounds:
            img = np.full((self.H, self.W, 3), T.bgr(T.INK), np.uint8)
            if self.bed:
                zone(img, self.bed, self.scale, bed_rgb)
            self.grounds[bed_rgb] = img
        return self.grounds[bed_rgb].copy()

    def render(self, t, people, events, monitor, camera=None, top=0, clock=True):
        """`top` moves the status card and clock down, to leave room for a label."""
        for e in events:
            if e["event"] in self.LABELS:
                self.alert, self.until = self.LABELS[e["event"]], t + self.hold
        if t > self.until:
            self.alert = None
        states = {p.track: monitor.tracks[p.track].state for p in people
                  if p.track in monitor.tracks}
        alert = self.alert or ("FALL" if any(s == "fallen" for s in states.values()) else None)
        bed_rgb, bed_clock = None, None
        if self.bed and getattr(monitor, "bp", None):
            if alert == "BED EXIT":
                bed_rgb = T.ALERT
            elif monitor.bed in ("in", "edge") and monitor.empty.elapsed(t) > 0:
                bed_rgb, bed_clock = T.WARN, monitor.empty.elapsed(t)   # the bed-empty clock runs
        img = self.ground(bed_rgb) if camera is None else camera.copy()
        draw(img, people, states, self.bed, monitor.bed if self.bed else None, alert, t,
             self.text, self.scale, top, bed_rgb, bed_clock, clock, self.solid,
             shade=camera is not None)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("csv")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("privacy", "how"), default="privacy")
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--bed")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--hold-alert", type=float, default=4.0,
                    help="seconds an alert banner stays up")
    a = ap.parse_args()

    bed = parse_poly(a.bed) if a.bed else None
    mon = Monitor(bed=BedParams(bed) if bed else None)
    frames = read_csv(a.csv, a.aspect)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(a.out + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    view = View(W, H, bed, a.hold_alert)
    by_frame = {fr: (t, people) for fr, t, people in frames}
    i = -1
    while True:
        ok, cam = cap.read()
        if not ok:
            break
        i += 1
        t, people = by_frame.get(i, (i / fps, []))
        events = mon.update(t, people)
        img = view.render(t, people, events, mon, cam if a.mode == "how" else None)
        if a.start <= t <= a.end:
            out.write(img)
    out.release()
    os.system(f'ffmpeg -loglevel error -y -i "{a.out}.tmp.mp4" -c:v libx264 -pix_fmt yuv420p '
              f'-crf 20 -movflags +faststart "{a.out}" && rm "{a.out}.tmp.mp4"')
    print(a.out)


if __name__ == "__main__":
    main()
