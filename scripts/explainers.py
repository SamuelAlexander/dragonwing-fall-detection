#!/usr/bin/env python3
"""Render the README's explainer visuals from the board's keypoints and the source clips.

    .venv/bin/python scripts/explainers.py pipeline VIDEO POSE.csv OUT.mp4 [--aspect 1.5]
    .venv/bin/python scripts/explainers.py timeline OUT.png LABEL VIDEO POSE.csv [LABEL ...]
    .venv/bin/python scripts/explainers.py grab VIDEO POSE.csv T OUT.jpg [--title ...]
    .venv/bin/python scripts/explainers.py strip OUT.jpg VIDEO POSE.csv T1 T2 ... [--bed ...]

Every panel comes from the same keypoints the board wrote (results/board/...) and the rules
re-run on them, the way scripts/eval_clips.py scores them: no hand-placed marks. Colors
and fonts are the brand's (v4, brand_tokens.py): calm colors by default, amber while the
app checks a fall (a timer runs), red with one solid chip once it alerts, green all clear.

  pipeline  a 4:3 clip of four numbered panels: the detector's box, HRNet's 17 keypoints,
            the two measures the fall rule watches, and the privacy view with the alert.
  timeline  hip drop and torso tilt over time against their thresholds, one column per
            clip, the rule's state as bands behind them: amber Checking, red Fall alert.
  grab      one frame of the "how it works" view with the two measures written on it.
  strip     several moments of one clip side by side, for a sequence such as a bed exit.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402
from keypoints import EDGES, read_csv  # noqa: E402
from render_view import STATE_RGB, Text, View  # noqa: E402
from render_view import skeleton as _skeleton  # noqa: E402
from rules import BedParams, FallParams, Monitor  # noqa: E402
from run_rules import parse_poly  # noqa: E402

FP = FallParams()


def run(video, csv, aspect, bed=None):
    """Yield (t, camera BGR, people, events, monitor) for every frame of the clip."""
    mon = Monitor(bed=BedParams(bed) if bed else None)
    by_frame = {fr: (t, ps) for fr, t, ps in read_csv(csv, aspect)}
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    i = -1
    while True:
        ok, cam = cap.read()
        if not ok:
            break
        i += 1
        t, people = by_frame.get(i, (i / fps, []))
        events = mon.update(t, people)
        yield t, cam, people, events, mon
    cap.release()


def main_person(people, mon):
    """The person the rules are most worried about, else the most confident one."""
    rank = {"fallen": 2, "candidate": 1}
    ps = [p for p in people if p.track in mon.debug]
    if not ps:
        return None
    return max(ps, key=lambda p: (rank.get(mon.tracks[p.track].state, 0)
                                  if p.track in mon.tracks else 0, p.conf))


def px(pt, W, H):
    return int(round(pt[0] * W)), int(round(pt[1] * H))


def dim(img, k=0.45):
    return (img.astype(np.float32) * k).astype(np.uint8)


def chip(img, text, n, x, y, size, tx):
    """A label on an ink plate, top left at (x, y): a number in bone ExtraBold, then the
    words in bone SemiBold (brand v4: no accent on footage)."""
    parts = ([(f"{n}", "ExtraBold", T.TEXT)] if n else []) + [(text, "SemiBold", T.TEXT)]
    return tx.plate(img, x, y, parts, size)


def skeleton(img, p, rgb=None, lw=3, dots=True):
    """The app's skeleton (render_view.skeleton): calm left and right colors, or every
    stroke in a state color (WARN, ALERT) when rgb is one."""
    _skeleton(img, p, rgb if rgb in (T.WARN, T.ALERT) else None, lw, dots)


def brackets(img, p, rgb, lw, tx=None, label=None, size=18):
    """The detector's box (brand v4): a plain azure box, square corners, 1 px of ink
    outside, its label on an ink plate flush on its top-left corner."""
    H, W = img.shape[:2]
    x0, y0 = int(p.x * W), int(p.y * H)
    x1, y1 = int((p.x + p.w) * W), int((p.y + p.h) * H)
    cv2.rectangle(img, (x0, y0), (x1, y1), T.bgr(T.INK), lw + 2)
    cv2.rectangle(img, (x0, y0), (x1, y1), T.bgr(T.AZURE if rgb is None else rgb), lw)
    if tx and label:
        w, h = tx.plate_size([(label, "SemiBold", T.TEXT)], size)
        tx.plate(img, x0 - lw // 2, max(0, y0 - lw // 2 - h), label, size)
    return x0, y0, x1, y1


def dashed(img, p0, p1, rgb, lw, dash=14):
    """A reference line (brand v4: no dashes on footage): a thin solid line, 1 px of ink."""
    p0 = tuple(int(v) for v in p0)
    p1 = tuple(int(v) for v in p1)
    cv2.line(img, p0, p1, T.bgr(T.INK), max(1, lw - 1) + 2, cv2.LINE_AA)
    cv2.line(img, p0, p1, T.bgr(rgb), max(1, lw - 1), cv2.LINE_AA)


def measures(img, p, mon, tx, scale, meters=True, meter_y=None):
    """Draw what the fall rule measures on one person: the hip's highest point over the
    last 1.5 s against where it is now, and the torso against straight up."""
    H, W = img.shape[:2]
    lw = max(2, round(3 * scale))
    d = mon.debug.get(p.track, {})
    tr = mon.tracks.get(p.track)
    hip, sho = p.hip, p.shoulder
    drop, ang = d.get("drop", 0.0), d.get("angle")
    if hip and tr and tr.hips:
        top = min(y for _, y, _ in tr.hips)
        hx, hy = px(hip, W, H)
        ty = int(top * H)
        col = T.WARN if drop > FP.drop else T.TEXT
        dashed(img, (hx - int(90 * scale), ty), (hx + int(90 * scale), ty), T.TEXT, lw)
        if hy - ty > 4:
            cv2.arrowedLine(img, (hx + int(60 * scale), ty), (hx + int(60 * scale), hy),
                            T.bgr(col), lw, cv2.LINE_AA, tipLength=min(0.4, 18 * scale / max(1, hy - ty)))
        cv2.circle(img, (hx, hy), lw + 5, T.bgr(col if drop > FP.drop else T.TEXT), -1, cv2.LINE_AA)
    if hip and sho and ang is not None:
        hx, hy = px(hip, W, H)
        sx, sy = px(sho, W, H)
        col = T.WARN if ang > FP.down_angle else T.AZURE
        L = int(np.hypot(sx - hx, sy - hy))
        dashed(img, (hx, hy), (hx, hy - L), T.TEXT, lw)
        cv2.line(img, (hx, hy), (sx, sy), T.bgr(col), lw + 2, cv2.LINE_AA)
        a0 = -90
        a1 = float(np.degrees(np.arctan2(sy - hy, sx - hx)))
        r = int(0.45 * L)
        lo, hi = sorted((a0, a1))
        if hi - lo > 180:
            lo, hi = hi, lo + 360
        cv2.ellipse(img, (hx, hy), (r, r), 0, lo, hi, T.bgr(col), lw, cv2.LINE_AA)
    if not meters:
        return
    # two meters along the bottom: value bar, threshold tick
    rows = [("Hip drop", min(drop, 1.0), 1.0, FP.drop, f"{drop:.2f} of body"),
            ("Torso tilt", ang or 0.0, 180.0, FP.down_angle,
             f"{ang:.0f}°" if ang is not None else "-")]
    size = round(19 * scale)
    pad = round(10 * scale)
    bh = max(3, round(6 * scale))
    rh = size + bh + 3 * pad // 2
    # top right: in a corner camera's view that is usually wall, not the floor
    # wide enough for a name and its value side by side, also in a narrow re-framed crop
    need = max(tx.width(n, size, "SemiBold") + tx.width(lab, size, "SemiBold")
               for n, _, _, _, lab in rows) + 3 * pad
    w = min(W - 4 * pad, max(int(0.40 * W), need))
    x0 = W - pad * 2 - w
    y = pad * 2 if meter_y is None else meter_y
    cv2.rectangle(img, (x0 - pad, y - pad), (x0 + w + pad, y + 2 * rh), T.bgr(T.INK), -1)
    for name, v, vmax, thr, label in rows:
        over = v > thr
        tx.put(img, name, (x0, y), size, T.TEXT, "SemiBold")
        tx.put(img, label, (x0 + w, y), size, T.WARN if over else T.TEXT_2,
               "Bold" if over else "SemiBold", "ra")
        by = y + size + pad // 2
        cv2.rectangle(img, (x0, by), (x0 + w, by + bh), T.bgr(T.LINE), -1)
        cv2.rectangle(img, (x0, by), (x0 + int(w * min(v, vmax) / vmax), by + bh),
                      T.bgr(T.WARN if over else T.HAZE), -1)
        xt = x0 + int(w * thr / vmax)
        cv2.line(img, (xt, by - max(2, bh // 2)), (xt, by + bh + max(2, bh // 2)), T.bgr(T.TEXT), max(2, lw - 1))
        y += rh


def down_timer(img, mon, people, tx, scale, top=0):
    """Under the status card: how long the person has been down since the drop."""
    for p in people:
        tr = mon.tracks.get(p.track)
        if tr and tr.state == "candidate":
            el = tr.down.elapsed(p.t) if tr.down.start is not None else 0.0
            pad, size = round(12 * scale), round(16 * scale)
            y = top + pad + round(18 * scale) + 2 * pad + pad // 2
            w = round(230 * scale)
            cv2.rectangle(img, (pad, y), (pad + w, y + size + 2 * pad + round(8 * scale)),
                          T.bgr(T.INK), -1)
            tx.put(img, f"down {el:.1f} of {FP.down_hold_s:.1f} s", (pad + pad, y + pad // 2 + 2),
                   size, T.WARN, "Bold")
            by = y + size + pad
            bh = max(3, round(5 * scale))
            cv2.rectangle(img, (pad + pad, by), (pad + w - pad, by + bh), T.bgr(T.LINE), -1)
            cv2.rectangle(img, (pad + pad, by),
                          (pad + pad + int((w - 2 * pad) * min(1, el / FP.down_hold_s)),
                           by + bh), T.bgr(T.WARN), -1)
            return


# ---------------------------------------------------------------- pipeline (4:3)
def pipeline(a):
    W, H, G = 1440, 1080, 12
    CW, CH = (W - 3 * G) // 2, (H - 3 * G) // 2
    cap = cv2.VideoCapture(a.video)
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    # one fixed crop for the whole clip, 4:3 like the panels, centered on the person
    cw = min(vw, int(round(vh * CW / CH)))
    xs = [p.x + p.w / 2 for _, _, ps in read_csv(a.csv, a.aspect) for p in ps]
    cx = float(np.median(xs)) * vw if xs else vw / 2
    x0 = int(np.clip(cx - cw / 2, 0, vw - cw))
    scale = CH / 480
    tx = Text()
    view = View(CW, CH, None, hold_alert=10.0)
    top = 66
    tmp = a.out + ".tmp.mp4"
    fps = 20.0
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    last = None
    for t, cam, people, events, mon in run(a.video, a.csv, a.aspect):
        shifted = [_shift(q, x0 / vw, cw / vw) for q in people]
        if t < a.start or t > a.end:
            view.render(t, shifted, events, mon, top=top)
            continue
        p = main_person(people, mon)
        panels = []
        # 1: the detector's box
        im = cam.copy()
        if p:
            brackets(im, p, None, 3, tx, f"Person {p.conf:.2f}", 18)
        panels.append(("Find the person", im))
        # 2: HRNet's keypoints
        im = cam.copy()
        for q in people:
            skeleton(im, q, None, 3)
        panels.append(("17 keypoints", im))
        # 3: what the fall rule measures
        im = dim(cam)
        if p:
            skeleton(im, p, None, 2, dots=False)
        panels.append(("Measure the drop and tilt", im))
        # 4: the privacy view, the only thing the app shows
        panels.append(("Privacy view and alert", view.render(t, shifted, events, mon, top=top)))

        canvas = np.full((H, W, 3), T.bgr(T.BG), np.uint8)
        for n, (label, im) in enumerate(panels, 1):
            if n < 4:
                im = cv2.resize(im[:, x0:x0 + cw], (CW, CH), interpolation=cv2.INTER_AREA)
            if n == 3 and p:
                # draw the measures at panel resolution so lines stay crisp
                q = _shift(p, x0 / vw, cw / vw)
                measures(im, q, mon, tx, scale, meter_y=90)
            r, c = divmod(n - 1, 2)
            X, Y = G + c * (CW + G), G + r * (CH + G)
            canvas[Y:Y + CH, X:X + CW] = im
            chip(canvas, label, n, X + 14, Y + 14, 30, tx)
        # panel 4: how long the person has been down, under the app's own status card
        X, Y = G + CW + G, G + CH + G
        down_timer(canvas[Y:Y + CH, X:X + CW], mon, people, tx, scale, top)
        out.write(canvas)
        last = canvas
    for _ in range(int(a.hold * fps)):
        out.write(last)
    out.release()
    subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-loglevel", "error", "-y", "-i", tmp, "-c:v", "libx264", "-threads", "4",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", a.out],
                   check=True)
    os.remove(tmp)
    print(a.out)


def _shift(p, x0, cw):
    """A copy of a person in the coordinates of a horizontal crop [x0, x0 + cw]."""
    import copy
    q = copy.copy(p)
    q.kps = p.kps.copy()
    q.kps[:, 0] = (p.kps[:, 0] - x0) / cw
    q.x, q.w = (p.x - x0) / cw, p.w / cw
    return q


# ---------------------------------------------------------------- timeline chart
def _timeline_data(clips):
    """Per clip: (label, t, hip drop, torso tilt, down, rule state, first fall alert), the
    rules re-run on the board's keypoints frame by frame."""
    data = []
    for label, video, csv, aspect in clips:
        ts, drops, angs, downs, states, alert = [], [], [], [], [], None
        for t, _, people, events, mon in run(video, csv, float(aspect)):
            pp = main_person(people, mon)
            dd = mon.debug.get(pp.track, {}) if pp else {}
            ts.append(t)
            drops.append(dd.get("drop", np.nan) if dd else np.nan)
            angs.append(dd["angle"] if dd and dd.get("angle") is not None else np.nan)
            downs.append(bool(dd.get("down")) if dd else False)
            # a frame without a pose keeps the last state (the rule keeps it too)
            states.append(mon.tracks[pp.track].state if pp and pp.track in mon.tracks
                          else (states[-1] if states else "idle"))
            for e in events:
                if e["event"] == "fall" and alert is None:
                    alert = (e["t"], e["since_drop_s"])
        data.append((label, np.array(ts), np.array(drops), np.array(angs), np.array(downs), states, alert))
    return data


def timeline(a):
    """Per clip, one column: hip drop, torso tilt, and whether the rule counts the person
    as down, over time. Behind them, the rule's state as bands over the full plot height
    (brand round 5, studio brand/charts.py bands()): amber "Checking" while it checks a fall,
    red "Fall alert" once it alerts. A README chart, 1600 x 900 on the `low` ground with the
    brand's head, footnote and mark (charts.chart)."""
    T.studio()                              # puts the studio's brand folder on sys.path
    import charts as C
    B = T.studio()
    clips = [a.clips[i:i + 4] for i in range(0, len(a.clips), 4)]
    data = _timeline_data(clips)
    spec = {"candidate": ("warn", "Checking"), "fallen": ("alert", "Fall alert")}
    BT = B.T

    def plot(fig, axes, fs=1.0):
        for c, (label, ts, drops, angs, downs, states, alert) in enumerate(data):
            rows = [(drops, FP.drop, f"alert line {FP.drop}", "hip drop", (-0.05, 1.25), BT.ACCENT),
                    (angs, FP.down_angle, f"alert line {FP.down_angle:.0f}°", "torso tilt (°)", (-5, 215), BT.TEXT)]
            for r, (y, thr, tl, yl, lim, col) in enumerate(rows):
                ax = axes[r, c]
                ax.set_xlim(ts[0], ts[-1])          # before bands(): its words are placed in pixels
                C.bands(ax, ts, states, spec, words=(r == 0))
                ax.axhline(thr, color=C.hexc(BT.HAZE), lw=C.px(1.5))
                ax.plot(ts, y, color=C.hexc(col), lw=C.px(3))
                # the alert line's name at its left end, over the calm stretch before any band
                ax.text(ts[0], thr, f" {tl}", color=C.hexc(BT.TEXT_2), fontsize=C.px(20 * fs),
                        ha="left", va="bottom")
                ax.set_ylim(*lim)
                ax.set_yticks([0, 0.5, 1.0] if r == 0 else [0, 50, 100, 150])
                if c == 0:
                    ax.set_ylabel(yl, color=C.hexc(BT.TEXT_2), fontsize=C.px(22 * fs))
            ax = axes[2, c]
            ax.set_xlim(ts[0], ts[-1])
            C.bands(ax, ts, states, spec, words=False, cap=0)
            # the down strip in haze, the band showing through
            ax.fill_between(ts, 0, 1, where=downs, color=C.hexc(BT.HAZE), alpha=0.7, lw=0, step="mid", zorder=2)
            ax.set_yticks([])
            ax.grid(False)
            if c == 0:
                ax.set_ylabel("down", rotation=0, ha="right", va="center", color=C.hexc(BT.TEXT_2),
                              fontsize=C.px(22 * fs))
            ax.set_xlabel("seconds", color=C.hexc(BT.TEXT_2), fontsize=C.px(22 * fs))
            for r in range(3):
                axes[r, c].tick_params(labelsize=C.px(22 * fs))
            said = f": alert {alert[1]:.1f} s after the drop" if alert else ": no alert"
            axes[0, c].set_title(label + said, loc="left", fontsize=C.px(28 * fs), fontweight="bold",
                                 color=C.hexc(BT.TEXT), pad=C.px(30))

    grid = dict(nrows=3, ncols=len(data), sharex="col", height_ratios=[3, 3, 0.8])
    C.chart(a.out, a.head, a.caption, a.foot, plot, left=110, bottom=70, right=10, top=58, top_pad=26,
            grid=grid, seed=4)
    print(a.out, [(d[0], d[6]) for d in data])
    if a.plot:      # the plot alone, transparent: the videos set it on their own ground
        import io

        from PIL import Image
        plt = C.mpl()
        W, H = 1456, 600
        kw = dict(grid)
        hr = kw.pop("height_ratios")
        fig, axes = plt.subplots(figsize=(W / 100, H / 100), dpi=100, squeeze=False,
                                 gridspec_kw={"height_ratios": hr}, **kw)
        fig.subplots_adjust(left=110 / W, bottom=70 / H, right=1 - 10 / W, top=1 - 58 / H)
        for ax in axes.flat:
            C.style(ax)
        fig.patch.set_alpha(0)
        fig.canvas.draw()
        plot(fig, axes)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, dpi=100)
        plt.close(fig)
        Image.open(buf).convert("RGBA").save(a.plot)
        print(a.plot)


# ---------------------------------------------------------------- frame grabs
def grab(a):
    tx = Text()
    for t, cam, people, events, mon in run(a.video, a.csv, a.aspect,
                                           parse_poly(a.bed) if a.bed else None):
        if t + 1e-6 >= a.t:
            break
    H, W = cam.shape[:2]
    scale = H / 480
    im = dim(cam, 0.75)
    view = View(W, H, parse_poly(a.bed) if a.bed else None)
    states = {p.track: mon.tracks[p.track].state for p in people if p.track in mon.tracks}
    for p in people:
        skeleton(im, p, STATE_RGB.get(states.get(p.track, "idle")), max(2, round(3 * scale)))
    p = main_person(people, mon)
    if p:
        measures(im, p, mon, tx, scale)
    if a.title:
        chip(im, a.title, 0, round(12 * scale), round(12 * scale), round(22 * scale), tx)
    # no mark: grabs are tiles of a composite, which gets the one mark (brand_stamp.py)
    cv2.imwrite(a.out, im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(a.out, f"t={t:.2f}", {k: v["state"] for k, v in mon.debug.items()})


class FaceBlur:
    """Blurs each person's head on the camera image, from HRNet's own face keypoints. For the
    stock clips, whose license does not allow showing recognizable people as unwell. A head
    keeps its last place for HOLD seconds when its keypoints drop out."""
    HOLD = 0.4

    def __init__(self):
        self.last = {}

    def __call__(self, cam, people, t):
        H, W = cam.shape[:2]
        for p in people:
            k = p.kps[:5]
            pts = k[k[:, 2] >= 0.3][:, :2] * (W, H)
            if len(pts) >= 3:
                c = pts.mean(0)
                r = np.linalg.norm(pts - c, axis=1).max()
                ears = np.linalg.norm((k[3, :2] - k[4, :2]) * (W, H))
                facing = min(k[3, 2], k[4, 2]) >= 0.3 and ears > 1.5 * r   # else in profile
                self.last[p.track] = (t, c, (1.8 if facing else 2.6) * r)
        self.last = {k: v for k, v in self.last.items() if t - v[0] <= self.HOLD}
        out = cam.copy()
        for _, (x, y), r in self.last.values():
            x0, x1 = max(0, int(x - r)), min(W, int(x + r))
            y0, y1 = max(0, int(y - r)), min(H, int(y + r))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            roi = out[y0:y1, x0:x1]
            soft = cv2.resize(cv2.resize(roi, (7, 7), interpolation=cv2.INTER_AREA),
                              (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
            m = np.zeros(roi.shape[:2], np.float32)
            cv2.circle(m, (int(x) - x0, int(y) - y0), int(r * 0.9), 1.0, -1)
            m = cv2.blur(m, (9, 9))[..., None]
            out[y0:y1, x0:x1] = (roi * (1 - m) + soft * m).astype(np.uint8)
        return out


def strip(a):
    """A row of moments from one clip, each the app's how-it-works view at that time."""
    tx = Text()
    bed = parse_poly(a.bed) if a.bed else None
    want = sorted(float(x) for x in a.times)
    caps = a.captions or [""] * len(want)
    tiles, j = [], 0
    view = None
    blur = FaceBlur() if a.blur_faces else None
    for t, cam, people, events, mon in run(a.video, a.csv, a.aspect, bed):
        if view is None:
            view = View(cam.shape[1], cam.shape[0], bed, hold_alert=a.hold)
        cam = blur(cam, people, t) if blur else cam
        img = view.render(t, people, events, mon, dim(cam, 0.8))
        if j < len(want) and t + 1e-6 >= want[j]:
            tiles.append(img)
            j += 1
    h = a.height
    tiles = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)
             for im in tiles]
    # brand v4: the tiles on the `low` ground, each caption under its tile in bone (the
    # number ExtraBold), the mark on the ground bottom right
    from PIL import Image
    B = T.studio()
    tw = tiles[0].shape[1]
    gap, m = round(h * 0.04), round(h * 0.07)
    cap_h = round(h * 0.17) if any(caps) else 0
    rows_n = (len(tiles) + a.cols - 1) // a.cols
    Wd = 2 * m + a.cols * tw + (a.cols - 1) * gap
    Hd = 2 * m + rows_n * (h + cap_h) + (rows_n - 1) * gap + round(h * 0.06)
    img = T.ground(Wd, Hd, "low")
    d = ImageDraw.Draw(img)
    cs = round(h * 0.062)
    for n, (im, cap) in enumerate(zip(tiles, caps), 1):
        r, c = divmod(n - 1, a.cols)
        x, y = m + c * (tw + gap), m + r * (h + cap_h + gap)
        img.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (x, y))
        d.rectangle((x, y, x + tw - 1, y + h - 1), outline=T.LINE, width=1)
        if cap:
            base = y + h + round(cap_h * 0.62)
            x2 = x + B.typo.put(d, (x, base), f"{n}", "ExtraBold", cs, fill=T.TEXT)
            B.typo.put(d, (x2 + round(cs * 0.5), base), cap, "SemiBold", cs, fill=T.TEXT)
    T.paste_mark(img, Wd - m, Hd - m)
    img.save(a.out, quality=90)
    print(a.out, len(tiles), "tiles")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("video"), p.add_argument("csv"), p.add_argument("out")
    p.add_argument("--aspect", type=float, default=1.5)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=1e9)
    p.add_argument("--hold", type=float, default=1.5, help="seconds to hold the last frame")
    p = sub.add_parser("timeline")
    p.add_argument("out")
    p.add_argument("--head", default="A fall stays down, bending over does not")
    p.add_argument("--caption", default="Hip drop and torso tilt against the fall rule's alert lines. "
                                         "Behind them: amber while it checks, red once it alerts")
    p.add_argument("--foot", nargs="+", default=["Board keypoints, rules re-run by scripts/explainers.py",
                                                 "CAUCAFall subject 6"])
    p.add_argument("--plot", help="also write the plot alone, transparent (for the videos)")
    p.add_argument("clips", nargs="+", help="LABEL VIDEO CSV ASPECT, repeated (the label gets \": alert N s after the drop\" or \": no alert\")")
    p = sub.add_parser("grab")
    p.add_argument("video"), p.add_argument("csv"), p.add_argument("t", type=float)
    p.add_argument("out")
    p.add_argument("--aspect", type=float, default=1.5)
    p.add_argument("--bed")
    p.add_argument("--title")
    p = sub.add_parser("strip")
    p.add_argument("out"), p.add_argument("video"), p.add_argument("csv")
    p.add_argument("times", nargs="+")
    p.add_argument("--captions", nargs="+")
    p.add_argument("--aspect", type=float, default=16 / 9)
    p.add_argument("--bed")
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--blur-faces", action="store_true", help="blur heads (stock clips of recognizable people)")
    p.add_argument("--hold", type=float, default=4.0)
    a = ap.parse_args()
    {"pipeline": pipeline, "timeline": timeline, "grab": grab, "strip": strip}[a.cmd](a)


if __name__ == "__main__":
    main()
