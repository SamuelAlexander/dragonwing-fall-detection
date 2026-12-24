#!/usr/bin/env python3
"""Photos for the brand's covers and the README diagram (brand v4), all from the app's own
replay of CAUCAFall subject 6, fall forward: the board's keypoints with the rules re-run,
as scripts/eval_clips.py does.

    .venv/bin/python scripts/brand_photos.py diagram VIDEO CSV
        writes images/src/assets/{camera,privacy,alert}.jpg and the alert card of
        images/src/how-it-works.html and how-it-works-phone.html (the time since the drop
        is the app's own event)

As photo functions for ~/Projects/studio/brand/tools/render.py (media/brand.json):

    thumb(w, h)     the camera frame 0.9 s after the alert, cropped to w x h around the
                    person, the skeleton in the alert red and the one alert chip
    privacy(w, h)   the privacy view the app draws at that moment, cropped round the person
    bed(w, h)       Pexels 4052924 at 24.5 s: the bed-empty clock running (the zone and
                    the status in amber), cropped round the person

VIDEO is the clip (default: the H.264 copy the board ran, ~/Datasets/caucafall/h264, or the
films' cache of the dataset's PNG frames); CSV its board keypoints.
"""
from __future__ import annotations

import os
import re
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import brand_tokens as T  # noqa: E402
from explainers import run  # noqa: E402
from render_view import Text, View, skeleton  # noqa: E402

CLIP = "S06_Fallforward"
CSV = os.path.join(ROOT, "results", "board", "caucafall_v3", CLIP + ".csv")
SOURCES = [os.path.expanduser(f"~/Datasets/caucafall/h264/{CLIP}.mp4"),
           os.path.expanduser(f"~/Library/Caches/fall-detection-films/{CLIP}.mp4")]
AFTER = 0.9          # seconds after the alert: the person is down and the chip is up


def video():
    return next(p for p in SOURCES if os.path.exists(p))


def moment(path=None, csv=CSV, after=AFTER):
    """(camera BGR, people, monitor, event) at `after` s past the first fall alert."""
    alert = None
    for t, cam, people, events, mon in run(path or video(), csv, 1.5):
        for e in events:
            if e["event"] == "fall" and alert is None:
                alert = e
        if alert and t >= alert["t"] + after:
            return cam, people, mon, alert, t
    raise SystemExit("no fall alert in " + csv)


def _crop(W, H, w, h, cx, cy):
    """The largest w:h window inside W x H centered as near (cx, cy) as it can be."""
    k = min(W / w, H / h)
    cw, ch = int(w * k), int(h * k)
    x = int(np.clip(cx - cw / 2, 0, W - cw))
    y = int(np.clip(cy - ch / 2, 0, H - ch))
    return x, y, cw, ch


def _shift(p, x, y, cw, ch, W, H):
    import copy
    q = copy.copy(p)
    q.kps = p.kps.copy()
    q.kps[:, 0] = (p.kps[:, 0] * W - x) / cw
    q.kps[:, 1] = (p.kps[:, 1] * H - y) / ch
    q.x, q.y, q.w, q.h = (p.x * W - x) / cw, (p.y * H - y) / ch, p.w * W / cw, p.h * H / ch
    return q


def thumb(w, h):
    cam, people, mon, alert, t = moment()
    H, W = cam.shape[:2]
    p = next(q for q in people if q.track == alert["track"])
    x, y, cw, ch = _crop(W, H, w, h, (p.x + p.w / 2) * W, (p.y + p.h / 2) * H)
    im = cv2.resize(cam[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_CUBIC)
    q = _shift(p, x, y, cw, ch, W, H)
    s = w / 1600
    skeleton(im, q, T.ALERT, max(3, round(7.5 * s)))
    tx = Text()
    size = max(20, round(36 * s * 1.6))
    bw, bh = tx.plate_size([("Fall", "Bold", T.TEXT)], size)
    bx = int(np.clip(q.x * w, 16, w - bw - 16))
    by = int(np.clip(q.y * h - bh - 12 * s, 16, h - bh - 16))
    tx.alert_chip(im, bx, by, "Fall", size)
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


def privacy(w, h):
    cam, people, mon, alert, t = moment()
    H, W = cam.shape[:2]
    p = next(q for q in people if q.track == alert["track"])
    x, y, cw, ch = _crop(W, H, w, h, (p.x + p.w / 2) * W, (p.y + p.h / 2) * H)
    im = np.full((h, w, 3), T.bgr(T.INK), np.uint8)
    q = _shift(p, x, y, cw, ch, W, H)
    s = w / 1600
    skeleton(im, q, T.ALERT, max(3, round(7.5 * s)))
    tx = Text()
    size = max(20, round(36 * s * 1.6))
    bw, bh = tx.plate_size([("Fall", "Bold", T.TEXT)], size)
    tx.alert_chip(im, int(np.clip(q.x * w, 16, w - bw - 16)),
                  int(np.clip(q.y * h - bh - 12 * s, 16, h - bh - 16)), "Fall", size)
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


BED = "0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1"       # Pexels 4052924's mattress outline (README Step 5)


def bed(w, h, at=24.5):
    from rules import BedParams, Monitor  # noqa: F401
    from run_rules import parse_poly
    from keypoints import read_csv
    poly = parse_poly(BED)
    src = os.path.expanduser("~/Datasets/fall-stock/h264/4052924.mp4")
    csv = os.path.join(ROOT, "results", "board", "stock", "4052924.csv")
    for t, cam, people, events, mon in run(src, csv, 1.778, poly):
        if t >= at:
            break
    H, W = cam.shape[:2]
    p = max(people, key=lambda q: q.h) if people else None
    cx = (p.x + p.w / 2) * W if p else W / 2
    x, y, cw, ch = _crop(W, H, w, h, cx, H / 2)
    crop = cv2.resize(cam[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_AREA)
    ps = [_shift(q, x, y, cw, ch, W, H) for q in people]
    vpoly = [((px * W - x) / cw, (py * H - y) / ch) for px, py in poly]
    view = View(w, h, vpoly, 4.0)
    view.scale = h / 480 * 0.9
    im = view.render(t, ps, [], mon, crop, clock=False)
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


def diagram(path=None, csv=CSV):
    """The diagram's three pictures and its alert row, from the same moment."""
    out = os.path.join(ROOT, "images", "src", "assets")
    os.makedirs(out, exist_ok=True)
    cam, people, mon, alert, t = moment(path, csv)
    H, W = cam.shape[:2]
    cv2.imwrite(os.path.join(out, "camera.jpg"), cam, [cv2.IMWRITE_JPEG_QUALITY, 92])
    # the privacy view, as the app draws it at that moment (a fresh View, so its alert is up)
    view = View(W, H, None, hold_alert=10.0)
    priv = view.render(t, people, [alert], mon)
    cv2.imwrite(os.path.join(out, "privacy.jpg"), priv, [cv2.IMWRITE_JPEG_QUALITY, 92])
    # the alert's crop: the person on the privacy view, in a thin alert box
    p = next(q for q in people if q.track == alert["track"])
    x, y, cw, ch = _crop(W, H, 4, 3, (p.x + p.w / 2) * W, (p.y + p.h / 2) * H)
    k = max(p.w * W / cw, p.h * H / ch) / 0.75        # the person fills three quarters
    cw2, ch2 = int(cw * k), int(ch * k)
    x = int(np.clip((p.x + p.w / 2) * W - cw2 / 2, 0, W - cw2))
    y = int(np.clip((p.y + p.h / 2) * H - ch2 / 2, 0, H - ch2))
    blank = np.full_like(cam, T.bgr(T.INK))
    skeleton(blank, p, T.ALERT, 3)
    crop = cv2.resize(blank[y:y + ch2, x:x + cw2], (220, 165), interpolation=cv2.INTER_AREA)
    cv2.rectangle(crop, (1, 1), (218, 163), T.bgr(T.ALERT), 2)
    cv2.imwrite(os.path.join(out, "alert.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    # the alert card in both diagrams (full and phone): the app's own time since the drop
    since = f'{alert["since_drop_s"]:.1f} s'
    cards = {"how-it-works.html":
             ('<div class="card alert desk" id="a1" style="left:1132px; top:308px; width:388px"><img src="assets/alert.jpg" alt="">'
              f'<div class="name">Fall</div><div class="what">Room 1, after the drop</div><div class="t">{since}</div></div>'),
             "how-it-works-phone.html":
             ('<div class="card alert desk" id="a1" style="left:646px; top:340px; width:356px"><img src="assets/alert.jpg" alt="">'
              f'<div class="t">{since}</div><div class="name">Fall</div><div class="what">Room 1</div></div>')}
    for name, card in cards.items():
        html = os.path.join(ROOT, "images", "src", name)
        s = open(html).read()
        s = re.sub(r"(<!-- alert: written by brand_photos.py diagram -->).*?(<!-- /alert -->)",
                   lambda m: m.group(1) + "\n  " + card + "\n  " + m.group(2), s, flags=re.S)
        open(html, "w").write(s)
    print(out, f"t={t:.2f} alert at {alert['t']} since_drop_s={alert['since_drop_s']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "diagram":
        diagram(*(sys.argv[2:4]))
    else:
        print(__doc__)
