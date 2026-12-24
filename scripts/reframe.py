"""Re-compose a clip for a narrower shape: a crop window that follows the people, drawn on
after cropping so the app's overlays stay inside the picture.

The window keeps the full height and slides horizontally. Its center follows the middle of
everyone the board found (box centers), held through gaps, eased over about a second, so
the camera seems to pan gently rather than jump. Rules always run on the uncropped
keypoints; only the drawing sees the shifted copies.
"""
from __future__ import annotations

import copy

import numpy as np

from keypoints import read_csv


def focus_track(csv_path, aspect, n_frames, fps, smooth_s=1.2, default=0.5):
    """Per video frame, the x center (fraction of the width) to keep in the window."""
    xs = np.full(n_frames, np.nan)
    for fr, _, ps in read_csv(csv_path, aspect):
        if 0 <= fr < n_frames and ps:
            xs[fr] = float(np.mean([p.x + p.w / 2 for p in ps]))
    if np.isnan(xs).all():
        return np.full(n_frames, default)
    idx = np.arange(n_frames)
    ok = ~np.isnan(xs)
    xs = np.interp(idx, idx[ok], xs[ok])          # hold the nearest known position
    k = max(1, int(smooth_s * fps))
    pad = np.pad(xs, (k, k), mode="edge")
    kern = np.ones(2 * k + 1) / (2 * k + 1)
    return np.convolve(pad, kern, mode="valid")


def window(cx, src_w, src_h, aspect):
    """(x0, width) in pixels of a full-height window of this aspect centered near cx."""
    cw = min(src_w, int(round(src_h * aspect)))
    x0 = int(np.clip(cx * src_w - cw / 2, 0, src_w - cw))
    return x0, cw


def shift_person(p, x0f, cwf):
    """A copy of a person in the window's coordinates; `.orig` keeps the original."""
    q = copy.copy(p)
    q.kps = p.kps.copy()
    q.kps[:, 0] = (p.kps[:, 0] - x0f) / cwf
    q.x, q.w = (p.x - x0f) / cwf, p.w / cwf
    if hasattr(p, "aspect"):
        q.aspect = p.aspect * cwf    # the window's own width to height
    q.orig = p
    return q


def shift_poly(poly, x0f, cwf):
    return [((x - x0f) / cwf, y) for x, y in poly] if poly else poly
