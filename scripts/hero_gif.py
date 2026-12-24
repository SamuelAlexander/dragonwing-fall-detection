#!/usr/bin/env python3
"""Make images/hero.gif from results/explainers/pipeline-s06.mp4 with the state colors kept.

A GIF has 256 colors. The palette ffmpeg builds from the clip spends them on the gray
camera image, so the small state words (All clear in green, Checking in amber) and the red
Fall chip drift to gray or get dithered. This builds that palette with room to spare, adds
the brand's footage and state colors exactly (scripts/brand_tokens.py), and maps every
frame to it without dithering, so a flat chip stays flat.

    .venv/bin/python scripts/hero_gif.py results/explainers/pipeline-s06.mp4 images/hero.gif

The overlay is the corner mark (assets/logo/corner-mark-720x540.png). Needs ffmpeg
(FFMPEG in the environment, or on PATH) and Pillow.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = os.environ.get("FFMPEG", "ffmpeg")
KEEP = [T.INK, T.TEXT, T.TEXT_2, T.AZURE, T.SIDE_L, T.SIDE_R, T.AQUA, T.OK, T.WARN, T.ALERT, T.ALERT_FILL]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=2.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--mark", default=os.path.join(ROOT, "assets", "logo", "corner-mark-720x540.png"))
    a = ap.parse_args()
    pre = f"[0]fps={a.fps},scale={a.width}:-1:flags=lanczos[v];[v][1]overlay=0:0"
    base = [FF, "-v", "error", "-y", "-threads", "4", "-ss", str(a.start), "-i", a.src, "-i", a.mark]
    with tempfile.TemporaryDirectory() as tmp:
        pal = os.path.join(tmp, "pal.png")
        n = 256 - len(KEEP)
        subprocess.run(base + ["-filter_complex", f"{pre},palettegen=max_colors={n}:stats_mode=full"
                               ":reserve_transparent=0", pal], check=True)
        cols = []
        for c in Image.open(pal).convert("RGB").getdata():
            if c not in cols:
                cols.append(c)
        cols = [c for c in cols if c not in KEEP][:n] + KEEP
        cols += [cols[0]] * (256 - len(cols))
        img = Image.new("RGB", (16, 16))
        img.putdata(cols)
        img.save(pal)
        subprocess.run(base + ["-i", pal, "-filter_complex", f"{pre}[f];[f][2]paletteuse=dither=none",
                               a.out], check=True)
    print(a.out)


if __name__ == "__main__":
    main()
