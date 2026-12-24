#!/usr/bin/env python3
"""Put the corner mark on a finished image, in place: the last step of every recipe that
writes a published still, chart or diagram (brand rule).

    .venv/bin/python scripts/brand_stamp.py IMAGE [IMAGE ...] [--pattern] [--corner br|bl|tr|tl]
        [--pad]

--pattern also lays the 3 % mark pattern behind the plain background (every pixel within
2 levels of the brand background), for cards, tables, charts and diagrams; footage stills
take the mark only. --pad adds a strip of background below the image for the mark, for
tables and panels that run to the edge, so it never sits on a border. Run it once per
fresh render: stamping twice stacks two marks.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand_tokens as T  # noqa: E402


def stamp(path, pattern=False, corner="br", pad=False):
    im = Image.open(path).convert("RGB")
    frac, margin = 0.035, 0.03
    if pad:
        W, H = im.size
        extra = round((frac + margin) * H)
        grown = Image.new("RGB", (W, H + extra), T.BG)
        grown.paste(im, (0, 0))
        frac, margin = frac * H / (H + extra), margin * H / (H + extra)
        im = grown
    if pattern:
        base = np.asarray(im)
        bg = (np.abs(base.astype(np.int16) - np.array(T.BG, np.int16)).max(axis=2) <= 2)
        pat = T.paste_pattern(Image.new("RGB", im.size, T.BG))
        im = Image.composite(pat, im, Image.fromarray((bg * 255).astype(np.uint8)))
    # paste_bug draws in the bottom-right of a box as tall as the image; slide that box so
    # its bottom-right corner is the one asked for (the mark is never mirrored)
    W, H = im.size
    reach = round((2 * margin + frac) * H)          # margin, mark, margin
    x2 = W if corner in ("br", "tr") else reach
    y2 = H if corner in ("br", "bl") else reach
    T.paste_bug(im, frac, margin=margin, box=(x2 - W, y2 - H, x2, y2))
    ext = os.path.splitext(path)[1].lower()
    im.save(path, quality=92) if ext in (".jpg", ".jpeg") else im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--pattern", action="store_true")
    ap.add_argument("--corner", default="br", choices=["br", "bl", "tr", "tl"])
    ap.add_argument("--pad", action="store_true")
    a = ap.parse_args()
    for p in a.images:
        stamp(p, a.pattern, a.corner, a.pad)
        print(p)


if __name__ == "__main__":
    main()
