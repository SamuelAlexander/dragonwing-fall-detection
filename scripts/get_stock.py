#!/usr/bin/env python3
"""Download the Pexels clips listed in test-data/stock/clips.csv (Pexels license).

    python3 scripts/get_stock.py ~/Datasets/fall-stock

Takes the 1080p (or nearest) file Pexels' download link redirects to, saves it as
<id>.mp4, and skips clips already on disk. The clips stay out of the repo; the CSV
keeps each clip's page URL for credits.
"""
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out = os.path.expanduser(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, "test-data/stock/clips.csv"), newline="") as f:
        clips = list(csv.DictReader(f))
    for c in clips:
        dest = os.path.join(out, f"{c['id']}.mp4")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        url = f"https://www.pexels.com/download/video/{c['id']}/"
        r = subprocess.run(["curl", "-sSL", "--fail", "-o", dest + ".part", url])
        if r.returncode == 0:
            os.replace(dest + ".part", dest)
            print(f"ok   {c['id']} {os.path.getsize(dest) / 1e6:.1f} MB {c['kind']}")
        else:
            print(f"FAIL {c['id']} {c['kind']}", file=sys.stderr)


if __name__ == "__main__":
    main()
