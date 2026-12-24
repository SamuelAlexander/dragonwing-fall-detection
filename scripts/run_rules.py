#!/usr/bin/env python3
"""Replay a keypoint CSV (from pose_ref.py or the board) through the rules.

    python3 scripts/run_rules.py POSE.csv [--aspect 4:3] [--bed x,y,x,y,...] [--debug OUT.csv]

Prints one JSON event per line, the same JSON the live app publishes over MQTT.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from keypoints import read_csv  # noqa: E402
from rules import BedParams, FallParams, Monitor  # noqa: E402


def parse_aspect(s: str) -> float:
    if ":" in s:
        a, b = s.split(":")
        return float(a) / float(b)
    return float(s)


def parse_poly(s: str) -> list[tuple[float, float]]:
    v = [float(x) for x in s.split(",")]
    return list(zip(v[::2], v[1::2]))


def replay(path, aspect, bed=None, fall=None, debug_path=None):
    mon = Monitor(fall or FallParams(), BedParams(bed) if bed else None)
    events, dbg = [], []
    for frame, t, people in read_csv(path, aspect):
        events += mon.update(t, people)
        if debug_path:
            for p in people:
                d = mon.debug.get(p.track, {})
                dbg.append(dict(frame=frame, t=t, track=p.track, **d))
    if debug_path and dbg:
        keys = sorted({k for r in dbg for k in r}, key=lambda k: list(dbg[0]).index(k)
                      if k in dbg[0] else 99)
        with open(debug_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(dbg)
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--aspect", default="16:9", help="frame width:height")
    ap.add_argument("--bed", help="bed polygon, normalized x,y pairs")
    ap.add_argument("--debug", help="write per-frame measures to this CSV")
    a = ap.parse_args()
    for e in replay(a.csv, parse_aspect(a.aspect), parse_poly(a.bed) if a.bed else None,
                    debug_path=a.debug):
        print(json.dumps(e))


if __name__ == "__main__":
    main()
