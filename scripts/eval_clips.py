#!/usr/bin/env python3
"""Evaluate whole clips against hand labels: did the expected event fire, how late,
and did anything else fire?

    python3 scripts/eval_clips.py LABELS.csv POSE_DIR [--out results/x/eval]

LABELS.csv columns: clip, aspect, start_s, end_s, bed (x,y,... normalized), expect
(fall, bed-exit, bed-edge or none; anything else is reported but not scored), event_s (hand-labeled time of the event), note.
POSE_DIR holds <clip>.csv keypoint files. Writes <out>.csv (one row per clip) and
<out>.json (totals), and prints the table.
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
from run_rules import parse_aspect, parse_poly  # noqa: E402

ALERTS = ("fall", "bed-exit", "bed-edge")


def evaluate(labels_path, pose_dir, fall=None):
    rows = []
    for lab in csv.DictReader(open(labels_path, newline="")):
        path = os.path.join(pose_dir, f"{lab['clip']}.csv")
        if not os.path.exists(path):
            rows.append(dict(clip=lab["clip"], expect=lab["expect"], result="no pose file"))
            continue
        start = float(lab["start_s"] or 0)
        end = float(lab["end_s"]) if lab.get("end_s") else float("inf")
        bed = BedParams(parse_poly(lab["bed"])) if lab["bed"] else None
        mon = Monitor(fall or FallParams(), bed)
        events, t_last = [], 0.0
        for _, t, people in read_csv(path, parse_aspect(lab["aspect"])):
            if start <= t <= end:
                events += mon.update(t, people)
                t_last = t
        alerts = [e for e in events if e["event"] in ALERTS]
        exp = lab["expect"]
        hit = [e for e in alerts if e["event"] == exp]
        other = [e for e in alerts if e["event"] != exp]
        if exp == "none":
            result = "ok" if not alerts else "false alert"
        elif exp == "fall-on-bed":
            # Going down onto the bed is lying down: with a bed zone it should raise nothing.
            # Without one it counts as a fall, so a fall alert is what the rules do there.
            if not alerts:
                result = "no alert"
            elif lab["bed"]:
                result = "false alert"
            else:
                result = "alerted without zone"
        elif hit:
            result = "ok" if not [e for e in other if e["event"] != "bed-edge"] else "ok + extra"
        elif exp == "fall" and any(tr.state == "candidate" and tr.down.elapsed(t_last) > 0
                                   for tr in mon.tracks.values()):
            # Dropped and still down when the clip ran out: the alert needs `down_hold_s`
            # on the floor, and short dataset clips stop before that.
            result = "pending at clip end"
        else:
            result = "missed"
        latency = ""
        if hit and lab["event_s"]:
            latency = f"{hit[0]['t'] - float(lab['event_s']):.1f}"
        rows.append(dict(clip=lab["clip"], expect=exp, result=result, latency_s=latency,
                         events=" ".join(f"{e['event']}@{e['t']:.1f}" for e in alerts),
                         note=lab["note"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("pose_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = evaluate(a.labels, a.pose_dir)
    keys = ["clip", "expect", "result", "latency_s", "events", "note"]
    tot = {k: sum(r["result"] == k for r in rows)
           for k in ("ok", "ok + extra", "pending at clip end", "missed", "false alert",
                     "alerted without zone", "no alert", "no pose file")}
    print(" | ".join(keys[:5]))
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in keys[:5]))
    print(json.dumps(tot))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        # One line per expected label and result, e.g. "fall: 22 of 25 ok", so a ratio in the
        # README traces to this file.
        summary = []
        for exp in dict.fromkeys(r["expect"] for r in rows):
            group = [r for r in rows if r["expect"] == exp]
            for res in dict.fromkeys(r["result"] for r in group):
                n = sum(r["result"] == res for r in group)
                summary.append(f"{exp}: {n} of {len(group)} {res}")
        json.dump(dict(totals=tot, summary=summary, command=" ".join(sys.argv)),
                  open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
