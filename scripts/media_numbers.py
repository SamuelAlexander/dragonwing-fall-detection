#!/usr/bin/env python3
"""Every number the videos, covers and cards show, read from the raw runs in results/ and
the rules' own parameters, into results/media_numbers.json (so no figure on screen is typed).

    python3 scripts/media_numbers.py            # writes results/media_numbers.json

render_video.py and media/brand.json (render.py) read that file.
"""
import csv
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rules import BedParams, FallParams  # noqa: E402

R = os.path.join(ROOT, "results")


def summary(path, kind, result):
    """("22", "25") from a line like "fall: 22 of 25 ok" in an eval_clips.py summary."""
    for line in json.load(open(path))["summary"]:
        m = re.fullmatch(rf"{kind}: (\d+) of (\d+) {result}", line)
        if m:
            return int(m.group(1)), int(m.group(2))
    raise SystemExit(f"no '{kind}: N of M {result}' in {path}")


def bench(label):
    for r in csv.DictReader(open(os.path.join(R, "bench", "bench_log.csv"))):
        if r["label"] == label:
            return float(r["mean_ms"]), r["threads"]
    raise SystemExit(f"no {label} in bench_log.csv")


def fps(log, pat):
    for line in open(os.path.join(R, "bench", log)):
        m = re.search(pat, line)
        if m:
            return float(m.group(1))
    raise SystemExit(f"no FPS in {log}")


def main():
    held = os.path.join(R, "board", "caucafall_v3", "eval_heldout.json")
    ok, n = summary(held, "fall", "ok")
    miss, _ = summary(held, "fall", "missed")
    false, n_none = summary(held, "none", "false alert")
    lat = [float(r["latency_s"]) for r in csv.DictReader(open(held.replace(".json", ".csv")))
           if r["expect"] == "fall" and r["result"] == "ok"]
    npu_ms, _ = bench("rtmdet htp default")
    cpu_rows = [r for r in csv.DictReader(open(os.path.join(R, "bench", "bench_log.csv")))
                if r["backend"] == "cpu" and r["model"] == "person_detector.tflite"]
    cpu = max(cpu_rows, key=lambda r: int(r["threads"] or 0))
    out = {
        "held_caught": f"{ok} of {n}",
        "held_ok": ok, "held_n": n,
        "held_missed": f"{miss} of {n}",
        "held_false": f"{false} of {n_none}",
        "held_latency_s": round(statistics.median(lat), 1),
        "hold_s": FallParams().down_hold_s,
        "bed_exit_s": BedParams([(0, 0), (1, 0), (1, 1)]).exit_hold_s,
        "rtmdet_npu_ms": round(npu_ms, 1),
        "rtmdet_cpu_ms": round(float(cpu["mean_ms"]), 1),
        "cpu_threads": int(cpu["threads"]),
        "app_fps": fps("pipeline_1080p_view_2026-12-16.log", r"([\d.]+) FPS end to end"),
        "cpu_fps": fps("pipeline_cpu_1080p.log", r"\(([\d.]+) FPS, CPU"),
    }
    path = os.path.join(R, "media_numbers.json")
    json.dump(out, open(path, "w"), indent=1)
    open(path, "a").write("\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
