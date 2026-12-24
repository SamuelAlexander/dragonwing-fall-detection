"""Recompute the README's one-off numbers from the raw keypoint CSVs and print one line each.

  .venv/bin/python scripts/trace_numbers.py > results/explainers/trace.log
  .venv/bin/python scripts/trace_numbers.py detectors > results/mac/gmdcsa/detector_last_frame.log

- The rule trace behind the explainer pictures (S06 chart, the three frame grabs, the S09 miss),
  replayed through the same Monitor as `explainers.py`.
- Board versus CPU reference keypoints on CAUCAFall S06 fall forward (the current build, RTMDet
  boxes, against `pose_ref.py --detector rtmdet`).
- `detectors`: the top person score of each detector, with no threshold, on the last frame of
  every GMDCSA-24 fall the YOLOX run missed (`results/mac/gmdcsa/eval.csv`), when the person
  is lying on the floor.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from explainers import run, main_person          # noqa: E402
from keypoints import read_csv                    # noqa: E402
from rules import Monitor                         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAUCA = os.path.expanduser("~/Datasets/caucafall/h264")
BOARD = os.path.join(ROOT, "results", "board", "caucafall_v3")


def clip(name):
    return os.path.join(CAUCA, name + ".mp4"), os.path.join(BOARD, name + ".csv")


def trace(name, at=()):
    """Print when the hip drop first passes the line, each alert, and the tilt at given times."""
    video, csv = clip(name)
    crossed, todo = False, sorted(at)
    for t, _, people, events, mon in run(video, csv, 1.5):
        p = main_person(people, mon)
        d = mon.debug.get(p.track, {}) if p else {}
        if not crossed and d.get("drop", 0) > mon.fp.drop:
            crossed = True
            print(f"{name}: hip drop passes {mon.fp.drop} at t={t:.2f} s (drop {d['drop']:.2f})")
        for e in events:
            print(f"{name}: event {e['event']} at t={e['t']:.2f} s, trigger {e.get('trigger')}")
        while todo and t + 1e-6 >= todo[0]:
            ang = d.get("angle")
            print(f"{name}: at t={todo.pop(0):.2f} s torso tilt "
                  f"{'none' if ang is None else f'{ang:.0f} degrees'}, state {d.get('state')}")


def gaps(name):
    """Each new track id that appears near an old one: hip distance in body heights, as
    Monitor._track measures it, against the 0.6 limit."""
    mon = Monitor()
    for _, t, people in read_csv(clip(name)[1], 1.5):
        for p in people:
            if p.track in mon.tracks or not p.hip:
                continue
            for tid, old in mon.tracks.items():
                if old.last_hip and t - old.last_t <= mon.fp.lost_s:
                    r = p.dist(p.hip, old.last_hip) / mon._body_h(old, p)
                    print(f"{name}: new track {p.track} at t={t:.2f} s, {r:.2f} body heights from "
                          f"track {tid} (last seen t={old.last_t:.2f} s); inherits if under 0.6")
        mon.update(t, people)


def peak_tilt(name):
    """The largest torso tilt in a clip, over every frame with a torso."""
    a = [p.torso_angle() for _, _, ps in read_csv(clip(name)[1], 1.5) for p in ps]
    print(f"{name}: peak torso tilt {max(x for x in a if x is not None):.0f} degrees")


def bed(name, poly, aspect):
    """Stock clip with a bed zone: when the bed started counting as empty for the exit that
    fired, and each bed event."""
    from rules import BedParams
    from run_rules import parse_poly
    mon = Monitor(bed=BedParams(parse_poly(poly)))
    path = os.path.join(ROOT, "results", "board", "stock", name + ".csv")
    for _, t, people in read_csv(path, aspect):
        for e in mon.update(t, people):
            if e["event"] == "bed-exit":
                print(f"{name}: bed empty from t={mon.empty.start:.2f} s (zone {poly})")
            if e["event"].startswith("bed"):
                print(f"{name}: event {e['event']} at t={e['t']:.2f} s")


def keypoint_px(board_csv, ref_csv, w, h):
    """Keypoint distance in pixels, board against the CPU reference: the first frame both
    files share, then the per-frame median over every frame with one person in both."""
    b = {fr: ps for fr, _, ps in read_csv(board_csv, w / h)}
    r = {fr: ps for fr, _, ps in read_csv(ref_csv, w / h)}
    meds = []
    for fr in sorted(set(b) & set(r)):
        if len(b[fr]) != 1 or len(r[fr]) != 1:
            continue
        kb, kr = b[fr][0].kps[:, :2], r[fr][0].kps[:, :2]
        dist = np.hypot((kb[:, 0] - kr[:, 0]) * w, (kb[:, 1] - kr[:, 1]) * h)
        if not meds:
            print(f"board vs CPU reference, first frame ({fr}), {w}x{h}: median "
                  f"{np.median(dist):.1f} px, worst {dist.max():.1f} px")
        meds.append(np.median(dist))
    print(f"board vs CPU reference, whole clip: per-frame median {np.median(meds):.1f} px "
          f"over {len(meds)} frames")


def detectors():
    import cv2
    from pose_ref import DETECTORS, Model, detect

    class FloatModel(Model):  # the float export takes RGB scaled to 0..1
        def __call__(self, x):
            return super().__call__(x.astype(np.float32) / 255.0)
    root = os.path.expanduser("~/Datasets/gmdcsa24/"
                              "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-5abac76")
    models = {"yolox w8a8": Model(DETECTORS["yolox"]),
              "yolox float": FloatModel(os.path.join(ROOT, "models/yolox_float/yolox.tflite")),
              "rtmdet w8a8": Model(DETECTORS["rtmdet"])}
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/mac/gmdcsa/eval.csv")))
            if r["expect"] == "fall" and r["result"] == "missed"]
    top = {k: [] for k in models}
    for r in rows:
        s, n = r["clip"].split("_Fall_")
        cap = cv2.VideoCapture(os.path.join(root, f"Subject {s[1:]}", "Fall", f"{n}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1)
        ok, frame = cap.read()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        line = []
        for k, m in models.items():
            _, sc = detect(m, rgb, 0.0)
            v = float(sc.max()) if len(sc) else 0.0
            top[k].append(v)
            line.append(f"{k} {v:.2f}")
        print(f"{r['clip']} last frame: " + ", ".join(line))
    # As the runs used them: YOLOX at pose_ref.py's default of 0.4 (until 2026-12-09),
    # RTMDet at 0.25 (results/mac/gmdcsa_rtmdet).
    thr = {"yolox w8a8": 0.4, "yolox float": 0.4, "rtmdet w8a8": 0.25}
    for k, v in top.items():
        side = sum(x >= thr[k] for x in v)
        print(f"{k}: top person score over {len(v)} clips, median {np.median(v):.2f}, "
              f"{min(v):.2f} to {max(v):.2f}; at or above its {thr[k]} threshold on {side} of "
              f"{len(v)}, below on {len(v) - side} of {len(v)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["detectors"]:
        detectors()
        sys.exit()
    trace("S06_Fallforward")
    trace("S07_Fallleft", at=[6.9])
    trace("S09_Fallforward", at=[5.5])
    trace("S10_Kneel", at=[4.7])
    peak_tilt("S06_Fallforward")
    peak_tilt("S06_Pickupobject")
    gaps("S09_Fallforward")
    bed("4052924", "0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1", 1920 / 1080)
    keypoint_px(os.path.join(BOARD, "S06_Fallforward.csv"),
                   os.path.join(ROOT, "results", "mac", "caucafall_rtmdet", "S06_Fallforward.csv"),
                   720, 480)
