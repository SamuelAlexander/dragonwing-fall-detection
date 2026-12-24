#!/usr/bin/env python3
"""Turn CAUCAFall's per-frame label files into our clip labels.

    python3 scripts/caucafall_labels.py "~/Datasets/caucafall/Dataset CAUCAFall/CAUCAFall" test-data/caucafall

Each activity folder holds one .avi and one YOLO-format .txt per frame (class 0 nofall,
1 fall). Fall folders expect `fall`, with the event time at the first frame labeled
`fall`; the five daily activities (hop, kneel, pick up object, sit down, walk) expect
`none`. The split was fixed before any result was seen (2026-12-09): subjects 1-5 for
development and tuning, 6-10 held out for evaluation.
"""
import csv
import glob
import os
import re
import sys

import cv2

DEV = {1, 2, 3, 4, 5}


def main():
    root, out = os.path.expanduser(sys.argv[1]), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rows = []
    for subj in sorted(glob.glob(os.path.join(root, "Subject.*")),
                       key=lambda p: int(p.rsplit(".", 1)[1])):
        s = int(subj.rsplit(".", 1)[1])
        for act in sorted(os.listdir(subj)):
            folder = os.path.join(subj, act)
            vids = glob.glob(os.path.join(folder, "*.avi"))
            if not vids:
                continue
            cap = cv2.VideoCapture(vids[0])
            fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            labels = []
            for t in glob.glob(os.path.join(folder, "*.txt")):
                m = re.search(r"(\d+)\.txt$", os.path.basename(t))
                if not m:
                    continue
                with open(t) as f:
                    cls = [int(line.split()[0]) for line in f if line.strip()]
                labels.append((int(m.group(1)), max(cls) if cls else -1))
            labels.sort()
            fall_idx = [i for i, (_, c) in enumerate(labels) if c == 1]
            is_fall = act.lower().startswith("fall")
            event = f"{fall_idx[0] / fps:.2f}" if (is_fall and fall_idx) else ""
            rows.append(dict(
                clip=f"S{s:02d}_{act.replace(' ', '')}", split="dev" if s in DEV else "eval",
                video=os.path.relpath(vids[0], root), aspect=f"{w:.0f}:{h:.0f}",
                start_s="0", end_s="", bed="", expect="fall" if is_fall else "none",
                event_s=event,
                note=f"{n} frames at {fps:.0f} FPS; {len(fall_idx)} of {len(labels)} label files say fall"))
    keys = ["clip", "split", "video", "aspect", "start_s", "end_s", "bed", "expect", "event_s", "note"]
    for split in ("dev", "eval"):
        with open(os.path.join(out, f"labels_{split}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(r for r in rows if r["split"] == split)
    for split in ("dev", "eval"):
        sub = [r for r in rows if r["split"] == split]
        print(split, len(sub), "clips,", sum(r["expect"] == "fall" for r in sub), "falls")


if __name__ == "__main__":
    main()
