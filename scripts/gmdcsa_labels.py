#!/usr/bin/env python3
"""Turn GMDCSA-24's per-subject CSVs into our clip labels.

    python3 scripts/gmdcsa_labels.py ~/Datasets/gmdcsa24/<extracted folder> test-data/gmdcsa

Writes two files. labels.csv (scored without a bed zone): falls to the floor, including
from a bed to the floor (expect `fall`), and daily activities that do not lie down on a
bed (expect `none`). labels_bed.csv: falls onto a bed and lying down on a bed, which need
a bed polygon per camera view; our rules treat going down onto the bed as lying down, not
as a fall, by design. Event time = the start of the dataset's "Falling" interval.
"""
import csv
import os
import re
import sys

ONTO_BED = re.compile(r"\bon the bed\b", re.I)
TO_FLOOR = re.compile(r"\b(floor|ground)\b", re.I)
LIES_DOWN = re.compile(r"\b(sleep\w*|lying|lie)\b", re.I)
FALL_START = re.compile(r"Fall\w*\s*\([^)]*\)?\s*\[\s*([\d.]+)")


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    plain, bed = [], []
    for s in range(1, 5):
        for kind in ("Fall", "ADL"):
            with open(os.path.join(root, f"Subject {s}", f"{kind}.csv"), newline="") as f:
                rows = list(csv.reader(f))
            for r in rows[1:]:
                if not r or not r[0].strip():
                    continue
                name = r[0].strip().removesuffix(".mp4")
                desc = ",".join(r[4:-1]).strip()
                classes = r[-1].strip()
                clip = f"S{s}_{kind}_{name}"
                m = FALL_START.search(classes)
                event = m.group(1).rstrip(".") if (kind == "Fall" and m) else ""
                row = dict(clip=clip, aspect="16:9", start_s="0", end_s="", bed="",
                           event_s=event, note=f"{desc} | {classes}")
                if kind == "Fall":
                    if ONTO_BED.search(desc) and not TO_FLOOR.search(desc):
                        bed.append(dict(row, expect="fall-on-bed"))
                    else:
                        plain.append(dict(row, expect="fall"))
                elif LIES_DOWN.search(desc) and "bed" in desc.lower():
                    bed.append(dict(row, expect="none"))
                else:
                    plain.append(dict(row, expect="none"))
    keys = ["clip", "aspect", "start_s", "end_s", "bed", "expect", "event_s", "note"]
    for name, rows in (("labels.csv", plain), ("labels_bed.csv", bed)):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        n_fall = sum(r["expect"].startswith("fall") for r in rows)
        print(f"{name}: {len(rows)} clips, {n_fall} falls, {len(rows) - n_fall} other")


if __name__ == "__main__":
    main()
