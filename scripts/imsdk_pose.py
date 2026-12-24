"""Read IMSDK pose metadata (`qtimlpostprocess module=hrnet`, text/x-raw).

In a detection -> pose daisy chain, `qtimlvconverter mode=roi-batch-cumulative` crops
every detection, and the pose stage emits one text buffer per crop (not per frame):

    PoseEstimation, poses=< "unknown, confidence=(double)0.798,
        keypoints=< "nose, confidence=(double)0.859, x=(double)0.252, y=(double)0.145,
                     color=(uint)16711935;", ... 17 entries ... >,
        connections=< ... >, id=(uint)65792;" >,
      timestamp=(guint64)100000000, sequence-index=(uint)1,
      sequence-num-entries=(uint)3, parent-id=(int)256;

each level escaped once more inside the one around it. `parent-id` is the `id` of the
detection box the crop came from, `sequence-num-entries` the number of crops in that
frame, and the keypoints are normalized to the detection box (x 0 at its left edge,
1 at its right), not to the frame (checked against the CPU reference, 2026-12-09).
`qtimlmetaparser module=json` drops the poses in QIM SDK 2.1, hence this parser.
Plain Python: no GStreamer import, testable on any machine.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_KP = re.compile(r"([A-Za-z][\w. ]*?), confidence=\(double\)([-\d.e+]+), "
                 r"x=\(double\)([-\d.e+]+), y=\(double\)([-\d.e+]+)")
_FIELD = {k: re.compile(rf"{k}=\((?:guint64|uint|int)\)(-?\d+)")
          for k in ("timestamp", "sequence-index", "sequence-num-entries", "parent-id")}
_POSE_CONF = re.compile(r"confidence=\(double\)([-\d.e+]+), keypoints=")


def _unescape_all(s: str) -> str:
    """Strip every level of backslash escaping (the structure is read by regex)."""
    while "\\" in s:
        s = re.sub(r"\\(.)", r"\1", s)
    return s


@dataclass
class PoseEntry:
    timestamp_ns: int
    parent_id: int           # id of the detection box this pose belongs to
    index: int               # 1-based position among this frame's crops
    count: int               # crops in this frame
    confidence: float
    kps: np.ndarray | None   # [17, 3]: x, y normalized to the parent box, score;
                             # None when the crop held no pose above the threshold


def parse(data: bytes | str) -> PoseEntry | None:
    """One pose buffer -> PoseEntry (kps None if the crop held no pose), or None if
    the buffer is not pose metadata at all (empty, GAP)."""
    s = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
    s = s.rstrip("\x00")
    if "PoseEstimation" not in s:
        return None
    flat = _unescape_all(s)
    kps = [(float(x), float(y), float(c)) for _, c, x, y in _KP.findall(flat)]
    fields = {}
    for k, rx in _FIELD.items():
        m = rx.findall(flat)
        fields[k] = int(m[-1]) if m else -1     # outer fields come last
    conf = _POSE_CONF.search(flat)
    return PoseEntry(fields["timestamp"], fields["parent-id"], fields["sequence-index"],
                     fields["sequence-num-entries"], float(conf.group(1)) if conf else 0.0,
                     np.array(kps[:17], np.float32) if len(kps) >= 17 else None)


def to_frame(kps: np.ndarray, box) -> np.ndarray:
    """Keypoints normalized to `box` (x, y, w, h normalized to the frame) -> frame."""
    out = kps.copy()
    out[:, 0] = box.x + kps[:, 0] * box.w
    out[:, 1] = box.y + kps[:, 1] * box.h
    return out
