"""Per-frame people with 17 COCO keypoints, and the body measures the rules use.

Coordinates are normalized to the frame (0-1) as IMSDK and `pose_ref.py` deliver them.
Distances and angles scale x by the frame's aspect ratio (width / height), so they come
out in frame-height units and real degrees.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
         "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_hip", "right_hip",
         "left_knee", "right_knee", "left_ankle", "right_ankle"]
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12
L_KNEE, R_KNEE, L_ANK, R_ANK = 13, 14, 15, 16
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
MIN_SCORE = 0.3   # keypoints below this peak score count as not seen


@dataclass
class Person:
    frame: int
    t: float
    track: int
    conf: float
    x: float
    y: float
    w: float
    h: float
    kps: np.ndarray            # [17, 3]: x, y, score
    aspect: float = 16 / 9

    # ---------------------------------------------------------------- keypoints
    def seen(self, k: int) -> bool:
        return bool(self.kps[k, 2] >= MIN_SCORE)

    def mid(self, a: int, b: int) -> tuple[float, float] | None:
        """Midpoint of a left/right pair, or the one that is seen, or None."""
        pts = [self.kps[k, :2] for k in (a, b) if self.seen(k)]
        if not pts:
            return None
        p = np.mean(pts, axis=0)
        return float(p[0]), float(p[1])

    @property
    def hip(self):
        return self.mid(L_HIP, R_HIP)

    @property
    def shoulder(self):
        return self.mid(L_SHO, R_SHO)

    def ankles(self) -> list[tuple[float, float]]:
        return [tuple(map(float, self.kps[k, :2])) for k in (L_ANK, R_ANK) if self.seen(k)]

    def knees(self) -> list[tuple[float, float]]:
        return [tuple(map(float, self.kps[k, :2])) for k in (L_KNEE, R_KNEE) if self.seen(k)]

    # ---------------------------------------------------------------- measures
    def dist(self, p, q) -> float:
        return math.hypot((p[0] - q[0]) * self.aspect, p[1] - q[1])

    def torso_len(self) -> float | None:
        s, h = self.shoulder, self.hip
        return self.dist(s, h) if s and h else None

    def torso_angle(self) -> float | None:
        """Degrees between the hip-to-shoulder line and straight up in the image:
        0 upright, 90 lying across the image. None without shoulders and hips."""
        s, h = self.shoulder, self.hip
        if not (s and h):
            return None
        dx, dy = (s[0] - h[0]) * self.aspect, s[1] - h[1]
        if dx == 0 and dy == 0:
            return None
        return math.degrees(math.atan2(abs(dx), -dy))

    def knee_angle(self) -> float | None:
        """Largest hip-knee-ankle angle over the two legs: about 180 straight, 90 seated."""
        best = None
        for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
            if not all(self.seen(k) for k in (hip, knee, ank)):
                continue
            a = (self.kps[hip, :2] - self.kps[knee, :2]) * [self.aspect, 1]
            b = (self.kps[ank, :2] - self.kps[knee, :2]) * [self.aspect, 1]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na == 0 or nb == 0:
                continue
            ang = math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1, 1))))
            best = ang if best is None else max(best, ang)
        return best

    def thigh_shin_ratio(self) -> float | None:
        """Image length of the thigh over the shin, best leg. About 1 standing or seated
        side-on; well under 1 when the thighs point at the camera (seated, facing it),
        which a 2D knee angle alone mistakes for straight legs."""
        best = None
        for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
            if not all(self.seen(k) for k in (hip, knee, ank)):
                continue
            thigh = self.dist(self.kps[hip, :2], self.kps[knee, :2])
            shin = self.dist(self.kps[knee, :2], self.kps[ank, :2])
            if shin > 0:
                r = thigh / shin
                best = r if best is None else max(best, r)
        return best

    @property
    def bottom(self) -> float:
        return self.y + self.h


def read_csv(path: str, aspect: float = 16 / 9) -> list[tuple[int, float, list[Person]]]:
    """CSV from pose_ref.py or the board app -> [(frame, t, [Person, ...])], in order.
    Frames with nobody in them appear only if the writer listed them (track -1)."""
    frames: dict[int, tuple[float, list[Person]]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            fr, t = int(r["frame"]), float(r["t"])
            people = frames.setdefault(fr, (t, []))[1]
            if int(r["track"]) < 0:
                continue
            kps = np.array([[float(r[f"k{k}_x"]), float(r[f"k{k}_y"]), float(r[f"k{k}_s"])]
                            for k in range(17)], np.float32)
            people.append(Person(fr, t, int(r["track"]), float(r["conf"]),
                                 float(r["x"]), float(r["y"]), float(r["w"]),
                                 float(r["h"]), kps, aspect))
    return [(fr, t, ps) for fr, (t, ps) in sorted(frames.items())]
