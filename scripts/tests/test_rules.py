"""Rules on synthetic stick figures. Run: python3 scripts/tests/test_rules.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from keypoints import Person  # noqa: E402
from rules import BedParams, Monitor  # noqa: E402

ASPECT = 16 / 9
FPS = 15


def figure(t, hip=(0.5, 0.6), body=0.5, torso=0.0, knee=180.0, track=1, facing=1, legs=None):
    """A stick person. torso: degrees from upright (positive leans towards +x);
    knee: hip-knee-ankle angle (180 straight, 90 seated, thigh pointing `facing`);
    legs: direction of the shins, default opposite the torso (180 = straight down)."""
    def step(p, length, deg):  # deg from straight up, clockwise towards +x
        r = math.radians(deg)
        return (p[0] + length * math.sin(r) / ASPECT, p[1] - length * math.cos(r))
    sho = step(hip, body / 3, torso)
    head = step(sho, body * 0.12, torso)
    shin_deg = torso + 180 if legs is None else legs
    thigh_deg = shin_deg - facing * (180 - knee)
    knee_pt = step(hip, body * 0.25, thigh_deg)
    ank = step(knee_pt, body * 0.25, shin_deg)
    pts = {0: head, 1: head, 2: head, 3: head, 4: head, 5: sho, 6: sho,
           7: sho, 8: sho, 9: sho, 10: sho, 11: hip, 12: hip,
           13: knee_pt, 14: knee_pt, 15: ank, 16: ank}
    kps = np.array([[*pts[k], 0.9] for k in range(17)], np.float32)
    x0, y0 = kps[:, 0].min(), kps[:, 1].min()
    w, h = kps[:, 0].max() - x0, kps[:, 1].max() - y0
    return Person(int(t * FPS), t, track, 0.9, float(x0), float(y0), float(w), float(h),
                  kps, ASPECT)


def run(mon, script):
    """script: list of (duration_s, fn(u) -> figure kwargs), u from 0 to 1."""
    t, events = 0.0, []
    for dur, fn in script:
        n = max(1, int(dur * FPS))
        for i in range(n):
            kw = fn(i / max(1, n - 1))
            events += mon.update(t, [] if kw is None else [figure(t, **kw)])
            t += 1 / FPS
    return events


def lerp(a, b, u):
    return a + (b - a) * u


def names(evs):
    return [e["event"] for e in evs]


STAND = lambda u: dict()


def test_fall_forward_alerts_once_and_recovers():
    evs = run(Monitor(), [
        (3, STAND),
        (0.6, lambda u: dict(hip=(0.5, lerp(0.6, 0.8, u)), torso=lerp(0, 85, u))),
        (5, lambda u: dict(hip=(0.5, 0.8), torso=85)),
        (4, STAND),
    ])
    assert names(evs) == ["fall", "recovered"], evs
    assert 2.0 <= evs[0]["since_drop_s"] <= 3.1, evs


def test_fall_away_from_camera_tilt_trigger():
    # little hip drop in the image, but the torso tips over fast
    evs = run(Monitor(), [
        (3, STAND),
        (0.6, lambda u: dict(hip=(0.5, lerp(0.6, 0.62, u)), torso=lerp(0, -80, u))),
        (5, lambda u: dict(hip=(0.5, 0.62), torso=-80)),
    ])
    assert names(evs) == ["fall"] and evs[0]["trigger"] == "tilt", evs


def test_slow_sit_on_floor_is_not_a_fall():
    evs = run(Monitor(), [
        (3, STAND),
        (4, lambda u: dict(hip=(0.5, lerp(0.6, 0.78, u)), knee=lerp(180, 80, u))),
        (8, lambda u: dict(hip=(0.5, 0.78), knee=80)),
    ])
    assert evs == [], evs


def test_bend_to_pick_up_is_not_a_fall():
    evs = run(Monitor(), [
        (3, STAND),
        (0.5, lambda u: dict(hip=(0.5, lerp(0.6, 0.64, u)), torso=lerp(0, 80, u), legs=180)),
        (1.5, lambda u: dict(hip=(0.5, 0.64), torso=80, legs=180)),
        (0.8, lambda u: dict(hip=(0.5, lerp(0.64, 0.6, u)), torso=lerp(80, 0, u), legs=180)),
        (4, STAND),
    ])
    assert evs == [], evs


def test_held_forward_bend_is_not_a_fall():
    # yoga's standing forward bend: torso past horizontal for seconds, legs straight
    evs = run(Monitor(), [
        (3, STAND),
        (0.8, lambda u: dict(torso=lerp(0, 100, u), legs=180)),
        (6, lambda u: dict(torso=100, legs=180)),
        (1, lambda u: dict(torso=lerp(100, 0, u), legs=180)),
    ])
    assert evs == [], evs


def test_duplicate_track_alerts_once():
    # after the fall the detector reports the person twice (two tracks, one copied from
    # the other): one alert, not two
    mon = Monitor()
    t, evs = 0.0, []
    for i in range(int(3 * FPS)):
        evs += mon.update(t, [figure(t)]); t += 1 / FPS
    for i in range(int(0.6 * FPS)):
        u = i / (0.6 * FPS - 1)
        evs += mon.update(t, [figure(t, hip=(0.5, lerp(0.6, 0.8, u)), torso=lerp(0, 85, u))])
        t += 1 / FPS
    for i in range(int(5 * FPS)):
        evs += mon.update(t, [figure(t, hip=(0.5, 0.8), torso=85),
                              figure(t, hip=(0.51, 0.8), torso=85, track=2)])
        t += 1 / FPS
    assert names(evs) == ["fall"], evs


def test_new_track_id_after_fall_inherits_state():
    def down(u):
        return dict(hip=(0.5, 0.8), torso=85, track=2)
    evs = run(Monitor(), [
        (3, STAND),
        (0.6, lambda u: dict(hip=(0.5, lerp(0.6, 0.8, u)), torso=lerp(0, 85, u))),
        (5, down),
    ])
    assert names(evs) == ["fall"], evs


BED = [(0.55, 0.45), (0.95, 0.45), (0.95, 0.75), (0.55, 0.75)]


def test_bed_edge_then_exit():
    mon = Monitor(bed=BedParams(BED))
    evs = run(mon, [
        (8, lambda u: dict(hip=(0.7, 0.6), torso=90, knee=180)),           # lying
        (1.0, lambda u: dict(hip=(0.58, 0.6), torso=lerp(90, 0, u), knee=lerp(180, 90, u), facing=-1)),
        (3, lambda u: dict(hip=(0.58, 0.6), torso=0, knee=90, facing=-1)),   # edge sit
        (1.0, lambda u: dict(hip=(lerp(0.58, 0.45, u), 0.6), knee=lerp(90, 180, u), facing=-1)),
        (4, lambda u: dict(hip=(0.4, 0.6))),                                 # walks off
    ])
    assert names(evs) == ["bed-edge", "bed-exit"], evs
    assert evs[1]["warned"] is True


def test_lying_in_bed_and_getting_in_raise_nothing():
    mon = Monitor(bed=BedParams(BED))
    evs = run(mon, [
        (3, lambda u: dict(hip=(0.4, 0.6))),                                  # beside bed
        (1.5, lambda u: dict(hip=(lerp(0.4, 0.7, u), 0.6), torso=lerp(0, 90, u))),
        (20, lambda u: dict(hip=(0.7, 0.6), torso=90)),                       # sleeps
    ])
    assert evs == [], evs


def test_push_ups_from_the_start_are_not_a_fall():
    # already down when first seen, hips bobbing fast: no drop from upright
    evs = run(Monitor(), [
        (10, lambda u: dict(hip=(0.5, 0.78 + 0.03 * math.sin(u * 40)), torso=85)),
    ])
    assert evs == [], evs


def test_bed_exit_when_the_person_walks_out_of_view():
    mon = Monitor(bed=BedParams(BED))
    evs = run(mon, [
        (8, lambda u: dict(hip=(0.7, 0.6), torso=90)),                       # lying
        (1.0, lambda u: dict(hip=(0.58, 0.6), torso=lerp(90, 0, u), knee=lerp(180, 90, u), facing=-1)),
        (2, lambda u: dict(hip=(0.58, 0.6), torso=0, knee=90, facing=-1)),     # edge sit
        (5, lambda u: None),                                                  # gone
    ])
    assert names(evs) == ["bed-edge", "bed-exit"], evs
    assert 2.9 <= evs[1]["t"] - 11.0 <= 3.6, evs


def test_sleeper_missed_by_the_detector_is_not_an_exit():
    mon = Monitor(bed=BedParams(BED))
    evs = run(mon, [
        (8, lambda u: dict(hip=(0.7, 0.6), torso=90)),
        (10, lambda u: None),                                                 # under the blanket
        (8, lambda u: dict(hip=(0.7, 0.6), torso=90)),
    ])
    assert evs == [], evs


def test_bed_edge_warns_once_despite_flicker():
    mon = Monitor(bed=BedParams(BED))
    edge = dict(hip=(0.58, 0.6), torso=0, knee=90, facing=-1)
    evs = run(mon, [
        (8, lambda u: dict(hip=(0.7, 0.6), torso=90)),
        (1.0, lambda u: dict(hip=(0.58, 0.6), torso=lerp(90, 0, u), knee=lerp(180, 90, u), facing=-1)),
        # sitting on the edge, with the pose misread as lying in one frame of every 15
        (6, lambda u: dict(hip=(0.58, 0.6), torso=90) if int(u * 90) % 15 == 0 else edge),
    ])
    assert names(evs) == ["bed-edge"], evs


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
