"""Fall and bed-exit rules on tracked people with keypoints.

Fall (decided 2026-12-09): the hip center drops fast (more than `drop` body
heights within `drop_window_s`), or the torso tips from upright to past `down_angle`
in that time (a fall straight away from a high camera shows little drop), then the
person stays down (torso tilted past `down_angle`, or squashed to under `down_height`
of their standing height) for `down_hold_s`. Going down with the hips inside the bed
zone is lying down, not a fall. One `fall` event per fall; `recovered` once they are up again.

Bed exit, two levels: `bed-edge` (a warning) when someone who was in the bed zone sits
up with a foot or knee over the edge, and `bed-exit` (the alert) when they have been out
of the bed zone for `exit_hold_s`.

Everything runs on video time, so a file processed at 150 FPS behaves like the same
scene live. Events are plain dicts, ready for JSON over MQTT; they never carry images.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field

from analytics import DwellTimer, point_in_polygon
from keypoints import Person

BODY_PER_TORSO = 3.0   # standing height is about three shoulder-to-hip lengths


def outside_by(pt, poly) -> float:
    """How far a point lies outside a polygon (0 if inside), in normalized units."""
    if point_in_polygon(pt, poly):
        return 0.0
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        dx, dy = x2 - x1, y2 - y1
        u = max(0.0, min(1.0, ((pt[0] - x1) * dx + (pt[1] - y1) * dy) / (dx * dx + dy * dy or 1)))
        best = min(best, ((pt[0] - x1 - u * dx) ** 2 + (pt[1] - y1 - u * dy) ** 2) ** 0.5)
    return best


@dataclass
class FallParams:
    drop: float = 0.35          # hip drop, in standing body heights...
    drop_window_s: float = 1.5  # ...within this long
    down_angle: float = 55.0    # torso this far from upright counts as down
    down_height: float = 0.55   # or box height under this share of standing height
    down_hold_s: float = 2.5    # down this long after the drop: alert (3.0 at kickoff,
                                # 2.5 tuned on CAUCAFall subjects 1-5 on 2026-12-09)
    confirm_within_s: float = 2.5  # must be down within this long after the drop
    up_angle: float = 30.0      # torso within this of upright and...
    up_height: float = 0.75     # ...box at least this share of standing: up again
    up_hold_s: float = 2.0
    ref_window_s: float = 10.0  # standing height = high percentile over this window
    lost_s: float = 2.0         # a new track this soon, this close, inherits the state
    was_up_s: float = 1.5       # upright within this long before the drop window
    on_feet_drop: float = 0.35  # ankles this many body heights below the hips...
    on_feet_knee: float = 140.0 # ...with knees this straight...
    on_feet_hip: float = 0.2    # ...and hips sunk less than this: on their feet, not down
    low_shoulder: float = 0.45  # shoulders sunk this far below where they were when the
    low_hip: float = 0.3        # person last stood upright (or hips this far): down,
                                # whichever way they lie (a corner camera sees someone
                                # lying along the room's depth as a diagonal, not flat)
    min_kps: int = 8            # a "person" with fewer confident keypoints is ignored
                                # (a low detector threshold also finds coats and chairs)


@dataclass
class BedParams:
    polygon: list[tuple[float, float]]
    in_hold_s: float = 5.0      # hips in the zone this long: the person is in bed
    edge_angle: float = 35.0    # torso within this of upright: sitting up
    edge_hold_s: float = 1.0
    exit_hold_s: float = 3.0    # bed empty this long after someone sat or stood up
    missing_s: float = 15.0     # ...or this long if they were last seen lying (a person
                                # under a blanket can go undetected for a while)
    stand_knee: float = 150.0   # knee angle above this: legs straight, standing...
    stand_thigh: float = 0.7    # ...and thighs not foreshortened (seated facing the camera)
    edge_margin: float = 0.03   # a foot counts as over the edge only this far outside
                                # the zone (keypoint jitter at the outline is not a foot)
    appear_in_s: float = 1.0    # first seen already in the bed zone: in bed after this,
    quiet_s: float = 2.0        # if nobody was in view for this long before


@dataclass
class Track:
    hips: deque = field(default_factory=deque)       # (t, hip_y, body_h)
    tilts: deque = field(default_factory=deque)      # (t, torso angle, upright)
    heights: deque = field(default_factory=deque)    # (t, box_h) while upright
    torsos: deque = field(default_factory=deque)     # (t, torso_len)
    up_hip: float | None = None       # hip and shoulder y the last time they stood upright
    up_sho: float | None = None
    state: str = "idle"          # idle, candidate, fallen
    impact_t: float = 0.0
    trigger: str = ""
    down: DwellTimer = field(default_factory=lambda: DwellTimer(0.5))
    up: DwellTimer = field(default_factory=lambda: DwellTimer(0.5))
    last_t: float = 0.0
    last_hip: tuple[float, float] | None = None


def _pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else None


class Monitor:
    """Feed it one frame at a time; it returns that frame's events."""

    def __init__(self, fall: FallParams | None = None, bed: BedParams | None = None):
        self.fp = fall or FallParams()
        self.bp = bed
        self.tracks: dict[int, Track] = {}
        self.debug: dict[int, dict] = {}   # per-track measures of the last frame
        self.falls: list = []               # (t, hip) of recent fall alerts
        # The bed is watched as a place, not per track: a person who gets up often walks
        # out of view, and a tracker id rarely survives the blanket.
        self.bed = "out"                    # out, in, edge
        self.bed_track = None               # last track seen in bed
        self.bed_lying = True               # was that person last seen lying?
        self.first_pose: dict[int, str | None] = {}
        self.last_seen_t = float("-inf")
        self.in_zone = DwellTimer(1.0)
        self.empty = DwellTimer(0.5)
        self.edge = DwellTimer(0.5)
        self.lying = DwellTimer(0.5)

    # ------------------------------------------------------------ bookkeeping
    def _track(self, p: Person) -> Track:
        tr = self.tracks.get(p.track)
        if tr is not None:
            return tr
        # A fall often breaks the tracker: the person reappears under a new id, already
        # on the floor, sometimes while the old id lingers for a frame or two. Hand the
        # newcomer a copy of the state of a track seen nearby moments ago.
        hip = p.hip
        best = None
        for tid, old in self.tracks.items():
            if p.t - old.last_t > self.fp.lost_s or not (hip and old.last_hip):
                continue
            body = self._body_h(old, p)
            d = p.dist(hip, old.last_hip)
            if d < 0.6 * body and (best is None or d < best[0]):
                best = (d, tid)
        if best is not None:
            tr = copy.deepcopy(self.tracks[best[1]])
        else:
            tr = Track()
        self.tracks[p.track] = tr
        return tr

    def _repeat_fall(self, t: float, p: Person) -> bool:
        """One fall, one alert: a track copied from another (see _track) carries the same
        fall, so a second alert within 5 s near the first is dropped."""
        hip = p.hip
        recent = [(t0, h) for t0, h in self.falls if t - t0 < 5.0]
        self.falls = recent
        if hip and any(h and p.dist(hip, h) < 0.3 for _, h in recent):
            return True
        self.falls.append((t, hip))
        return False

    def _body_h(self, tr: Track, p: Person) -> float:
        """Standing body height in frame-height units, from what this track has shown."""
        cands = []
        h = _pct([v for _, v in tr.heights], 0.9)
        if h:
            cands.append(h)
        tl = _pct([v for _, v in tr.torsos], 0.9)
        if tl:
            cands.append(tl * BODY_PER_TORSO)
        if not cands:
            # Never seen upright: the longer side of the box (someone first seen lying
            # on the floor spans its width or its diagonal, not its height).
            tl = p.torso_len()
            cands.append(max(p.h, p.w * p.aspect, (tl or 0) * BODY_PER_TORSO))
        return max(cands)

    @staticmethod
    def _trim(dq, t, window):
        while dq and t - dq[0][0] > window:
            dq.popleft()

    # ------------------------------------------------------------ main step
    def update(self, t: float, people: list[Person]) -> list[dict]:
        events = []
        people = [p for p in people
                  if sum(p.seen(k) for k in range(17)) >= self.fp.min_kps]
        for p in people:
            tr = self._track(p)
            for e in self._fall(tr, p, t):
                if e["event"] == "fall" and self._repeat_fall(t, p):
                    continue
                events.append(e)
            tr.last_t, tr.last_hip = t, p.hip or tr.last_hip
        if self.bp:
            events += self._bed(t, people)
        # forget tracks long gone
        for tid in [k for k, v in self.tracks.items() if t - v.last_t > 30]:
            del self.tracks[tid]
        return events

    def _fall(self, tr: Track, p: Person, t: float) -> list[dict]:
        fp = self.fp
        ang = p.torso_angle()
        tl = p.torso_len()
        upright = ang is not None and ang < fp.up_angle
        if upright:
            tr.heights.append((t, p.h))
            if tl:
                tr.torsos.append((t, tl))
        self._trim(tr.heights, t, fp.ref_window_s)
        self._trim(tr.torsos, t, fp.ref_window_s)
        body = self._body_h(tr, p)

        hip = p.hip
        if hip:
            tr.hips.append((t, hip[1], body))
        self._trim(tr.hips, t, fp.drop_window_s)
        if ang is not None:
            tr.tilts.append((t, ang, upright))
        self._trim(tr.tilts, t, fp.drop_window_s + fp.was_up_s)
        # A fall starts from upright: someone already on the floor (push-ups, yoga) who
        # moves their hips is not falling.
        was_up = any(u for _, _, u in tr.tilts)
        tipped = ang is not None and ang > fp.down_angle and was_up

        # On their feet: a deep forward bend (yoga, picking something up) tips the torso as
        # far as a fall does, but the legs stay straight and vertical under the hips.
        sho = p.shoulder
        if upright and hip and sho:
            tr.up_hip, tr.up_sho = hip[1], sho[1]
        hip_sunk = (hip[1] - tr.up_hip) / body if hip and tr.up_hip is not None else 0.0
        sho_sunk = (sho[1] - tr.up_sho) / body if sho and tr.up_sho is not None else 0.0
        ankles = p.ankles()
        knee = p.knee_angle()
        on_feet = bool(hip and ankles and knee is not None and knee > fp.on_feet_knee
                       and (sum(a[1] for a in ankles) / len(ankles) - hip[1]) / body
                       > fp.on_feet_drop and hip_sunk < fp.on_feet_hip)
        low = sho_sunk > fp.low_shoulder or hip_sunk > fp.low_hip
        down = ((ang is not None and ang > fp.down_angle) or p.h < fp.down_height * body
                or low) and not on_feet
        up = upright and p.h >= fp.up_height * body
        tr.down.update(t, down)
        tr.up.update(t, up)
        drop = (hip[1] - min(y for _, y, _ in tr.hips)) / body if hip and tr.hips else 0.0
        self.debug[p.track] = dict(angle=ang, body=body, drop=drop, tipped=tipped,
                                   on_feet=on_feet, hip_sunk=hip_sunk, sho_sunk=sho_sunk,
                                   down=down, up=up, state=tr.state)

        ev = []
        if tr.state == "idle" and was_up and (drop > fp.drop or tipped):
            tr.state, tr.impact_t = "candidate", t
            tr.trigger = "drop" if drop > fp.drop else "tilt"
            tr.down.reset()             # the down clock starts at the drop
            tr.down.update(t, down)
        on_bed = bool(self.bp and hip and point_in_polygon(hip, self.bp.polygon))
        if tr.state == "candidate":
            if on_bed:
                tr.state = "idle"       # went down onto the bed: lying down, not a fall
            elif tr.down.elapsed(t) >= fp.down_hold_s:
                tr.state = "fallen"
                tr.up.reset()
                ev.append(dict(event="fall", track=p.track, t=round(t, 3),
                               trigger=tr.trigger,
                               since_drop_s=round(t - tr.impact_t, 2)))
            elif t - tr.impact_t > fp.confirm_within_s and not down:
                tr.state = "idle"       # dropped, but did not stay down (sat, bent)
            elif tr.up.elapsed(t) >= fp.up_hold_s:
                tr.state = "idle"
        elif tr.state == "fallen" and tr.up.elapsed(t) >= fp.up_hold_s:
            tr.state = "idle"
            tr.hips.clear()
            tr.tilts.clear()
            tr.up_hip = tr.up_sho = None
            ev.append(dict(event="recovered", track=p.track, t=round(t, 3)))
        return ev

    def _bed_pose(self, p: Person) -> str | None:
        """Where one person is relative to the bed: lying or sitting in it, on the edge
        (sitting up with a foot or knee over the side), or out. None without hips."""
        bp = self.bp
        hip = p.hip
        if hip is None:
            return None
        ang = p.torso_angle()
        knee = p.knee_angle()
        hip_in = point_in_polygon(hip, bp.polygon)
        feet = p.ankles() or p.knees()
        feet_out = [outside_by(f, bp.polygon) > bp.edge_margin for f in feet]
        upright = ang is not None and ang < bp.edge_angle
        ratio = p.thigh_shin_ratio()
        standing = (upright and knee is not None and knee > bp.stand_knee
                    and ratio is not None and ratio >= bp.stand_thigh)
        # Out: hips outside the zone, or standing with both feet on the floor beside it
        # (from a high camera, standing hips can project over the mattress).
        if (not hip_in) or (standing and len(feet_out) == 2 and all(feet_out)):
            return "out"
        if upright and not standing and any(feet_out):
            return "edge"
        return "sitting" if upright else "lying"

    def _bed(self, t: float, people: list[Person]) -> list[dict]:
        bp = self.bp
        poses = {p.track: self._bed_pose(p) for p in people}
        for p in people:
            self.debug.setdefault(p.track, {})["bed"] = poses[p.track]
        inside = [(tid, b) for tid, b in poses.items() if b in ("lying", "sitting", "edge")]
        # Someone on the bed whose hips can't be seen (blanket, frame edge, low scores) is
        # still there: the bottom of their box is on the mattress. They keep the bed from
        # counting as empty, though they set no state.
        hidden = any(poses[p.track] is None and
                     point_in_polygon((p.x + p.w / 2, p.y + 0.9 * p.h), bp.polygon)
                     for p in people)
        # A detector can miss a sleeper under a blanket (YOLOX did on stock clip 8860231;
        # RTMDet found him): someone whose track starts inside the bed zone, rather than
        # walking in, was already in bed.
        # Only when nobody was in view just before: a tracker id switch mid-scene is not
        # a sleeper appearing.
        for tid, b in poses.items():
            if tid not in self.first_pose:
                quiet = t - self.last_seen_t > bp.quiet_s
                self.first_pose[tid] = b if quiet else None
        if people:
            self.last_seen_t = t
        appeared = any(self.first_pose.get(tid) in ("lying", "sitting", "edge")
                       for tid, _ in inside)
        if inside:
            self.bed_track = inside[0][0]
            self.bed_lying = any(b == "lying" for _, b in inside)
        self.in_zone.update(t, bool(inside))
        self.empty.update(t, not inside and not hidden)
        self.edge.update(t, any(b == "edge" for _, b in inside))
        self.lying.update(t, bool(inside) and all(b == "lying" for _, b in inside))

        ev = []
        hold = bp.appear_in_s if appeared else bp.in_hold_s
        if self.bed == "out" and self.in_zone.elapsed(t) >= hold:
            self.bed = "in"
            self.empty.reset()
        elif self.bed == "in" and self.edge.elapsed(t) >= bp.edge_hold_s:
            self.bed = "edge"
            ev.append(dict(event="bed-edge", track=self.bed_track, t=round(t, 3)))
        if self.bed in ("in", "edge"):
            need = bp.missing_s if self.bed_lying else bp.exit_hold_s
            if self.empty.elapsed(t) >= need:
                ev.append(dict(event="bed-exit", track=self.bed_track, t=round(t, 3),
                               warned=self.bed == "edge"))
                self.bed = "out"
                self.in_zone.reset()
            elif self.bed == "edge" and self.lying.elapsed(t) >= bp.in_hold_s:
                self.bed = "in"     # lay back down for a while: re-arm the warning
        return ev
