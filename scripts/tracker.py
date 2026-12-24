"""A small IoU tracker, shared by the CPU reference (pose_ref.py) and the board app.

Greedy: each box takes the free track it overlaps most (IoU above `thr`), or starts a new
one; tracks unseen for `max_age` frames are dropped. Unlike ByteTrack (qtiobjtracker) it
keeps low-confidence boxes, which matters here: a person lying on the floor often scores
0.25 to 0.45, and ByteTrack only starts tracks from confident boxes.
Boxes are (x1, y1, x2, y2) in any consistent unit.
"""


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class IouTracker:
    def __init__(self, thr=0.3, max_age=30):
        self.thr, self.max_age = thr, max_age
        self.tracks = {}    # id -> (box, last frame seen)
        self.next = 1

    def update(self, frame, boxes):
        ids, used = [], set()
        for b in boxes:
            best, best_iou = None, self.thr
            for tid, (tb, _) in self.tracks.items():
                v = iou(b, tb)
                if tid not in used and v > best_iou:
                    best, best_iou = tid, v
            if best is None:
                best, self.next = self.next, self.next + 1
            used.add(best)
            self.tracks[best] = (b, frame)
            ids.append(best)
        self.tracks = {t: v for t, v in self.tracks.items() if frame - v[1] <= self.max_age}
        return ids
