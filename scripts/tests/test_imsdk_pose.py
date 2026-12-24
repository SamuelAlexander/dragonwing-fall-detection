"""Pose metadata parser against buffers recorded on the board. Run: python3 scripts/tests/test_imsdk_pose.py"""
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
import imsdk_meta as meta  # noqa: E402
import imsdk_pose as pose  # noqa: E402


def load(name):
    with open(os.path.join(HERE, "fixtures", name), "rb") as f:
        return [b for b in f.read().split(b"\0") if b]


def test_pose_buffers():
    entries = [pose.parse(b) for b in load("board_poses.bin")]
    assert [(e.timestamp_ns, e.parent_id, e.index, e.count) for e in entries] == [
        (100000000, 256, 1, 3), (100000000, 257, 2, 3), (100000000, 258, 3, 3),
        (150000000, 256, 1, 2), (150000000, 257, 2, 2)]
    assert entries[0].kps.shape == (17, 3) and entries[1].kps is None
    assert abs(entries[0].kps[0, 0] - 0.2519685) < 1e-6


def test_join_maps_to_frame():
    e = pose.parse(load("board_poses.bin")[0])
    frame = meta.parse(load("board_detections.bin")[0])
    box = {b.det_id: b for b in frame.boxes}[e.parent_id]
    assert box.label == "person"
    k = pose.to_frame(e.kps, box)
    # nose near the top of the box, ankles near its bottom
    assert box.y <= k[0, 1] < box.y + 0.2 * box.h
    assert k[15, 1] > box.y + 0.8 * box.h


def test_not_pose():
    assert pose.parse(b"") is None and pose.parse(b"{ }") is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
