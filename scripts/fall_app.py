#!/usr/bin/env python3
"""Fall and bed-exit monitor on the IQ-9075, inside the QIM SDK 2.1 container.

    source -> decode -> tee -+-> qtimetamux -> tee -+-> qtimlvconverter (one crop per box)
                             |      ^               |     -> HRNet (NPU) -> qtimlpostprocess hrnet
                             |      |               |     -> appsink ==> Python: join, rules, events
                             |      |               +-> fakesink (or, with --output, a debug video)
                             +-> qtimlvconverter -> detector (NPU) -> qtimlpostprocess yolov8
                                 -> tee -+-> qtimetamux (boxes become crops)
                                         +-> appsink ==> Python (boxes, labels)

Python sees two small text streams: the boxes, and one pose buffer per crop. It joins
each pose to its box through `parent-id`, keeps people, tracks them (tracker.py), maps the
keypoints to the frame, and runs the rules.

Two choices worth knowing (QIM SDK 2.1, 2026-12-09):
- The boxes go into qtimetamux straight from the detector. Text pushed into qtimetamux
  from Python through an appsrc is parsed but never becomes crop regions, so HRNet also
  runs on the few non-person boxes and Python drops those poses.
- No qtiobjtracker. ByteTrack starts tracks only from confident boxes, and a person lying
  on the floor often scores 0.25 to 0.45: after a fall broke the track, their boxes were
  dropped. Python's IoU tracker keeps them.

Outputs: --csv (per person per frame, the same columns as pose_ref.py), --events
(events.jsonl), --view (the privacy view, skeletons on black), --mqtt (JSON on
<topic>/tracks every frame and <topic>/events on each event; never images). --output
writes the camera image with IMSDK's boxes, for debugging only; it is off by default.

    python3 scripts/fall_app.py --input media/clip.mp4 --csv out/clip.csv --events out/clip
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
import traceback

import cv2
import gi
import numpy as np
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imsdk_meta as meta  # noqa: E402
import imsdk_pose as pose  # noqa: E402
from keypoints import Person  # noqa: E402
from rules import BedParams, Monitor  # noqa: E402
from run_rules import parse_poly  # noqa: E402
from tracker import IouTracker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = "/home/qimsdk/Downloads/qimsdk_samples"
DETECTORS = {
    "yolox": f"{SAMPLES}/models/yolox_quantized.tflite",
    "rtmdet": f"{ROOT}/models/hrnet_pose_w8a8/person_detector.tflite",
}
HRNET = f"{SAMPLES}/models/hrnet_pose_quantized.tflite"
DET_LABELS = f"{SAMPLES}/labels/yolox.json"
POSE_LABELS = f"{SAMPLES}/labels/hrnet_pose.json"
POSE_SETTINGS = f"{ROOT}/configs/hrnet_settings.json"   # Qualcomm's, with the pose
# confidence floor lowered from 51 to 10: people lying on the floor score below 51, and the
# rules filter on keypoint scores themselves
CACHE = f"{ROOT}/.qnn_cache"


def qnn(model: str) -> str:
    """qtimltflite delegate options. The prepared HTP graph is cached on disk, keyed by
    the model's name, size and mtime, so later runs skip the graph preparation."""
    st = os.stat(model)
    token = f"{os.path.basename(model).split('.')[0]}-{st.st_size}-{int(st.st_mtime)}"
    return ('delegate=external external-delegate-path=libQnnTFLiteDelegate.so '
            f'external-delegate-options="QNNExternalDelegate,backend_type=htp,'
            f'cache_dir={CACHE},model_token={token};"')
HEADER = ["frame", "t", "track", "conf", "x", "y", "w", "h"] + \
    [f"k{k}_{c}" for k in range(17) for c in "xys"]


def pipeline_text(a) -> str:
    # The camera image is written only when asked for (--output, for debugging). By default
    # the encoder's output goes to a fakesink and nothing of the room is stored. The encoder
    # stays: a bare fakesink here makes the decoder hand out plain memory instead of
    # dmabufs, and qtimlvconverter then fails on every frame ("does not have FD memory").
    if a.output:
        sink = (f"qtivoverlay ! queue ! v4l2h264enc capture-io-mode=4 output-io-mode=5 "
                f"! h264parse ! mp4mux ! filesink location={a.output} async=false")
    else:
        sink = ("v4l2h264enc capture-io-mode=4 output-io-mode=5 ! fakesink sync=false "
                "async=false")
    det_settings = json.dumps({"confidence": a.det_conf * 100}).replace('"', '\\"')
    view = ""
    if a.view:
        # The privacy view: Python draws each frame on black (render_view.View) and this
        # branch encodes it. No camera pixel enters it.
        w, h, fps = a.view_size
        view = (f"appsrc name=view is-live=false format=time block=true stream-type=0 "
                f"caps=video/x-raw,format=BGRA,width={w},height={h},framerate={fps} "
                f"! videoconvert n-threads=4 ! video/x-raw,format=NV12 ! queue "
                f"! v4l2h264enc ! h264parse ! mp4mux ! filesink location={a.view} async=false\n")
    mqtt = ""
    if a.mqtt:
        # Python publishes each frame's people as JSON on <topic>/tracks through this
        # appsrc, and the events on <topic>/events through qtimsgpub's add-publish. Not a
        # third branch off the detector's tee: one before qtimetamux broke the crops after
        # a few hundred frames in another project on this SDK.
        host, _, port = a.mqtt.partition(":")
        mqtt = (f"appsrc name=tracksrc is-live=false format=time block=false "
                f"caps=text/x-raw,format=utf8 ! queue leaky=2 max-size-buffers=30 "
                f"! qtimsgpub name=msgpub protocol=mqtt host={host} port={port or 1883} "
                f"topic={a.topic}/tracks config={a.mqtt_conf} sync=false async=false\n")
    return f"""
filesrc location={a.input} ! qtdemux ! queue ! h264parse
 ! v4l2h264dec capture-io-mode=4 output-io-mode=4 ! video/x-raw,format=NV12 ! queue ! tee name=t0
t0. ! queue ! mux.
t0. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={DETECTORS[a.detector]} {qnn(DETECTORS[a.detector])} ! queue
 ! qtimlpostprocess module=yolov8 results=10 labels={DET_LABELS} settings="{det_settings}"
 ! text/x-raw ! tee name=td
td. ! queue ! mux.
td. ! queue ! appsink name=det emit-signals=true sync=false async=false max-buffers=0
qtimetamux name=mux ! queue ! tee name=t1
t1. ! queue ! qtimlvconverter mode=roi-batch-cumulative image-disposition=centre ! queue
 ! qtimltflite model={HRNET} {qnn(HRNET)} ! queue
 ! qtimlpostprocess module=hrnet results=1 labels={POSE_LABELS} settings={POSE_SETTINGS}
 ! text/x-raw ! queue ! appsink name=pose emit-signals=true sync=false async=false max-buffers=0
t1. ! queue ! {sink}
{view}{mqtt}"""


class Joiner:
    """Pairs each frame's boxes with its pose buffers (one per box, or one empty buffer
    when there are no boxes), in frame order, then writes CSV rows and runs the rules.
    The two appsinks run on different streaming threads, hence the lock."""

    def __init__(self, args):
        self.lock = threading.Lock()
        self.boxes: dict[int, list] = {}
        self.order: list[int] = []
        self.poses: dict[int, list] = {}
        self.t0 = None
        self.n = 0
        self.aspect = args.aspect
        self.csv_file = open(args.csv, "w", newline="") if args.csv else None
        self.csv = csv.writer(self.csv_file) if self.csv_file else None
        if self.csv:
            self.csv.writerow(HEADER)
        self.events = (open(os.path.join(args.events, "events.jsonl"), "w")
                       if args.events else None)
        self.monitor = Monitor(bed=BedParams(parse_poly(args.bed)) if args.bed else None)
        self.stats = dict(frames=0, people=0, poses=0, crops=0)
        self.wall0 = None
        self.publish = None       # set when --mqtt is on
        self.tracks_src = None    # appsrc feeding qtimsgpub, with --mqtt
        self.tracker = IouTracker(max_age=args.track_age)
        self.view = None          # (render_view.View, appsrc, frame duration) with --view

    def add_boxes(self, ts: int, boxes: list) -> None:
        with self.lock:
            if self.wall0 is None:
                self.wall0 = time.monotonic()
            self.boxes[ts] = boxes
            self.order.append(ts)
            self._flush()

    def add_pose(self, e) -> None:
        with self.lock:
            self.poses.setdefault(e.timestamp_ns, []).append(e)
            self._flush()

    def _complete(self, ts) -> bool:
        got = self.poses.get(ts, [])
        return ts in self.boxes and bool(got) and len(got) >= got[0].count

    def _flush(self, final: bool = False) -> None:
        while self.order and (final or self._complete(self.order[0])):
            ts = self.order.pop(0)
            self._finish(ts, self.boxes.pop(ts), self.poses.pop(ts, []))

    def _finish(self, ts, boxes, entries) -> None:
        if self.t0 is None:
            self.t0 = ts
        t, idx = (ts - self.t0) / 1e9, self.n
        self.n += 1
        by_parent = {e.parent_id: e for e in entries if e.kps is not None}
        self.stats["crops"] += sum(e.parent_id >= 0 for e in entries)
        people, rows = [], []
        persons = [b for b in boxes if b.label == "person"]
        ids = self.tracker.update(idx, [(b.x, b.y, b.x + b.w, b.y + b.h) for b in persons])
        for b, tid in zip(persons, ids):
            e = by_parent.get(b.det_id)
            row = [idx, f"{t:.3f}", tid, f"{b.confidence / 100:.3f}",
                   f"{b.x:.4f}", f"{b.y:.4f}", f"{b.w:.4f}", f"{b.h:.4f}"]
            if e is None:
                row += [0] * 51
            else:
                kps = pose.to_frame(e.kps, b)
                self.stats["poses"] += 1
                row += [f"{v:.4f}" if i % 3 < 2 else f"{v:.3f}"
                        for i, v in enumerate(kps.reshape(-1))]
                people.append(Person(idx, t, tid, b.confidence / 100, b.x, b.y, b.w, b.h,
                                     kps, self.aspect))
            rows.append(row)
        if self.csv:
            self.csv.writerows(rows or [[idx, f"{t:.3f}", -1] + [0] * (len(HEADER) - 3)])
        self.stats["frames"] += 1
        self.stats["people"] += len(rows)
        events = self.monitor.update(t, people)
        if self.tracks_src is not None:
            msg = json.dumps({"t": round(t, 3), "people": [
                {"track": p.track, "confidence": round(p.conf, 3),
                 "box": [round(p.x, 4), round(p.y, 4), round(p.w, 4), round(p.h, 4)]}
                for p in people]})
            buf = Gst.Buffer.new_wrapped(msg.encode())
            buf.pts = ts - self.t0
            self.tracks_src.emit("push-buffer", buf)
        # Alerts first: nothing in the drawing below may hold one back.
        for ev in events:
            msg = json.dumps(ev)
            print("EVENT", msg, flush=True)
            if self.publish:
                self.publish(msg)
            if self.events:
                self.events.write(msg + "\n")
                self.events.flush()
        if self.view:
            view, src, dur = self.view
            try:
                img = view.render(t, people, events, self.monitor)
            except Exception:
                traceback.print_exc()
                img = np.zeros((view.H, view.W, 3), np.uint8)
            buf = Gst.Buffer.new_wrapped(cv2.cvtColor(img, cv2.COLOR_BGR2BGRA).tobytes())
            buf.pts, buf.duration = ts - self.t0, dur
            src.emit("push-buffer", buf)

    def finish_stream(self) -> None:
        """Both appsinks have seen EOS: flush what is left and end the view stream."""
        with self.lock:
            self._flush(final=True)
        if self.view:
            self.view[1].emit("end-of-stream")
        if self.tracks_src is not None:
            self.tracks_src.emit("end-of-stream")

    def close(self) -> None:
        with self.lock:
            self._flush(final=True)
        wall = time.monotonic() - (self.wall0 or time.monotonic())
        s = self.stats
        print(f"frames {s['frames']}, people {s['people']}, poses {s['poses']}, "
              f"crops {s['crops']}, {s['frames'] / max(wall, 1e-6):.1f} FPS end to end "
              f"({wall:.1f} s wall)", flush=True)
        for f in (self.events, self.csv_file):
            if f:
                f.close()


def video_size(path: str) -> tuple[int, int, str]:
    """Width, height and frame rate of the input, read with GStreamer's discoverer."""
    gi.require_version("GstPbutils", "1.0")
    from gi.repository import GstPbutils
    info = GstPbutils.Discoverer.new(10 * Gst.SECOND).discover_uri(
        Gst.filename_to_uri(os.path.abspath(path)))
    v = info.get_video_streams()[0]
    return v.get_width(), v.get_height(), f"{v.get_framerate_num()}/{v.get_framerate_denom()}"


def _payload(sink) -> tuple[bytes, int]:
    sample = sink.emit("pull-sample")
    buf = sample.get_buffer()
    return buf.extract_dup(0, buf.get_size()), buf.pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="H.264 MP4")
    ap.add_argument("--csv")
    ap.add_argument("--events", help="folder for events.jsonl")
    ap.add_argument("--output", help="debug only: the CAMERA IMAGE with IMSDK's boxes and "
                    "skeletons, as an MP4. Off by default; it records the room")
    ap.add_argument("--detector", choices=DETECTORS, default="rtmdet")
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--aspect", type=float, default=16 / 9, help="frame width / height")
    ap.add_argument("--bed", help="bed polygon, normalized x,y pairs")
    ap.add_argument("--mqtt", help="broker host[:port]; publishes <topic>/tracks and <topic>/events")
    ap.add_argument("--topic", default="fall/room-1")
    ap.add_argument("--view", help="write the privacy view (skeletons on black) to this MP4")
    args = ap.parse_args()
    if args.mqtt:
        args.mqtt_conf = "/tmp/fall_mqtt.conf"
        with open(args.mqtt_conf, "w") as f:
            f.write(f"mqtt_version = MQTTV311\nid = {args.topic.replace('/', '-')}\nqos = 1\n")
    if args.events:
        os.makedirs(args.events, exist_ok=True)
    for path in (args.csv, args.view, args.output):
        if path and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)

    os.makedirs(CACHE, exist_ok=True)   # the delegate ignores a cache_dir that is missing
    Gst.init(None)
    args.size = video_size(args.input)
    num, den = (int(x) for x in args.size[2].split("/"))
    args.track_age = max(1, round(num / den))     # tracks live for one second unseen
    # Skeletons on black need no more than 540 lines; drawing 1080p frames in Python
    # held a 1080p input to 20.6 FPS (2026-12-09).
    w, h, fps = args.size
    k = min(1.0, 540 / h)
    args.view_size = (round(w * k / 2) * 2, round(h * k / 2) * 2, fps)
    joiner = Joiner(args)
    pipe = Gst.parse_launch(pipeline_text(args))

    def on_det(sink):
        try:
            data, pts = _payload(sink)
            frame = meta.parse(data)
            joiner.add_boxes(frame.timestamp_ns or pts, frame.boxes)
        except Exception:
            traceback.print_exc()
        return Gst.FlowReturn.OK

    def on_pose(sink):
        try:
            data, _ = _payload(sink)
            e = pose.parse(data)
            if e is not None:
                joiner.add_pose(e)
        except Exception:
            traceback.print_exc()
        return Gst.FlowReturn.OK

    if args.mqtt:
        pub = pipe.get_by_name("msgpub")
        joiner.publish = lambda msg: pub.emit("add-publish", f"{args.topic}/events", msg)
        joiner.tracks_src = pipe.get_by_name("tracksrc")
    if args.view:
        from render_view import View
        w, h, fps = args.view_size
        num, den = (int(x) for x in fps.split("/"))
        joiner.view = (View(w, h, parse_poly(args.bed) if args.bed else None),
                       pipe.get_by_name("view"), Gst.SECOND * den // num)
    ended = set()

    def on_eos(name):
        def cb(_sink):
            ended.add(name)
            if ended == {"det", "pose"}:
                joiner.finish_stream()
        return cb
    for name in ("det", "pose"):
        pipe.get_by_name(name).connect("eos", on_eos(name))
    pipe.get_by_name("det").connect("new-sample", on_det)
    pipe.get_by_name("pose").connect("new-sample", on_pose)
    loop = GLib.MainLoop()

    def on_msg(_bus, msg):
        if msg.type == Gst.MessageType.EOS:
            loop.quit()
        elif msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print("ERROR", err.message, dbg, file=sys.stderr, flush=True)
            loop.quit()
    bus = pipe.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_msg)
    pipe.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    finally:
        pipe.set_state(Gst.State.NULL)
        joiner.close()


if __name__ == "__main__":
    main()
