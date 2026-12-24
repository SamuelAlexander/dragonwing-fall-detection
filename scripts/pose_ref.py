#!/usr/bin/env python3
"""Reference pose run on any computer: person boxes, then HRNet's 17 keypoints.

Runs RTMDet (the board's detector) and AI Hub's HRNet (the board runs Qualcomm's sample
HRNet, the same network) as w8a8 tflites on the CPU through LiteRT, so the rules can be
developed without the board. The board app writes the same CSV; evaluations quote board
keypoints.

    .venv/bin/python scripts/pose_ref.py VIDEO OUT.csv [--stride N] [--max-frames N]

CSV (one row per person per frame, coordinates normalized 0-1):
    frame, t, track, conf, x, y, w, h, k0_x, k0_y, k0_s, ... k16_x, k16_y, k16_s
Keypoints in COCO order (see keypoints.py). `track` comes from tracker.py, the same IoU
tracker the board app uses.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracker import IouTracker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLOX = os.path.join(ROOT, "models/yolox_w8a8/yolox.tflite")
# RTMDet-m person detector (Apache-2.0), shipped in AI Hub's HRNetPose w8a8 bundle. Unlike
# YOLOX it finds people lying on the floor (GMDCSA-24, 2026-12-09).
RTMDET = os.path.join(ROOT, "models/hrnet_pose_w8a8/person_detector.tflite")
DETECTORS = {"yolox": YOLOX, "rtmdet": RTMDET}
HRNET = os.path.join(ROOT, "models/hrnet_pose_w8a8/pose_estimator.tflite")
DET = 640
IN_W, IN_H = 192, 256          # HRNet input; heatmaps are a quarter of it
PAD = 1.25                     # HRNet's margin around the person box
PERSON = 0


class Model:
    def __init__(self, path, threads=8):
        self.it = Interpreter(model_path=path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = {d["name"]: d for d in self.it.get_output_details()}

    def __call__(self, x):
        self.it.set_tensor(self.inp["index"], x[None])
        self.it.invoke()
        res = {}
        for name, d in self.out.items():
            v = self.it.get_tensor(d["index"])[0]
            scale, zero = d["quantization"]
            res[name] = (v.astype(np.float32) - zero) * scale if scale else v
        return res


def letterbox(rgb):
    h, w = rgb.shape[:2]
    s = DET / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.zeros((DET, DET, 3), np.uint8)
    py, px = (DET - nh) // 2, (DET - nw) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, px, py


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][iou < thr]
    return keep


def detect(model, rgb, min_conf):
    img, s, px, py = letterbox(rgb)
    r = model(img)
    m = (r["class_idx"].astype(int) == PERSON) & (r["scores"] >= min_conf)
    boxes, scores = r["boxes"][m], r["scores"][m]
    keep = nms(boxes, scores, 0.5)
    boxes = (boxes[keep] - [px, py, px, py]) / s
    return boxes, scores[keep]


def crop_affine(box):
    """Box (x1, y1, x2, y2) in pixels -> affine to the HRNet input, and the region."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    aspect = IN_W / IN_H
    if w > aspect * h:
        h = w / aspect
    else:
        w = h * aspect
    w, h = w * PAD, h * PAD
    x0, y0 = cx - w / 2, cy - h / 2
    src = np.float32([[x0, y0], [x0 + w, y0], [x0, y0 + h]])
    dst = np.float32([[0, 0], [IN_W, 0], [0, IN_H]])
    return cv2.getAffineTransform(src, dst), (x0, y0, w, h)


def decode(heat, region):
    """Heatmaps [64, 48, 17] -> [17, 3]: x, y in pixels and the peak score, with the
    usual quarter-pixel shift towards the higher neighbour."""
    hh, hw, k = heat.shape
    x0, y0, w, h = region
    out = np.zeros((k, 3), np.float32)
    for j in range(k):
        hm = heat[:, :, j]
        py, px = divmod(int(hm.argmax()), hw)
        fx, fy = float(px), float(py)
        if 0 < px < hw - 1:
            fx += 0.25 * np.sign(hm[py, px + 1] - hm[py, px - 1])
        if 0 < py < hh - 1:
            fy += 0.25 * np.sign(hm[py + 1, px] - hm[py - 1, px])
        out[j] = (x0 + (fx + 0.5) * w / hw, y0 + (fy + 0.5) * h / hh, hm[py, px])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--detector", choices=DETECTORS, default="rtmdet")
    args = ap.parse_args()

    det, pose = Model(DETECTORS[args.detector]), Model(HRNET)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    tracker = IouTracker(max_age=int(fps))
    header = ["frame", "t", "track", "conf", "x", "y", "w", "h"]
    header += [f"k{k}_{c}" for k in range(17) for c in "xys"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0, n, i = time.time(), 0, -1
    with open(args.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            i += 1
            if i % args.stride:
                continue
            if args.max_frames and n >= args.max_frames:
                break
            n += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes, scores = detect(det, rgb, args.min_conf)
            if not len(boxes):   # keep empty frames so the timeline is complete
                wr.writerow([i, f"{i / fps:.3f}", -1] + [0] * (len(header) - 3))
            for b, conf, tid in zip(boxes, scores, tracker.update(i, list(boxes))):
                M, region = crop_affine(b)
                crop = cv2.warpAffine(rgb, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR)
                kps = decode(pose(crop)["heatmaps"], region)
                x1, y1, x2, y2 = b
                row = [i, f"{i / fps:.3f}", tid, f"{conf:.3f}", f"{x1 / W:.4f}",
                       f"{y1 / H:.4f}", f"{(x2 - x1) / W:.4f}", f"{(y2 - y1) / H:.4f}"]
                for kx, ky, ks in kps:
                    row += [f"{kx / W:.4f}", f"{ky / H:.4f}", f"{ks:.3f}"]
                wr.writerow(row)
    dt = time.time() - t0
    print(f"{n} frames in {dt:.1f} s ({n / dt:.1f} FPS, CPU, w8a8 tflite), "
          f"{W:.0f}x{H:.0f} at {fps:.2f} FPS -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
