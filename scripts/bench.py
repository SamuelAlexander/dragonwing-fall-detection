#!/usr/bin/env python3
"""Invoke-only latency of one model on one backend: 5 warm-up runs, 50 timed runs,
mean / p50 / p90, one row appended to results/bench/bench_log.csv (the series' method).

    python3 scripts/bench.py --model M.tflite --backend htp|cpu --label NAME
        [--perf-mode default|1] [--threads 8]

`htp` loads the QNN TFLite delegate; `--perf-mode 1` sets htp_performance_mode=1
(the delegate's default keeps the NPU near its idle clock). The first HTP invoke prepares
the graph and is reported separately, never timed with the rest. Input is random data
of the model's input type: timing only, outputs are not checked here.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter, load_delegate
except ImportError:  # the QIM SDK container ships tflite_runtime
    from tflite_runtime.interpreter import Interpreter, load_delegate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELEGATE = os.environ.get("QNN_DELEGATE", "libQnnTFLiteDelegate.so")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=("htp", "cpu"), required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--perf-mode", choices=("default", "1"), default="default")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()

    t0 = time.perf_counter()
    if a.backend == "cpu":
        it = Interpreter(model_path=a.model, num_threads=a.threads)
    else:
        opts = {"backend_type": "htp"}
        if a.perf_mode == "1":
            opts["htp_performance_mode"] = "1"
        it = Interpreter(model_path=a.model,
                         experimental_delegates=[load_delegate(DELEGATE, options=opts)])
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = (np.random.rand(*inp["shape"]) * 255).astype(inp["dtype"])
    it.set_tensor(inp["index"], x)
    it.invoke()
    first_ms = (time.perf_counter() - t0) * 1000   # load + graph preparation + 1 run

    for _ in range(a.warmup):
        it.set_tensor(inp["index"], x)
        it.invoke()
    ms = []
    for _ in range(a.runs):
        t = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        ms.append((time.perf_counter() - t) * 1000)
    ms = np.array(ms)
    mean, p50, p90 = ms.mean(), np.percentile(ms, 50), np.percentile(ms, 90)
    gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip() \
        if os.path.exists("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") else "?"
    print(f"{a.label}: mean {mean:.2f} ms, p50 {p50:.2f}, p90 {p90:.2f}, "
          f"{1000 / mean:.1f} inf/s; first run incl. load {first_ms:.0f} ms; governor {gov}")
    path = os.path.join(ROOT, "results", "bench", "bench_log.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "host", "label", "model", "backend", "perf_mode", "threads",
                        "runs", "mean_ms", "p50_ms", "p90_ms", "first_ms", "governor"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    platform.node(), a.label, os.path.basename(a.model), a.backend,
                    a.perf_mode if a.backend == "htp" else "", a.threads if a.backend == "cpu" else "",
                    a.runs, f"{mean:.2f}", f"{p50:.2f}", f"{p90:.2f}", f"{first_ms:.0f}", gov])


if __name__ == "__main__":
    main()
