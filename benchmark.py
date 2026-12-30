"""Single-frame latency on predecoded BGR frames. CPU/GPU transfers included."""

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from armor import make_detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="Video, or directory of 720p PNGs")
    ap.add_argument(
        "--mode",
        choices=["edge", "gpu", "both", "classical", "yolo", "academic", "all"],
        default="edge",
    )
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--adaptive", action="store_true", help="Add multiscale glyph matching")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    if args.count < 1:
        ap.error("count must be positive")
    frames = []
    if args.source.is_dir():
        files = sorted(args.source.glob("*.png"))
        for p in files[:: max(1, len(files) // 160)][:160]:
            frames.append(cv2.imread(str(p)))
    else:
        cap = cv2.VideoCapture(str(args.source))
        for _ in range(160):
            ok, im = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA))
        cap.release()
    if not frames or any(f is None or f.shape != (720, 1280, 3) for f in frames):
        raise ValueError("Provide a readable video or a folder of 720p PNG frames")
    report = {"frames": len(frames), "iterations": args.count, "processor": platform.processor()}
    for name in (
        ["classical", "edge", "gpu", "yolo"]
        if args.mode == "all"
        else ["classical", "gpu"]
        if args.mode == "academic"
        else ["edge", "gpu"]
        if args.mode == "both"
        else [args.mode]
    ):
        det = make_detector(name, adaptive=args.adaptive)
        for _ in range(64):
            det(frames[_ % len(frames)])
        ms = []
        found = 0
        for i in range(args.count):
            f = frames[i % len(frames)]
            start = time.perf_counter_ns()
            result = det(f)
            ms.append((time.perf_counter_ns() - start) * 1e-6)
            found += len(result)
        report[name] = {
            "mean_ms": np.mean(ms),
            "median_ms": np.median(ms),
            "p95_ms": np.percentile(ms, 95),
            "fps": 1000 / np.mean(ms),
            "detections": found,
        }
    msg = json.dumps(report, indent=2)
    print(msg)
    if args.out:
        args.out.write_text(msg, encoding="utf8")


if __name__ == "__main__":
    main()
