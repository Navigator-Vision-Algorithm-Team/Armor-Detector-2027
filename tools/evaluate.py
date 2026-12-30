"""Evaluate video-level labels, plus the separate hand-read corner subset."""

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from armor import LABELS, make_detector
from tools.data import ROOT, TEST, info


def stream(path, stride):
    vf = f"select='not(mod(n,{stride}))',scale_cuda=1280:720:interp_algo=bilinear:format=nv12,hwdownload,format=nv12,format=bgr24,setpts=N/FRAME_RATE/TB"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(path),
        "-an",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=8 * 1024 * 1024) as proc:
        size = 720 * 1280 * 3
        while True:
            data = proc.stdout.read(size)
            if not data:
                break
            if len(data) != size:
                raise OSError("truncated video")
            yield np.frombuffer(data, np.uint8).reshape(720, 1280, 3).copy()
        if proc.wait() != 0:
            raise OSError(path)


def evaluate():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        type=Path,
        help="Directory of original videos. Requires ffmpeg with CUDA. Default uses sampled PNGs.",
    )
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument(
        "--mode",
        choices=["edge", "gpu", "both", "classical", "yolo", "academic", "all"],
        default="both",
    )
    ap.add_argument("--out", type=Path, default=Path("results/eval.json"))
    ap.add_argument("--adaptive", action="store_true", help="Add multiscale glyph matching")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.stride < 1:
        ap.error("stride must be positive")
    anno = json.loads(Path("tests/corners.json").read_text())
    groups = info()
    if not args.source and not list(ROOT.glob("*.png")):
        ap.error("Run tools.sample first or provide --source")
    if args.source:
        files = sorted(args.source.rglob("*.mp4"))
        expected = json.loads(Path("tests/videos.json").read_text(encoding="utf8"))
        if [f.relative_to(args.source).as_posix() for f in files] != [
            v[0].replace(chr(92), "/") for v in expected.values()
        ]:
            ap.error("Expected the original 38-clip RMU folder layout")
    else:
        stride = json.loads((ROOT / "videos.json").read_text(encoding="utf8"))["0"][2]
    models = {
        k: make_detector(k, adaptive=args.adaptive)
        for k in (
            ["classical", "edge", "gpu", "yolo"]
            if args.mode == "all"
            else ["classical", "gpu"]
            if args.mode == "academic"
            else ["edge", "gpu"]
            if args.mode == "both"
            else [args.mode]
        )
    }
    stats = {mode: {} for mode in models}
    times = defaultdict(list)
    corners = defaultdict(list)
    anomalies = defaultdict(list)
    for i in sorted(TEST):
        if args.source:
            frames = stream(files[i], args.stride)
        else:
            frames = (cv2.imread(str(f)) for f in sorted(ROOT.glob(f"{i:02}_*.png")))
        t, c = groups[i]
        team = "red" if t > 0 else "blue"
        for mode in models:
            stats[mode][i] = {"frames": 0, "hit": 0, "reported": 0, "wrong": 0, "multiple": 0}
        for j, im in enumerate(frames):
            frame_idx = j * args.stride if args.source else j * stride
            key = f"{i:02}_{frame_idx // 36:03}" if frame_idx % 36 == 0 else ""
            for mode, model in models.items():
                s = stats[mode][i]
                tic = time.perf_counter_ns()
                found = model(im)
                times[mode].append((time.perf_counter_ns() - tic) * 1.0e-6)
                good = [r for r in found if r.team == team and r.label == LABELS[c]]
                s["frames"] += 1
                s["hit"] += int(bool(good))
                s["reported"] += len(found)
                s["wrong"] += len(found) - len(good)
                s["multiple"] += int(len(good) > 1)
                if not good or len(good) != len(found):
                    anomalies[mode].append(
                        [i, frame_idx, [(r.team, r.label, *map(int, r.center)) for r in found]]
                    )
                if key in anno and good:
                    truth = np.array(anno[key])
                    closest = min(good, key=lambda r: np.linalg.norm(r.center - truth.mean(0)))
                    if np.linalg.norm(closest.center - truth.mean(0)) < 10:
                        corners[mode].append(
                            np.linalg.norm(truth - closest.corners, axis=1).tolist()
                        )
        print(i, *[stats[m][i] for m in models], flush=True)
    summary = {}
    for mode, records in stats.items():
        totals = {k: sum(rec[k] for rec in records.values()) for k in next(iter(records.values()))}
        ms = times[mode][20:]
        err = np.array(corners[mode])
        summary[mode] = {
            **totals,
            "hit_rate": totals["hit"] / totals["frames"],
            "ms_mean": np.mean(ms),
            "ms_p50": np.median(ms),
            "ms_p95": np.percentile(ms, 95),
            "corner_count": int(err.size),
            "mean_corner_px": np.mean(err) if err.size else None,
            "p95_corner_px": np.percentile(err, 95) if err.size else None,
        }
    print(json.dumps(summary, indent=2))
    args.out.write_text(
        json.dumps(
            {"summary": summary, "per_clip": stats, "anomalies": anomalies, "errors_px": corners},
            indent=2,
        )
    )


if __name__ == "__main__":
    evaluate()
