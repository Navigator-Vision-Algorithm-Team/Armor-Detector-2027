"""Fit the four-panel display model from real frames, before any rendering."""

import argparse
import json
import subprocess
from collections import deque
from pathlib import Path

import numpy as np

from armor import Detector
from armor.chassis import Chassis, Geometry

# Source index and start time (seconds). Three camera setups, two colors, four numbers.
CLIPS = [(11, 5.0), (16, 9.0), (10, 13.0), (17, 4.0), (22, 7.0), (29, 5.0), (24, 8.0), (6, 19.0)]
FPS = 60
COUNT = 450
LEAD = 6


def calibration(i):
    if i < 10:
        return Geometry(1050.0, -0.01)
    if i < 18:
        return Geometry(1120.0, 0.19)
    return Geometry(1280.0, 0.025)


def frames(path, start):
    vf = "fps=60,scale_cuda=1280:720:interp_algo=bilinear:format=nv12,hwdownload,format=nv12,format=bgr24"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(start),
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(path),
        "-an",
        "-vf",
        vf,
        "-frames:v",
        str(COUNT),
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=8 << 20) as proc:
        for _ in range(COUNT):
            data = proc.stdout.read(720 * 1280 * 3)
            if len(data) != 720 * 1280 * 3:
                raise OSError("Incomplete clip")
            yield np.frombuffer(data, np.uint8).reshape(720, 1280, 3).copy()
        if proc.wait():
            raise OSError(path)


def estimate(detect, frames, geom):
    model = Chassis(geom)
    predictions = deque(maxlen=LEAD)
    for frame in frames:
        raw = detect(frame)
        observed = model.update(raw, 1 / FPS)
        if model.age < 2:
            predictions.clear()
        errors = []
        if len(predictions) == LEAD and predictions[0] is not None:
            for slot, obj in observed.items():
                errors.append(float(np.linalg.norm(predictions[0][slot].mean(0) - obj.center)))
        future = model.project(LEAD / FPS) if model.age > 5 else None
        predictions.append(future)
        yield {
            "detections": len(raw),
            "observed": {str(i): o.to_dict() for i, o in observed.items()},
            "state": model.state.tolist() if model.state is not None else None,
            "key": model.key,
            "speed": model.speed.tolist(),
            "fit_error": model.error if observed else None,
            "forecast": future.tolist() if future is not None else None,
            "errors": errors,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    paths = sorted(args.root.rglob("*.mp4"))
    if len(paths) != 38:
        ap.error("Expected 38 RMU videos")
    detector = Detector("edge")
    Path(".work").mkdir(exist_ok=True)
    summary = []
    all_errors = []
    hold_errors = []
    for i, start in CLIPS:
        trace = list(estimate(detector, frames(paths[i], start), calibration(i)))
        Path(f".work/trace_{i:02}.json").write_text(json.dumps(trace))
        errors = [e for r in trace for e in r["errors"]]
        for k, r in enumerate(trace):
            if r["errors"]:
                previous = trace[k - LEAD]
                fixed = calibration(i).project(previous["state"]).mean(1)
                hold_errors.extend(
                    [
                        float(np.linalg.norm(fixed[int(s)] - np.mean(o["corners"], axis=0)))
                        for s, o in r["observed"].items()
                    ]
                )
        all_errors.extend(errors)
        obs = [len(r["observed"]) for r in trace]
        modelled = sum(r["state"] is not None for r in trace)
        fit = [r["fit_error"] for r in trace if r["fit_error"] is not None]
        row = {
            "clip": i,
            "start_s": start,
            "frames": len(trace),
            "modelled": modelled,
            "observed": obs.count(1) + obs.count(2),
            "two": obs.count(2),
            "median_fit_px": round(float(np.median(fit)), 2),
            "forecast_pairs": len(errors),
            "median_100ms_px": round(float(np.median(errors)), 2),
            "p95_100ms_px": round(float(np.percentile(errors, 95)), 2),
        }
        print(row, flush=True)
        summary.append(row)
    report = {
        "clips": summary,
        "visible_pairs": len(all_errors),
        "horizon_ms": 1000 * LEAD / FPS,
        "predicted_median_px": float(np.median(all_errors)),
        "predicted_p95_px": float(np.percentile(all_errors, 95)),
        "stationary_median_px": float(np.median(hold_errors)),
        "stationary_p95_px": float(np.percentile(hold_errors, 95)),
    }
    Path("results/chassis.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
