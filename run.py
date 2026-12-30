"""Run the RMU 2027 plate detector on a camera, image or video."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from armor import make_detector


def draw(frame, found):
    for obj in found:
        pts = np.int32(np.round(obj.corners))
        color = (85, 240, 155)
        cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)
        for j, (x, y) in enumerate(pts):
            cv2.circle(
                frame, (x, y), 2, (25, 225, 255) if j == 0 else (255, 255, 255), -1, cv2.LINE_AA
            )
        tag = f"{obj.team.upper()}  {obj.label}  {obj.confidence:.2f}"
        (w, h), _ = cv2.getTextSize(tag, 0, 0.46, 1)
        x = max(0, min(frame.shape[1] - w - 12, int(obj.center[0] - w / 2)))
        y = max(h + 10, int(pts[:, 1].min()) - 8)
        cv2.rectangle(frame, (x, y - h - 6), (x + w + 10, y + 5), (24, 28, 35), -1)
        cv2.putText(
            frame,
            tag,
            (x + 4, y),
            0,
            0.46,
            (110, 130, 255) if obj.team == "red" else (255, 205, 87),
            1,
            16,
        )
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="Image/video path or camera index (e.g. 0)")
    ap.add_argument("--mode", choices=["edge", "gpu", "classical", "yolo"], default="edge")
    ap.add_argument("--output", type=Path, help="Annotated .mp4, or .png for a still")
    ap.add_argument("--jsonl", type=Path, help="Per-frame detections in 1280x720 pixels")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--fps", type=float, help="Requested camera FPS")
    ap.add_argument("--adaptive", action="store_true", help="Add multiscale glyph matching")
    args = ap.parse_args()
    if args.output and args.jsonl and args.output.resolve() == args.jsonl.resolve():
        ap.error("Choose separate image/video and JSONL paths")
    for p in (args.jsonl, args.output):
        if p:
            if p.resolve() == Path(args.source).resolve():
                ap.error("Output must differ from source")
            p.parent.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(2)
    det = make_detector(args.mode, args.threshold, adaptive=args.adaptive)
    still = Path(args.source).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    cam = args.source.isdecimal()
    cap = None
    fps = 30
    if not still:
        cap = cv2.VideoCapture(int(args.source) if cam else args.source)
        if not cap.isOpened():
            raise OSError(f"Cannot open {args.source}")
        if cam:
            cap.set(3, 1280)
            cap.set(4, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if args.fps:
                cap.set(5, args.fps)
        fps = cap.get(5) or fps
    out = None
    log = args.jsonl.open("w", encoding="utf8") if args.jsonl else None
    ms = []
    try:
        if args.output and not still:
            out = cv2.VideoWriter(
                str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
            )
            if not out.isOpened():
                raise OSError(args.output)
        while True:
            if still:
                frame = cv2.imdecode(np.fromfile(args.source, dtype=np.uint8), 1)
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            if frame is None:
                raise OSError("Empty image")
            if frame.shape[:2] != (720, 1280):
                frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
            tic = time.perf_counter_ns()
            found = det(frame)
            ms.append((time.perf_counter_ns() - tic) * 1e-6)
            if log or still:
                row = json.dumps({"frame": len(ms) - 1, "detections": [x.to_dict() for x in found]})
                if log:
                    print(row, file=log)
                if still:
                    print(row)
            if args.output or args.show:
                draw(frame, found)
                if out:
                    out.write(frame)
                if args.output and still:
                    cv2.imencode(".png", frame)[1].tofile(str(args.output))
                if args.show:
                    cv2.imshow("RMU 2027 | " + args.mode, frame)
                    if cv2.waitKey(1) in (27, ord("q")):
                        break
            if still or (args.limit and len(ms) >= args.limit):
                break
    finally:
        if cap:
            cap.release()
        if out:
            out.release()
        if log:
            log.close()
        if args.show:
            cv2.destroyAllWindows()
    if not ms:
        raise OSError("No frames decoded")
    a = ms[10:] if len(ms) > 10 else ms
    print(
        f"{len(ms)} frames | detector mean {np.mean(a):.3f} ms | p95 {np.percentile(a, 95):.3f} ms"
    )


if __name__ == "__main__":
    main()
