"""Sample the provided RMU 4K clips by frame index. Requires ffmpeg."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path(".work/frames"))
    ap.add_argument("--gpu", action="store_true", help="NVIDIA decode for dataset preparation only")
    ap.add_argument("--stride", type=int, default=36)
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("stride must be positive")
    videos = sorted(args.root.rglob("*.mp4"))
    if not videos:
        ap.error("No MP4 files found")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for i, v in enumerate(videos):
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        manifest[i] = [str(v.relative_to(args.root)), n, args.stride]
    old = args.out / "videos.json"
    if old.exists() and json.loads(old.read_text(encoding="utf8")) != {
        str(k): v for k, v in manifest.items()
    }:
        ap.error("Source or stride changed. Choose a fresh --out folder.")
    (args.out / "videos.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )
    for i, v in enumerate(videos):
        print(i, v, flush=True)
        if (args.out / f"{i:02}_done").exists():
            continue
        opts = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if args.gpu else []
        post = (
            "scale_cuda=1280:720:interp_algo=bilinear:format=nv12,hwdownload,format=nv12,"
            if args.gpu
            else "scale=1280:720:flags=area,"
        )
        vf = f"select='not(mod(n,{args.stride}))'," + post + "format=rgb24"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                *opts,
                "-i",
                str(v),
                "-an",
                "-vf",
                vf,
                "-fps_mode",
                "passthrough",
                "-start_number",
                "0",
                "-compression_level",
                "1",
                str(args.out / f"{i:02}_%03d.png"),
            ],
            check=True,
        )
        (args.out / f"{i:02}_done").touch()


if __name__ == "__main__":
    main()
