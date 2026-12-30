"""Generate the local two-model reel from each of the original RMU clips."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from armor import Detector
from tools.data import TEST

FPS = 60
N = 150
TEAL = (70, 229, 197)
FG = (242, 247, 251)
MUTED = (165, 186, 207)
INK = (11, 21, 34)


@lru_cache(None)
def font(size, bold=True):
    win = Path("C:/Windows/Fonts")
    return ImageFont.truetype(str(win / ("msyhbd.ttc" if bold else "msyh.ttc")), size)


def title_panel(i, f):
    far = i < 10
    close = 10 <= i < 18
    caption = (
        "15 mm   /   约 5 m   /   平视"
        if far
        else ("24 mm   /   约 2 m   /   俯拍" if close else "24 mm   /   约 3 m   /   平视")
    )
    panel = Image.new("RGB", (1280, 227), INK)
    d = ImageDraw.Draw(panel)
    d.rectangle((0, 0, 7, 226), fill=TEAL)
    d.text((29, 17), "RMU   /   2027", font=font(16), fill=TEAL)
    d.text((27, 47), "装甲板识别", font=font(34), fill=FG)
    d.text((29, 107), caption, font=font(17, False), fill=FG)
    d.text((29, 148), f"片段  {i + 1:02d} / 38", font=font(17), fill=MUTED)
    name = "留出视频" if i in TEST else "训练来源视频"
    d.text((170, 148), name, font=font(17, False), fill=MUTED)
    d.text((29, 186), "原图  1280 × 720    /    60 fps", font=font(15, False), fill=MUTED)
    for x, s, dev in [(340, "边缘版", "CPU"), (811, "高算力版", "RTX 5090")]:
        d.text((x, 9), s, font=font(19), fill=FG)
        d.text((x + 104, 11), dev, font=font(16), fill=TEAL)
        d.rectangle((x - 1, 42, x + 448, 211), fill=(46, 61, 79))
    foot = Image.new("RGB", (1280, 46), INK)
    z = ImageDraw.Draw(foot)
    z.text((23, 9), "主画面   /   高算力版", font=font(16), fill=FG)
    z.ellipse((282, 18, 292, 28), fill=(255, 206, 68))
    z.text((303, 9), "左上角", font=font(16, False), fill=MUTED)
    z.ellipse((405, 18, 415, 28), fill=(247, 251, 254))
    z.text((427, 9), "其余角点", font=font(16, False), fill=MUTED)
    z.text(
        (602, 9), "R   红方       B   蓝方       数字为模型识别结果", font=font(16, False), fill=FG
    )
    return np.array(panel)[:, :, ::-1].copy(), np.array(foot)[:, :, ::-1].copy()


def read_clip(f, i):
    cap = cv2.VideoCapture(str(f))
    fps = cap.get(5)
    duration = cap.get(7) / fps
    cap.release()
    start = (duration - 2.5) * (0.30 + 0.08 * (i % 5))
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
        str(f),
        "-an",
        "-vf",
        vf,
        "-frames:v",
        str(N),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    if len(raw) != N * 1280 * 720 * 3:
        raise ValueError((f, len(raw)))
    return start, np.frombuffer(bytearray(raw), np.uint8).reshape(N, 720, 1280, 3)


def panel_crop(frame, center, scale, items):
    origin = np.float32([224, 84]) - scale * center
    mat = np.float32([[scale, 0, origin[0]], [0, scale, origin[1]]])
    patch = cv2.warpAffine(
        frame, mat, (448, 168), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    for obj in items:
        pts = np.rint(obj.corners * scale + origin).astype("int32")
        cv2.polylines(patch, [pts], True, (30, 37, 32), 3, 16)
        cv2.polylines(patch, [pts], True, (190, 255, 85), 1, 16)
        for j, p in enumerate(pts):
            cv2.circle(patch, p, 5, (34, 26, 14), -1, 16)
            cv2.circle(patch, p, 3, (53, 205, 255) if j == 0 else (255, 255, 255), -1, 16)
    return patch


def annotate(frame, i, j, head, foot, center, items):
    view = frame.copy()
    for obj in items[1]:
        pts = np.rint(obj.corners).astype("int32")
        cv2.polylines(view, [pts], 1, (177, 250, 64), 1, 16)
        for k, p in enumerate(pts):
            cv2.circle(view, p, 2, (53, 205, 255) if k == 0 else (255, 255, 255), -1, 16)
    view[:227] = head
    view[-51:-5] = foot
    for slot, x in enumerate([340, 811]):
        ds = sorted(items[slot], key=lambda o: o.center[0])
        view[43:211, x : x + 448] = panel_crop(
            frame, center, 4.75 if i < 10 else (1.98 if i < 18 else 2.26), ds
        )
        for k, d in enumerate(reversed(ds[:4])):
            txt = ("R " if d.team == "red" else "B ") + d.label
            color = (95, 115, 255) if d.team == "red" else (255, 189, 82)
            x0 = x + 380 - 76 * k
            cv2.rectangle(view, (x0, 8), (x0 + 65, 35), color, -1)
            cv2.putText(view, txt, (x0 + 11, 29), 0, 0.64, (22, 18, 12), 2, 16)
        if not ds:
            cv2.putText(view, "--", (x + 402, 28), 0, 0.75, (205, 190, 166), 1, 16)
    seconds = (i * N + j) // 60
    cv2.putText(
        view,
        f"{seconds // 60:02}:{seconds % 60:02} / 01:35",
        (1095, 699),
        0,
        0.61,
        (231, 216, 203),
        1,
        16,
    )
    view[-5:] = (72, 59, 44)
    view[-5:, : round(1280 * (i * N + j + 1) / (N * 38))] = TEAL[::-1]
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--sample", type=int)
    ap.add_argument("--output", type=Path, default=Path("RMU2027_Demo.mp4"))
    args = ap.parse_args()
    files = sorted(args.root.rglob("*.mp4"))
    assert len(files) == 38
    cv2.setNumThreads(2)
    models = [Detector(k) for k in ("edge", "gpu")]
    encoder = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x720",
        "-r",
        "60",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "18",
        "-b:v",
        "8M",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    manifest = []
    if args.sample is None:
        enc = subprocess.Popen(encoder, stdin=subprocess.PIPE)
    try:
        for i, f in enumerate(files):
            if args.sample is not None and i != args.sample:
                continue
            start, frames = read_clip(f, i)
            header, footer = title_panel(i, f)
            records = []
            centers = []
            for frame in frames:
                pair = [model(frame) for model in models]
                records.append(pair)
                objs = pair[1] or pair[0]
                centers.append(np.mean([o.center for o in objs], axis=0) if objs else [np.nan] * 2)
            centers = np.array(centers, np.float32)
            valid = np.flatnonzero(np.isfinite(centers[:, 0]))
            if not len(valid):
                centers[:] = [640, 455]
            else:
                for dim in [0, 1]:
                    centers[:, dim] = np.interp(np.arange(N), valid, centers[valid, dim])
            centers = cv2.GaussianBlur(centers[:, None, :], (1, 9), 2.0).reshape(N, 2)
            manifest.append(
                {
                    "start_seconds": i * 2.5,
                    "source": str(f.relative_to(args.root)),
                    "source_start": round(start, 3),
                    "split": "held_out" if i in TEST else "train",
                    "counts": [[len(ds) for ds in p] for p in records],
                }
            )
            for j, (frame, pair) in enumerate(zip(frames, records)):
                view = annotate(frame, i, j, header, footer, centers[j], pair)
                if args.sample is None:
                    enc.stdin.write(view.tobytes())
                if j == 75 and (args.sample is not None or i in [2, 11, 16, 31]):
                    cv2.imwrite(f"results/preview_{i:02}.jpg", view, [1, 97])
            print(i, f, flush=True)
    finally:
        if args.sample is None:
            enc.stdin.close()
            if enc.wait() != 0:
                raise OSError("Video encoding failed")
    if args.sample is None:
        Path("results/demo.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf8"
        )


if __name__ == "__main__":
    main()
