"""Re-render a second, synchronized 38-clip academic comparison. No trained edge weights."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from armor import make_detector
from tools.data import TEST
from tools.demo import N, read_clip


@lru_cache(None)
def font(size, face="STZHONGS.TTF"):
    return ImageFont.truetype("C:/Windows/Fonts/" + face, size)


FG = (21, 36, 51)
GRAY = (78, 99, 114)
BLUE = (0, 98, 113)
PAPER = (246, 248, 249)
WHITE = (255, 255, 255)


def page(i):
    p = Image.new("RGB", (1920, 1080), PAPER)
    d = ImageDraw.Draw(p)

    def label(x, y, s, n, color=FG, face="msyh.ttc", anchor="lm"):
        d.text((x, y), s, font=font(n, face), fill=color, anchor=anchor)

    d.rectangle((0, 0, 1920, 110), fill=(17, 35, 49))
    label(48, 52, "RMU 2027", 40, (119, 223, 204), "segoeuib.ttf")
    d.line((287, 31, 287, 79), (105, 134, 148), 2)
    label(322, 51, "装甲板识别与角点定位", 39, WHITE, "msyhbd.ttc")
    label(1534, 51, "视频序列", 25, (198, 216, 221))
    label(1870, 53, f"{i + 1:02d}  /  38", 34, WHITE, "consola.ttf", "rm")
    d.rectangle((0, 107, round(1920 * (i + 1) / 38), 110), fill=(70, 192, 172))
    label(50, 153, "原始图像", 27, FG, "msyhbd.ttc")
    label(203, 155, "1280 × 720", 24, GRAY, "segoeui.ttf")
    label(1330, 155, "训练来源视频" if i not in TEST else "留出视频", 22, GRAY, "msyh.ttc", "rm")
    for y, ordinal, name in [
        (153, "01", "边缘版   /   纯传统视觉识别"),
        (548, "02", "高算力版   /   PlateNet 全卷积网络"),
    ]:
        label(1370, y + 1, ordinal, 24, BLUE, "consolab.ttf")
        label(1422, y, name, 25, FG, "msyhbd.ttc")
    label(1371, 488, "AMD Ryzen 9 9900X", 22, GRAY, "segoeui.ttf")
    label(1371, 884, "NVIDIA GeForce RTX 5090", 21, GRAY, "segoeui.ttf")
    d.line((1370, 519, 1870, 519), (183, 199, 205), 1)
    d.line((50, 938, 1870, 938), (183, 199, 205), 1)
    cap = (
        "15 mm      /      约 5 m      /      平视"
        if i < 10
        else (
            "24 mm      /      约 2 m      /      俯拍"
            if i < 18
            else "24 mm      /      约 3 m      /      平视"
        )
    )
    label(51, 976, cap, 24, FG, "msyhbd.ttc")
    label(51, 1024, "两种方法使用同一帧 720p 输入，右侧为同步局部放大图。", 21, GRAY)
    label(
        1330,
        976,
        "测试平台     AMD Ryzen 9 9900X    +    NVIDIA GeForce RTX 5090",
        23,
        FG,
        "msyh.ttc",
        "rm",
    )
    d.ellipse((714, 1019, 728, 1033), fill=(255, 197, 41), outline=(171, 137, 52))
    label(741, 1024, "左上角", 21, GRAY)
    d.ellipse((857, 1019, 871, 1033), fill=WHITE, outline=(72, 88, 90), width=2)
    label(884, 1024, "其余三角点", 21, GRAY)
    label(1870, 1023, "北师香港浸会大学算法组", 21, (109, 128, 140), "msyh.ttc", "rm")
    return np.array(p)[:, :, ::-1].copy()


@lru_cache(None)
def caption(labels):
    p = Image.new("RGB", (235, 41), PAPER)
    d = ImageDraw.Draw(p)
    s = "   ".join(
        ("红 " if team == "red" else "蓝 ")
        + ({"base": "基地", "outpost": "前哨站"}.get(cls, cls + " 号"))
        for team, cls in labels
    )
    if len(labels) > 1 and len(set(labels)) == 1:
        s = s.split("   ")[0] + f"  × {len(labels)}"
    color = GRAY if not labels else ((166, 36, 45) if labels[0][0] == "red" else (21, 83, 172))
    d.text(
        (233, 19), s if labels else "未检出", font=font(21, "msyhbd.ttc"), anchor="rm", fill=color
    )
    return np.array(p)[:, :, ::-1].copy()


def render(base, frame, i, center, pair):
    view = base.copy()
    view[190:910, 50:1330] = frame
    zoom = 4.85 if i < 10 else (2.10 if i < 18 else 2.36)
    origin = np.float32([250, 135]) - center * zoom
    mat = np.float32([[zoom, 0, origin[0]], [0, zoom, origin[1]]])
    roi = cv2.warpAffine(
        frame, mat, (500, 270), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    for y, items in zip((190, 586), pair):
        img = roi.copy()
        for o in items:
            pts = np.rint(o.corners * zoom + origin).astype("int32")
            cv2.polylines(img, [pts], True, (13, 30, 36), 3, 16)
            cv2.polylines(img, [pts], True, (175, 255, 116), 1, 16)
            for k, p in enumerate(pts):
                cv2.circle(img, p, 6, (19, 29, 30), -1, 16)
                cv2.circle(img, p, 4, (42, 212, 255) if k == 0 else (255, 255, 255), -1, 16)
        view[y : y + 270, 1370:1870] = img
        labels = tuple((o.team, o.label) for o in sorted(items, key=lambda obj: obj.center[0]))
        view[y + 278 : y + 319, 1635:1870] = caption(labels)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--sample", type=int)
    args = ap.parse_args()
    files = sorted(args.root.rglob("*.mp4"))
    assert len(files) == 38
    cv2.setNumThreads(2)
    models = [make_detector(k) for k in ("classical", "gpu")]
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
        "1920x1080",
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
        "19",
        "-b:v",
        "10M",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "RMU2027_Academic.mp4",
    ]
    manifest = []
    if args.sample is None:
        enc = subprocess.Popen(encoder, stdin=subprocess.PIPE)
    try:
        for i, f in enumerate(files):
            if args.sample is not None and i != args.sample:
                continue
            start, frames = read_clip(f, i)
            base = page(i)
            records = []
            centers = []
            for frame in frames:
                pair = [m(frame) for m in models]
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
            centers = cv2.GaussianBlur(centers[:, None, :], (1, 7), 1.35).reshape(N, 2)
            manifest.append(
                {
                    "start_seconds": i * 2.5,
                    "source": str(f.relative_to(args.root)),
                    "source_start": round(start, 3),
                    "split": "held_out" if i in TEST else "train",
                    "detections": [
                        [[o.team + "_" + o.label for o in ds] for ds in p] for p in records
                    ],
                }
            )
            for j, (frame, pair) in enumerate(zip(frames, records)):
                view = render(base, frame, i, centers[j], pair)
                if args.sample is None:
                    enc.stdin.write(view.tobytes())
                if j == 75 and (args.sample is not None or i in [2, 11, 16, 31]):
                    cv2.imwrite(f"results/academic_{i:02}.jpg", view, [1, 96])
            print(i, f, flush=True)
    finally:
        if args.sample is None:
            enc.stdin.close()
            if enc.wait() != 0:
                raise OSError("Video encoding failed")
    if args.sample is None:
        Path("results/academic.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf8"
        )


if __name__ == "__main__":
    main()
