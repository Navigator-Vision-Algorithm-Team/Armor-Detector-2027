"""Side-by-side plate measurements, single-robot reconstruction, and 100 ms forecast."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from armor.chassis import SLOTS
from tools.chassis_eval import CLIPS, COUNT, FPS, calibration, frames

DARK = (49, 34, 20)
BG = (247, 245, 241)
INK = (59, 40, 23)
OBS = (164, 241, 68)
MODEL = (255, 193, 93)
NEXT = (54, 182, 255)
WHITE = (249, 249, 249)
GRAY = (134, 114, 94)
AA = cv2.LINE_AA


@lru_cache(None)
def font(n, bold):
    return ImageFont.truetype("C:/Windows/Fonts/" + ("msyhbd.ttc" if bold else "msyh.ttc"), n)


def label(d, x, y, s, n, col=INK, b=True, anchor="lm"):
    d.text((x, y), s, font=font(n, b), fill=col[::-1], anchor=anchor)


def txt(img, s, x, y, size, col, thick=1, center=False):
    w, h = cv2.getTextSize(s, 0, size, thick)[0]
    pos = (int(x - w / 2) if center else int(x), int(y + h / 2))
    cv2.putText(img, s, pos, 0, size, col, thick, AA)


def plate_background(sequence, i):
    p = Image.new("RGB", (1920, 1080), BG[::-1])
    d = ImageDraw.Draw(p)
    d.rectangle((0, 0, 1920, 103), fill=DARK[::-1])
    label(d, 46, 51, "RMU 2027", 37, (195, 231, 115))
    label(d, 319, 50, "四装甲板车辆建模与短时预测", 38, WHITE)
    label(d, 1530, 51, "CPU    AMD Ryzen 9 9900X", 24, (220, 208, 186), False, "rm")
    label(
        d,
        1871,
        50,
        f"实验序列    {sequence + 1:02d}   /   {len(CLIPS):02d}",
        25,
        WHITE,
        False,
        "rm",
    )
    label(d, 46, 150, "图像观测与模型重投影", 28)
    caption = (
        "15 mm   /   约 5 m   /   平视"
        if i < 10
        else ("24 mm   /   约 2 m   /   俯拍" if i < 18 else "24 mm   /   约 3 m   /   平视")
    )
    label(d, 1210, 151, caption, 23, GRAY, False, "rm")
    label(d, 1255, 150, "四板位置与车体朝向", 27)
    label(d, 1872, 151, "车心固定俯视图", 22, GRAY, False, "rm")
    d.rectangle((1256, 187, 1871, 842), fill=(20, 35, 50))
    for k, (col, name) in enumerate(
        [(OBS, "实测角点"), (MODEL, "未观测板估计"), (NEXT, "100 ms 后的预测中心")]
    ):
        x = [1268, 1422, 1616][k]
        d.ellipse((x, 796, x + 14, 810), fill=col[::-1])
        label(d, x + 23, 802, name, 17, WHITE, False)
    label(d, 1564, 748, "相机方向", 19, (210, 196, 182), False, "mm")
    d.line((47, 867, 1873, 867), fill=(192, 204, 213), width=1)
    label(d, 49, 901, "装甲板中心位置", 23)
    label(d, 49, 945, "当前估计  →  100 ms 预测", 19, GRAY, False)
    label(d, 49, 982, "原始图像坐标  /  px", 18, GRAY, False)
    for k in range(4):
        x = 368 + k * 378
        d.line((x - 27, 900, x - 27, 990), fill=(189, 200, 210), width=1)
        label(d, x, 901, "装甲板  " + chr(65 + k), 22)
    d.line((46, 1016, 1873, 1016), fill=(195, 204, 210), width=1)
    label(
        d,
        46,
        1047,
        "单目几何拟合  /  A–D 为相对编号，隐藏板位置由模型推算。相机内参与车体尺度为估计值。",
        19,
        GRAY,
        False,
    )
    label(d, 1870, 1047, "北师香港浸会大学算法组", 20, GRAY, False, "rm")
    return np.array(p)[:, :, ::-1].copy()


def pt(p):
    return tuple(np.rint(p).astype(int))


def tag(img, q, letter, col):
    x, y = pt(q)
    cv2.circle(img, (x, y), 16, DARK, -1, AA)
    cv2.circle(img, (x, y), 15, col, 2, AA)
    txt(img, letter, x, y, 0.55, col, 2, True)


def crossed(img, q):
    x, y = pt(q)
    for dx, dy in ((7, 0), (0, 7)):
        cv2.line(img, (x - dx, y - dy), (x + dx, y + dy), DARK, 4, AA)
        cv2.line(img, (x - dx, y - dy), (x + dx, y + dy), NEXT, 2, AA)


def plan(canvas, state, speed, observed, forecast):
    # Project the local chassis into a fixed tilted view, oriented toward the camera below.
    view = canvas[187:843, 1256:1872]
    mid = np.array([308.0, 279.0])

    def draw(x, z, h=0):
        return pt(mid + np.array([x, -z * 0.84 - h * 0.52]) * 746)

    for j in range(-6, 7):
        v = j * 0.06
        for a, b in [((v, -0.38), (v, 0.38)), ((-0.4, v), (0.4, v))]:
            cv2.line(view, draw(*a), draw(*b), (67, 49, 32), 1, AA)
    cv2.arrowedLine(view, (308, 532), (308, 502), (211, 194, 167), 2, AA, tipLength=0.29)
    if state is None:
        return
    _, _, _log_scale, theta, r, dz = state

    def uv(phi):
        return np.array([np.sin(phi), -np.cos(phi)]), np.array([np.cos(phi), np.sin(phi)])

    def shape(points, level):
        return np.int32([draw(*v, level) for v in points])

    def block(points, h, deep, color, line):
        a = shape(points, h)
        b = shape(points, h - deep)
        for i in range(len(a)):
            cv2.fillConvexPoly(
                view,
                np.int32([a[i - 1], a[i], b[i], b[i - 1]]),
                tuple(int(c * 0.54) for c in color),
                AA,
            )
        cv2.fillConvexPoly(view, a, color, AA)
        cv2.polylines(view, [a], True, line, 1, AA)

    cv2.ellipse(view, pt(mid), pt([746 * r, 746 * r * 0.84]), 0, 0, 360, (115, 90, 67), 1, AA)
    angles = theta + SLOTS
    for phi in angles + np.pi / 4:
        n, t = uv(phi)
        block(
            [
                n * r * f + t * r * g
                for f, g in [(0.63, -0.2), (1.02, -0.2), (1.02, 0.2), (0.63, 0.2)]
            ],
            -0.01,
            0.076,
            (67, 56, 42),
            (135, 119, 95),
        )
        for v in np.arange(-0.15, 0.18, 0.07):
            cv2.line(
                view,
                draw(*(n * r * 0.68 + t * r * (v - 0.031))),
                draw(*(n * r * 0.98 + t * r * (v + 0.024))),
                (114, 98, 80),
                3,
                AA,
            )
    body = [uv(theta + j * np.pi / 4)[0] * r * (0.79 if j % 2 == 0 else 0.67) for j in range(8)]
    block(body, 0.021, 0.073, (105, 83, 60), (161, 137, 112))
    block([p * 0.86 for p in body], 0.038, 0.017, (75, 59, 41), (145, 125, 100))
    for k, phi in enumerate(angles):
        n, t = uv(phi)
        col = OBS if str(k) in observed else MODEL
        lift = 0.046 + (-1) ** (k + 1) * dz / 2
        center = n * r
        cv2.line(view, pt(mid), draw(*center), col, 1, AA)
        block(
            [
                n * (r + a) + t * b
                for a, b in [(-0.042, -0.055), (0, -0.055), (0, 0.055), (-0.042, 0.055)]
            ],
            lift,
            0.084,
            tuple(int(c * 0.79) for c in col),
            col,
        )
        cv2.line(
            view, draw(*(center - t * 0.052), lift), draw(*(center + t * 0.052), lift), col, 4, AA
        )
        tag(view, draw(*(n * (r + 0.061)), lift * 0.5), chr(65 + k), col)
        if forecast is not None:
            n2, _ = uv(phi + speed[3] * 0.1)
            crossed(view, draw(*(r * n2), lift))
    cv2.ellipse(view, draw(0, 0, 0.057), (54, 46), 0, 0, 360, DARK, -1, AA)
    cv2.ellipse(view, draw(0, 0, 0.057), (54, 46), 0, 0, 360, (172, 151, 131), 2, AA)
    cv2.circle(view, draw(0, 0, 0.057), 9, WHITE, -1, AA)


def render(page, frame, trace, center, i, seq, j):
    view = page.copy()
    state = trace["state"]
    speed = trace["speed"]
    observed = trace["observed"]
    forecast = trace["forecast"]
    zoom = 4.18 if i < 10 else (2.04 if i < 18 else 2.38)
    offset = np.array([582.0, 392.0]) - zoom * center
    crop = cv2.warpAffine(
        frame,
        np.float32([[zoom, 0, offset[0]], [0, zoom, offset[1]]]),
        (1164, 656),
        flags=cv2.INTER_LINEAR,
        borderValue=(46, 37, 30),
    )
    if state:
        current = calibration(i).project(state)
        # Hidden panels are shown as dashed contours behind measured panels.
        for k, q in enumerate(current):
            if str(k) in observed:
                continue
            pts = q * zoom + offset
            for p, v in zip(pts, np.roll(pts, -1, axis=0)):
                for t in np.arange(0, 1, 0.17):
                    cv2.line(crop, pt(p + (v - p) * t), pt(p + (v - p) * (t + 0.087)), MODEL, 2, AA)
        for key, o in observed.items():
            pts = np.rint(np.array(o["corners"]) * zoom + offset).astype("int32")
            cv2.polylines(crop, [pts], True, (33, 26, 16), 4, AA)
            cv2.polylines(crop, [pts], True, OBS, 2, AA)
            for p in pts:
                cv2.circle(crop, p, 5, INK, -1, AA)
                cv2.circle(crop, p, 3, WHITE, -1, AA)
            tag(crop, pts[:2].mean(0) - [0, 24], chr(65 + int(key)), OBS)
        if forecast is not None:
            for q in np.array(forecast):
                crossed(crop, q.mean(0) * zoom + offset)
        team, num = trace["key"]
        cv2.rectangle(crop, (16, 16), (369, 62), DARK, -1)
        txt(
            crop,
            team.upper() + "  " + num,
            33,
            38,
            0.72,
            (133, 159, 255) if team == "red" else (255, 199, 108),
            2,
        )
        txt(crop, f"{len(observed)} / 4  FOUND", 178, 39, 0.61, WHITE, 1)
        for k, q in enumerate(current):
            x = 368 + k * 378
            value = pt(q.mean(0))
            txt(view, f"{value[0]:4} , {value[1]:3}", x, 945, 0.71, INK, 2)
            txt(
                view,
                "OBS" if str(k) in observed else "EST",
                x + 226,
                902,
                0.55,
                (79, 117, 24) if str(k) in observed else (150, 100, 29),
                2,
            )
            if forecast is not None:
                ahead = pt(np.mean(forecast[k], axis=0))
                txt(view, f"{ahead[0]:4} , {ahead[1]:3}", x, 983, 0.67, (35, 100, 157), 1)
    else:
        txt(crop, "REACQUIRING", 32, 40, 0.65, WHITE, 2)
    view[187:843, 46:1210] = crop
    plan(view, state, speed, observed, forecast)
    cv2.rectangle(
        view,
        (0, 102),
        (int(1920 * (seq * COUNT + j + 1) / (COUNT * len(CLIPS))), 106),
        (182, 214, 86),
        -1,
    )
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--music", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("RMU2027_Chassis.mp4"))
    args = ap.parse_args()
    paths = sorted(args.root.rglob("*.mp4"))
    cv2.setNumThreads(2)
    seconds = COUNT * len(CLIPS) / FPS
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
        str(FPS),
        "-i",
        "pipe:0",
    ]
    if args.music:
        encoder += [
            "-i",
            ".work/score.wav",
            "-af",
            f"atrim=end={seconds},afade=t=out:st={seconds - 2}:d=2",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
        ]
    encoder += [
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
        str(args.output),
    ]
    if not args.preview:
        enc = subprocess.Popen(encoder, stdin=subprocess.PIPE)
    try:
        for seq, (i, start) in enumerate(CLIPS):
            trace = json.loads(Path(f".work/trace_{i:02}.json").read_text())
            page = plate_background(seq, i)
            centers = np.array(
                [r["state"][:2] if r["state"] else [np.nan, np.nan] for r in trace], float
            )
            valid = np.flatnonzero(np.isfinite(centers[:, 0]))
            if len(valid):
                for k in range(2):
                    centers[:, k] = np.interp(np.arange(COUNT), valid, centers[valid, k])
            else:
                centers[:] = [640, 420]
            centers = cv2.GaussianBlur(centers[:, None, :], (1, 15), 3.0).reshape(COUNT, 2)
            for j, frame in enumerate(frames(paths[i], start)):
                if args.preview and j != 60:
                    continue
                img = render(page, frame, trace[j], centers[j], i, seq, j)
                if j == 60:
                    cv2.imwrite(f".work/vehicle_{i}.jpg", img, [1, 96])
                if not args.preview:
                    enc.stdin.write(img.tobytes())
            print(i, flush=True)
            if args.preview and seq == 1:
                break
    finally:
        if not args.preview:
            enc.stdin.close()
            if enc.wait():
                raise OSError("video encoder failed")


if __name__ == "__main__":
    main()
