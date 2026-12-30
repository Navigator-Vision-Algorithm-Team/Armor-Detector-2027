"""Controlled scale tests. Synthetic data are reported separately from real frames."""

import json
from pathlib import Path

import cv2
import numpy as np

from armor import LABELS, Detector
from armor.glyphs import grid
from tools.data import ROOT, info


def targets(scale):
    groups = info()
    for tag, xy in json.loads(Path("tests/corners.json").read_text()).items():
        vi = int(tag[:2])
        im = cv2.imread(str(ROOT / (tag + ".png")))
        q = np.array(xy)
        offset = np.array([640, 360]) - q.mean(0) * scale
        mat = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
        img = cv2.warpAffine(im, mat, (1280, 720), borderValue=(77, 78, 78))
        yield img, q * scale + offset, *groups[vi]


def synthetic(s, cls, team, height, shear=0.0):
    # Keep the border fixed, move the glyph LEDs towards or away from the center.
    g = grid(cls)
    raw = np.zeros((121, 137), np.float32)
    for y, x in np.argwhere(g):
        k = 1.0 if (y in (0, 15) or x in (0, 17)) else s
        cy, cx = round(60 + 6 * (y - 7.5) * k), round(68 + 6 * (x - 8.5) * k)
        cv2.circle(raw, (cx, cy), 2, 1.0, -1)
    raw = cv2.GaussianBlur(raw, (13, 13), 2.15)
    q = np.float32([[-0.56, -0.5], [0.56, -0.5], [0.56, 0.5], [-0.56, 0.5]]) @ np.float32(
        [[1 - abs(shear), shear * 0.48], [shear * 0.48, 1]]
    )
    q = q * height + [640.0, 360.0]
    H = cv2.getPerspectiveTransform(
        np.float32([[17, 15], [119, 15], [119, 105], [17, 105]]), q.astype("float32")
    )
    a = cv2.warpPerspective(raw, H, (1280, 720))
    color = np.float32([35, 96, 340] if team > 0 else [350, 147, 18])
    img = np.clip(19 + a[:, :, None] * color, 0, 255).astype("uint8")
    return img, q, team, cls


def glyphs(s):
    for cls in range(1, 7):
        for team in (-1, 1):
            for h in [21, 34, 53, 82]:
                for shear in [0.0, 0.24, -0.24]:
                    yield synthetic(s, cls, team, h, shear)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    models = {k: Detector(k, adaptive=not args.baseline) for k in ("edge", "gpu")}
    results = {}
    for name, gen, scales in [
        ("whole", targets, [0.6, 0.8, 1.0, 1.5, 2.0, 3.0]),
        ("glyph", glyphs, [0.60, 0.70, 0.80, 0.90, 1.0, 1.08]),
    ]:
        for s in scales:
            counts = {k: [0] * 6 for k in models}
            n = 0
            for im, q, t, c in gen(s):
                n += 1
                for k, model in models.items():
                    good = any(
                        x.team == ("red" if t == 1 else "blue")
                        and x.label == LABELS[c]
                        and np.linalg.norm(x.center - q.mean(0))
                        < 0.22 * np.linalg.norm(q[3] - q[0])
                        for x in model(im)
                    )
                    counts[k][c - 1] += int(good)
            print(name, s, n, counts, flush=True)
            results[f"{name}_{s}"] = dict(total=n, **counts)
    Path("results/stress_baseline.json" if args.baseline else "results/stress.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
