"""Generate candidate crops and weak supervision, never used by runtime."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from armor.native import LABELS, Native

ROOT = Path(".work/frames")
# Entire clips, all four robot digits and both teams at each distance.
TEST = {0, 2, 6, 8, 11, 13, 14, 16, 20, 22, 24, 27, 29, 31, 33, 37}


def info():
    manifest = ROOT / "videos.json"
    if not manifest.exists():
        manifest = Path("tests/videos.json")
    paths = json.loads(manifest.read_text(encoding="utf8"))
    return {
        int(i): (1 if "红方" in p else -1, LABELS.index(p.replace(chr(92), "/").split("/")[-2][0]))
        for i, (p, n, s) in paths.items()
    }


def generate():
    native = Native(True)
    files = sorted(ROOT.glob("*.png"))

    def get(f):
        im = cv2.imread(str(f))
        det, patches = native.run(im, features=True)
        return det, patches

    groups = info()
    dets = []
    xs = []
    meta = []
    with ThreadPoolExecutor(6) as pool:
        for f, (d, x) in zip(files, pool.map(get, files)):
            video, frame = map(int, f.stem.split("_"))
            dets.extend(d)
            xs.extend(x)
            meta.extend([[video, frame, *groups[video]]] * len(d))
    d, x, m = map(np.array, (dets, xs, meta))
    np.savez(".work/proposals.npz", d=d, x=x, m=m)
    for i in groups:
        k = m[:, 0] == i
        n = len(list(ROOT.glob(f"{i:02}_*.png")))
        a = (
            k
            & (d[:, 8] == m[:, 2])
            & (d[:, 9] > 0.69)
            & (d[:, 11] > [12, 32, 22][int(i >= 10) + int(i >= 18)])
            & (d[:, 10] / d[:, 11] > 0.45)
        )
        print(
            i, n, k.sum(), a.sum(), len(set(m[a, 1])), np.round(np.median(d[a, 11]), 1), flush=True
        )


if __name__ == "__main__":
    generate()
