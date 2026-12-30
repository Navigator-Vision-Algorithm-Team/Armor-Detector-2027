"""Build box crops, using only training clips, with a frozen full-frame teacher."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from armor.gpu import FullFrame
from armor.native import Native
from tools.data import ROOT, TEST, info
from tools.prepare import synth


def boxes(native, im):
    lib = native.lib
    out = np.empty((128, 5), np.float32)
    lib.armor_boxes.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
    n = lib.armor_boxes(
        im.ctypes.data, im.shape[1], im.shape[0], im.strides[0], out.ctypes.data, len(out)
    )
    return out[:n]


def crop(im, b):
    u, v, w, h, t = b
    w = max(w, h * 0.56)
    pts = np.float32(
        [[w * 1.5 / 40, 0, u - w * 1.5 * 19.5 / 40], [0, h * 1.5 / 40, v - h * 1.5 * 19.5 / 40]]
    )
    a = cv2.warpAffine(im, pts, (40, 40), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    return a[:, :, [1 + int(t), 1 - int(t)]], np.float32([w, h])


def main():
    teacher = FullFrame()
    files = sorted(f for f in ROOT.glob("*.png") if int(f.stem[:2]) not in TEST)
    native = Native(True)
    groups = info()
    data = []
    counts = []
    rng = np.random.default_rng(207)
    with ThreadPoolExecutor(5) as pool:
        for f, im in zip(files, pool.map(lambda f: cv2.imread(str(f)), files)):
            t, k = groups[int(f.stem[:2])]
            pred = teacher(im)
            bxs = boxes(native, im)
            counts.append(len(bxs))
            for b in bxs:
                a, wh = crop(im, b)
                d = pred[:, :8].reshape(-1, 4, 2) - b[:2]
                idx = np.linalg.norm(d.mean(1) / wh, axis=1).argmin()
                row = pred[idx]
                quad = d[idx] / wh
                center_err = np.linalg.norm(quad.mean(0))
                if (
                    center_err < 0.19
                    and row[9] > 0.46
                    and np.sign(row[8]) == t == b[4]
                    and abs(quad).max() < 0.78
                    and row[10:].argmax() + 1 == k
                ):
                    data.append((a, quad, k))
                elif (
                    b[4] != t or (b[1] < 310 or b[0] < 150 or b[0] > 1100) and center_err > 0.48
                ) and rng.random() < 0.32:
                    data.append((a, quad * 0, 0))
    print(
        "Boxes per frame",
        np.percentile(counts, [10, 50, 95]),
        "real labels",
        np.bincount([i[2] for i in data]),
        flush=True,
    )
    data.extend([e for e in data if e[2]] * 3)
    for i in range(8200):
        k = i % 6 + 1
        t = rng.choice([-1, 1])
        im, q = synth(rng, k, t)
        bxs = boxes(native, im)
        for b in bxs:
            if b[4] != t or np.linalg.norm(b[:2] - q.mean(0)) > 6:
                continue
            a, wh = crop(im, b)
            quad = (q - b[:2]) / wh
            if abs(quad).max() < 0.76:
                data.append((a, quad, k))
    x, q, c = map(np.array, zip(*data))
    print(x.shape, np.bincount(c))
    np.savez(".work/crops.npz", x=x, q=q, c=c)


if __name__ == "__main__":
    main()
