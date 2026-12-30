"""Construct local crops for center, corner, team and glyph supervision."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from tools.data import ROOT, TEST
from tools.glyphs import clean, render

SIDE = 112
C = SIDE // 2


def synth(rng, cls, team):
    # 18x16 dots with clipping at the far vertical edge, variable blur and bloom.
    img = render(cls, rng)
    w = rng.uniform(0.39, 1.25)
    h = rng.uniform(16, 56)
    q = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    side = rng.choice([-1, 1])
    shear = side * min(1.0, (1.3 - w) * 1.65)
    q = (
        q
        @ np.float32([[w, rng.uniform(-0.06, 0.22) * shear], [rng.uniform(0.10, 0.32) * shear, 1]])
        * h
    )
    q += rng.normal(0, 0.013 * h, (4, 2)).astype("float32") + C
    hom = cv2.getPerspectiveTransform(np.float32([[10, 10], [78, 10], [78, 70], [10, 70]]), q)
    if w < 0.84 and rng.random() < 0.74:
        if side > 0:
            img[:, 76:] *= rng.uniform(0, 0.5)
        else:
            img[:, :13] *= rng.uniform(0, 0.5)
    intensity = cv2.warpPerspective(img, hom, (SIDE, SIDE), flags=cv2.INTER_LINEAR)
    color = np.float32([rng.uniform(0, 0.34), rng.uniform(0.03, 0.7), rng.uniform(0.85, 1.4)])
    if team == -1:
        color = color[::-1]
    bg = cv2.resize(
        rng.uniform(0, rng.uniform(0.1, 0.87), (6, 6, 3)).astype("float32"), (SIDE, SIDE)
    )
    cv2.fillConvexPoly(bg, np.int32((q - C) * 1.24 + C), [rng.uniform(0.01, 0.29)] * 3)
    im = bg + intensity[:, :, None] * color
    im = cv2.GaussianBlur(im, (5, 5), rng.uniform(0.4, 1.25))
    if rng.random() < 0.23:
        im = cv2.blur(im, (int(rng.uniform(2, 6)), 1))
    return np.uint8(np.clip(im * 255, 0, 255)), q


def make():
    rng = np.random.default_rng(304)
    z = np.load(".work/proposals.npz")
    d, x, m = [z[k] for k in "dxm"]
    pos, neg, _corr, _margin = clean(d, x, m)
    train = ~np.isin(m[:, 0], list(TEST))
    ids = np.where(train & (pos | neg))[0]
    files = {}
    for k in ids:
        i, j = m[k, :2]
        files.setdefault(ROOT / f"{i:02}_{j:03}.png", []).append(k)

    def load(item):
        f, indices = item
        r = np.random.default_rng(int(f.stem.replace("_", "")))
        im = cv2.imread(str(f))
        results = []
        for k in indices:
            q = d[k, :8].reshape(4, 2)
            u, v = np.clip(np.round(q.mean(0)).astype(int), C, [1280 - C, 720 - C])
            if not pos[k] and (abs(v - 450) < 130 and 215 < u < 1050):
                continue
            results.append(
                (
                    im[v - C : v + C, u - C : u + C].copy(),
                    q - [u - C, v - C],
                    m[k, 2],
                    m[k, 3] if pos[k] else 0,
                )
            )
        u, v = r.integers([C, C], [1280 - C, 270])
        results.append((im[v - C : v + C, u - C : u + C].copy(), np.zeros((4, 2)), 1, 0))
        return results

    samples = []
    with ThreadPoolExecutor(6) as pool:
        for group in pool.map(load, files.items()):
            samples.extend(group)
    print("real crops", len(samples), flush=True)
    for i in range(4200):
        cls = i % 6 + 1
        team = rng.choice([-1, 1])
        img, q = synth(rng, cls, team)
        samples.append((img, q, team, cls))
    ims, q, t, c = map(np.array, zip(*samples))
    np.savez(".work/dense.npz", ims=ims, q=q.astype("float32"), t=t, c=c)
    print(np.bincount(c))


if __name__ == "__main__":
    make()
