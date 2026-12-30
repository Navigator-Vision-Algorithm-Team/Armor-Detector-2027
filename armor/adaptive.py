"""Optional scale search inside the LED ring, independent of its pixel dimensions."""

from functools import lru_cache

import cv2
import numpy as np

from .detector import _detection
from .glyphs import grid


@lru_cache(None)
def bank():
    refs = []
    yy, xx = np.mgrid[3:17, 3:17].astype("float32")
    for cls in range(1, 7):
        y, x = np.nonzero(grid(cls)[1:-1, 1:-1])
        for scale in np.arange(0.54, 1.11, 0.04):
            a = 9.5 + (x - 7.5) * scale
            b = 9.5 + (y - 6.5) * scale * 17 / 15
            r = (xx[:, :, None] - a) ** 2 + (yy[:, :, None] - b) ** 2
            ref = np.exp(-r / (2 * 0.72**2)).sum(-1)
            ref -= ref.mean()
            refs.append(ref.ravel() / np.linalg.norm(ref))
    return np.array(refs, np.float32)


def candidates(frame):
    b, r = cv2.extractChannel(frame, 0), cv2.extractChannel(frame, 2)
    mask = cv2.compare(cv2.absdiff(b, r), 43, cv2.CMP_GT)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seeds = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (10 <= h <= 490 and 0.38 * h <= w <= 1.65 * h):
            continue
        if cv2.contourArea(contour) < 0.40 * w * h:
            continue
        hull = cv2.convexHull(contour)
        approx = cv2.approxPolyDP(hull, 0.055 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            continue
        q = approx.reshape(4, 2).astype("float32")
        q = np.roll(q, -np.argmin(q[:, 0] + q[:, 1]), 0)
        if q[1, 0] - q[0, 0] < 0.24 * w:
            continue
        team = (
            1 if cv2.mean(r[y : y + h, x : x + w])[0] > cv2.mean(b[y : y + h, x : x + w])[0] else -1
        )
        q = q.mean(0) + (q - q.mean(0)) * 0.97
        seeds.append([*q.ravel(), team])
    return seeds


def adjust(frame, found, native, threshold):
    seeds = candidates(frame)
    seeds.extend([*o.corners.ravel(), 1 if o.team == "red" else -1] for o in found)
    if not seeds:
        return found
    rows, patch = native.run(frame, seeds=np.float32(seeds), features=True)
    if not len(rows):
        return found
    x = patch[:, 3:17, 3:17].reshape(-1, 196)
    x = x - x.mean(1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    sim = np.einsum("ik,jk->ij", x / (norm + 0.0001), bank()).reshape(len(rows), 6, -1).max(2)
    result = list(found)
    for k in sim.max(1).argsort()[::-1]:
        a, v, n = rows[k], sim[k], norm[k, 0]
        if a[9] < 0.57 or min(a[12:16]) < 0.22 or n < 1.25:
            continue
        runner, best = v.argsort()[-2:]
        if v[best] < 0.65 or v[best] - v[runner] < 0.075:
            continue
        q = a[:8].reshape(4, 2)
        near = [r for r in result if np.linalg.norm(r.center - q.mean(0)) < 0.38 * a[11]]
        if near and v[best] < 0.78:
            continue
        if any(r.source == "scale" for r in near):
            continue
        score = float((1 + v[best]) / 2)
        if score < threshold:
            continue
        result = [o for o in result if not any(o is r for r in near)]
        result.append(_detection(q, a[8], best + 1, score, a[12:16], "scale"))
    return result
