"""No learned weights. Chroma components, robust line intersection, normalized correlation."""

import numpy as np

from .adaptive import bank, candidates
from .detector import _detection
from .native import Native


class Classical:
    def __init__(self, threshold=0.48, adaptive=False):
        self.native = Native(True)
        self.threshold = threshold
        self.adaptive = adaptive
        self.refs = bank().reshape(6, -1, 196)
        if not adaptive:
            self.refs = self.refs[:, 8:14]

    def __call__(self, im):
        a, x = self.native.run(im, features=True)
        result = self.classify(a, x)
        if not result or self.adaptive:
            seeds = candidates(im)
            if seeds:
                a, x = self.native.run(im, seeds=np.float32(seeds), features=True)
                for obj in self.classify(a, x):
                    if all(
                        np.linalg.norm(obj.center - r.center)
                        > np.linalg.norm(r.corners[0] - r.corners[3]) * 0.45
                        for r in result
                    ):
                        result.append(obj)
        return result

    def classify(self, rows, x):
        if len(rows) == 0:
            return []
        p = x[:, 3:17, 3:17].reshape(-1, 196)
        y = p - p.mean(1, keepdims=True)
        norm = np.linalg.norm(y, axis=1, keepdims=True)
        score = np.einsum("ij,klj->ikl", y / (norm + 0.0001), self.refs).max(-1)
        border = (
            x[:, 1, 4:-4].mean(1)
            + x[:, -2, 4:-4].mean(1)
            + x[:, 4:-4, 1].mean(1)
            + x[:, 4:-4, -2].mean(1)
        ) / 4
        result = []
        for a, v, n, d in zip(rows, score, norm[:, 0], border - p.mean(1)):
            second, best = v.argsort()[-2:]
            if a[9] < 0.46 or a[10] < 0.39 * a[11] or n < 0.94 or d < 0.01:
                continue
            if v[best] < self.threshold or v[best] - v[second] < 0.062:
                continue
            result.append(
                _detection(a[:8].reshape(4, 2), a[8], best + 1, v[best], a[12:16], "classical")
            )
        return result
