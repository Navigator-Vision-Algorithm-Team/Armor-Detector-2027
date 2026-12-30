import cv2
import numpy as np

from armor.glyphs import grid


def render(cls, rng):
    """Continuous LED optical response with variable bloom and dead dots."""
    g = grid(cls).astype("float32")
    g *= rng.uniform(0.7, 1.2, g.shape)
    g[1:-1, 1:-1] *= rng.uniform(0.72, 1.25)
    g *= rng.random(g.shape) > rng.uniform(0, 0.045)
    canvas = np.zeros((81, 89), np.float32)
    canvas[10:71:4, 10:79:4] = g
    sharp = cv2.GaussianBlur(canvas, (11, 11), rng.uniform(1.25, 2.45))
    glow = cv2.GaussianBlur(sharp, (21, 21), 4.6)
    a = sharp + rng.uniform(0.2, 1.4) * glow
    return np.minimum(a * rng.uniform(1, 1.85) / a.max(), 1)


def clean(d, x, m):
    """Clip class is a weak label. Confirm visual agreement before using it."""
    scores = []
    for k in range(1, 5):
        ref = cv2.resize(grid(k).astype("float32"), (18, 18))
        ref = cv2.GaussianBlur(ref, (5, 5), 0.75)[2:-2, 2:-2]
        ref -= ref.mean()
        y = x[:, 3:-3, 3:-3]
        y = y - y.mean((1, 2), keepdims=True)
        scores.append((y * ref).mean((1, 2)) / (ref.std() * y.std((1, 2)) + 0.0001))
    corr = np.stack(scores, 1)[np.arange(len(x)), m[:, 3] - 1]
    border = (
        x[:, 1, 4:-4].mean(1)
        + x[:, -2, 4:-4].mean(1)
        + x[:, 4:-4, 1].mean(1)
        + x[:, 4:-4, -2].mean(1)
    ) / 4
    margin = border - x[:, 3:-3, 3:-3].mean((1, 2))
    pos = (
        (corr > 0.32)
        & (margin > 0.042)
        & (d[:, 8] == m[:, 2])
        & (d[:, 9] > 0.48)
        & (d[:, 11] >= 12)
    )
    neg = (
        (margin < -0.02)
        | (d[:, 8] != m[:, 2])
        | (x.std((1, 2)) < 0.085)
        | ((corr < 0.1) & (margin < 0.07))
    )
    return pos, neg, corr, margin
