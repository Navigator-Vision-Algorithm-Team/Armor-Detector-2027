"""Public single-image API for the edge and full-frame versions."""

from dataclasses import dataclass

import numpy as np

from .native import LABELS, Native


@dataclass(slots=True)
class Detection:
    team: str
    label: str
    corners: np.ndarray
    confidence: float
    edge_support: tuple
    source: str

    @property
    def center(self):
        return self.corners.mean(axis=0)

    def to_dict(self):
        return {
            "team": self.team,
            "label": self.label,
            "corners": self.corners.astype(float).round(3).tolist(),
            "confidence": round(self.confidence, 5),
            "edge_support": self.edge_support,
            "source": self.source,
        }


def _detection(q, team, idx, score, support, source):
    return Detection(
        "red" if team > 0 else "blue",
        LABELS[idx],
        q.copy(),
        float(score),
        tuple(round(float(v), 3) for v in support),
        source,
    )


class Detector:
    """One instance per stream. No frame history or clip metadata is used."""

    def __init__(self, mode="edge", threshold=0.88, graph=True, adaptive=False):
        if mode not in ("edge", "gpu"):
            raise ValueError(mode)
        if not 0.5 <= threshold <= 1:
            raise ValueError("threshold must be between .5 and 1")
        self.native = Native()
        self.net = None
        self.threshold = threshold
        self.adaptive = adaptive
        if mode == "gpu":
            from .gpu import FullFrame

            self.net = FullFrame(graph)

    def __call__(self, frame):
        found = self._detect(frame)
        if self.adaptive:
            from .adaptive import adjust

            return adjust(frame, found, self.native, self.threshold)
        return found

    def _detect(self, frame):
        if self.net is None:
            rows = self.native.run(frame, threshold=self.threshold)
            return [
                _detection(
                    a[:8].reshape(4, 2), a[8], a[17:].argmax() + 1, a[17:].max(), a[12:16], "edge"
                )
                for a in rows
            ]
        # Overlap the independent component network with the full-frame forward pass.
        pending = self.net.launch(frame)
        rows = self.native.run(frame, threshold=0.55)
        dense = pending.cpu().numpy()
        dense = dense[(dense[:, 9] > 0.37) & (np.abs(dense[:, 8]) > 2)]
        result = []
        used = set()
        for a in rows:
            q = a[:8].reshape(4, 2)
            label = a[17:].argmax() + 1
            score = a[16 + label]
            source = "edge"
            for j, b in enumerate(dense):
                r = b[:8].reshape(4, 2)
                if b[8] * a[8] <= 0 or np.linalg.norm(q.mean(0) - r.mean(0)) > 0.33 * a[11]:
                    continue
                used.add(j)
                if b[10:].argmax() + 1 == label:
                    source = "fusion"
                    # Preserve strong ridge localization. Lean on the network at occluded sides.
                    conf = a[12:16]
                    weight = np.clip(
                        0.10 + 0.50 * (1 - np.minimum(conf, np.roll(conf, 1))), 0.10, 0.60
                    )
                    if np.max(np.abs(r - q)) < 0.22 * a[11]:
                        q = q + (r - q) * weight[:, None]
                    if b[9] > 0.50:
                        score = 1.0 - (1.0 - score) * (1.0 - b[9 + label])
                elif a[10] < a[11] * 0.66 and b[10:].max() > 0.88 and score < 0.985:
                    score = 0.0
                break
            if score >= self.threshold:
                result.append(_detection(q, a[8], label, score, a[12:16], source))
        for j, b in enumerate(dense):
            if j in used:
                continue
            label = b[10:].argmax() + 1
            r = b[:8].reshape(4, 2)
            if b[9 + label] < max(0.91, self.threshold) or b[9] < 0.42:
                continue
            if any(
                np.linalg.norm(z.center - r.mean(0)) < 0.37 * np.linalg.norm(r[3] - r[0])
                for z in result
            ):
                continue
            refined = self.native.run(frame, seeds=b[None, :9])
            if not len(refined):
                continue
            a = refined[0]
            if a[9] < 0.48 or a[16] > 0.93 or a[11] < 11:
                continue
            if a[10] < 0.52 * a[11] and label in (1, 4) and a[16 + label] < 0.98:
                continue
            if a[11] < 22 and (a[16 + label] < 0.68 or b[9 + label] < 0.96):
                continue
            if a[16 + label] < 0.05 and a[17:].max() > 0.93:
                continue
            q = 0.68 * a[:8].reshape(4, 2) + 0.32 * r
            result.append(_detection(q, b[8], label, b[9 + label], a[12:16], "full"))
        return result
