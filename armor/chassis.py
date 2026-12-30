"""Offline four-panel reconstruction for a single RMU robot, in camera coordinates."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

STEP = np.pi / 2
SLOTS = np.arange(4) * STEP
SIGNS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
ORIGIN = np.array([640.0, 360.0])


@dataclass(frozen=True)
class Geometry:
    focal_px: float
    tilt: float
    width: float = 0.102
    height: float = 0.090
    pitch: float = math.radians(15.0)
    radius: float = 0.22

    def local(self, angles, radius, height=0.0):
        """3D points relative to chassis, +x right, +y down, +z away."""
        sn, cs = np.sin(angles), np.cos(angles)
        n = np.stack((sn, np.zeros_like(sn), -cs), -1)
        right = np.stack((cs, np.zeros_like(cs), sn), -1)
        down = n * np.sin(self.pitch) + np.array([0.0, np.cos(self.pitch), 0.0])
        q = (
            n[..., None, :] * radius
            + right[..., None, :] * SIGNS[:, 0, None] * (self.width / 2)
            + down[..., None, :] * SIGNS[:, 1, None] * (self.height / 2)
        )
        q[..., 1] += np.asarray(height)[..., None]
        c, s = np.cos(self.tilt), np.sin(self.tilt)
        return q @ np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])

    def project(self, state, slots=SLOTS):
        x, y, log_scale, angle, r, height = state
        q = self.local(angle + slots, r, np.cos(2 * slots) * height / 2)
        scale = np.exp(log_scale)
        return ORIGIN + (q[..., :2] * scale + [x - 640, y - 360]) / (
            1 + q[..., 2:] * scale / self.focal_px
        )


class Chassis:
    """Fourfold-symmetric orientation. A is the first anchor, not a physical front ID."""

    def __init__(self, geometry):
        self.g = geometry
        self.reset()

    def reset(self):
        self.state = None
        self.speed = np.zeros(6)
        self.age = 0
        self.missing = 0.0
        self.key = None
        self.error = None

    def project(self, horizon=0.0):
        if self.state is None:
            return None
        return self.g.project(self.state + horizon * self.speed)

    def _associate(self, observed, offsets, prior):
        # Search visible normals. For two panels the signed neighbor is fixed by image order.
        angles = np.deg2rad(np.arange(-73, 74, 2.0))
        if len(observed) == 2:
            angles = angles[np.abs(angles + offsets[1]) < np.deg2rad(76)]
        xyz = self.g.local(angles[:, None] + offsets, self.g.radius if prior is None else prior[4])
        # Linear least squares initialization for perspective scale and projected vehicle center.
        a = xyz[..., :2] - xyz[..., 2:] * (observed - ORIGIN) / self.g.focal_px
        centered = a - a.mean((1, 2), keepdims=True)
        rel = observed - observed.mean((0, 1))
        scale = (centered * rel).sum((1, 2, 3)) / np.square(centered).sum((1, 2, 3))
        scale = np.clip(scale, 42, 2600)
        center = observed.mean((0, 1)) - a.mean((1, 2)) * scale[:, None]
        score = np.mean(np.square(centered * scale[:, None, None, None] - rel), (1, 2, 3))
        if prior is not None:
            diff = (angles - prior[3] + STEP / 2) % STEP - STEP / 2
            score += 0.04 * np.square(center - prior[:2]).sum(1) + (diff * 6) ** 2
        i = score.argmin()
        anchor = 0 if prior is None else round((angles[i] - prior[3]) / STEP)
        ids = (anchor + np.rint(offsets / STEP).astype(int)) % 4
        start = np.array(
            [
                *center[i],
                np.log(scale[i]),
                angles[i] - anchor * STEP,
                self.g.radius if prior is None else prior[4],
                0.0 if prior is None else prior[5],
            ]
        )
        return start, ids

    def _coast(self, dt):
        self.missing += dt
        if self.missing > 0.15:
            self.reset()
        elif self.state is not None:
            self.state += dt * self.speed
        return {}

    def update(self, objects, dt):
        if not (0 < dt <= 0.2):
            raise ValueError("Need monotonically increasing frame timestamps")
        objects = [o for o in objects if o.label in ("1", "3", "4", "7")]
        if self.key is not None:
            objects = [o for o in objects if (o.team, o.label) == self.key]
        if not objects:
            return self._coast(dt)

        def width(o):
            return np.linalg.norm(o.corners[1] - o.corners[0])

        objects.sort(key=width, reverse=True)
        main = objects[0]
        h = np.linalg.norm(main.corners[3] - main.corners[0])
        if h < 10 or width(main) < 0.31 * h:
            return self._coast(dt)
        use = [main]
        for obj in objects[1:]:
            delta = obj.center - main.center
            if (
                (obj.team, obj.label) == (main.team, main.label)
                and 1.65 * h < abs(delta[0]) < 5.3 * h
                and abs(delta[1]) < 0.95 * h
                and width(obj) > 0.34 * h
            ):
                use.append(obj)
                break
        offsets = np.array([0.0] if len(use) == 1 else [0.0, np.sign(delta[0]) * STEP])
        observed = np.array([o.corners for o in use], float)
        prior = None if self.state is None else self.state + self.speed * dt
        start, ids = self._associate(observed, offsets, prior)
        support = np.array([o.edge_support for o in use])
        corner_weight = np.sqrt(
            np.clip(np.minimum(support, np.roll(support, 1, axis=1)), 0.18, 1.0)
        )[:, :, None]
        if prior is None:
            prior = start.copy()
        # Estimate the extra degree of freedom only with two consistent observations.
        # Otherwise vertical translation and panel height are not separable.
        allow_height = False
        if len(use) == 2:
            e = (self.g.project(start, SLOTS[ids]) - observed).mean(1)
            allow_height = abs(e[0, 1] - e[1, 1]) > 0.20 * h or abs(prior[5]) > 0.006
        h_gain = 65.0 if allow_height else 20000.0

        def residual(p):
            geom = (self.g.project(p, SLOTS[ids]) - observed) * corner_weight
            regularizer = (p - prior) * [0.24, 0.24, 38.0, 8.0, 95.0, h_gain]
            return np.r_[geom.ravel(), regularizer, 30.0 * p[5]]

        estimate = least_squares(residual, start, max_nfev=6, loss="soft_l1", f_scale=2.0).x
        error = np.linalg.norm(self.g.project(estimate, SLOTS[ids]) - observed, axis=-1).mean()
        if error > max(3.4, h * 0.105) and len(use) == 2:
            return self.update([main], dt)
        if not (
            0.13 < estimate[4] < 0.36
            and abs(estimate[5]) < 0.095
            and np.log(42) < estimate[2] < np.log(2600)
            and error < max(3.4, h * 0.105)
        ):
            return self._coast(dt)
        if self.state is None:
            self.state = estimate
            self.key = (main.team, main.label)
        else:
            innovation = estimate - prior
            self.state = prior + innovation * np.array([0.69, 0.69, 0.33, 0.59, 0.24, 0.34])
            self.speed += innovation * np.array([0.114, 0.087, 0.037, 0.092, 0.0, 0.0]) / dt
            self.speed = np.clip(
                self.speed, [-1500, -850, -1.5, -18.0, 0.0, 0.0], [1500, 850, 1.5, 18.0, 0.0, 0.0]
            )
        self.age += 1
        self.missing = 0.0
        self.error = float(error)
        return dict(zip(map(int, ids), use))
