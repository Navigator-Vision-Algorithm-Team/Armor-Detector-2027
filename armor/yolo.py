"""YOLOv8n-Pose with four ordered keypoints. CPU ridge refinement uses no classifier."""

from pathlib import Path

import numpy as np
import torch

from .detector import _detection
from .native import Native


class Yolo:
    def __init__(self, threshold=0.44, graph=True):
        from ultralytics.nn.tasks import PoseModel

        self.native = Native(True)
        self.threshold = threshold
        model = PoseModel("yolov8n-pose.yaml", nc=6, data_kpt_shape=[4, 2], verbose=False)
        model.load_state_dict(
            torch.load(
                Path(__file__).with_name("yolov8n_rm.pt"), map_location="cpu", weights_only=True
            )
        )
        self.model = (
            model.eval().fuse(verbose=False).cuda().half().to(memory_format=torch.channels_last)
        )
        self.buf = torch.zeros((736, 1280, 3), device="cuda", dtype=torch.uint8)
        self.graph = None
        self.capture = graph

    def _step(self):
        x = self.buf.permute(2, 0, 1)[None].half() / 255
        a = self.model(x)[0][0].T
        conf, idx = a[:, 4:10].max(1)
        scores, k = conf.topk(64)
        return torch.cat([a[k, 10:18], scores[:, None], idx[k, None]], 1).float()

    @torch.inference_mode()
    def __call__(self, frame):
        if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected 1280x720 BGR uint8")
        if self.capture and self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._step()
        self.buf[:720].copy_(torch.from_numpy(np.ascontiguousarray(frame)), non_blocking=True)
        if self.graph:
            self.graph.replay()
            rows = self.out.cpu().numpy()
        else:
            rows = self._step().cpu().numpy()
        result = []
        for a in rows:
            if a[8] < self.threshold:
                break
            q = a[:8].reshape(4, 2) - 0.5
            u, v = q.mean(0)
            h = np.linalg.norm(q[3] - q[0])
            if h < 10 or not (0 < u < 1280 and 0 < v < 720):
                continue
            if any(np.linalg.norm(r.center - [u, v]) < 0.52 * h for r in result):
                continue
            x, y = np.maximum(0, np.floor(q.min(0)).astype(int))
            r, b = np.ceil(q.max(0)).astype(int) + 1
            crop = frame[y:b, x:r]
            if not crop.size:
                continue
            t = 1 if crop[:, :, 2].mean() > crop[:, :, 0].mean() else -1
            seeds = np.float32([[*q.ravel(), t]])
            fit = self.native.run(frame, seeds=seeds)
            if not len(fit) or fit[0, 9] < 0.43:
                continue
            a0 = fit[0]
            corners = 0.8 * a0[:8].reshape(4, 2) + 0.2 * q
            result.append(_detection(corners, t, int(a[9]) + 1, a[8], a0[12:16], "yolo"))
        return result
