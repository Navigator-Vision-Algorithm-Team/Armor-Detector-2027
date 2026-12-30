"""Full-frame FP16 network. Captures preprocessing, inference and peak extraction."""

from pathlib import Path

import numpy as np
import torch

from .network import PlateNet, decode


class FullFrame:
    def __init__(self, graph=True):
        if not torch.cuda.is_available():
            raise RuntimeError("GPU mode needs CUDA-enabled PyTorch and an NVIDIA GPU")
        model = PlateNet()
        model.load_state_dict(
            torch.load(Path(__file__).with_name("plate.pt"), weights_only=True, map_location="cpu")
        )
        model.eval()
        for block in model.modules():
            if (
                isinstance(block, torch.nn.Sequential)
                and isinstance(block[0], torch.nn.Conv2d)
                and isinstance(block[1], torch.nn.BatchNorm2d)
            ):
                block[0] = torch.nn.utils.fuse_conv_bn_eval(block[0], block[1])
                block[1] = torch.nn.Identity()
        self.net = model.cuda().to(memory_format=torch.channels_last, dtype=torch.float16)
        self.capture = graph
        self.graph = None
        self.buf = None

    def _step(self):
        x = self.buf.permute(2, 0, 1).unsqueeze(0).half() * (1 / 255.0)
        return decode(self.net(x))[0]

    @torch.inference_mode()
    def launch(self, bgr):
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[-1] != 3:
            raise ValueError("Expected BGR uint8")
        h, w = bgr.shape[:2]
        if h % 8 or w % 8 or min(h, w) < 32:
            raise ValueError("Height and width must be multiples of 8 and >=32.")
        if self.buf is None or tuple(self.buf.shape) != bgr.shape:
            self.buf = torch.zeros(bgr.shape, device="cuda", dtype=torch.uint8)
            if self.capture:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self._step()
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.out = self._step()
        self.buf.copy_(torch.from_numpy(np.ascontiguousarray(bgr)), non_blocking=True)
        if self.graph:
            self.graph.replay()
            return self.out
        return self._step()

    def __call__(self, bgr):
        return self.launch(bgr).cpu().numpy()
