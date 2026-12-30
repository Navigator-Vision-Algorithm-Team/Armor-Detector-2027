import ctypes as ct
import sys
from pathlib import Path

import numpy as np

LABELS = ("background", "1", "3", "4", "7", "base", "outpost")


class Native:
    def __init__(self, bootstrap=False):
        name = ("seed" if bootstrap else "core") + (".dll" if sys.platform == "win32" else ".so")
        lib = Path(__file__).with_name(name)
        if not lib.exists():
            raise FileNotFoundError(
                f"{name} missing. Run python build.py" + (" --bootstrap" if bootstrap else "")
            )
        self.lib = ct.CDLL(str(lib))
        proto = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
        self.lib.armor_propose.argtypes = proto + [ct.c_void_p, ct.c_int]
        self.lib.armor_detect.argtypes = proto + [ct.c_float]

    def run(self, im, seeds=None, features=False, threshold=None):
        if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3:
            raise ValueError("Expected uint8 HWC BGR")
        if threshold is not None and (features or seeds is not None):
            raise ValueError("threshold cannot be combined with seeds or features")
        im = np.ascontiguousarray(im)
        out = np.empty((128, 23), np.float32)
        nseed = 0
        if seeds is not None:
            nseed = min(len(seeds), len(out))
            if not nseed:
                return (out[:0], np.empty((0, 20, 20), np.float32)) if features else out[:0]
            out[:nseed, :9] = seeds[:nseed, :9]
        args = (im.ctypes.data, im.shape[1], im.shape[0], im.strides[0], out.ctypes.data, len(out))
        if threshold is not None:
            n = self.lib.armor_detect(*args, threshold)
        else:
            x = np.empty((len(out), 20, 20), np.float32) if features else None
            n = self.lib.armor_propose(*args, x.ctypes.data if features else None, nseed)
        if n < 0:
            raise ValueError("Invalid image size or stride")
        if features:
            return out[:n].copy(), x[:n].copy()
        return out[:n]
