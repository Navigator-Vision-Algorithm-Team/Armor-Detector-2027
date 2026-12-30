"""RMU 2027 armor plate detection."""

from .detector import Detection, Detector
from .native import LABELS

__all__ = ["LABELS", "Detection", "Detector", "make_detector"]


def make_detector(mode, threshold=None, adaptive=False):
    if mode == "classical":
        from .classical import Classical

        return Classical(0.48 if threshold is None else threshold, adaptive)
    if mode == "yolo":
        from .yolo import Yolo

        return Yolo(0.44 if threshold is None else threshold)
    return Detector(mode, 0.88 if threshold is None else threshold, adaptive=adaptive)
