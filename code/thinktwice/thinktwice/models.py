import time

from ultralytics import YOLO

from . import config


class Classifier:
    def __init__(self, weights):
        self.model = YOLO(weights)

    def __call__(self, path):
        """Return (class name, confidence, milliseconds)."""
        start = time.perf_counter()
        r = self.model.predict(str(path), imgsz=config.IMGSZ,
                               device=config.DEVICE, verbose=False)[0]
        label = r.names[r.probs.top1]
        conf = float(r.probs.top1conf)
        return label, conf, (time.perf_counter() - start) * 1000
