import math

from .monitor import free_memory_mb


class ThinkTwice:
    def __init__(self, nano, small, threshold, small_ms=0.0,
                 small_mem_mb=0.0, free_mem=free_memory_mb):
        self.nano, self.small = nano, small
        self.threshold = threshold
        self.small_ms = small_ms
        self.small_mem_mb = small_mem_mb
        self.free_mem = free_mem

    def predict(self, image, budget_ms=math.inf):
        label, conf, used = self.nano(image)
        if conf >= self.threshold:
            return label, "nano", used
        if (budget_ms - used < self.small_ms
                or self.free_mem() < self.small_mem_mb):
            return label, "nano (no resources)", used
        label, _, extra = self.small(image)
        return label, "small", used + extra
