"""Usage: python predict.py image.png [latency_budget_ms]"""
import json
import math
import sys
from pathlib import Path

from thinktwice import config
from thinktwice.controller import ThinkTwice
from thinktwice.models import Classifier

report = json.loads(Path("results.json").read_text())
nano = Classifier(config.NANO_WEIGHTS)
small = Classifier(config.SMALL_WEIGHTS)
image = sys.argv[1]
for _ in range(config.WARMUP):
    nano(image)
    small(image)

system = ThinkTwice(nano, small, report["threshold"],
                    small_ms=report["small only"]["avg_ms"],
                    small_mem_mb=200)  # estimate: measure on your device
budget = float(sys.argv[2]) if len(sys.argv) > 2 else math.inf
label, route, ms = system.predict(image, budget)
print(f"{label} via {route} in {ms:.1f} ms")
