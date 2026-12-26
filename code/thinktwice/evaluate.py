"""Pick thresholds on val, then report on test."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from thinktwice import config
from thinktwice.models import Classifier

GRID = [t / 100 for t in range(102)]  # 0.00 never passes on, 1.01 always does
METHODS = {
    "nano only": ["n"],
    "small only": ["s"],
    "medium only": ["m"],
    "ThinkTwice": ["n", "s"],
    "ThinkTwice+m": ["n", "s", "m"],
}


def run(models, split):
    """Run every model on every image: confidence, correct, milliseconds."""
    images = sorted((Path(config.DATA) / split).rglob("*.png"))
    for path in images[:config.WARMUP]:
        for model in models.values():
            model(path)
    rows = {name: [] for name in models}
    for path in images:
        for name, model in models.items():
            label, conf, ms = model(path)
            rows[name].append((conf, label == path.parent.name, ms))
    return {name: np.array(r, dtype=float).T for name, r in rows.items()}


def score(data, stages, thresholds):
    """Accuracy, average ms and share of images reaching each stage."""
    total = data[stages[0]].shape[1]
    active = np.ones(total, dtype=bool)
    correct, ms, shares = 0.0, 0.0, []
    for i, name in enumerate(stages):
        conf, ok, times = data[name]
        shares.append(float(active.mean()))
        ms += times.mean() * shares[-1]
        if i < len(stages) - 1:
            stop = active & (conf >= thresholds[i])
        else:
            stop = active
        correct += ok[stop].sum()
        active = active & ~stop
    return float(correct / total), float(ms), shares


def choose_thresholds(data, stages):
    """Fastest setting within ACC_TOLERANCE of the best val accuracy."""
    results = [(ts, *score(data, stages, ts)[:2])
               for ts in product(GRID, repeat=len(stages) - 1)]
    best = max(r[1] for r in results)
    good = [r for r in results if r[1] >= best - config.ACC_TOLERANCE]
    return list(min(good, key=lambda r: r[2])[0])


def main():
    models = {
        "n": Classifier(config.NANO_WEIGHTS),
        "s": Classifier(config.SMALL_WEIGHTS),
        "m": Classifier(config.MEDIUM_WEIGHTS),
    }
    val = run(models, "val")
    chosen = {name: choose_thresholds(val, stages)
              for name, stages in METHODS.items()}
    test = run(models, "test")

    report = {"threshold": chosen["ThinkTwice"][0]}  # used by predict.py
    for name, stages in METHODS.items():
        acc, ms, shares = score(test, stages, chosen[name])
        report[name] = {"accuracy": acc, "avg_ms": ms,
                        "thresholds": chosen[name], "share_per_stage": shares}
        reached = " -> ".join(f"{s} {p:.1%}" for s, p in zip(stages, shares))
        print(f"{name:13s} acc={acc:.2%} time={ms:.2f} ms  "
              f"thresholds={chosen[name]}  [{reached}]")
    Path("results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()