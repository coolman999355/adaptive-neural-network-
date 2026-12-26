"""Run n, s and m once on the validation images, then try many thresholds."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

DATA = Path("data/cifar100_split/val").resolve()
T = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
SKIP = [0.2, 0.3, 0.4, 0.5]          # below this, nano jumps straight to medium
COST = {"n": 1, "s": 3, "m": 10}     # rough guess: replace with Pi 4 latencies


def predict(size, paths):
    model = YOLO(f"runs/classify/cifar100_{size}/weights/best.pt")
    conf, correct = [], []
    for i in range(0, len(paths), 64):
        batch = paths[i:i + 64]
        results = model.predict([str(p) for p in batch], imgsz=224,
                                device=0, verbose=False)
        for path, r in zip(batch, results):
            conf.append(float(r.probs.top1conf))
            correct.append(r.names[r.probs.top1] == path.parent.name)
    return np.array(conf), np.array(correct)


def score(method, t1, t2, skip, run_s, run_m, ok):
    final = np.where(run_m, ok["m"], np.where(run_s, ok["s"], ok["n"]))
    cost = COST["n"] + COST["s"] * run_s.mean() + COST["m"] * run_m.mean()
    return dict(method=method, T1=t1, T2=t2, skip=skip, accuracy=final.mean(),
                ran_small=run_s.mean(), ran_medium=run_m.mean(), cost=cost)


def main():
    paths = sorted(DATA.rglob("*.png"))
    conf, ok = {}, {}
    for size in "nsm":
        conf[size], ok[size] = predict(size, paths)

    none = np.zeros(len(paths), dtype=bool)
    rows = [score("only n", None, None, None, none, none, ok),
            score("only s", None, None, None, ~none, none, ok),
            score("only m", None, None, None, none, ~none, ok)]
    rows[1]["cost"], rows[2]["cost"] = COST["s"], COST["m"]  # no nano first

    for t1 in T:
        unsure = conf["n"] < t1
        rows.append(score("n>s", t1, None, None, unsure, none, ok))
        rows.append(score("n>m", t1, None, None, none, unsure, ok))
        for t2 in T:
            run_m = unsure & (conf["s"] < t2)
            rows.append(score("n>s>m", t1, t2, None, unsure, run_m, ok))
            for skip in SKIP:
                if skip >= t1:
                    continue
                jump = conf["n"] < skip
                run_s = unsure & ~jump
                run_m = jump | (run_s & (conf["s"] < t2))
                rows.append(score("with skip", t1, t2, skip, run_s, run_m, ok))

    table = pd.DataFrame(rows)
    table.to_csv("selector_results.csv", index=False)

    print("\nFixed models")
    print(table.head(3)[["method", "accuracy", "cost"]].to_string(index=False))
    target = table.accuracy[2] - 0.002  # within 0.2 points of medium
    good = table[(table.accuracy >= target) & table.T1.notna()]
    print("\nCheapest adaptive setting near medium's accuracy")
    print(good.sort_values("cost").groupby("method").head(1).to_string(index=False))
    any_right = (ok["n"] | ok["s"] | ok["m"]).mean()
    print(f"\nAt least one model correct: {any_right:.4f} (upper limit)")


if __name__ == "__main__":
    main()
