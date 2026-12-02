"""Probabilistic forecasting: ETTh1 + ETTh2, every channel as a univariate series, 96 h -> 48 h, 9 quantiles.

challenge.json:
    "metric": {"key": "crps", "name": "CRPS", "higher_is_better": false, "decimals": 4,
               "extra": ["coverage_80"]},
    "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Submission shape: (n_test, 48, 9), set automatically.
"""
import urllib.request
from pathlib import Path

import numpy as np

from tools.prepare_lib import main

ROOT = Path(__file__).resolve().parent
SEED = 0
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
BORDERS = (12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24)


def load(name):
    path = ROOT / "private" / "raw" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL.format(name), path)
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8), dtype=np.float32)


def build():
    window, horizon = 96, 48
    train, xs, ys = [], [], []
    for name in ["ETTh1", "ETTh2"]:
        v = load(name)
        v = (v - v[: BORDERS[0]].mean(0)) / v[: BORDERS[0]].std(0)  # train statistics only
        train.append(v[: BORDERS[1]])
        # Disjoint test blocks: with overlapping blocks, the target of one block would
        # appear in the input of another one.
        for c in range(v.shape[1]):
            for s in range(BORDERS[1], BORDERS[2] - window - horizon + 1, window + horizon):
                xs.append(v[s : s + window, c])
                ys.append(v[s + window : s + window + horizon, c])
    x, y = np.stack(xs), np.stack(ys)
    perm = np.random.default_rng(SEED).permutation(len(x))
    return {
        "train": {"series": (np.stack(train), "standardized ETTh1 and ETTh2, first 16 months, (dataset, time, channel)")},
        "test": {"x": (x[perm], f"input windows of {window} hours (one channel each), shuffled")},
        "targets": y[perm],
        "target_description": f"the next {horizon} hours of each test window",
    }


if __name__ == "__main__":
    main(build)
