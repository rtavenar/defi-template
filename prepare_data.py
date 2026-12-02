"""Build the challenge data (run ONCE, by the instructor).

Only `build()` is challenge-specific: edit it (or replace this file by one of examples/).
It returns the training arrays, the test INPUTS and the hidden test TARGETS (see the
docstring of build() for the expected format). tools/prepare_lib.py then writes:

    release/train.npz, release/test.npz, release/SHA256SUMS.txt   -> publish (GitHub release)
    private/test_targets.npz     -> DO NOT publish (plain ground truth, for final_ranking.py)
    private/GT_KEY.txt           -> DO NOT publish (set it as the GT_KEY secret of the repo)
    scoring/test_targets.enc     -> encrypted ground truth, committed (used by the bot)
    challenge.json               -> updated with the array descriptions and submission shape

Usage:
    pip install numpy cryptography
    python prepare_data.py
    python tools/render.py

Anti-leakage checklist (see TEMPLATE.md): test targets must not appear in any released
array, in particular not in the INPUTS of another test window (no overlapping test
windows!), and the test order must not reveal the original time order.
"""

import urllib.request
from pathlib import Path

import numpy as np

from tools.prepare_lib import main

ROOT = Path(__file__).resolve().parent
SEED = 0


ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
ETT_BORDERS = (12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24)  # end of train / valid / test (hours)


def load_ett(name, cache=ROOT / "private" / "raw"):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.csv"
    if not path.exists():
        urllib.request.urlretrieve(ETT_URL.format(name), path)
    values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8), dtype=np.float32)
    return values  # (T, 7): HUFL, HULL, MUFL, MULL, LUFL, LULL, OT


def non_overlapping_windows(series, start, end, window, horizon):
    """Disjoint (input, target) blocks inside series[start:end]: no target value of one
    block can appear in the input of another one."""
    xs, ys = [], []
    for s in range(start, end - window - horizon + 1, window + horizon):
        xs.append(series[s : s + window])
        ys.append(series[s + window : s + window + horizon])
    return np.stack(xs), np.stack(ys)


def build():
    """Example: univariate 24h-ahead forecasting on ETTh1 + ETTh2 (all 7 channels).

    Must return a dict with:
      "train":   {key: (array, description)}   released training arrays (inputs AND targets)
      "test":    {key: (array, description)}   released test INPUTS
      "targets": array                         hidden test targets, first axis = test samples
      optional "target_description" (str) and "submission_dtype" ("float32", "int64", ...)

    Train: the full first 16 months of both datasets (standardized), to be windowed freely.
    Test: disjoint windows from the last 4 months, every channel as a univariate series,
    shuffled.
    """
    window, horizon = 96, 24
    train_series, test_x, test_y = [], [], []
    for name in ["ETTh1", "ETTh2"]:
        values = load_ett(name)
        mean, std = values[: ETT_BORDERS[0]].mean(0), values[: ETT_BORDERS[0]].std(0)
        values = (values - mean) / std  # train statistics only
        train_series.append(values[: ETT_BORDERS[1]])
        for c in range(values.shape[1]):
            x, y = non_overlapping_windows(values[:, c], ETT_BORDERS[1], ETT_BORDERS[2], window, horizon)
            test_x.append(x)
            test_y.append(y)
    test_x, test_y = np.concatenate(test_x), np.concatenate(test_y)
    perm = np.random.default_rng(SEED).permutation(len(test_x))  # hide the time order
    return {
        "train": {
            "series": (np.stack(train_series).astype(np.float32),
                       "standardized ETTh1 and ETTh2 series (first 16 months), (dataset, time, channel); "
                       "channels: HUFL, HULL, MUFL, MULL, LUFL, LULL, OT"),
        },
        "test": {
            "x": (test_x[perm].astype(np.float32), f"input windows of {window} hours (one channel each), shuffled"),
        },
        "targets": test_y[perm].astype(np.float32),
        "target_description": f"the next {horizon} hours of each test window",
        "submission_dtype": "float32",
    }


if __name__ == "__main__":
    main(build)
