"""Classification: UCI HAR (smartphone sensors, 9 channels x 128 steps, 6 activities).

challenge.json:
    "metric": {"key": "accuracy", "name": "Accuracy", "higher_is_better": true, "decimals": 4,
               "extra": ["macro_f1"]}

LABEL_FRACTION < 1 releases the labels of a stratified subset only (few-labels challenge);
the other training series are released without labels (usable for self-supervision).
NB: the official UCI HAR test labels are public. The test series are shuffled and the code
of the top teams is checked, but do mention it in the rules.
"""
import urllib.request
from pathlib import Path

import numpy as np

from tools.prepare_lib import main

ROOT = Path(__file__).resolve().parent
SEED = 0
URL = "https://github.com/rtavenar/ml-datasets/releases/download/UCIHAR/UCIHAR.npz"
LABEL_FRACTION = 0.1


def build():
    path = ROOT / "private" / "raw" / "UCIHAR.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    d = np.load(path)
    y_min = d["y_train"].min()
    X_tr, y_tr = d["X_train"].astype(np.float32), (d["y_train"].ravel() - y_min).astype(np.int64)
    X_te, y_te = d["X_test"].astype(np.float32), (d["y_test"].ravel() - y_min).astype(np.int64)
    rng = np.random.default_rng(SEED)
    labelled = np.zeros(len(y_tr), dtype=bool)
    for c in np.unique(y_tr):
        idx = np.flatnonzero(y_tr == c)
        labelled[rng.choice(idx, max(2, int(round(LABEL_FRACTION * len(idx)))), replace=False)] = True
    perm = rng.permutation(len(X_te))
    train = {"x": (X_tr[labelled], "labelled training series, (n, time, channel)"),
             "y": (y_tr[labelled], "activity labels in {0, ..., 5}")}
    if LABEL_FRACTION < 1:
        train["x_unlabelled"] = (X_tr[~labelled], "unlabelled training series")
    return {
        "train": train,
        "test": {"x": (X_te[perm], "test series, shuffled")},
        "targets": y_te[perm],
        "target_description": "activity label of each test series",
        "submission_dtype": "int64",
    }


if __name__ == "__main__":
    main(build)
