"""Challenge data: download, loading, official metric, submission file.

    from challenge_data import load_train, load_test, score, save_submission

    train = load_train()     # dict of numpy arrays (see the challenge page for their meaning)
    test = load_test()       # dict of numpy arrays: test INPUTS only
    ...
    print(score(pred_valid, y_valid))   # official metric, to use on your own validation split
    save_submission(pred)               # -> submission.zip, to attach to a "Submission" issue

Depends on numpy only.
"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# --- BEGIN GENERATED (tools/render.py, from challenge.json) -----------------------------
REPO = "rtavenar/dl4ts-challenge-00"
RELEASE_TAG = "data-v1"
METRIC = "mse"
HIGHER_IS_BETTER = False
EXTRA_METRICS = ['mae']
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SUBMISSION_SHAPE = (336, 24)
SUBMISSION_DTYPE = 'float32'
# --- END GENERATED ----------------------------------------------------------------------

BASE_URL = f"https://github.com/{REPO}/releases/download/{RELEASE_TAG}/"
FILES = ["train.npz", "test.npz"]
DEFAULT_DIR = Path("data")


# ----------------------------------------------------------------------------- download
def _download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = [-1]

    def hook(n_blocks, block_size, total):
        if total > 0:
            done = min(n_blocks * block_size, total)
            pct = int(100 * done / total)
            if pct // 10 != last[0] // 10:
                last[0] = pct
                sys.stdout.write(f"\r  {dest.name}: {done / 1e6:6.1f} / {total / 1e6:.1f} MB ({pct}%)")
                sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    print()
    tmp.rename(dest)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(data_dir=DEFAULT_DIR, base_url=BASE_URL):
    """Download the challenge files into data_dir (no-op if already there and intact)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    sums = data_dir / "SHA256SUMS.txt"
    if not sums.exists():
        _download(base_url + "SHA256SUMS.txt", sums)
    expected = dict(line.split()[::-1] for line in sums.read_text().splitlines() if line.strip())
    for name in FILES:
        path = data_dir / name
        if path.exists() and _sha256(path) == expected[name]:
            continue
        print(f"Downloading {name}")
        _download(base_url + name, path)
        if _sha256(path) != expected[name]:
            path.unlink()
            raise IOError(f"{name} is corrupted, run download() again")
    return data_dir


def _load(name, data_dir):
    with np.load(Path(download(data_dir)) / name, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def load_train(data_dir=DEFAULT_DIR):
    """Training data: dict of arrays (inputs AND targets)."""
    return _load("train.npz", data_dir)


def load_test(data_dir=DEFAULT_DIR):
    """Test data: dict of arrays (inputs only, targets are kept by the organizers)."""
    return _load("test.npz", data_dir)


# ----------------------------------------------------------------------------- metrics
def _check(pred, target):
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs target {target.shape}")
    return pred, target


def mse(pred, target):
    pred, target = _check(pred, target)
    return float(((pred - target) ** 2).mean())


def mae(pred, target):
    pred, target = _check(pred, target)
    return float(np.abs(pred - target).mean())


def nmse(pred, target):
    """MSE normalized by the energy of the target (= MSE of predicting 0)."""
    pred, target = _check(pred, target)
    return float(((pred - target) ** 2).sum() / max((target ** 2).sum(), 1e-12))


def crps(pred, target, quantiles=None):
    """CRPS approximated by twice the mean pinball loss over the quantile grid.

    pred: (..., n_quantiles), sorted along the last axis as `quantiles`; target: (...).
    """
    q = np.asarray(QUANTILES if quantiles is None else quantiles, dtype=np.float64)
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape + (len(q),):
        raise ValueError(f"Expected prediction of shape {target.shape + (len(q),)}, got {pred.shape}")
    err = target[..., None] - pred
    return float(2 * np.maximum(q * err, (q - 1) * err).mean())


def coverage_80(pred, target, quantiles=None):
    """Fraction of targets inside [q0.1, q0.9] (should be close to 0.8)."""
    q = list(QUANTILES if quantiles is None else quantiles)
    pred, target = np.asarray(pred), np.asarray(target)
    lo, hi = pred[..., q.index(0.1)], pred[..., q.index(0.9)]
    return float(((target >= lo) & (target <= hi)).mean())


def accuracy(pred, target):
    pred, target = np.asarray(pred).astype(np.int64).ravel(), np.asarray(target).astype(np.int64).ravel()
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    return float((pred == target).mean())


def macro_f1(pred, target):
    pred, target = np.asarray(pred).astype(np.int64).ravel(), np.asarray(target).astype(np.int64).ravel()
    f1s = []
    for c in np.unique(target):
        tp = np.sum((pred == c) & (target == c))
        p, r = tp / max(np.sum(pred == c), 1), tp / max(np.sum(target == c), 1)
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.mean(f1s))


def dice(pred, target):
    """Mean per-sample Dice for binary masks (N, ...); two empty masks count as 1."""
    pred, target = np.asarray(pred) > 0.5, np.asarray(target) > 0.5
    axes = tuple(range(1, pred.ndim))
    inter, denom = (pred & target).sum(axis=axes), pred.sum(axis=axes) + target.sum(axis=axes)
    return float(np.where(denom == 0, 1.0, 2 * inter / np.maximum(denom, 1)).mean())


METRICS = {"mse": mse, "mae": mae, "nmse": nmse, "crps": crps, "coverage_80": coverage_80,
           "accuracy": accuracy, "macro_f1": macro_f1, "dice": dice}


def score(pred, target, metric=None):
    """Official metric of the challenge (or another one from METRICS)."""
    return METRICS[metric or METRIC](pred, target)


# ----------------------------------------------------------------------------- submission
def save_submission(pred, path="submission.zip"):
    """Write predictions for the WHOLE test set, in the order of load_test()."""
    pred = np.asarray(pred)
    if SUBMISSION_SHAPE is not None and tuple(pred.shape) != tuple(SUBMISSION_SHAPE):
        raise ValueError(f"Expected shape {tuple(SUBMISSION_SHAPE)}, got {pred.shape}")
    if pred.dtype.kind == "f" and not np.isfinite(pred).all():
        raise ValueError("Predictions contain NaN or inf")
    buf = io.BytesIO()
    np.savez(buf, pred=pred.astype(SUBMISSION_DTYPE))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("submission.npz", buf.getvalue())
    size = Path(path).stat().st_size / 1e6
    print(f"Submission written to {path} ({size:.2f} MB)")
    if size > 25:
        print("Warning: GitHub rejects attachments larger than 25 MB.")
    return path


def load_submission(path):
    """Read a submission file back (used by the scoring bot)."""
    with zipfile.ZipFile(path) as z:
        if "submission.npz" not in z.namelist():
            raise ValueError("submission.npz missing from the archive")
        if z.getinfo("submission.npz").file_size > 500e6:
            raise ValueError("Archive too large once decompressed")
        with np.load(io.BytesIO(z.read("submission.npz")), allow_pickle=False) as data:
            return data["pred"]
