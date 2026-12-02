"""Synthetic long-memory task (Lab 02): noisy sine + a spike of random amplitude; the
target is a damped echo of the spike. The test set uses a SECRET seed: keep this file
out of the public repository once the data is released (or change SECRET_SEED locally).

challenge.json:
    "metric": {"key": "nmse", "name": "NMSE", "higher_is_better": false, "decimals": 4, "extra": []}
"""
import numpy as np

from tools.prepare_lib import main

SECRET_SEED = 123456  # change it locally before running, do not commit the real value
LENGTH, HORIZON = 200, 20


def spike_echo(n, rng):
    t = np.arange(LENGTH)
    x = np.sin(2 * np.pi * t / 25 + 2 * np.pi * rng.random((n, 1))) + 0.1 * rng.standard_normal((n, LENGTH))
    pos = rng.integers(0, LENGTH // 2, n)
    amp = (1.5 + 1.5 * rng.random(n)) * np.sign(rng.random(n) - 0.5)
    x[np.arange(n), pos] += amp
    k = np.arange(HORIZON)
    y = amp[:, None] * (np.sin(2 * np.pi * k / HORIZON) * np.exp(-k / HORIZON))[None]
    return x[..., None].astype(np.float32), y[..., None].astype(np.float32)


def build():
    x_tr, y_tr = spike_echo(2000, np.random.default_rng(0))
    x_te, y_te = spike_echo(1000, np.random.default_rng(SECRET_SEED))
    return {
        "train": {"x": (x_tr, f"input series of length {LENGTH}"), "y": (y_tr, f"targets: the next {HORIZON} steps")},
        "test": {"x": (x_te, "test input series")},
        "targets": y_te,
        "target_description": f"the next {HORIZON} steps",
    }


if __name__ == "__main__":
    main(build)
