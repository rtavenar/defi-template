# %% [markdown]
# # Starter notebook
#
# Loading the data, a validation split, a baseline, the official metric and a submission.
# Your final code must be a `make_submission.py` script that regenerates your
# `submission.zip` from the provided files only (see the rules on the challenge page).

# %%
import numpy as np
from challenge_data import load_train, load_test, score, save_submission

train = load_train()
test = load_test()
for k, v in train.items():
    print("train", k, v.shape, v.dtype)
for k, v in test.items():
    print("test ", k, v.shape, v.dtype)

# %% [markdown]
# ## A validation split
#
# The test windows come from the **end** of the series: validate on the end of the training
# period, never on windows drawn at random (neighbouring windows share most of their values).

# %%
WINDOW, HORIZON = test["x"].shape[1], 24
series = train["series"]  # (dataset, time, channel)
n_valid = 4 * 30 * 24


def windows(block, stride):
    """All univariate (input, target) windows of a (time, channel) block."""
    xs, ys = [], []
    for c in range(block.shape[1]):
        for s in range(0, len(block) - WINDOW - HORIZON + 1, stride):
            xs.append(block[s : s + WINDOW, c])
            ys.append(block[s + WINDOW : s + WINDOW + HORIZON, c])
    return np.array(xs), np.array(ys)


X_tr, Y_tr = map(np.concatenate, zip(*[windows(s[:-n_valid], stride=1) for s in series]))
# validation windows start after the last training target
X_va, Y_va = map(np.concatenate, zip(*[windows(s[-n_valid - WINDOW:], stride=WINDOW + HORIZON) for s in series]))
print(X_tr.shape, X_va.shape)

# %% [markdown]
# ## Baselines

# %%
naive = np.repeat(X_va[:, -1:], HORIZON, axis=1)
print("naive (last value), valid:", score(naive, Y_va))

# Linear model fitted by least squares
A = np.hstack([X_tr, np.ones((len(X_tr), 1))])
W, *_ = np.linalg.lstsq(A, Y_tr, rcond=None)
linear = np.hstack([X_va, np.ones((len(X_va), 1))]) @ W
print("linear (least squares), valid:", score(linear, Y_va))

# %% [markdown]
# ## Submission

# %%
pred = np.hstack([test["x"], np.ones((len(test["x"]), 1))]) @ W
save_submission(pred)
