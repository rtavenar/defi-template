# Examples of `prepare_data.py`

Copy one of these files to the root of the repository as `prepare_data.py`, adapt the
`metric` block of `challenge.json` as indicated at the top of the file, then run
`python prepare_data.py && python tools/render.py`.

| File | Task | Metric |
|---|---|---|
| `prepare_quantiles.py` | ETTh1 `OT`, 48 h ahead, 9 quantiles | `crps` (+ `coverage_80`) |
| `prepare_classification.py` | UCI HAR, 6 activities, optional label budget | `accuracy` (+ `macro_f1`) |
| `prepare_synthetic.py` | synthetic long-memory task, test generated with a secret seed | `nmse` |
