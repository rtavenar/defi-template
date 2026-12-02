"""Generic part of prepare_data.py: writes the release, the private ground truth, the
encrypted ground truth for the bot, and updates challenge.json. No need to edit."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEED = 0

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(arrays):
    return [{"name": k, "shape": list(a.shape), "dtype": str(a.dtype), "description": d}
            for k, (a, d) in arrays.items()]


def write(spec, public_fraction):
    rel, priv, scoring = ROOT / "release", ROOT / "private", ROOT / "scoring"
    for d in (rel, priv, scoring):
        d.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(rel / "train.npz", **{k: a for k, (a, _) in spec["train"].items()})
    np.savez_compressed(rel / "test.npz", **{k: a for k, (a, _) in spec["test"].items()})
    with open(rel / "SHA256SUMS.txt", "w") as f:
        for name in ["train.npz", "test.npz"]:
            f.write(f"{sha256(rel / name)}  {name}\n")

    targets = spec["targets"]
    n_test = len(targets)
    perm = np.random.default_rng(SEED + 1).permutation(n_test)
    n_pub = int(round(public_fraction * n_test))
    public_idx, private_idx = np.sort(perm[:n_pub]), np.sort(perm[n_pub:])
    np.savez_compressed(priv / "test_targets.npz", targets=targets,
                        public_idx=public_idx, private_idx=private_idx)

    from cryptography.fernet import Fernet

    key_file = priv / "GT_KEY.txt"
    if key_file.exists():
        key = key_file.read_text().strip().encode()
    else:
        key = Fernet.generate_key()
        key_file.write_text(key.decode() + "\n")
    buf = io.BytesIO()
    np.savez_compressed(buf, targets=targets, public_idx=public_idx, private_idx=private_idx)
    (scoring / "test_targets.enc").write_bytes(Fernet(key).encrypt(buf.getvalue()))

    # Submission shape: targets shape, plus a quantile axis for CRPS
    cfg_path = ROOT / "challenge.json"
    cfg = json.loads(cfg_path.read_text())
    shape = list(targets.shape)
    if cfg["metric"]["key"] == "crps":
        shape.append(len(cfg["quantiles"]))
    cfg["submission_shape"] = shape
    cfg["submission_dtype"] = spec.get("submission_dtype", "float32")
    cfg["arrays"] = {"train": describe(spec["train"]), "test": describe(spec["test"]),
                     "target": {"shape": list(targets.shape), "description": spec.get("target_description", "")}}
    cfg["n_test"] = {"total": n_test, "public": int(n_pub), "private": int(n_test - n_pub)}
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")

    sizes = {p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in rel.glob("*.npz")}
    print(json.dumps({"submission_shape": shape, "n_test": cfg["n_test"], "files": sizes}, indent=2))
    print("\nNext: python tools/render.py, then tools/publish.sh (see TEMPLATE.md).")




def main(build):
    cfg = json.loads((ROOT / "challenge.json").read_text())
    write(build(), cfg.get("public_fraction", 0.5))
