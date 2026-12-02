"""Organizer tools to check a team's code before announcing the results.

1. Scan the code for possible data leakage (network access, unexpected files):

    python scoring/verify.py scan path/to/team_code/

2. Run the team's entry point yourself (ideally in a fresh environment / container, without
   network access: `docker run --network none ...`), then compare the reproduced
   submission with the one the team submitted:

    python scoring/verify.py compare --team "Team X" path/to/reproduced/submission.zip

   The check passes when the private scores agree within the tolerance (seeds, hardware
   and library versions make bit-exact reproduction unlikely for deep models).
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scoring"))
import challenge_data as cd  # noqa: E402
from final_ranking import load_pred, selected_submissions  # noqa: E402

CFG = json.loads((ROOT / "challenge.json").read_text())

SUSPICIOUS = {
    "network access": r"urllib|requests\.|http[s]?://|wget|curl |socket|hf_hub|huggingface|load_dataset|kaggle|gdown",
    "file reading": r"open\(|np\.load|numpy\.load|loadtxt|genfromtxt|read_csv|read_parquet|torch\.load|pickle",
    "raw dataset names": r"ETTh|ETTm|ETDataset|UCI|HAR|\.csv|\.npz|\.parquet|\.arff|\.ts\b",
    "hard-coded arrays": r"np\.array\(\s*\[\s*[-\d.e]+\s*,\s*[-\d.e]+\s*,\s*[-\d.e]+\s*,\s*[-\d.e]+",
}
CODE_SUFFIXES = {".py", ".ipynb", ".sh", ".txt", ".cfg", ".toml", ".yaml", ".yml", ".json", ".md"}


def scan(code_dir):
    code_dir = Path(code_dir)
    files = [p for p in code_dir.rglob("*") if p.is_file()]
    big = [p for p in files if p.stat().st_size > 5e6]
    entry = CFG.get("code", {}).get("entry_point", "make_submission.py")
    print(f"{len(files)} files in {code_dir}")
    print(f"Entry point {entry}: {'found' if any(p.name == entry for p in files) else 'MISSING'}")
    for p in big:
        print(f"  large file ({p.stat().st_size / 1e6:.1f} MB): {p.relative_to(code_dir)}  <- data shipped with the code?")
    data_like = [p for p in files if p.suffix in {".npz", ".npy", ".csv", ".parquet", ".pkl", ".pt", ".pth", ".zip"}]
    for p in data_like:
        print(f"  data-like file: {p.relative_to(code_dir)}")
    for label, pattern in SUSPICIOUS.items():
        hits = []
        for p in files:
            if p.suffix not in CODE_SUFFIXES or p.stat().st_size > 5e6:
                continue
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if re.search(pattern, line):
                    hits.append(f"    {p.relative_to(code_dir)}:{i}: {line.strip()[:120]}")
        print(f"\n[{label}] {len(hits)} line(s)")
        print("\n".join(hits[:40]) + ("\n    ..." if len(hits) > 40 else ""))
    print("\nExpected: data read only through challenge_data.load_train / load_test; network only "
          "for declared pre-trained weights.")


def compare(team, reproduced, tol):
    gt = np.load(ROOT / "private" / "test_targets.npz")
    targets, priv = gt["targets"], gt["private_idx"]
    chosen = selected_submissions()
    match = {t.lower(): t for t in chosen}
    if team.lower() not in match:
        sys.exit(f"Unknown team {team!r}. Teams: {', '.join(chosen)}")
    s = chosen[match[team.lower()]]
    with tempfile.TemporaryDirectory() as tmp:
        submitted = load_pred(s, tmp)
    repro = cd.load_submission(reproduced)
    if repro.shape != submitted.shape:
        sys.exit(f"FAIL: reproduced shape {repro.shape} != submitted shape {submitted.shape}")
    s_sub, s_rep = cd.score(submitted[priv], targets[priv]), cd.score(repro[priv], targets[priv])
    rel = abs(s_sub - s_rep) / max(abs(s_sub), 1e-12)
    dec = CFG["metric"].get("decimals", 4)
    print(f"Team {s['team']} (issue #{s['issue']})")
    print(f"  private {CFG['metric']['name']}: submitted={s_sub:.{dec}f}  reproduced={s_rep:.{dec}f}  "
          f"relative difference={rel:.2%}")
    a, b = submitted.astype(np.float64), repro.astype(np.float64)
    if CFG["metric"]["key"] in ("accuracy", "macro_f1"):
        print(f"  identical predictions: {(a == b).mean():.2%}")
    else:
        print(f"  max |submitted - reproduced| = {np.abs(a - b).max():.4g}, "
              f"correlation = {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.4f}")
    print("  -> OK" if rel <= tol else f"  -> FAIL (tolerance {tol:.0%}): ask the team for explanations")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("scan")
    ps.add_argument("code_dir")
    pc = sub.add_parser("compare")
    pc.add_argument("--team", required=True)
    pc.add_argument("--tol", type=float, default=0.02, help="relative tolerance on the private score")
    pc.add_argument("reproduced")
    a = p.parse_args()
    scan(a.code_dir) if a.cmd == "scan" else compare(a.team, a.reproduced, a.tol)
