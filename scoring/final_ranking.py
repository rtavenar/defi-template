"""Final ranking on the PRIVATE test half (run locally by the organizer, after the deadline).

For each team, the submission selected is its best one on the public test (or its last one
with --select last). It is then scored on the private half, never used by the leaderboard.

    python scoring/final_ranking.py
    python scoring/final_ranking.py --exclude "Team X" --exclude "Team Y"   # disqualified teams

Writes private/final_ranking.csv and private/announcement.md (draft of the announcement),
and flags pairs of teams whose predictions are suspiciously close.
"""

import argparse
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import challenge_data as cd  # noqa: E402

CFG = json.loads((ROOT / "challenge.json").read_text())
HIB = CFG["metric"]["higher_is_better"]


def selected_submissions(select="best", exclude=()):
    subs = json.loads((ROOT / "docs" / "submissions.json").read_text())
    excluded = {e.lower() for e in exclude}
    chosen = {}
    for s in subs:
        t = s["team"]
        if t.lower() in excluded:
            continue
        if select == "last" or t not in chosen or (
                s["public_score"] > chosen[t]["public_score"] if HIB else s["public_score"] < chosen[t]["public_score"]):
            chosen[t] = s
    return chosen


def load_pred(s, tmp):
    if s.get("local_path"):
        return cd.load_submission(s["local_path"])
    path = Path(tmp) / f"{s['issue']}.zip"
    urllib.request.urlretrieve(s["url"], path)
    return cd.load_submission(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--select", choices=["best", "last"], default="best")
    p.add_argument("--exclude", action="append", default=[], help="team to exclude (repeatable)")
    p.add_argument("--top", type=int, default=3, help="number of teams to verify")
    args = p.parse_args()

    gt = np.load(ROOT / "private" / "test_targets.npz")
    targets, priv = gt["targets"], gt["private_idx"]
    key, dec = CFG["metric"]["key"], CFG["metric"].get("decimals", 4)

    rows, preds = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for team, s in selected_submissions(args.select, args.exclude).items():
            pred = load_pred(s, tmp)
            preds[team] = pred
            private = cd.score(pred[priv], targets[priv])
            rows.append({"team": team, "public": s["public_score"], "private": private, "issue": s["issue"],
                         "baseline": team.lower().startswith("baseline"), "description": s.get("description", "")})
            print(f"{team:40s} public={s['public_score']:.{dec}f} private={private:.{dec}f}")
    rows.sort(key=lambda r: -r["private"] if HIB else r["private"])

    # Suspiciously similar predictions between teams
    teams = [t for t in preds if not t.lower().startswith("baseline")]
    flags = []
    for i, a in enumerate(teams):
        for b in teams[i + 1:]:
            pa, pb = preds[a].astype(np.float64).ravel(), preds[b].astype(np.float64).ravel()
            if pred_kind_is_label(pa):
                agreement = float((pa == pb).mean())
                if agreement > 0.99:
                    flags.append(f"{a} / {b}: {agreement:.1%} identical labels")
            else:
                ea = pa - targets_flat_like(targets, preds[a])
                eb = pb - targets_flat_like(targets, preds[b])
                corr = float(np.corrcoef(ea, eb)[0, 1])
                if corr > 0.995:
                    flags.append(f"{a} / {b}: error correlation {corr:.4f}")

    out = ROOT / "private"
    with open(out / "final_ranking.csv", "w") as f:
        f.write("rank,team,public,private,issue\n")
        rank = 0
        for r in rows:
            rank += 0 if r["baseline"] else 1
            f.write(f'{"-" if r["baseline"] else rank},"{r["team"]}",{r["public"]:.6f},{r["private"]:.6f},{r["issue"]}\n')

    contenders = [r for r in rows if not r["baseline"]][: args.top]
    lines = [f"# {CFG['title']} — final ranking (private test, {CFG['metric']['name']})", ""]
    lines += ["| Rank | Team | Private | Public |", "|---|---|---|---|"]
    rank = 0
    for r in rows:
        rank += 0 if r["baseline"] else 1
        name = f"*{r['team']}*" if r["baseline"] else r["team"]
        lines.append(f"| {'–' if r['baseline'] else rank} | {name} | {r['private']:.{dec}f} | {r['public']:.{dec}f} |")
    lines += ["", "## To verify before announcing", ""]
    lines += [f"- [ ] **{r['team']}** (issue #{r['issue']}): code received, `python scoring/verify.py scan <code>`, "
              f"reproduction, `python scoring/verify.py compare --team \"{r['team']}\" <reproduced.zip>`"
              for r in contenders]
    if flags:
        lines += ["", "## Suspiciously similar predictions", ""] + [f"- {f}" for f in flags]
    (out / "announcement.md").write_text("\n".join(lines) + "\n")
    print(f"\nWritten: {out / 'final_ranking.csv'}, {out / 'announcement.md'}")
    if flags:
        print("WARNING, similar predictions:\n  " + "\n  ".join(flags))


def pred_kind_is_label(flat):
    return CFG["metric"]["key"] in ("accuracy", "macro_f1")


def targets_flat_like(targets, pred):
    """Targets broadcast to the prediction's shape (quantile axis for CRPS), flattened."""
    t = targets.astype(np.float64)
    if pred.ndim == t.ndim + 1:
        t = np.repeat(t[..., None], pred.shape[-1], axis=-1)
    return t.ravel()


if __name__ == "__main__":
    main()
