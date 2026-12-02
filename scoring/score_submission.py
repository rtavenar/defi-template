"""Score a submission posted as a GitHub issue (run by the GitHub Action).

Environment variables: ISSUE_BODY, ISSUE_USER, ISSUE_NUMBER, GT_KEY.
Writes comment.md (posted on the issue) and updates docs/submissions.json and
docs/leaderboard.json. Exit code 0 if the submission is accepted, 1 otherwise.

Local test (no GitHub, plain ground truth from private/):
    python scoring/score_submission.py --local submission.zip --team "Baseline linear"
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import challenge_data as cd  # noqa: E402

CFG = json.loads((ROOT / "challenge.json").read_text())
SUBMISSIONS = ROOT / "docs" / "submissions.json"
LEADERBOARD = ROOT / "docs" / "leaderboard.json"
FIELD_TEAM, FIELD_FILE, FIELD_DESC = "Team name", "Submission file", "Method description (optional)"
ALLOWED_URL = re.compile(
    r"https://(github\.com/user-attachments/files/|github\.com/[\w.-]+/[\w.-]+/files/"
    r"|objects\.githubusercontent\.com/)[^\s)]+"
)
HIB = CFG["metric"]["higher_is_better"]


def parse_issue_form(body):
    fields, current = {}, None
    for line in body.splitlines():
        if line.startswith("### "):
            current = line[4:].strip()
            fields[current] = []
        elif current is not None:
            fields[current].append(line)
    return {k: "\n".join(v).strip() for k, v in fields.items()}


def load_ground_truth(local=False):
    if local:
        data = np.load(ROOT / "private" / "test_targets.npz")
    else:
        from cryptography.fernet import Fernet

        blob = (ROOT / "scoring" / "test_targets.enc").read_bytes()
        data = np.load(io.BytesIO(Fernet(os.environ["GT_KEY"].strip().encode()).decrypt(blob)))
    return data["targets"], data["public_idx"], data["private_idx"]


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def is_baseline(team):
    """Team names starting with "Baseline" are reserved to the organizers."""
    return team.strip().lower().startswith("baseline")


def better(a, b):
    return a > b if HIB else a < b


def evaluate(pred, targets, idx):
    """Main + extra metrics on a subset of the test set."""
    out = {CFG["metric"]["key"]: cd.score(pred[idx], targets[idx])}
    for m in CFG["metric"].get("extra", []):
        out[m] = cd.score(pred[idx], targets[idx], m)
    return out


def build_leaderboard(subs):
    best = {}
    for s in subs:
        if s["team"] not in best or better(s["public_score"], best[s["team"]]["public_score"]):
            best[s["team"]] = s
    rows = sorted(best.values(), key=lambda s: ((-1 if HIB else 1) * s["public_score"], s["date"]))
    counts = {}
    for s in subs:
        counts[s["team"]] = counts.get(s["team"], 0) + 1
    return {
        "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "metric": CFG["metric"]["name"],
        "higher_is_better": HIB,
        "decimals": CFG["metric"].get("decimals", 4),
        "rows": [{"team": r["team"], "score": r["public_score"], "date": r["date"], "issue": r["issue"],
                  "description": r.get("description", ""), "n_submissions": counts[r["team"]],
                  "baseline": is_baseline(r["team"])} for r in rows],
    }


def fail(msg):
    Path("comment.md").write_text(f"❌ **Submission rejected**: {msg}\n")
    print(msg)
    sys.exit(1)


def fetch(url, dest):
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read(30_000_001))
    except Exception as e:  # noqa: BLE001
        fail(f"could not download the file ({e}).")
    if dest.stat().st_size > 30_000_000:
        fail("file too large.")


def main(local_zip=None, local_team=None):
    if local_zip:
        fields = {FIELD_TEAM: local_team or "Baseline", FIELD_DESC: "", FIELD_FILE: ""}
        user, issue = CFG["admins"][0], 0
    else:
        fields = parse_issue_form(os.environ.get("ISSUE_BODY", ""))
        user = os.environ.get("ISSUE_USER", "?")
        issue = int(os.environ.get("ISSUE_NUMBER", "0"))

    team = fields.get(FIELD_TEAM, "").strip()
    if not team or team == "_No response_":
        fail("missing team name.")
    team = re.sub(r"\s+", " ", team)[:40]
    admins = {u.lower() for u in CFG.get("admins", [])}
    if is_baseline(team) and user.lower() not in admins:
        fail('team names starting with "Baseline" are reserved.')
    desc = fields.get(FIELD_DESC, "")
    desc = "" if desc == "_No response_" else desc.replace("\n", " ")[:120]

    allowed_file = ROOT / "scoring" / "allowed_users.txt"
    if allowed_file.exists():
        allowed = {line.strip().lower() for line in allowed_file.read_text().splitlines()
                   if line.strip() and not line.strip().startswith("#")}
        if allowed and user.lower() not in allowed and user.lower() not in admins:
            fail(f"GitHub account `{user}` is not registered for this challenge.")

    subs = read_json(SUBMISSIONS, [])
    known = {s["team"].lower(): s["team"] for s in subs}  # same team whatever the case
    team = known.get(team.lower(), team)
    now = dt.datetime.now(dt.timezone.utc)
    cal = CFG["calendar"]
    if user.lower() not in admins:
        if now < dt.datetime.fromisoformat(cal["opens"]):
            fail("the challenge is not open yet.")
        if now > dt.datetime.fromisoformat(cal["deadline"]):
            fail("the deadline has passed.")
    recent = [s for s in subs if s["team"].lower() == team.lower()
              and now - dt.datetime.fromisoformat(s["date"]) < dt.timedelta(hours=24)]
    max_per_day = CFG["rules"]["max_per_day"]
    if len(recent) >= max_per_day and user.lower() not in admins:
        fail(f'team "{team}" already made {max_per_day} submissions in the last 24 hours.')

    with tempfile.TemporaryDirectory() as tmp:
        if local_zip:
            path, url = Path(local_zip), ""
        else:
            m = ALLOWED_URL.search(fields.get(FIELD_FILE, ""))
            if not m:
                fail("no attached file found. Drag and drop `submission.zip` into the dedicated field.")
            url = m.group(0)
            path = Path(tmp) / "submission.zip"
            fetch(url, path)
        try:
            pred = cd.load_submission(path)
        except Exception as e:  # noqa: BLE001
            fail(f"unreadable file ({e}). Use `save_submission()`.")

    shape = tuple(CFG.get("submission_shape") or ())
    if shape and tuple(pred.shape) != shape:
        fail(f"shape {tuple(pred.shape)} instead of {shape}.")
    if pred.dtype.kind == "f" and not np.isfinite(pred).all():
        fail("predictions contain NaN or inf.")

    # The same predictions submitted by two different teams are rejected
    digest = hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()
    for s in subs:
        if s.get("sha256") == digest and s["team"].lower() != team.lower():
            fail("these predictions were already submitted by another team.")

    targets, public_idx, _ = load_ground_truth(local=bool(local_zip))
    scores = evaluate(pred, targets, public_idx)
    main_score = scores[CFG["metric"]["key"]]

    entry = {"team": team, "user": user, "issue": issue, "url": url, "sha256": digest,
             "date": now.isoformat(timespec="seconds"), "public_score": round(main_score, 6),
             "public_extra": {k: round(v, 6) for k, v in scores.items() if k != CFG["metric"]["key"]},
             "description": desc}
    if local_zip:
        entry["local_path"] = str(Path(local_zip).resolve())
    subs.append(entry)
    SUBMISSIONS.write_text(json.dumps(subs, indent=1, ensure_ascii=False))
    lb = build_leaderboard(subs)
    LEADERBOARD.write_text(json.dumps(lb, indent=1, ensure_ascii=False))
    rank = next(i for i, r in enumerate(lb["rows"], 1) if r["team"] == team)
    dec = CFG["metric"].get("decimals", 4)
    extra_rows = "".join(f"| {k} (public test) | {v:.{dec}f} |\n" for k, v in scores.items()
                         if k != CFG["metric"]["key"])
    Path("comment.md").write_text(
        f"✅ Submission scored for team **{team}**.\n\n"
        f"| | |\n|---|---|\n| **{CFG['metric']['name']}** (public test) | **{main_score:.{dec}f}** |\n"
        f"{extra_rows}"
        f"| Current rank of the team (best submission) | {rank} / {len(lb['rows'])} |\n"
        f"| Submissions left in the last 24 h | {max(0, max_per_day - len(recent) - 1)} |\n\n"
        f"The leaderboard on the challenge page will be updated within a few minutes.\n"
        f"Reminder: the final ranking uses the **private** half of the test set, and only "
        f"submissions whose code reproduces them.\n"
    )
    print(f"{team}: {main_score:.{dec}f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true", help="rebuild leaderboard.json from submissions.json")
    p.add_argument("--local", help="score a local submission.zip (organizer test / baseline)")
    p.add_argument("--team", help="team name for --local")
    a = p.parse_args()
    if a.rebuild:
        LEADERBOARD.write_text(json.dumps(build_leaderboard(read_json(SUBMISSIONS, [])), indent=1,
                                          ensure_ascii=False))
        print("docs/leaderboard.json rebuilt")
    else:
        main(a.local, a.team)
