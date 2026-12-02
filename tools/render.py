"""Generate every challenge-specific file from challenge.json (run after prepare_data.py).

    python tools/render.py

Writes:
    docs/index.html                         challenge page (from docs_src/page.html + fragments)
    .github/ISSUE_TEMPLATE/submission.yml   submission form
    .github/ISSUE_TEMPLATE/config.yml       disables blank issues
    challenge_data.py                       constants between the GENERATED markers
    README.md                               short repo README pointing to the page
"""

import datetime as dt
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "challenge.json").read_text())

METRIC_TEXT = {
    "mse": ("Mean squared error over all test values (lower is better).",
            "MSE = mean over samples and steps of (prediction − target)²"),
    "mae": ("Mean absolute error over all test values (lower is better).",
            "MAE = mean over samples and steps of |prediction − target|"),
    "nmse": ("Squared error normalized by the energy of the targets, i.e. by the error of always predicting 0 "
             "(lower is better; 1 = no better than 0).",
             "NMSE = Σ (prediction − target)² / Σ target²"),
    "crps": ("Continuous ranked probability score, approximated with the predicted quantiles "
             "(lower is better). Predictions are the quantiles {q} of the predictive distribution, "
             "in this order, along the last axis.",
             "CRPS ≈ 2 × mean over samples, steps and quantile levels τ of max(τ (y − q̂τ), (τ − 1)(y − q̂τ))"),
    "accuracy": ("Fraction of correctly classified test samples (higher is better). Predictions are integer "
                 "class labels.", "accuracy = mean of 1[prediction = label]"),
    "macro_f1": ("F1 score averaged over classes (higher is better). Predictions are integer class labels.",
                 "macro-F1 = mean over classes c of 2 P_c R_c / (P_c + R_c)"),
    "dice": ("Dice coefficient averaged over test samples (higher is better). Predictions are binary masks.",
             "Dice(P, G) = 2 |P ∩ G| / (|P| + |G|)"),
}
EXTRA_NAMES = {"mae": "MAE", "mse": "MSE", "coverage_80": "coverage of the [q0.1, q0.9] interval (target: 0.80)",
               "macro_f1": "macro-F1", "accuracy": "accuracy", "nmse": "NMSE"}


def fmt_date(iso, short=False):
    d = dt.datetime.fromisoformat(iso)
    if short:
        return d.strftime("%a %d %b")
    return d.strftime("%A %d %B %Y, %H:%M") + f" ({CFG.get('timezone_label', '')})".replace(" ()", "")


def array_rows():
    rows = []
    arrays = CFG.get("arrays")
    if not arrays:
        return '      <tr><td colspan="4" class="empty">Run prepare_data.py first.</td></tr>'
    for split in ("train", "test"):
        for a in arrays[split]:
            rows.append(f"      <tr><td>{split}</td><td><code>{html.escape(a['name'])}</code></td>"
                        f"<td><code>{tuple(a['shape'])}</code> {a['dtype']}</td><td>{a['description']}</td></tr>")
    t = arrays["target"]
    rows.append(f"      <tr><td>hidden</td><td>—</td><td><code>{tuple(t['shape'])}</code></td>"
                f"<td>test targets, kept by the organizers: {t['description']}</td></tr>")
    return "\n".join(rows)


def shapes_comment():
    arrays = CFG.get("arrays")
    if not arrays:
        return ""
    parts = [f"train[{a['name']!r}].shape == {tuple(a['shape'])}" for a in arrays["train"]]
    parts += [f"test[{a['name']!r}].shape == {tuple(a['shape'])}" for a in arrays["test"]]
    return "\n".join(f'<span class="c"># {html.escape(p)}</span>' for p in parts)


def metric_html():
    m = CFG["metric"]
    text, formula = METRIC_TEXT[m["key"]]
    text = text.replace("{q}", ", ".join(str(q) for q in CFG.get("quantiles", [])))
    out = f"  <p>{text}</p>\n  <div class=\"formula\">{html.escape(formula)}</div>\n"
    if m.get("extra"):
        names = ", ".join(EXTRA_NAMES.get(e, e) for e in m["extra"])
        out += f"  <p class=\"note\">Also reported (not used for the ranking): {names}.</p>\n"
    return out


def rules_html():
    r, c = CFG["rules"], CFG["code"]
    items = [
        f"Teams of {r['team_size']} people. Always the same team name, whoever submits.",
        f"<strong>At most {r['max_per_day']} submissions per team in any 24-hour window.</strong>",
        "Only the data provided on this page may be used for training. Using the original public dataset, "
        "or any other source containing test data, leads to disqualification.",
        "Pre-trained models are allowed; state it in the description of your submission."
        if r.get("pretrained_allowed") else "No pre-trained models: train everything on the provided data.",
        f"Compute budget: {r['compute_budget']}." if r.get("compute_budget") else None,
        "No manual labelling of the test set; no sharing of predictions between teams "
        "(identical predictions from two teams are rejected).",
    ]
    if c.get("required"):
        items.append(f"<strong>Code is mandatory</strong>, before the deadline: {c['how_to_submit']} "
                     "A submission whose code is missing, reads anything else than the provided files, or does "
                     "not reproduce its score is removed from the final ranking.")
    items += r.get("extra_rules", [])
    return "\n".join(f"    <li>{i}</li>" for i in items if i)


def submission_what():
    k = CFG["metric"]["key"]
    return {"crps": "the quantiles", "accuracy": "a class label", "macro_f1": "a class label",
            "dice": "a binary mask"}.get(k, "the targets")


def fill(template, values):
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"Unknown placeholder {{{{{key}}}}}")
        return str(values[key])
    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def render_page():
    m, cal = CFG["metric"], CFG["calendar"]
    shape = CFG.get("submission_shape")
    res_path = ROOT / "docs_src" / "resources.html"
    data_extra = ROOT / "docs_src" / "data_extra.html"
    base = {"repo": CFG["repo"]}
    resources = ""
    if res_path.exists():
        resources = ('\n<section id="resources">\n  <h2><span class="n">08</span>Resources</h2>\n'
                     + fill(res_path.read_text(), base) + "</section>\n")
    values = {
        "title": html.escape(CFG["title"]), "description": re.sub("<[^>]+>", "", CFG["lede"]),
        "kicker": html.escape(CFG["kicker"]), "lede": CFG["lede"], "repo": CFG["repo"],
        "tag": CFG["data_release_tag"], "course": html.escape(CFG["course"]),
        "organizer": html.escape(CFG["organizer"]), "metric_name": html.escape(m["name"]),
        "metric_direction": "higher is better" if m["higher_is_better"] else "lower is better",
        "n_test": CFG.get("n_test", {}).get("total", "?"), "deadline_short": fmt_date(cal["deadline"], short=True),
        "max_per_day": CFG["rules"]["max_per_day"],
        "task": fill((ROOT / "docs_src" / "task.html").read_text(), base),
        "shapes_comment": shapes_comment(), "array_rows": array_rows(),
        "data_extra": fill(data_extra.read_text(), base) if data_extra.exists() else "",
        "metric_html": metric_html(), "submission_what": submission_what(),
        "submission_shape": str(tuple(shape)) if shape else "(see the data table)",
        "rules": rules_html(), "opens": fmt_date(cal["opens"]), "deadline": fmt_date(cal["deadline"]),
        "announcement": fmt_date(cal["announcement"]), "presentation": fmt_date(cal["presentation"]),
        "bonus": CFG.get("bonus", ""), "resources": resources,
        "resources_link": '<a href="#resources">Resources</a>' if resources else "",
    }
    (ROOT / "docs" / "index.html").write_text(fill((ROOT / "docs_src" / "page.html").read_text(), values))


def render_issue_templates():
    d = ROOT / ".github" / "ISSUE_TEMPLATE"
    d.mkdir(parents=True, exist_ok=True)
    shape = CFG.get("submission_shape")
    (d / "submission.yml").write_text(f'''name: Submission
description: Submit predictions on the test set of "{CFG['title']}"
title: "[Submission] "
labels: ["submission"]
body:
  - type: markdown
    attributes:
      value: |
        Create the file with `save_submission(pred)` (see `challenge_data.py`){f", pred of shape `{tuple(shape)}`" if shape else ""},
        then **drag and drop `submission.zip`** into the field below.
        Your public score is posted as a comment within 1 to 2 minutes.
  - type: input
    id: team
    attributes:
      label: Team name
      description: Always the same for all your submissions (40 characters max).
    validations:
      required: true
  - type: textarea
    id: file
    attributes:
      label: Submission file
      description: Drag and drop submission.zip here (25 MB max).
    validations:
      required: true
  - type: input
    id: description
    attributes:
      label: Method description (optional)
      description: "One line, shown in the leaderboard. E.g.: PatchTST, patch 16, RevIN, 20 epochs"
''')
    (d / "config.yml").write_text("blank_issues_enabled: false\n")


def render_challenge_data():
    path = ROOT / "challenge_data.py"
    src = path.read_text()
    m = CFG["metric"]
    block = (
        "# --- BEGIN GENERATED (tools/render.py, from challenge.json) -----------------------------\n"
        f'REPO = "{CFG["repo"]}"\n'
        f'RELEASE_TAG = "{CFG["data_release_tag"]}"\n'
        f'METRIC = "{m["key"]}"\n'
        f'HIGHER_IS_BETTER = {m["higher_is_better"]}\n'
        f'EXTRA_METRICS = {m.get("extra", [])!r}\n'
        f'QUANTILES = {CFG.get("quantiles", [])!r}\n'
        f'SUBMISSION_SHAPE = {tuple(CFG["submission_shape"]) if CFG.get("submission_shape") else None!r}\n'
        f'SUBMISSION_DTYPE = {CFG.get("submission_dtype", "float32")!r}\n'
        "# --- END GENERATED ----------------------------------------------------------------------\n"
    )
    new = re.sub(r"# --- BEGIN GENERATED.*?# --- END GENERATED -+\n", lambda _: block, src, flags=re.S)
    path.write_text(new)


def render_readme():
    owner, name = CFG["repo"].split("/")
    (ROOT / "README.md").write_text(
        f"# {CFG['title']}\n\n{re.sub('<[^>]+>', '', CFG['lede'])}\n\n"
        f"**Challenge page (task, data, rules, leaderboard): https://{owner}.github.io/{name}/**\n\n"
        f"- `challenge_data.py`: data loading, official metric, `save_submission()`\n"
        f"- `starter.py`: starter notebook (jupytext format)\n"
        f"- Submissions: open a [\"Submission\" issue](https://github.com/{CFG['repo']}/issues/new?template=submission.yml)\n\n"
        f"{CFG['course']} — {CFG['organizer']}\n")


if __name__ == "__main__":
    render_page()
    render_issue_templates()
    render_challenge_data()
    render_readme()
    if not (ROOT / "docs" / "leaderboard.json").exists():
        (ROOT / "docs" / "leaderboard.json").write_text(json.dumps(
            {"updated": None, "metric": CFG["metric"]["name"], "higher_is_better": CFG["metric"]["higher_is_better"],
             "decimals": CFG["metric"].get("decimals", 4), "rows": []}, indent=1))
    print("Rendered docs/index.html, .github/ISSUE_TEMPLATE/, challenge_data.py, README.md")
