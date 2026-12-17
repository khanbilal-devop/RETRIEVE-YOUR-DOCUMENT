"""Layer 9, evaluation: re-run every scoring script on a copy of experiments/ and compare the scores.

The scripts turn the judge's committed labels into the published numbers. They write next to
themselves, so they run on a copy in the run folder (output/, input/ and src/ are linked, not
copied): the published files are never written. Each new score file is compared with the committed one.
"""

import shutil
import subprocess
import sys
from pathlib import Path

from src.config.config import REPO_ROOT

LINKED = ["output", "input", "src", "default.yaml"]

# (the command after python, the files it writes), paths from the repo root.
SCRIPTS = [
    (["experiments/enrichment/evaluation/score_rules.py"],
     ["experiments/enrichment/evaluation/rules_scores.json", "experiments/enrichment/evaluation/rules_failures.json"]),
    (["experiments/enrichment/evaluation/final_score.py"], ["experiments/enrichment/evaluation/final_scores.json"]),
    (["experiments/retrieval/compare_with_authors/score.py"], ["experiments/retrieval/compare_with_authors/scores.json"]),
] + [
    (["experiments/retrieval/completeness/tally.py", f"{source}_{kind}"],
     [f"experiments/retrieval/completeness/{source}_{kind}/results.json"])
    for kind in ["plain", "path", "enriched"] for source in ["md", "docx", "pymupdf", "docling"]
] + [
    (["experiments/answering/judge_answers/score_answers.py"], ["experiments/answering/judge_answers/scores.json"]),
    (["experiments/answering/judge_answers/score_seven_models.py"],
     ["experiments/answering/judge_answers/seven_models.json"]),
    (["experiments/answering/judge_answers/winners_by_category.py"],
     ["experiments/answering/judge_answers/winners_by_category.json"]),
    (["experiments/answering/judge_answers/extra_analysis.py"],
     ["experiments/answering/judge_answers/extra_analysis.json"]),
    (["experiments/answering/retrieval_vs_answer/score_by_verdict.py"],
     ["experiments/answering/retrieval_vs_answer/results.json"]),
]


def make_copy(work_dir):
    """A fresh project folder for the scripts: a copy of experiments/ and links to the rest."""
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    shutil.copytree(REPO_ROOT / "experiments", work_dir / "experiments",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in LINKED:
        if (REPO_ROOT / name).exists():
            (work_dir / name).symlink_to(REPO_ROOT / name)
    return work_dir


def run_script(work_dir, command, outputs, log):
    """Run one script in the copy (its old outputs deleted first). Returns (status, how many files match)."""
    for out in outputs:
        (work_dir / out).unlink(missing_ok=True)
    result = subprocess.run([sys.executable] + command, cwd=work_dir, capture_output=True, text=True)
    log.write(f"$ python {' '.join(command)}\n{result.stdout}{result.stderr}\n")
    if result.returncode != 0:
        return "failed", 0
    same = 0
    for out in outputs:
        made = work_dir / out
        if made.is_file() and made.read_bytes() == (REPO_ROOT / out).read_bytes():
            same += 1
    return ("same" if same == len(outputs) else "different"), same


def evaluate(work_dir, log):
    """Run every scoring script. Returns the result for report.json and True if all of them reproduced."""
    work_dir = make_copy(work_dir)
    rows = []
    reproduced = 0
    for command, outputs in SCRIPTS:
        status, same = run_script(work_dir, command, outputs, log)
        name = " ".join([Path(command[0]).relative_to("experiments").as_posix()] + command[1:])
        rows.append([name, f"{same} of {len(outputs)}", status])
        reproduced += status == "same"
    summary = (f"{reproduced} of {len(SCRIPTS)} scoring scripts gave back the published scores exactly "
               "(from the judge's committed labels)")
    result = {"title": "Scores from the judge's labels", "summary": summary,
              "head": ["Script", "Files the same", "Result"], "rows": rows}
    return result, reproduced == len(SCRIPTS)
