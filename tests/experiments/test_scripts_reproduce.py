"""Re-run each scoring script of experiments/ and check it writes the same file that is committed.

The scripts write next to themselves, so they run on a temporary copy of experiments/ (output/,
input/ and src/ are linked, not copied). The repo is never written to. A test skips when its
committed output or the data it reads is not there.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
LINKED = ["output", "input", "src", "default.yaml"]

# (script, its output files), paths from the repo root.
SCRIPTS = [
    ("experiments/retrieval/compare_with_authors/score.py",
     ["experiments/retrieval/compare_with_authors/scores.json"]),
    ("experiments/answering/judge_answers/score_answers.py",
     ["experiments/answering/judge_answers/scores.json"]),
    ("experiments/answering/judge_answers/score_seven_models.py",
     ["experiments/answering/judge_answers/seven_models.json"]),
    ("experiments/answering/judge_answers/winners_by_category.py",
     ["experiments/answering/judge_answers/winners_by_category.json"]),
    ("experiments/answering/judge_answers/extra_analysis.py",
     ["experiments/answering/judge_answers/extra_analysis.json"]),
    ("experiments/answering/retrieval_vs_answer/score_by_verdict.py",
     ["experiments/answering/retrieval_vs_answer/results.json"]),
    ("experiments/enrichment/evaluation/score_rules.py",
     ["experiments/enrichment/evaluation/rules_scores.json",
      "experiments/enrichment/evaluation/rules_failures.json"]),
    ("experiments/enrichment/evaluation/final_score.py",
     ["experiments/enrichment/evaluation/final_scores.json"]),
]
TALLY_SOURCES = [f"{source}_{kind}" for kind in ["plain", "path", "enriched"]
                 for source in ["md", "docx", "pymupdf", "docling"]]

pytestmark = pytest.mark.skipif(not (ROOT / "output" / "answers").exists(), reason="no output/answers")


@pytest.fixture(scope="module")
def copy_root(tmp_path_factory):
    """A temporary project folder: a copy of experiments/ and links to the rest."""
    root = tmp_path_factory.mktemp("repo")
    shutil.copytree(EXPERIMENTS, root / "experiments",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in LINKED:
        if (ROOT / name).exists():
            (root / name).symlink_to(ROOT / name)
    return root


def run_and_compare(root, command, outputs):
    """Delete the outputs in the copy, run the command there, and compare each new file with the committed one."""
    for out in outputs:
        if not (ROOT / out).exists():
            pytest.skip(f"{out} is not committed")
        (root / out).unlink()
    run = subprocess.run([sys.executable] + command, capture_output=True, text=True, cwd=root)
    assert run.returncode == 0, run.stderr[-2000:]
    for out in outputs:
        assert (root / out).exists(), f"{command[0]} did not write {out}"
        assert (root / out).read_bytes() == (ROOT / out).read_bytes(), f"{out} differs from the committed file"


@pytest.mark.parametrize("script, outputs", SCRIPTS, ids=[Path(s).stem for s, _ in SCRIPTS])
def test_script_reproduces_its_output(copy_root, script, outputs):
    run_and_compare(copy_root, [script], outputs)


@pytest.mark.parametrize("source", TALLY_SOURCES)
def test_tally_reproduces_its_results(copy_root, source):
    results = f"experiments/retrieval/completeness/{source}/results.json"
    run_and_compare(copy_root, ["experiments/retrieval/completeness/tally.py", source], [results])
