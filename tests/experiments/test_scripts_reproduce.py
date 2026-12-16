"""Re-run each scoring script of experiments/ and check it writes the same file that is committed.

The scripts write next to themselves, so they run on a temporary copy of experiments/ (output/,
input/ and src/ are linked, not copied). The repo is never written to. A test skips when its
committed output or the data it reads is not there.
"""

import json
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


# ---------- the batch makers: the judge's input, made again with the same fixed seeds ----------

JUDGE = "experiments/answering/judge_answers"
COMPLETENESS = "experiments/retrieval/completeness"
AUTHORS = "experiments/retrieval/compare_with_authors"
BATCH_FILES = ["batch_*.txt", "key.json"]

# (command, the folder it writes in, the names of the files it writes there). Round 6 has no maker here.
BATCH_MAKERS = (
    [([f"{JUDGE}/make_answer_batches.py", str(n)], f"{JUDGE}/round{n}", BATCH_FILES) for n in [1, 2, 3, 4]]
    + [([f"{JUDGE}/make_full_batches.py"], f"{JUDGE}/round5", BATCH_FILES)]
    + [([f"{COMPLETENESS}/make_batches.py", source], f"{COMPLETENESS}/{source}", BATCH_FILES + ["auto_labels.json"])
       for source in TALLY_SOURCES]
    + [(["experiments/enrichment/evaluation/make_reading_pack.py"], "experiments/enrichment/evaluation",
        ["reading_pack.md", "reading_key.json"])]
)


def committed_files(folder, patterns):
    """The committed files of a folder that match the patterns, as paths from the repo root."""
    found = []
    for pattern in patterns:
        found += sorted(str(path.relative_to(ROOT)) for path in (ROOT / folder).glob(pattern))
    return found


def batch_id(command):
    """A short test name: the script and its argument, for example make_batches-md_plain."""
    return "-".join([Path(command[0]).stem] + command[1:])


@pytest.mark.parametrize("command, folder, patterns", BATCH_MAKERS, ids=[batch_id(c) for c, _, _ in BATCH_MAKERS])
def test_batch_maker_writes_the_committed_batches(copy_root, command, folder, patterns):
    outputs = committed_files(folder, patterns)
    if not outputs:
        pytest.skip(f"no committed batches in {folder}")
    run_and_compare(copy_root, command, outputs)
    # And nothing more: no batch that is not committed.
    written = []
    for pattern in patterns:
        written += sorted(str(path.relative_to(copy_root)) for path in (copy_root / folder).glob(pattern))
    assert written == outputs


OLD_RUNS_COMMIT = "581fda5"      # the three older runs without the company filter, kept in git history
OLD_RUNS = ["plain_chunks_top5.json", "chunks_with_path_top5.json", "enriched_chunks_reranked_top5.json"]


@pytest.mark.parametrize("round_number", ["1", "2"])
def test_compare_with_authors_batches_are_the_committed_ones(copy_root, round_number):
    """make_judge_batches.py also reads three older runs from git history and the authors' runs from
    the benchmark clone (input/), so it runs only where both are there."""
    if not (ROOT / "input" / ".git").exists():
        pytest.skip("no benchmark clone in input/")
    old = copy_root / "data" / "retrieval" / "no_company_filter"
    old.mkdir(parents=True, exist_ok=True)
    for name in OLD_RUNS:
        show = subprocess.run(["git", "-C", str(ROOT), "show",
                               f"{OLD_RUNS_COMMIT}:data/retrieval/no_company_filter/{name}"], capture_output=True)
        if show.returncode != 0:
            pytest.skip(f"commit {OLD_RUNS_COMMIT} is not in this clone")
        (old / name).write_bytes(show.stdout)
    folder = f"{AUTHORS}/round{round_number}"
    run_and_compare(copy_root, [f"{AUTHORS}/make_judge_batches.py", round_number], committed_files(folder, BATCH_FILES))


# ---------- merge.py: its files are not committed, so check what it writes ----------

ENRICHMENT = "experiments/enrichment"
MERGE_MODELS = ["Mistral-Small-3.2-24B-Instruct-2506", "Qwen2.5-32B-Instruct", "Qwen2.5-7B-Instruct", "Qwen3-32B"]


def test_merge_joins_the_three_results_of_every_model(copy_root):
    run = subprocess.run([sys.executable, f"{ENRICHMENT}/merged_enriched_chunks/merge.py"],
                         capture_output=True, text=True, cwd=copy_root)
    assert run.returncode == 0, run.stderr[-2000:]
    merged = copy_root / ENRICHMENT / "merged_enriched_chunks"
    for model in MERGE_MODELS:
        info = json.loads((merged / model / "merge_info.json").read_text())
        assert info["chunks"] == info["complete_chunks"] == 50 and info["ids_not_in_chunk_files"] == []

        # One merged chunk: the original chunk, with the fields of the three result files.
        document = sorted((merged / model).glob("*/md/*.json"))[0]
        relative = document.relative_to(merged / model)
        chunk = json.loads(document.read_text())[0]
        assert list(chunk["enrichment"]) == ["summary", "questions", "keywords", "related_words",
                                             "dropped_keywords", "dropped_related_words"]
        assert chunk["missing"] == []

        def result(folder):
            items = json.loads((copy_root / ENRICHMENT / folder / model / relative).read_text())
            return next(item for item in items if item["id"] == chunk["id"])

        assert chunk["enrichment"]["summary"] == result("summary_and_questions_enrichment")["summary"]
        assert chunk["enrichment"]["keywords"] == result("keyword_enrichment")["keywords"]
        assert chunk["enrichment"]["related_words"] == result("related_words_enrichment")["related_words"]
        original = json.loads((ROOT / "output" / "chunks" / relative).read_text())
        assert chunk["text"] == next(c for c in original if c["id"] == chunk["id"])["text"]
