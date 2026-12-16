"""Negative tests for the experiment scripts: the checks that stop a script, or warn, on bad input.

The scripts built from functions (final_score.py, score_rules.py, merge.py and the two batch
makers) are called directly, pointed at temporary folders. The scripts that run from top to bottom
(tally.py, winners_by_category.py, score_seven_models.py, score_answers.py, make_reading_pack.py)
run on a temporary copy of their own folder with one input file broken on purpose; the rest of
the project is linked and only read. The repo is never written to.
"""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVALUATION = ROOT / "experiments" / "enrichment" / "evaluation"
JUDGE = "experiments/answering/judge_answers"
COMPLETENESS = "experiments/retrieval/completeness"
LINKED = ["output", "input", "src", "default.yaml"]

# The two scoring scripts of the enrichment trial import nothing but each other's neighbours.
sys.path.insert(0, str(EVALUATION))
import final_score   # noqa: E402
import score_rules   # noqa: E402


def load_script(relative_path):
    """Import one experiment script by its path. Only its definitions run: its work is in main()."""
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge = load_script("experiments/enrichment/merged_enriched_chunks/merge.py")
answer_batches = load_script(f"{JUDGE}/make_answer_batches.py")
judge_batches = load_script("experiments/retrieval/compare_with_authors/make_judge_batches.py")


# ---- helpers ------------------------------------------------------------------------------------

def copy_of(folder, tmp_path):
    """A temporary project folder in which only `folder` is a real copy; everything else is linked."""
    root = tmp_path / "repo"
    root.mkdir()
    for name in LINKED:
        if (ROOT / name).exists():
            (root / name).symlink_to(ROOT / name)
    # Walk down to the folder: each level is a real folder whose other entries are links.
    parts = Path(folder).parts
    source, here = ROOT, root
    for depth, part in enumerate(parts):
        source, here = source / part, here / part
        if depth == len(parts) - 1:
            shutil.copytree(source, here, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            here.mkdir()
            for entry in source.iterdir():
                if entry.name != parts[depth + 1]:
                    (here / entry.name).symlink_to(entry)
    return root


def edit_json(path, change):
    """Read a JSON file, let `change` edit the data, and write it back."""
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def run_script(root, command):
    return subprocess.run([sys.executable] + command, capture_output=True, text=True, cwd=root)


needs_answers = pytest.mark.skipif(not (ROOT / "output" / "answers").exists(), reason="no output/answers")


# ============================================================================
# GROUP 1: final_score.py, the reading scores of the enrichment trial
# ============================================================================

FULL_MARKS = {question: 2 for question in final_score.ALL_QUESTIONS}
KEY = {"chunk_1": {"A": "m1", "B": "m2", "C": "m3", "D": "m4"},
       "chunk_2": {"A": "m2", "B": "m1", "C": "m4", "D": "m3"}}


def full_scores(chunk_ids):
    """Every chunk scored 2 on every question, for every letter."""
    return {cid: {letter: dict(FULL_MARKS) for letter in "ABCD"} for cid in chunk_ids}


def test_a_reading_that_is_not_finished_stops_before_the_key_is_used():
    with pytest.raises(SystemExit, match="1 of 2 chunks are scored"):
        final_score.check_scores(full_scores(["chunk_1"]), KEY)


def test_a_letter_without_scores_and_a_score_out_of_range_are_both_named():
    scores = full_scores(["chunk_1", "chunk_2"])
    del scores["chunk_1"]["B"]
    scores["chunk_2"]["C"]["Ka"] = 3
    with pytest.raises(SystemExit) as stop:
        final_score.check_scores(scores, KEY)
    message = str(stop.value)
    assert message.startswith("2 problems in reading_scores.json")
    assert "chunk_1 B: no scores" in message and "chunk_2 C Ka: 3 (must be 0, 1 or 2)" in message


def test_a_score_below_2_without_a_reason_is_counted():
    scores = full_scores(["chunk_1", "chunk_2"])
    scores["chunk_1"]["A"]["Sa"] = 1                                   # no reason written down
    scores["chunk_2"]["D"]["Rb"] = 0
    scores["chunk_2"]["D"]["reasons"] = {"Rb": "not related"}          # this one has its reason
    assert final_score.check_scores(scores, KEY) == 1


def test_final_score_stops_when_the_reading_is_not_done(monkeypatch, tmp_path):
    monkeypatch.setattr(final_score, "HERE", tmp_path)
    with pytest.raises(SystemExit, match="reading_scores.json is not there yet"):
        final_score.main()


def test_final_score_warns_about_a_missing_rules_score_and_a_missing_reason(monkeypatch, tmp_path, capsys):
    for name in ["reading_scores.json", "reading_key.json", "rules_scores.json"]:
        shutil.copy(EVALUATION / name, tmp_path / name)
    # One model without its rules score.
    rules = json.loads((tmp_path / "rules_scores.json").read_text())
    model = next(iter(rules))
    rules[model]["rules_score"] = None
    (tmp_path / "rules_scores.json").write_text(json.dumps(rules))
    # One more score below 2 without its reason.
    scores = json.loads((tmp_path / "reading_scores.json").read_text())
    key = json.loads((tmp_path / "reading_key.json").read_text())
    before = final_score.check_scores(scores, key)
    block, question = next((block, question) for chunk in scores.values() for block in chunk.values()
                           for question in block.get("reasons", {}) if block[question] < 2)
    del block["reasons"][question]
    (tmp_path / "reading_scores.json").write_text(json.dumps(scores))

    monkeypatch.setattr(final_score, "HERE", tmp_path)
    final_score.main()
    out = capsys.readouterr().out
    assert "The rules score is missing for some models" in out
    assert f"WARNING: {before + 1} scores below 2 have no reason written down." in out
    assert json.loads((tmp_path / "final_scores.json").read_text())[model]["final_score"] is None


# ============================================================================
# GROUP 2: score_rules.py, the rule checks of the enrichment trial
# ============================================================================

CHUNK = {"id": "c1", "text": "The boot holds 400 litres.", "path": "Guide > Cargo"}


@pytest.mark.parametrize("check, result, rules", [
    (score_rules.check_summary_and_questions, None, ["Q1", "S1"]),
    (score_rules.check_summary_and_questions, {"error": "bad reply"}, ["Q1", "S1"]),
    (score_rules.check_keywords, {"keywords": "not a list"}, ["K1"]),
    (score_rules.check_related_words, {"error": "bad reply"}, ["R1"]),
], ids=["summary-missing", "summary-bad", "keywords-bad", "related-bad"])
def test_a_missing_or_bad_reply_fails_its_first_rule_once_and_nothing_more(check, result, rules):
    tally = score_rules.Tally("m1")
    if check is score_rules.check_related_words:
        check(tally, CHUNK, result, {})
    else:
        check(tally, CHUNK, result)
    assert sorted(tally.counts) == rules
    assert all(counts == [0, 1] for counts in tally.counts.values())
    assert {failure["what"] for failure in tally.failures} == {"missing" if result is None else "bad reply"}


def test_think_tags_is_none_before_a_run(monkeypatch, tmp_path):
    monkeypatch.setattr(score_rules, "ENRICH", tmp_path)
    assert score_rules.think_tags("keyword_enrichment", "Qwen3-32B") is None


def test_score_rules_leaves_the_score_of_a_model_without_results_empty(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(score_rules, "MODELS", ["Qwen3-32B", "No-Such-Model"])
    monkeypatch.setattr(score_rules, "OUT_DIR", tmp_path)
    score_rules.main()
    assert "Some fields have no results yet" in capsys.readouterr().out
    scores = json.loads((tmp_path / "rules_scores.json").read_text())
    assert scores["No-Such-Model"]["rules_score"] is None and scores["Qwen3-32B"]["complete"]


# ============================================================================
# GROUP 3: tally.py, the completeness verdicts
# ============================================================================


@needs_answers
def test_tally_lists_every_problem_with_the_judges_labels(tmp_path):
    root = copy_of(COMPLETENESS, tmp_path)
    folder = root / COMPLETENESS / "md_plain"
    (folder / "labels_3.json").unlink()                                       # a batch with no labels

    def drop_a_question(labels):
        labels.pop(next(iter(labels)))

    def label_a_passage_that_is_not_there(labels):
        facts = labels[next(iter(labels))]
        facts["P99"] = facts.pop(next(iter(facts)))

    edit_json(folder / "labels_2.json", drop_a_question)
    edit_json(folder / "labels_4.json", label_a_passage_that_is_not_there)
    run = run_script(root, [f"{COMPLETENESS}/tally.py", "md_plain"])
    assert "batch 3: no labels file" in run.stdout
    assert "batch 2: questions differ" in run.stdout
    assert "instead of" in run.stdout and "P99" in run.stdout


# ============================================================================
# GROUP 4: the answer judge's scripts (rounds 5 and 6)
# ============================================================================


def read_key(root, round_number):
    return json.loads((root / JUDGE / f"round{round_number}" / "key.json").read_text())


def first_question_with_answers(key):
    """The first new question of batch 1 that has answers to judge, and its first answer id."""
    qid = next(q for q in key["batches"][0]["new"] if key["questions"][q]["answers"])
    return qid, next(iter(key["questions"][qid]["answers"]))


@needs_answers
def test_winners_stops_on_a_question_without_labels(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    qid = read_key(root, 5)["batches"][0]["new"][0]
    edit_json(root / JUDGE / "round5" / "labels_1.json", lambda labels: labels.pop(qid))
    run = run_script(root, [f"{JUDGE}/winners_by_category.py"])
    assert run.returncode == 1 and f"labels_1.json has no {qid}" in run.stderr


@needs_answers
def test_winners_stops_on_a_label_that_is_not_one_of_the_four(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    qid, aid = first_question_with_answers(read_key(root, 5))
    edit_json(root / JUDGE / "round5" / "labels_1.json", lambda labels: labels[qid].update({aid: "great"}))
    run = run_script(root, [f"{JUDGE}/winners_by_category.py"])
    assert run.returncode == 1 and f"has no good label for {qid} {aid}" in run.stderr


@needs_answers
def test_winners_stops_on_a_question_with_answers_in_no_batch(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    qid, _ = first_question_with_answers(read_key(root, 5))
    edit_json(root / JUDGE / "round5" / "key.json", lambda key: key["batches"][0]["new"].remove(qid))
    run = run_script(root, [f"{JUDGE}/winners_by_category.py"])
    assert run.returncode == 1 and f"{qid} has answers to judge but is in no batch" in run.stderr


@needs_answers
def test_seven_models_stops_on_a_label_that_is_not_one_of_the_four(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    qid, aid = first_question_with_answers(read_key(root, 6))
    edit_json(root / JUDGE / "round6" / "labels_1.json", lambda labels: labels[qid].update({aid: "great"}))
    run = run_script(root, [f"{JUDGE}/score_seven_models.py"])
    assert run.returncode == 1 and "bad label 'great' for" in run.stderr and qid in run.stderr


@needs_answers
def test_seven_models_stops_when_an_answer_gets_two_labels(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    key = read_key(root, 6)
    qid, aid = first_question_with_answers(key)
    name = key["questions"][qid]["answers"][aid][0]
    # The same answer also listed as a copy of an old answer: it would get a second label.
    edit_json(root / JUDGE / "round6" / "key.json", lambda key: key["questions"][qid]["reused"].update({name: "correct"}))
    run = run_script(root, [f"{JUDGE}/score_seven_models.py"])
    assert run.returncode == 1 and f"{name} {qid} got two labels" in run.stderr


@needs_answers
def test_seven_models_stops_when_round_5_and_6_have_different_questions(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    key = read_key(root, 6)
    in_batches = {q for batch in key["batches"] for q in batch["new"]} | {b["repeat"] for b in key["batches"]}
    unbatched = [q for q in key["questions"] if q not in in_batches]
    if not unbatched:
        pytest.skip("every round 6 question is in a batch")
    edit_json(root / JUDGE / "round6" / "key.json", lambda key: key["questions"].pop(unbatched[0]))
    run = run_script(root, [f"{JUDGE}/score_seven_models.py"])
    assert run.returncode == 1 and "round 5 and round 6 do not have the same questions" in run.stderr


@needs_answers
def test_seven_models_stops_when_an_answer_set_has_no_label(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    key = read_key(root, 6)
    qid = next(q for q, record in key["questions"].items() if record["no_answer"])
    name = key["questions"][qid]["no_answer"][0]
    edit_json(root / JUDGE / "round6" / "key.json", lambda key: key["questions"][qid]["no_answer"].remove(name))
    run = run_script(root, [f"{JUDGE}/score_seven_models.py"])
    assert run.returncode == 1 and f"{name} has no label for 1 questions, e.g. ['{qid}']" in run.stderr


@needs_answers
def test_winners_stops_when_an_answer_set_has_no_label(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    key = read_key(root, 5)
    qid = next(q for batch in key["batches"] for q in batch["new"] if key["questions"][q]["no_answer"])
    name = key["questions"][qid]["no_answer"][0]
    edit_json(root / JUDGE / "round5" / "key.json", lambda key: key["questions"][qid]["no_answer"].remove(name))
    run = run_script(root, [f"{JUDGE}/winners_by_category.py"])
    assert run.returncode == 1 and f"{name} has no label for 1 questions, e.g. ['{qid}']" in run.stderr


@needs_answers
def test_seven_models_stops_when_a_model_has_fewer_than_12_answer_sets(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    name = read_key(root, 6)["answer_sets"][0]

    def forget_the_set(key):
        # The answer set is gone from the key, as if its answers were never made.
        key["answer_sets"].remove(name)
        for record in key["questions"].values():
            for names in record["answers"].values():
                if name in names:
                    names.remove(name)
            record["reused"].pop(name, None)
            if name in record["no_answer"]:
                record["no_answer"].remove(name)

    edit_json(root / JUDGE / "round6" / "key.json", forget_the_set)
    run = run_script(root, [f"{JUDGE}/score_seven_models.py"])
    assert run.returncode == 1 and "does not have 12 answer sets" in run.stderr


@needs_answers
def test_score_answers_leaves_out_a_round_that_is_not_judged_yet(tmp_path):
    root = copy_of(JUDGE, tmp_path)
    (root / JUDGE / "round4" / "key.json").unlink()
    run = run_script(root, [f"{JUDGE}/score_answers.py"])
    assert run.returncode == 0, run.stderr[-2000:]
    scores = json.loads((root / JUDGE / "scores.json").read_text())
    committed = json.loads((ROOT / JUDGE / "scores.json").read_text())
    assert scores != committed                       # round 4's answer sets are left out of the scores


# ============================================================================
# GROUP 5: merge.py, which joins the three enrichment results of every model
# ============================================================================


@pytest.fixture
def merge_folders(monkeypatch, tmp_path):
    """merge.py pointed at empty result, chunk and output folders under tmp_path."""
    enrich, chunks, out = tmp_path / "enrichment", tmp_path / "chunks", tmp_path / "merged"
    enrich.mkdir()
    monkeypatch.setattr(merge, "ENRICH", enrich)
    monkeypatch.setattr(merge, "CHUNKS_DIR", chunks)
    monkeypatch.setattr(merge, "HERE", out)
    return enrich, chunks, out


def test_merge_stops_when_no_folder_has_results(merge_folders, capsys):
    merge.main()
    assert "no results found in the three folders, nothing to merge" in capsys.readouterr().out
    assert not merge_folders[2].exists()                             # nothing written


def test_merge_marks_what_is_missing_and_names_what_it_skipped(merge_folders, capsys):
    enrich, chunks, out = merge_folders
    document = "Acme/md/guide.json"
    write_json(chunks / document, [{"id": "c1", "text": "One."}, {"id": "c2", "text": "Two."}])
    # Summaries: c1 fine, c2 a bad reply. Keywords: c1 only, plus an id that no chunk file has,
    # and a document whose chunk file is gone. Related words: no folder at all.
    write_json(enrich / "summary_and_questions_enrichment" / "m1" / document,
               [{"id": "c1", "summary": "S", "questions": ["Q?"]}, {"id": "c2", "error": "bad reply"}])
    write_json(enrich / "keyword_enrichment" / "m1" / document,
               [{"id": "c1", "keywords": ["k"], "dropped_keywords": []}, {"id": "c9", "keywords": ["x"]}])
    write_json(enrich / "keyword_enrichment" / "m1" / "Acme" / "md" / "gone.json", [{"id": "g1", "keywords": ["y"]}])
    merge.main()

    printed = capsys.readouterr().out
    assert "WARNING: no chunk file for Acme/md/gone.json, skipped" in printed
    assert "WARNING: 1 result ids are not in the chunk files" in printed
    info = json.loads((out / "m1" / "merge_info.json").read_text())
    assert (info["documents"], info["chunks"], info["complete_chunks"]) == (1, 2, 0)
    assert info["ids_not_in_chunk_files"] == ["c9"]
    assert info["missing"] == {"summary and questions": {"no result": 0, "bad reply": 1},
                               "keywords": {"no result": 1, "bad reply": 0},
                               "related words": {"no result": 2, "bad reply": 0}}
    c1, c2 = json.loads((out / "m1" / document).read_text())
    assert c1["missing"] == ["related words: no result"]
    assert c1["enrichment"]["summary"] == "S" and c1["enrichment"]["related_words"] is None
    assert c2["missing"] == ["summary and questions: bad reply", "keywords: no result", "related words: no result"]
    assert set(c2["enrichment"].values()) == {None}                  # None: nothing usable, not "the model gave none"


# ============================================================================
# GROUP 6: make_reading_pack.py, the blind reading pack of the enrichment trial
# ============================================================================


def test_the_reading_pack_shows_missing_results_bad_replies_and_fields_without_results(tmp_path):
    root = copy_of("experiments/enrichment", tmp_path)
    enrich = root / "experiments" / "enrichment"
    first, second = json.loads((enrich / "sample50.json").read_text())["chunks"][:2]
    keywords = enrich / "keyword_enrichment" / "Qwen3-32B"

    def drop_first(results):
        results.remove(next(r for r in results if r["id"] == first["id"]))

    def spoil_second(results):
        next(r for r in results if r["id"] == second["id"])["error"] = "bad reply"

    edit_json(keywords / first["file"], drop_first)
    edit_json(keywords / second["file"], spoil_second)
    shutil.rmtree(enrich / "related_words_enrichment")
    run = run_script(root, ["experiments/enrichment/evaluation/make_reading_pack.py"])
    assert run.returncode == 0, run.stderr
    pack = (enrich / "evaluation" / "reading_pack.md").read_text()
    assert pack.count("(missing)") == 1 and pack.count("(bad reply, nothing usable)") == 1
    assert pack.count("(no results yet)") == 50                      # related words, in each of the 50 chunks
    assert "fields still waiting: related_words" in run.stdout


# ============================================================================
# GROUP 7: the batch makers' own checks
# ============================================================================


@pytest.mark.parametrize("arguments", [[], ["no_such_source"], ["md_plain", "md_plain"]],
                         ids=["no-source", "unknown-source", "two-sources"])
def test_the_completeness_batch_maker_says_how_to_call_it(tmp_path, arguments):
    # Only the script is copied, to its own place in an empty project: it must stop before it reads
    # or writes anything.
    folder = tmp_path / COMPLETENESS
    folder.mkdir(parents=True)
    script = shutil.copy(ROOT / COMPLETENESS / "make_batches.py", folder)
    run = subprocess.run([sys.executable, script] + arguments, capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 1 and "usage: make_batches.py" in run.stderr and "md_plain" in run.stderr
    assert sorted(path.name for path in folder.iterdir()) == ["make_batches.py"]


@pytest.mark.parametrize("labels, fault", [
    ({"a1": "correct", "a3": "wrong"}, "q1 a2"),                       # an answer without a label
    ({"a1": "correct", "a2": "partly", "a3": "great"}, "q1 a3"),       # an anchor with a label not of the four
], ids=["missing-label", "bad-anchor-label"])
def test_answer_batches_stop_on_a_label_that_is_missing_or_odd(tmp_path, labels, fault):
    key = {"batches": [["q1"]],
           "questions": {"q1": {"answers": {"a1": ["s1"], "a2": ["s2"]}, "anchors": {"a3": "correct"}}}}
    write_json(tmp_path / "labels_1.json", {"q1": labels})
    with pytest.raises(SystemExit, match=f"labels_1.json has no good label for {fault}"):
        answer_batches.read_labels(tmp_path, key)


def test_answer_batches_mark_cut_off_answers_and_stop_on_a_missing_answer(monkeypatch, tmp_path):
    write_json(tmp_path / "md" / "m1" / "plain_answers.json", {"answers": [
        {"id": "q1", "answer": "Yes.", "finish_reason": "stop"},
        {"id": "q2", "answer": "The list goes on and", "finish_reason": "length"}]})
    monkeypatch.setattr(answer_batches, "ANSWERS", tmp_path)
    answers, cut_off = answer_batches.load_answers(["md/m1/plain"], ["q1", "q2"])
    assert answers["md/m1/plain"]["q1"] == "Yes." and cut_off["md/m1/plain"] == {"q1": False, "q2": True}
    with pytest.raises(SystemExit, match="md/m1/plain has no answer for 1 of the questions"):
        answer_batches.load_answers(["md/m1/plain"], ["q1", "q2", "q3"])


def test_judge_batches_stop_on_a_chunk_without_a_label(tmp_path):
    key = {"batches": [["q1"]], "questions": {"q1": {"chunks": ["c1", "c2"]}}}
    write_json(tmp_path / "labels_1.json", {"q1": {"c1": True}})
    with pytest.raises(SystemExit, match="labels_1.json has no label for q1 c2"):
        judge_batches.read_labels(tmp_path, key)


def test_judge_batches_find_the_full_chunk_of_a_preview_or_stop():
    company = next(iter(judge_batches.CHUNK_FILE_START))
    start = judge_batches.CHUNK_FILE_START[company]
    chunks = {(start, "guide.json"): ["Another chunk.", "The boot holds 400 litres."]}
    assert judge_batches.find_full_text(chunks, company, "guide.json", "The boot holds...") == "The boot holds 400 litres."
    with pytest.raises(SystemExit, match="No full chunk found for: The roof holds"):
        judge_batches.find_full_text(chunks, company, "guide.json", "The roof holds...")
