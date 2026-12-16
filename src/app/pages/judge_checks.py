"""The judge page: how stable the published judge is, how labels become scores, and any fresh judge
runs (the committed answers judged again with another model) next to the published judge."""

import json

from src.app import charts
from src.app.judge import CLAUDE_JUDGES, RUNS
from src.app.layout import esc, figure, number, page, section, table, tile
from src.app.pages.common import LABEL_NAME, LABEL_SYMBOL, LABELS

POINTS_OF = {"correct": "1", "partly": "0.5", "no_answer": "0", "wrong": "0"}
# What each label means, in short (the judge's full rules: experiments/answering/judge_answers/judge_prompt.md).
MEANING = {"correct": "gives the main facts and nothing that contradicts them",
           "partly": "gets part right but leaves out a main part, or also says something that contradicts the facts",
           "no_answer": "says the documents do not hold the answer and gives none of the main facts",
           "wrong": "contradicts the facts, is about another item, or gives none of the main facts"}
KIND_ORDER = {"all": 0, "model": 1, "chunks": 2}


def checks_section(answers):
    """Three numbers on how often the judge gives the same label again."""
    checks = answers["judge_checks"]
    tiles = []
    for key, what in [("repeats_same", "same label when a question was judged again in the next batch"),
                      ("anchors_correct_kept", "of earlier 'correct' labels kept when judged again"),
                      ("anchors_other_kept", "of earlier other labels kept when judged again")]:
        same, total = checks[key]
        tiles.append(tile(f"{100 * same / total:.1f}%", what, f"{same:,} of {total:,} answers"))
    same, total = checks["repeats_same"]
    return section(
        f"The judge is stable: it gives the same label {100 * same / total:.0f}% of the time when it reads an "
        "answer again",
        "Checks from the last judging round: 2 questions per batch were judged again in the next batch, and "
        "answers judged in earlier rounds were mixed in ('anchors'). These show the judge is consistent, "
        "not that it is right: no person has checked its labels.",
        '<div class="tiles">' + "".join(tiles) + "</div>")


def scoring_section():
    """The four labels and the points each gives."""
    rows = []
    for label in LABELS:
        rows.append([f"{LABEL_SYMBOL[label]} {LABEL_NAME[label]}", MEANING[label], POINTS_OF[label]])
    content = (table(["Label", "The answer…", "Points"], rows, 2)
               + "<p>A score is the average points × 100. The judge (Claude Sonnet) read the question, its type, "
                 "the benchmark's supporting facts and the answers of one question together, shuffled and without "
                 "the model names, and gave every answer one label. The answer models never judged themselves.</p>")
    return section("Each answer gets one of four labels, and the labels become a score out of 100", "", content)


def read_runs():
    """The fresh judge runs saved in output/judge_runs/<judge>/scores.json, newest folder name order."""
    if not RUNS.exists():
        return []
    runs = []
    for path in sorted(RUNS.glob("*/scores.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue                                  # a run being written right now; it shows next time
    return runs


def run_html(run):
    """One fresh run: published and fresh scores side by side, and how often the two labels agree."""
    rows = []
    table_rows = []
    ordered = sorted(run["rows"], key=lambda r: (KIND_ORDER.get(r["kind"], 3), r["name"]))
    for r in ordered:
        name = "All answers" if r["kind"] == "all" else r["name"]
        rows.append({"label": name, "values": {"published": r["published"], "fresh": r["fresh"]},
                     "text": f"same label {number(r['same_label'], 0)}%", "bold": r["kind"] == "all",
                     "tip": f"{name}: published judge {number(r['published'])}, {run['judge']} {number(r['fresh'])}, "
                            f"same label for {number(r['same_label'])}% of answers"})
        table_rows.append([r["kind"], name, number(r["published"]), number(r["fresh"]), number(r["same_label"])])
    series = [("published", "published judge", "c-reference"), ("fresh", run["judge"], "c-accent")]
    chart = charts.dumbbell_chart(rows, series, 0, 100, [0, 20, 40, 60, 80, 100],
                                  f"Published judge and {run['judge']}", label_width=170, value_width=150)
    numbers = table(["Group", "Name", "Published score", "Fresh score", "Same label %"], table_rows, 2)
    key = charts.legend([("published judge (Claude Sonnet)", "c-reference"), (f"fresh: {run['judge']}", "c-accent")])
    skipped = f", {len(run['skipped'])} skipped" if run.get("skipped") else ""
    return (f"<h3>{esc(run['judge'])}: {run['questions']} questions{esc(skipped)}</h3>"
            + figure(chart, numbers, key))


def fresh_section():
    """Fresh judge runs, or how to start one."""
    commands = ('<pre class="command">cp .env.example .env              # then fill in JUDGE_MODEL (and the key for Claude)\n'
                'docker compose run --build --rm --service-ports app --fresh-judge\n'
                'python -m src.app --fresh-judge          # the same without Docker</pre>')
    judges = ", ".join(f"<code>{esc(name)}</code>" for name in CLAUDE_JUDGES)
    how = (f"<p>Pick a judge: {judges} (put your Anthropic API key in <code>.env</code> as "
           "<code>ANTHROPIC_API_KEY</code>), or <code>ollama:&lt;model&gt;</code> for a model in a local Ollama. "
           "Write it in <code>.env</code> as <code>JUDGE_MODEL</code>, or after <code>--fresh-judge</code>. "
           "The run judges the committed answers of a fixed sample of questions (100 unless "
           "<code>JUDGE_QUESTIONS</code> or <code>--questions</code> says otherwise), saves after every question, "
           "and shows up here when the page is opened again.</p>" + commands)
    runs = read_runs()
    if not runs:
        return section("Judge the answers again with another model", "No fresh run yet.", how)
    return section(
        "Fresh judge runs next to the published judge",
        "The committed answers judged again by another model, on the same sample of questions. The grey dot is "
        "the published judge on those questions, the blue dot the fresh judge.",
        "".join(run_html(run) for run in runs) + "<h3>Start another run</h3>" + how)


def build(results):
    """The judge page."""
    answers = results["answers"]
    total = len(answers["answer_sets"]) * answers["winners"]["overall"][0]["n"]
    lede = (f"Every one of the {total:,} answers was labelled by an LLM judge against the benchmark's supporting "
            "facts. Here is how stable that judge is, how its labels become scores, and how to check it with "
            "another judge of your choice.")
    body = checks_section(answers) + scoring_section() + fresh_section()
    return page("/judge", "Judge", "Judge", "How far to trust the scores", lede, body)
