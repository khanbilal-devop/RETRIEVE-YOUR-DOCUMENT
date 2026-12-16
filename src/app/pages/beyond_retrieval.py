"""The 'beyond retrieval' page: answers whose top 5 chunks held every fact. Retrieval did its job there,
so what is left is the model: its score, the gap between two models on the very same chunks, what it
does with part of the facts, the question types that stay hard, and three worked examples."""

import re

from src.app import charts
from src.app.layout import esc, figure, is_tie, number, page, section, signed, span, table
from src.app.pages.common import (CHUNKS, LABEL_NAME, LABEL_SYMBOL, LABELS, MODELS, VERDICT_NAME, VERDICTS,
                                  shares_text)


def models_section(joined):
    """The hero chart: each model's score when every fact was retrieved."""
    by_model = joined["complete_by_model"]
    ranked = sorted(MODELS, key=lambda m: -by_model[m]["score"])
    rows = []
    table_rows = []
    for model in ranked:
        s = by_model[model]
        interval = span(s["low"], s["high"])
        rows.append({"label": model, "value": s["score"], "low": s["low"], "high": s["high"],
                     "text": f"{number(s['score'])}  ({interval})",
                     "tip": f"{model}, complete retrieval: score {number(s['score'])} (95% interval {interval}); "
                            f"{shares_text(s['shares'])}"})
        table_rows.append([model, number(s["score"]), interval] + [number(s["shares"].get(label, 0)) for label in LABELS])
    best, worst = by_model[ranked[0]]["score"], by_model[ranked[-1]]["score"]
    chart = charts.dot_chart(rows, 80, 100, [80, 85, 90, 95, 100], "Score with complete retrieval, by model",
                             label_width=170, value_width=170)
    numbers = table(["Model", "Score", "95% interval"] + [f"{LABEL_NAME[label].capitalize()} %" for label in LABELS],
                    table_rows)
    answers = by_model[ranked[0]]["answers"]
    return section(
        f"With every fact in hand, the models still range from {number(worst)} to {number(best)} points",
        f"Each model wrote {answers:,} answers whose top 5 chunks held every supporting fact, from the very same "
        "chunks as the other models (all chunk types and formats together), so they are compared on exactly the "
        "same material.",
        figure(chart, numbers))


def same_chunks_section(joined):
    """Two models on the very same complete chunks: the gap is the model, not the retrieval."""
    rows = []
    table_rows = []
    for pair in joined["same_chunk_gaps"]:
        gap = pair["all"]
        tie = is_tie(gap["low"], gap["high"])
        interval = span(gap["low"], gap["high"], True)
        rows.append({"label": f"{pair['a']} minus {pair['b']}", "sub": pair["what"], "value": gap["gap"],
                     "low": gap["low"], "high": gap["high"], "hollow": tie,
                     "text": f"{signed(gap['gap'])}  ({interval})" + (" tie" if tie else ""),
                     "tip": f"{pair['a']} minus {pair['b']} on the same complete chunks: {signed(gap['gap'])} "
                            f"points (95% interval {interval}), {gap['pairs']:,} answer pairs"})
        cells = []
        for chunks in CHUNKS:
            g = pair["by_chunks"][chunks]
            cells.append(f"{signed(g['gap'])} ({span(g['low'], g['high'], True)})")
        table_rows.append([f"{pair['a']} minus {pair['b']}", f"{signed(gap['gap'])} ({interval})"] + cells)
    chart = charts.dot_chart(rows, -2, 10, [-2, 0, 2, 4, 6, 8, 10], "Difference between two models on the same chunks",
                             fmt=lambda v: signed(v, 0), zero=0, zero_label="no difference",
                             label_width=290, value_width=170)
    numbers = table(["Models", "All chunk types", "Plain", "With path", "Enriched"], table_rows)
    return section(
        "On the very same chunks, a newer model answers better; a bigger model of the same generation barely does",
        "Points of the first model minus the second, counted only where both read the same complete chunks, "
        "with 95% intervals.",
        figure(chart, numbers))


def partial_section(joined):
    """Each model's score for complete, partial and missing retrieval."""
    by_verdict = joined["model_by_verdict"]
    rows = []
    for model in sorted(MODELS, key=lambda m: -by_verdict[m]["complete"]):
        rows.append([model] + [by_verdict[model][v] for v in VERDICTS])
    heat = charts.heat_table(["Model"] + [VERDICT_NAME[v] for v in VERDICTS], rows, 0, 100)
    partial = sorted(by_verdict[m]["partial"] for m in MODELS)
    return section(
        f"With only part of the facts, the models differ most: {number(partial[0])} to {number(partial[-1])} points",
        "Score of each model for each kind of retrieval (all chunk types and formats). Darker means a higher "
        "score. With some of the facts, the newer Qwen3 models still answer most of the question.",
        heat)


def question_types_section(joined):
    """Score by question type when every fact was retrieved."""
    rows = []
    table_rows = []
    for question_type, s in joined["complete_by_type"].items():
        interval = span(s["low"], s["high"])
        rows.append({"label": question_type, "sub": f"{s['questions']} questions", "value": s["score"],
                     "low": s["low"], "high": s["high"], "text": f"{number(s['score'])}  ({interval})",
                     "tip": f"{question_type}, complete retrieval: score {number(s['score'])} "
                            f"(95% interval {interval}) over {s['questions']} questions"})
        table_rows.append([question_type, str(s["questions"]), number(s["score"]), interval])
    chart = charts.dot_chart(rows, 50, 100, [50, 60, 70, 80, 90, 100], "Score with complete retrieval, by question type",
                             label_width=170, value_width=170)
    numbers = table(["Question type", "Questions", "Score", "95% interval"], table_rows)
    note = ""
    if "Temporal" in joined["complete_by_type"]:
        temporal = joined["complete_by_type"]["Temporal"]
        note = (f"Only {temporal['questions']} temporal questions had complete retrieval, so their interval is wide. "
                "Question types with fewer than 20 such questions are left out.")
    return section(
        "Comparing and reasoning about dates stay hard even when every fact is retrieved",
        "Score by the benchmark's question type, complete retrieval only, all models together.",
        figure(chart, numbers, note=note))


def tidy(text):
    """An answer without its outer spaces and with blank lines closed up, for showing."""
    return re.sub(r"\n\s*\n", "\n", text.strip())


def chip(label):
    """An answer label as a small coloured chip with its symbol."""
    return f'<span class="chip {esc(label)}">{LABEL_SYMBOL[label]} {esc(LABEL_NAME[label])}</span>'


def example_html(example):
    """One worked example: the question, the chunks that hold the facts, the 7 answers and a note."""
    chunks = []
    for chunk in example["chunks"]:
        chunks.append(f'<div class="chunk"><div class="path">{esc(chunk["path"])}</div>'
                      f'<pre>{esc(chunk["text"])}</pre></div>')
    answers = []
    for answer in example["answers"]:
        answers.append(f'<div class="answer"><div><div class="who">{esc(answer["model"])}</div>{chip(answer["label"])}</div>'
                       f'<div class="said">{esc(tidy(answer["text"]))}</div></div>')
    return (f'<article class="example"><h3>{esc(example["title"])}</h3>'
            f'<p class="meta">{esc(example["id"])} · {esc(example["type"])} question · {esc(example["company"])} · '
            "Markdown, enriched chunks</p>"
            f'<p class="question">{esc(example["question"])}</p>'
            f'<p class="note"><b>What it took:</b> {esc(example["note"])}</p>'
            '<div class="columns"><div><p class="heading">What every model read (the chunks with the facts)</p>'
            + "".join(chunks) + '</div><div><p class="heading">What each model answered</p>'
            + "".join(answers) + "</div></div></article>")


def examples_section(joined):
    """Three questions where every model had the facts and the answers still differ."""
    if not joined["examples"]:
        return ""
    return section(
        f"{len(joined['examples'])} questions where every model had the facts, and the answers still differ",
        "All 7 models read the same top 5 chunks, and the chunks shown here held the supporting facts. "
        "Labels are the judge's.",
        "".join(example_html(e) for e in joined["examples"]))


def build(results):
    """The 'beyond retrieval' page."""
    joined = results["joined"]
    share = 100 * joined["complete_answers"] / joined["all_answers"]
    lede = (f"Here we keep only the {joined['complete_answers']:,} answers ({share:.0f}%) whose top 5 chunks held every "
            "supporting fact. Retrieval did its job, so what still separates a good answer from a poor one is the "
            "model: reading a table under its heading, giving every fact, putting chunks together, comparing and "
            "working with dates.")
    body = (models_section(joined) + same_chunks_section(joined) + partial_section(joined)
            + question_types_section(joined) + examples_section(joined))
    return page("/beyond", "Beyond retrieval", "Beyond retrieval", "Complete chunks are not enough: the model "
                "still has to read them well", lede, body)
