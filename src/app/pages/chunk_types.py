"""The chunk-type page: how often each chunk type's retrieval held every fact, what the answers scored
for complete, partial and missing retrieval, and our retrieval next to the benchmark authors'."""

from src.app import charts
from src.app.layout import esc, figure, number, page, section, signed, table
from src.app.pages.common import (CHUNK_CLASS, CHUNK_TITLE, CHUNKS, FORMAT_NAME, FORMATS, LABEL_NAME, LABELS,
                                  SOURCE_FORMAT, VERDICT_NAME, VERDICT_SUB, VERDICTS, shares_text)

# Our three retrieval runs and the authors' two, as named in the retrieval comparison.
RETRIEVAL_RUNS = [("authors, normal chunks", "Authors, normal chunks", "c-reference"),
                  ("authors, fewer-token chunks", "Authors, fewer-token chunks", "c-reference"),
                  ("ours, plain", "Ours, plain", "c-plain"),
                  ("ours, with path", "Ours, with path", "c-path"),
                  ("ours, enriched (reranked)", "Ours, enriched", "c-enriched")]


def shares_section(joined):
    """The hero chart: how often the top 5 held every fact, some or none, for each chunk type."""
    panels = []
    for verdict in VERDICTS:
        values = {}
        tips = {}
        for chunks in CHUNKS:
            share = joined["chunks"][chunks]["verdicts"][verdict]["question_share"]
            values[chunks] = share
            tips[chunks] = f"{CHUNK_TITLE[chunks]}: {VERDICT_NAME[verdict].lower()} for {number(share)}% of questions"
        panels.append({"title": f"{VERDICT_NAME[verdict]}: {VERDICT_SUB[verdict]}", "values": values, "tips": tips})
    series = [(c, c, CHUNK_CLASS[c]) for c in CHUNKS]
    chart = charts.column_panels(panels, series, 80, [0, 20, 40, 60, 80], "Share of questions by retrieval verdict",
                                 fmt=lambda v: f"{v:.0f}%")
    rows = []
    for verdict in VERDICTS:
        rows.append([f"{VERDICT_NAME[verdict]} ({VERDICT_SUB[verdict]})"]
                    + [number(joined["chunks"][c]["verdicts"][verdict]["question_share"]) for c in CHUNKS])
    numbers = table(["Retrieval", "Plain %", "With path %", "Enriched %"], rows)
    plain = joined["chunks"]["plain"]["verdicts"]
    path = joined["chunks"]["with path"]["verdicts"]
    return section(
        f"With the heading path, the top 5 chunks hold every fact for {path['complete']['question_share']:.0f}% "
        f"of questions, against {plain['complete']['question_share']:.0f}% with plain chunks",
        "For each question, an LLM judged whether the 5 retrieved chunks held all of the benchmark's "
        "supporting facts, some of them or none. Share of the 1,071 questions, averaged over the 4 document formats.",
        figure(chart, numbers, charts.chunk_legend(),
               f"Missing facts fall from {plain['missing']['question_share']:.0f}% of questions with plain chunks "
               f"to {path['missing']['question_share']:.0f}% with the path."))


def score_by_verdict_section(joined):
    """Answer score for each kind of retrieval and chunk type: complete retrieval scores alike."""
    rows = []
    table_rows = []
    for verdict in VERDICTS:
        rows.append({"heading": f"{VERDICT_NAME[verdict]}: {VERDICT_SUB[verdict]}"})
        for chunks in CHUNKS:
            s = joined["chunks"][chunks]["verdicts"][verdict]
            interval = f"{number(s['low'])} to {number(s['high'])}"
            rows.append({"label": chunks, "value": s["score"], "low": s["low"], "high": s["high"],
                         "cls": CHUNK_CLASS[chunks], "text": f"{number(s['score'])}  ({interval})",
                         "tip": f"{CHUNK_TITLE[chunks]}, {verdict} retrieval: score {number(s['score'])} "
                                f"(95% interval {interval}) over {s['answers']:,} answers"})
            table_rows.append([VERDICT_NAME[verdict], chunks, f"{s['answers']:,}", number(s["score"]), interval])
    complete = [joined["chunks"][c]["verdicts"]["complete"]["score"] for c in CHUNKS]
    chart = charts.dot_chart(rows, 0, 100, [0, 20, 40, 60, 80, 100], "Answer score by retrieval verdict and chunk type",
                             label_width=150, value_width=170)
    numbers = table(["Retrieval", "Chunk type", "Answers", "Score", "95% interval"], table_rows, 2)
    return section(
        f"Once the facts are retrieved, the chunk type stops mattering: {number(min(complete))} to "
        f"{number(max(complete))} points for all three",
        "Score of all answers (7 models × 4 formats) for each kind of retrieval, with 95% intervals over "
        "the questions.",
        figure(chart, numbers, charts.chunk_legend()))


def equation_section(joined):
    """Why the chunk types differ: share of each kind of retrieval times its score, added up."""
    head = "".join(f'<th class="num">{esc(VERDICT_NAME[v])}</th>' for v in VERDICTS)
    rows = []
    totals = {}
    for chunks in CHUNKS:
        cells = []
        total = 0.0
        for verdict in VERDICTS:
            s = joined["chunks"][chunks]["verdicts"][verdict]
            points = s["question_share"] * s["score"] / 100
            total += points
            cells.append(f'<td class="num">{number(s["question_share"])}% × {number(s["score"])} = '
                         f'<b>{number(points)}</b></td>')
        totals[chunks] = total
        rows.append(f'<tr><th scope="row"><span class="swatch {CHUNK_CLASS[chunks]}"></span> {esc(chunks)}</th>'
                    + "".join(cells) + f'<td class="num"><b>{number(total)}</b></td></tr>')
    plain = joined["chunks"]["plain"]["verdicts"]["complete"]
    path = joined["chunks"]["with path"]["verdicts"]["complete"]
    from_complete = (path["question_share"] * path["score"] - plain["question_share"] * plain["score"]) / 100
    lead = round(totals["with path"], 1) - round(totals["plain"], 1)
    content = (f'<table><thead><tr><th>Chunk type</th>{head}<th class="num">Score</th></tr></thead>'
               f'<tbody>{"".join(rows)}</tbody></table>'
               f"<figcaption>Each cell: share of answers with that kind of retrieval × their score = the points it "
               f"adds. The path's {number(lead)}-point lead over plain chunks comes from complete retrievals "
               f"({signed(from_complete)}); partial and missing retrievals add {number(from_complete - lead)} fewer "
               "points, as fewer questions end up there.</figcaption>")
    return section(
        "So the chunk-type gap is a retrieval gap: plain chunks lose their points on the questions whose facts "
        "they fail to retrieve",
        "A chunk type's score is the sum, over the three kinds of retrieval, of how often it happened times "
        "how well the answers scored then.",
        content)


def labels_section(joined):
    """What the answers did for each kind of retrieval: correct, partly, no answer or wrong."""
    rows = []
    table_rows = []
    for chunks in CHUNKS:
        rows.append({"heading": CHUNK_TITLE[chunks]})
        for verdict in VERDICTS:
            s = joined["chunks"][chunks]["verdicts"][verdict]
            rows.append({"label": VERDICT_NAME[verdict], "sub": VERDICT_SUB[verdict], "shares": s["shares"],
                         "end": number(s["score"]),
                         "tip": f"{CHUNK_TITLE[chunks]}, {verdict} retrieval: {shares_text(s['shares'])}; "
                                f"score {number(s['score'])}"})
            table_rows.append([chunks, VERDICT_NAME[verdict], f"{s['answers']:,}"]
                              + [number(s["shares"].get(label, 0)) for label in LABELS] + [number(s["score"])])
    chart = charts.stacked_chart(rows, "Answer labels by retrieval verdict and chunk type")
    numbers = table(["Chunk type", "Retrieval", "Answers"] + [f"{LABEL_NAME[label].capitalize()} %" for label in LABELS]
                    + ["Score"], table_rows, 2)
    plain = joined["chunks"]["plain"]["verdicts"]["missing"]["shares"]
    richer = [joined["chunks"][c]["verdicts"]["missing"]["shares"]["wrong"] for c in ["with path", "enriched"]]
    return section(
        "When the facts are missing, plain chunks lead to 'no answer'; richer chunks lead to more wrong answers",
        f"With plain chunks and no facts retrieved, {plain['no_answer']:.0f}% of answers say they cannot answer "
        f"and {plain['wrong']:.0f}% are wrong. With the path or enrichment, wrong answers rise to "
        f"{min(richer):.0f}–{max(richer):.0f}%, likely because chunks from the right section look relevant even when "
        "they lack the fact. The number after each bar is the score.",
        figure(chart, numbers, charts.label_legend()))


def formats_section(completeness):
    """Share of complete retrievals for every format and chunk type."""
    by_format = {}
    for row in completeness:
        by_format.setdefault(SOURCE_FORMAT[row["source"]], {})[row["chunks"]] = row["complete"]
    rows = []
    values = []
    for format_name in FORMATS:
        if format_name not in by_format:
            continue
        cells = [by_format[format_name].get(c) for c in CHUNKS]
        values += [v for v in cells if v is not None]
        rows.append([FORMAT_NAME[format_name]] + cells)
    if not rows:
        return ""
    heat = charts.heat_table(["Format", "Plain", "With path", "Enriched"], rows, min(values), max(values),
                             fmt=lambda v: f"{v:.1f}%")
    plain = [r[1] for r in rows if r[1] is not None]
    path = [r[2] for r in rows if r[2] is not None]
    return section(
        f"The heading path makes retrieval complete in every format: {min(path):.0f}–{max(path):.0f}% "
        f"against {min(plain):.0f}–{max(plain):.0f}% for plain chunks",
        "Share of the 1,071 questions whose top 5 chunks held every supporting fact. Darker means more.",
        heat)


def authors_section(retrieval):
    """Our retrieval next to the benchmark authors' (100 questions, one judge for all)."""
    table_runs = retrieval["table"]
    rows = []
    for key, name, cls in RETRIEVAL_RUNS:
        if key not in table_runs:
            continue
        s = table_runs[key]
        rows.append({"label": name, "value": s["recall"], "cls": cls, "text": f"{s['recall']:.3f}",
                     "tip": f"{name}: recall {s['recall']:.3f}, precision {s['precision']:.3f}, "
                            f"MRR {s['mrr']:.3f}, NDCG {s['ndcg']:.3f}"})
    table_rows = []
    for name, s in table_runs.items():
        table_rows.append([name, f"{s['recall']:.3f}", f"{s['precision']:.3f}", f"{s['mrr']:.3f}",
                           f"{s['ndcg']:.3f}", str(s.get("useful", "–"))])
    chart = charts.bar_chart(rows, 1.0, [0, 0.2, 0.4, 0.6, 0.8, 1.0], "Recall at 5, ours and the authors'",
                             fmt=lambda v: f"{v:.1f}", label_width=220, value_width=80)
    numbers = table(["Run", "Recall", "Precision", "MRR", "NDCG", "Questions with a useful chunk"], table_rows)
    key = charts.legend([("the authors' runs", "c-reference")] + [(c, CHUNK_CLASS[c]) for c in CHUNKS])
    path = table_runs.get("ours, with path", {}).get("recall")
    authors = table_runs.get("authors, normal chunks", {}).get("recall")
    heading = "Our retrieval with the heading path ties the benchmark authors' best"
    if path is not None and authors is not None:
        heading += f" (recall {path:.2f} against {authors:.2f})"
    return section(
        heading,
        f"Recall at {retrieval['k']} on a sample of {retrieval['questions']} questions: the share of the expected "
        "passages found in the top 5. Both sides were judged again by the same LLM judge, without the company filter.",
        figure(chart, numbers, key,
               "The differences between our path or enriched runs and the authors' normal chunks are 0.01 or "
               "less, and their 95% intervals hold 0: a tie. With 100 questions, small differences cannot be "
               "told apart."))


def build(results):
    """The chunk-type page."""
    joined = results["joined"]
    lede = ("Three chunk types were tried on the same documents: plain chunks; chunks that start with their "
            "heading path (Company › Section › Subsection); and enriched chunks, which add a summary, likely "
            "questions and keywords to the path. What decides the answer is whether the retrieved chunks hold "
            "the facts.")
    body = (shares_section(joined) + score_by_verdict_section(joined) + equation_section(joined)
            + labels_section(joined) + formats_section(results["completeness"]) + authors_section(results["retrieval"]))
    return page("/chunks", "Chunk types", "Chunk types", "The heading path makes retrieval complete, and complete "
                "retrieval makes good answers", lede, body)
