"""The overview page: which choice moves the answers most, the four main findings, every model with
every chunk type, the document formats, and the pipeline in one line."""

from src.app import charts
from src.app.layout import card, esc, figure, is_tie, number, page, section, signed, span, table
from src.app.pages.common import (CHUNK_CLASS, CHUNKS, FORMAT_NAME, FORMATS, MODELS, ranked_models)

CHOICE_NAME = {"plain": "plain chunks", "with path": "chunks with path", "enriched": "enriched chunks"}
PIPELINE = [("Ingest", "register the files"), ("Parse", "Markdown, Word, PDF"), ("Chunk", "by heading"),
            ("Enrich", "summary, questions"), ("Embed", "BGE-M3"), ("Index", "Chroma, Qdrant"),
            ("Retrieve", "top 5 chunks"), ("Answer", "7 models"), ("Judge", "LLM labels")]


def option_name(choice, option):
    """A readable name for one option of a choice ('pdf_pymupdf' -> 'PDF read by PyMuPDF')."""
    if choice == "Document format":
        return FORMAT_NAME.get(option, option)
    if choice == "Chunk type":
        return CHOICE_NAME.get(option, option)
    return option


def choices_section(gaps):
    """The hero chart: how far each choice moves the score (its best option minus its worst)."""
    rows = []
    table_rows = []
    for item in gaps["largest"]:
        best, worst = option_name(item["choice"], item["a"]), option_name(item["choice"], item["b"])
        interval = span(item["low"], item["high"])
        rows.append({"label": item["choice"], "sub": f"{best} minus {worst}", "value": item["gap"],
                     "low": item["low"], "high": item["high"], "text": f"{number(item['gap'])} points",
                     "tip": f"{item['choice']}: {best} minus {worst} = {number(item['gap'])} points "
                            f"(95% interval {interval})"})
        table_rows.append([item["choice"], best, worst, number(item["gap"]), interval])
    chunk, model, file_format = (item["gap"] for item in gaps["largest"])
    chart = charts.bar_chart(rows, 30, [0, 5, 10, 15, 20, 25, 30], "How far each choice moves the score",
                             label_width=260, value_width=110)
    numbers = table(["Choice", "Best option", "Worst option", "Difference", "95% interval"], table_rows, 3)
    return section(
        f"Choosing the chunk type moves the score by {number(chunk)} points, the model by {number(model)}, "
        f"the file format by {number(file_format)}",
        "For each choice, its best option minus its worst, in points out of 100. Each difference is paired "
        "by question over all 1,071 questions; the line on each bar is its 95% interval.",
        figure(chart, numbers))


def findings_section(gaps, joined, answers):
    """Four findings, each linking to the page that explains it."""
    path = gaps["path_vs_plain"]
    enriched = gaps["enriched_vs_path"]
    same_chunks = joined["same_chunk_gaps"][0]["all"]
    newer = None
    for h in answers["head_to_head"]:
        if h["a"] == "Qwen3-8B" and h["b"] == "Qwen2.5-32B":
            newer = h
    enriched_interval = f"95% interval {span(enriched['low'], enriched['high'], True)}"
    if is_tie(enriched["low"], enriched["high"]):
        enriched_interval += ": a tie"
    cards = [
        card(signed(path["gap"]), "Chunks that start with their heading path score higher than plain chunks.",
             f"95% interval {span(path['low'], path['high'], True)}", "/chunks", "Why: retrieval finds the facts"),
        card(signed(enriched["gap"]), "Adding a summary, questions and keywords to the path adds nothing more.",
             enriched_interval, "/chunks", "Chunk types"),
        card(signed(same_chunks["gap"]), "With the very same complete chunks, the newer Qwen3-8B still beats Qwen2.5-7B.",
             f"95% interval {span(same_chunks['low'], same_chunks['high'], True)}", "/beyond",
             "Beyond retrieval"),
    ]
    if newer:
        cards.append(card(signed(newer["gap"]), "The newer Qwen3-8B beats the four times bigger, older Qwen2.5-32B.",
                          f"95% interval {span(newer['low'], newer['high'], True)}", "/models", "Models"))
    return section("What we found", "Differences in points out of 100; open a card for the page behind it.",
                   '<div class="cards two">' + "".join(cards) + "</div>")


def models_section(answers):
    """Every model with every chunk type: the jump from plain to path is the same for all of them."""
    by_chunks = answers["model_x_chunks"]
    rows = []
    table_rows = []
    gains = []
    for model in ranked_models(answers["overall"]):
        scores = by_chunks[model]
        gain = scores["with path"] - scores["plain"]
        gains.append(gain)
        rows.append({"label": model, "values": scores, "text": f"{signed(gain)} with path",
                     "tip": f"{model}: plain {number(scores['plain'])}, with path {number(scores['with path'])}, "
                            f"enriched {number(scores['enriched'])}"})
        table_rows.append([model] + [number(scores[c]) for c in CHUNKS] + [signed(gain)])
    series = [(c, c, CHUNK_CLASS[c]) for c in CHUNKS]
    chart = charts.dumbbell_chart(rows, series, 50, 90, [50, 60, 70, 80, 90], "Score of each model with each chunk type")
    numbers = table(["Model", "Plain", "With path", "Enriched", "Path minus plain"], table_rows)
    return section(
        f"Every model gains {number(min(gains))} to {number(max(gains))} points from the heading path, "
        "and the ranking hardly changes",
        "Score of each model with each chunk type (the 4 document formats together). The number on the right "
        "is what the heading path adds over plain chunks.",
        figure(chart, numbers, charts.chunk_legend()))


def formats_section(answers, gaps):
    """The document formats against Markdown."""
    by_format = answers["model_x_format"]
    averages = {}
    for format_name in FORMATS:
        averages[format_name] = sum(by_format[m][format_name] for m in MODELS) / len(MODELS)
    rows = []
    table_rows = [[FORMAT_NAME["md"], number(averages["md"]), "–", "–"]]
    for format_name in ["docx", "pdf_docling", "pdf_pymupdf"]:
        gap = gaps["formats_vs_md"][format_name]
        tie = is_tie(gap["low"], gap["high"])
        interval = span(gap["low"], gap["high"], True)
        rows.append({"label": FORMAT_NAME[format_name], "sub": "minus Markdown", "value": gap["gap"],
                     "low": gap["low"], "high": gap["high"], "hollow": tie,
                     "text": f"{signed(gap['gap'])}" + (" (tie)" if tie else ""),
                     "tip": f"{FORMAT_NAME[format_name]} minus Markdown: {signed(gap['gap'])} points "
                            f"(95% interval {interval})"})
        table_rows.append([FORMAT_NAME[format_name], number(averages[format_name]), signed(gap["gap"]), interval])
    pdf_losses = [-gaps["formats_vs_md"][f]["gap"] for f in ["pdf_docling", "pdf_pymupdf"]]
    chart = charts.dot_chart(rows, -5, 2, [-5, -4, -3, -2, -1, 0, 1, 2], "Each format minus Markdown",
                             fmt=lambda v: signed(v, 0), zero=0, zero_label="same as Markdown",
                             label_width=230, value_width=110)
    numbers = table(["Format", "Score", "Minus Markdown", "95% interval"], table_rows)
    return section(
        f"The file format matters little: Word is within a point of Markdown, and PDFs lose "
        f"{number(min(pdf_losses))} to {number(max(pdf_losses))} points",
        "Score of each format minus Markdown, all models and chunk types together, with 95% intervals. "
        "The formats differ in how well their parser keeps headings, lists and tables.",
        figure(chart, numbers))


def pipeline_section():
    """The nine layers in one line, with a link to the method page."""
    steps = []
    for number_of_step, (name, what) in enumerate(PIPELINE, start=1):
        steps.append(f"<li><b>{number_of_step}. {esc(name)}</b><span>{esc(what)}</span></li>")
    return section("How the answers were made", "",
                   f'<ol class="pipeline">{"".join(steps)}</ol>'
                   '<p><a href="/method">The method in full →</a></p>')


def build(results):
    """The overview page."""
    answers, gaps, joined = results["answers"], results["gaps"], results["joined"]
    sets = len(answers["answer_sets"])
    questions = answers["winners"]["overall"][0]["n"]
    companies = len(answers["winners"]["by company"])
    facts = (f"<b>{questions:,}</b> questions · <b>{companies}</b> fictional companies · "
             f"<b>{sets}</b> answer sets · <b>{sets * questions:,}</b> judged answers")
    lede = (f"We answered the {questions:,} questions of the RAG-Multi-Corpus benchmark {sets} ways: 4 document "
            "formats × 3 chunk types × 7 answering models. An LLM judge labelled every answer. Changing one "
            "choice while the others stay the same shows how much each one matters.")
    body = (choices_section(gaps) + findings_section(gaps, joined, answers) + models_section(answers)
            + formats_section(answers, gaps) + pipeline_section())
    return page("/", "Overview", "Results", "The chunk type decides answer quality more than the model "
                "or the file format", lede, body, facts)
