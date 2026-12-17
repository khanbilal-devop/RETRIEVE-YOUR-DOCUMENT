"""The method page: the nine layers, the grid of 84 answer sets, how scores and intervals are worked
out, how the enrichment model was picked, and how to read the charts."""

from src.app import charts
from src.app.layout import esc, figure, number, page, section, table
from src.app.pages.common import CHUNK_CLASS, CHUNKS, FORMAT_NAME, FORMATS, LABEL_NAME, LABEL_SYMBOL, LABELS, MODELS

LAYERS = [
    ("Ingestion", "Registers every file of the benchmark (Markdown, Word, PDF) with an id and a clean name."),
    ("Parsing", "Turns each file into typed blocks (paragraph, list, table) nested by heading. PDFs are read two "
                "ways: with PyMuPDF and with Docling."),
    ("Chunking", "Merges blocks into small chunks by fixed rules; a list or a table stays whole, and each chunk "
                 "keeps its heading path."),
    ("Enrichment", "Qwen2.5-32B writes a summary, likely questions, keywords and related words for every chunk."),
    ("Embedding", "BGE-M3 turns each chunk type into vectors of 1,024 numbers."),
    ("Indexing", "Chroma holds the plain and with-path vectors; Qdrant holds the enriched ones with a keyword index."),
    ("Retrieval", "The top 5 chunks per question, searched only in the question's own company. Enriched chunks are "
                  "searched three ways, merged, and reranked."),
    ("Answering", "Each of 7 models reads the question and its 5 chunks and answers with sources, or says it could "
                  "not find the answer."),
    ("Judging", "An LLM judge (Claude Sonnet) labels every answer: correct, partly, wrong or no answer."),
]


def layers_section():
    """The nine layers, one line each."""
    items = []
    for name, what in LAYERS:
        items.append(f"<li><b>{esc(name)}.</b> {esc(what)}</li>")
    return section("Nine layers turn the benchmark's documents into judged answers",
                   "Each layer reads the output of the one before it, and every layer's output is committed, "
                   "so nothing has to be run again to see these results. The Pipeline run page shows them "
                   "made again by one command (python -m src.pipeline).",
                   f'<ol class="steps">{"".join(items)}</ol>')


def grid_section(answers):
    """The 4 x 3 x 7 grid of answer sets."""
    formats = "".join(f"<li>{esc(FORMAT_NAME[f])}</li>" for f in FORMATS)
    chunks = "".join(f'<li><span class="swatch {CHUNK_CLASS[c]}"></span> {esc(c)}</li>' for c in CHUNKS)
    models = "".join(f"<li>{esc(m)}</li>" for m in MODELS)
    sets = len(answers["answer_sets"])
    content = ('<div class="cards">'
               f'<div class="card"><span class="figure">4</span><span class="claim">document formats</span><ul>{formats}</ul></div>'
               f'<div class="card"><span class="figure">3</span><span class="claim">chunk types</span><ul>{chunks}</ul></div>'
               f'<div class="card"><span class="figure">7</span><span class="claim">answering models</span><ul>{models}</ul></div>'
               "</div>")
    return section(f"4 formats × 3 chunk types × 7 models = {sets} answer sets",
                   "Every answer set answers all 1,071 questions. Comparing sets that differ in one choice only "
                   "shows what that choice does.", content)


def scoring_section():
    """How a score and its interval are worked out."""
    rows = [[f"{LABEL_SYMBOL[label]} {LABEL_NAME[label]}", {"correct": "1", "partly": "0.5"}.get(label, "0")]
            for label in LABELS]
    content = (table(["Label", "Points"], rows)
               + "<ul class='steps'>"
                 "<li><b>Score:</b> the average points of a group of answers × 100.</li>"
                 "<li><b>95% interval:</b> the questions are drawn again at random, with repeats, thousands of times; "
                 "the middle 95% of the scores (or differences) is the interval.</li>"
                 "<li><b>Paired differences:</b> two options are compared on the same questions, so the interval of a "
                 "difference is narrower than the two scores' own intervals suggest.</li>"
                 "<li><b>Tie:</b> a difference whose interval holds 0.</li></ul>")
    return section("Scores are out of 100, and every difference comes with a 95% interval", "", content)


def enrichment_section(enrichment):
    """How the enrichment model was picked: 4 models on 50 sample chunks."""
    ranked = sorted(enrichment.items(), key=lambda item: -item[1]["final_score"])
    rows = []
    table_rows = []
    for number_in_list, (model, s) in enumerate(ranked):
        picked = number_in_list == 0
        rows.append({"label": model, "value": s["final_score"], "cls": "c-accent" if picked else "c-reference",
                     "text": number(s["final_score"]) + ("  picked" if picked else ""),
                     "tip": f"{model}: final {number(s['final_score'])} = 70% reading {number(s['reading_score'])} "
                            f"+ 30% rules {number(s['rules_score'])}"})
        table_rows.append([model, number(s["final_score"]), number(s["reading_score"]), number(s["rules_score"])])
    chart = charts.bar_chart(rows, 100, [0, 20, 40, 60, 80, 100], "Enrichment model scores", label_width=290,
                             value_width=110)
    numbers = table(["Model", "Final", "Reading", "Rules"], table_rows)
    best = ranked[0][0] if ranked else ""
    return section(f"{best} wrote the best enrichments on 50 sample chunks, so it enriched all of them",
                   "Final score = 70% a reading check of the summaries, questions and keywords + 30% rule checks.",
                   figure(chart, numbers, charts.legend([("picked", "c-accent"), ("not picked", "c-reference")])))


def reading_section():
    """How to read the charts on these pages."""
    content = (
        "<h3>Colours</h3>"
        + charts.chunk_legend()
        + "<p>Violet, orange and aqua always mean the three chunk types.</p>"
        + charts.label_legend()
        + "<p>Green, amber, grey and red always mean the judge's labels, and each comes with its symbol.</p>"
        + charts.legend([("our result, when there is one series", "c-accent"), ("what we compare against", "c-reference")])
        + "<h3>Marks</h3><ul class='steps'>"
          "<li>A dot with a line through it is a score or a difference with its 95% interval.</li>"
          "<li>An open dot is a tie: the difference's interval holds 0.</li>"
          "<li>A dashed line marks no difference.</li>"
          "<li>Hover a row to see its numbers; <i>Show the numbers</i> under a chart opens all of them as a table.</li>"
          "</ul>")
    return section("How to read the charts", "", content)


def build(results):
    """The method page."""
    lede = ("A controlled experiment: the same 1,071 questions answered from 4 document formats, 3 chunk types "
            "and 7 answering models, and every answer judged the same way.")
    body = (layers_section() + grid_section(results["answers"]) + scoring_section()
            + enrichment_section(results["enrichment"]) + reading_section())
    return page("/method", "Method", "Method", "How the answers were made and scored", lede, body)
