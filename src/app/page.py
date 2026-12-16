"""Build the results page: one HTML document from the published results and any fresh judge runs.
Plain HTML tables and a little CSS; no JavaScript and nothing loaded from the internet."""

import html
import json

from src.app.judge import RUNS

MODELS = ["Qwen3-32B", "Qwen3-32B-FP8", "Qwen3-30B-A3B", "Qwen3-8B", "Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]
CHUNKS = ["plain", "with path", "enriched"]
FORMATS = ["md", "docx", "pdf_pymupdf", "pdf_docling"]

STYLE = """
body { font-family: Arial, Helvetica, sans-serif; margin: 0; color: #1f2933; background: #ffffff; }
header { background: #1f3b4d; color: #ffffff; padding: 28px 40px; }
header h1 { margin: 0 0 6px 0; font-size: 28px; }
header p { margin: 0; color: #d7e3ea; }
main { max-width: 1100px; margin: 0 auto; padding: 10px 40px 40px 40px; }
h2 { margin-top: 36px; font-size: 21px; }
p.note { color: #52606d; font-size: 14px; max-width: 860px; }
table { border-collapse: collapse; margin: 10px 0; font-size: 14px; }
th, td { border: 1px solid #d9e2ec; padding: 6px 10px; text-align: right; }
th { background: #f0f4f8; }
td:first-child, th:first-child { text-align: left; }
.bar { display: inline-block; height: 10px; background: #2f7d6d; vertical-align: middle; margin-right: 6px; }
.cards { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 18px; }
.card { background: #f0f4f8; border-radius: 8px; padding: 14px 18px; min-width: 200px; }
.card b { display: block; font-size: 26px; color: #1f3b4d; }
"""


def cell(value, digits=1):
    """A number for a table cell ('-' when there is none)."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def table(head, rows):
    """An HTML table from a header list and a list of row lists."""
    parts = ["<table><tr>"]
    for name in head:
        parts.append(f"<th>{html.escape(str(name))}</th>")
    parts.append("</tr>")
    for row in rows:
        parts.append("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>")
    parts.append("</table>")
    return "".join(parts)


def bar(score):
    """A small bar for a score out of 100, next to the number."""
    return f'<span class="bar" style="width:{max(score, 0) * 1.6:.0f}px"></span>{score:.1f}'


def answers_section(answers):
    """The judge's scores of the 7 answering models."""
    overall = answers["overall"]
    rows = []
    for model in MODELS:
        s = overall[model]
        rows.append([html.escape(model), bar(s["score"]), f"{s['low']:.1f} to {s['high']:.1f}"])
    by_chunks = []
    for model in MODELS:
        by_chunks.append([html.escape(model)] + [cell(answers["model_x_chunks"][model][c]) for c in CHUNKS])
    by_format = []
    for model in MODELS:
        by_format.append([html.escape(model)] + [cell(answers["model_x_format"][model][f]) for f in FORMATS])
    spreads = answers["spreads"]
    checks = answers["judge_checks"]
    same, total = checks["repeats_same"]
    return (
        "<h2>Answer quality: 7 models, 84 answer sets, 1,071 questions</h2>"
        "<p class='note'>Score out of 100 = correct + half of partly, from the LLM judge's labels "
        "(Claude Sonnet; no person has checked them). Each model is scored over its 12 answer sets "
        "(4 document formats x 3 chunk types). A difference whose 95% interval holds 0 is a tie.</p>"
        + table(["Model", "Score", "95% interval"], rows)
        + "<div class='cards'>"
        + f"<div class='card'><b>{spreads['chunk_type']:.1f}</b>points between chunk types</div>"
        + f"<div class='card'><b>{spreads['model']:.1f}</b>points between models</div>"
        + f"<div class='card'><b>{spreads['format']:.1f}</b>points between formats</div>"
        + f"<div class='card'><b>{100 * same / total:.1f}%</b>same label when judged twice (round 6 repeats)</div>"
        + "</div>"
        + "<h2>By chunk type</h2>" + table(["Model"] + CHUNKS, by_chunks)
        + "<h2>By document format</h2>" + table(["Model"] + FORMATS, by_format)
    )


def retrieval_section(retrieval, completeness):
    """Our retrieval next to the benchmark authors', and how often the top 5 is complete."""
    rows = []
    for name, s in retrieval["table"].items():
        rows.append([html.escape(name), cell(s["recall"], 3), cell(s["precision"], 3),
                     cell(s["mrr"], 3), cell(s["ndcg"], 3)])
    complete_rows = []
    for r in completeness:
        complete_rows.append([html.escape(r["source"]), html.escape(r["chunks"]), cell(r["complete"]),
                              cell(r["partial"]), cell(r["missing"])])
    return (
        f"<h2>Retrieval: top {retrieval['k']} chunks, {retrieval['questions']} questions</h2>"
        "<p class='note'>Our three chunk types next to the benchmark authors' results, scored the same "
        "way as theirs (relevance judged by an LLM).</p>"
        + table(["Run", "Recall", "Precision", "MRR", "NDCG"], rows)
        + "<h2>Are the top 5 chunks complete? (all 1,071 questions)</h2>"
        "<p class='note'>Share of questions whose top 5 chunks hold all, part or none of the supporting facts.</p>"
        + table(["Source", "Chunks", "Complete %", "Partial %", "Missing %"], complete_rows)
    )


def enrichment_section(enrichment):
    """How the enrichment model was picked (4 models, 50 chunks)."""
    rows = []
    for model, s in sorted(enrichment.items(), key=lambda item: -item[1]["final_score"]):
        rows.append([html.escape(model), bar(s["final_score"]), cell(s["reading_score"]), cell(s["rules_score"])])
    return (
        "<h2>Enrichment model choice (50 sample chunks)</h2>"
        "<p class='note'>Final score = 70% reading score + 30% rule checks.</p>"
        + table(["Model", "Final", "Reading", "Rules"], rows)
    )


def fresh_section():
    """One table per fresh judge run found in output/judge_runs/."""
    runs = sorted(RUNS.glob("*/scores.json")) if RUNS.exists() else []
    if not runs:
        return ("<h2>Fresh judge runs</h2><p class='note'>None yet. Start one with "
                "<code>--fresh-judge &lt;model&gt;</code> (see the README).</p>")
    parts = ["<h2>Fresh judge runs</h2><p class='note'>Each run judged the committed answers again with "
             "another judge model, on a fixed sample of questions. 'Published' is the published judge on "
             "the same questions; 'same label' is how often the two judges agree on an answer.</p>"]
    for path in runs:
        run = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for r in run["rows"]:
            rows.append([html.escape(r["kind"]), html.escape(r["name"]), cell(r["fresh"]),
                         cell(r["published"]), cell(r["same_label"])])
        skipped = f", {len(run['skipped'])} skipped" if run["skipped"] else ""
        parts.append(f"<h3>{html.escape(run['judge'])}: {run['questions']} questions{skipped}</h3>")
        parts.append(table(["Group", "Name", "Fresh score", "Published score", "Same label %"], rows))
    return "".join(parts)


def build_page(results):
    """The whole results page as one HTML string."""
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Retrieve Your Document: results</title><style>{STYLE}</style></head><body>"
        "<header><h1>Retrieve Your Document</h1>"
        "<p>A RAG system over the RAG-Multi-Corpus benchmark: 4 document formats x 3 chunk types x 7 answering models.</p>"
        "</header><main>"
        + answers_section(results["answers"])
        + retrieval_section(results["retrieval"], results["completeness"])
        + enrichment_section(results["enrichment"])
        + fresh_section()
        + "</main></body></html>"
    )
