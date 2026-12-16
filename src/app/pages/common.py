"""Names, orders and colour classes that the pages share."""

from src.app.published import MODEL_NAMES

MODELS = list(MODEL_NAMES.values())
CHUNKS = ["plain", "with path", "enriched"]
CHUNK_CLASS = {"plain": "c-plain", "with path": "c-path", "enriched": "c-enriched"}
CHUNK_TITLE = {"plain": "Plain chunks", "with path": "Chunks with the heading path",
               "enriched": "Enriched chunks (path, summary, questions, keywords)"}
FORMATS = ["md", "docx", "pdf_pymupdf", "pdf_docling"]
FORMAT_NAME = {"md": "Markdown", "docx": "Word (docx)", "pdf_pymupdf": "PDF read by PyMuPDF",
               "pdf_docling": "PDF read by Docling"}
# The completeness runs name the PDF sources without the 'pdf_' part.
SOURCE_FORMAT = {"md": "md", "docx": "docx", "pymupdf": "pdf_pymupdf", "docling": "pdf_docling"}
VERDICTS = ["complete", "partial", "missing"]
VERDICT_NAME = {"complete": "Complete", "partial": "Partial", "missing": "Missing"}
VERDICT_SUB = {"complete": "every fact in the top 5", "partial": "some of the facts", "missing": "none of the facts"}
LABELS = ["correct", "partly", "no_answer", "wrong"]                 # the order the bars are stacked in
LABEL_NAME = {"correct": "correct", "partly": "partly", "no_answer": "no answer", "wrong": "wrong"}
LABEL_SYMBOL = {"correct": "✓", "partly": "◐", "no_answer": "–", "wrong": "✗"}


def ranked_models(overall):
    """The model names from the highest overall score to the lowest."""
    return sorted(MODELS, key=lambda model: -overall[model]["score"])


def shares_text(shares):
    """'correct 72.3%, partly 10.9%, no answer 10.7%, wrong 6.1%' for a tooltip or a table."""
    parts = []
    for label in LABELS:
        parts.append(f"{LABEL_NAME[label]} {shares.get(label, 0):.1f}%")
    return ", ".join(parts)
