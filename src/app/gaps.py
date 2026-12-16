"""Paired differences between the options of one choice (chunk type, document format or model), with
95% intervals, worked out the same way as experiments/answering/judge_answers/score_seven_models.py:

  - for every question, the average points of the answer sets of option A and of option B
    (each average covers the other two choices, so A and B are compared on the same mix)
  - the difference is the mean of (A - B) over the 1,071 questions, out of 100
  - the interval is a bootstrap over the questions: 4,000 draws, seed 11, the middle 95%

With the same draws and seed, a model comparison gives exactly the published numbers
(a test checks this against seven_models.json). It takes a few seconds, so it is worked out once.
"""

import random
from functools import lru_cache

from src.app.published import POINTS, chunks_of, model_of, published_labels

DRAWS = 4000
SEED = 11
CHUNKS = ["plain", "with path", "enriched"]
FORMATS = ["md", "docx", "pdf_pymupdf", "pdf_docling"]


def format_of(answer_set):
    """'pdf_docling/Qwen3-8B/plain_chunks_docling_filtered' -> 'pdf_docling'."""
    return answer_set.split("/")[0]


def sets_where(labels, chunks=None, model=None, format_name=None):
    """The answer sets of one chunk type / model / format (None = any)."""
    picked = []
    for name in sorted(labels):
        if chunks is not None and chunks_of(name) != chunks:
            continue
        if model is not None and model_of(name) != model:
            continue
        if format_name is not None and format_of(name) != format_name:
            continue
        picked.append(name)
    return picked


def per_question(labels, names, question_ids):
    """Question id -> average points of these answer sets on that question."""
    averages = {}
    for qid in question_ids:
        total = 0.0
        for name in names:
            total += POINTS[labels[name][qid]]
        averages[qid] = total / len(names)
    return averages


def interval(values):
    """95% bootstrap interval of the mean of the values, times 100 (the judge scripts' own recipe)."""
    rng = random.Random(SEED)
    means = []
    for _ in range(DRAWS):
        sample = rng.choices(values, k=len(values))
        means.append(sum(sample) / len(values))
    means.sort()
    return 100 * means[int(0.025 * DRAWS)], 100 * means[int(0.975 * DRAWS)]


def gap(labels, first, second):
    """First minus second (points out of 100), paired by question, with its 95% interval."""
    question_ids = sorted(labels[first[0]])
    a = per_question(labels, first, question_ids)
    b = per_question(labels, second, question_ids)
    diffs = []
    for qid in question_ids:
        diffs.append(a[qid] - b[qid])
    low, high = interval(diffs)
    return {"gap": round(100 * sum(diffs) / len(diffs), 1), "low": round(low, 1), "high": round(high, 1)}


def mean_score(labels, names):
    """Score out of 100 of these answer sets over all their answers."""
    total = 0.0
    count = 0
    for name in names:
        for label in labels[name].values():
            total += POINTS[label]
            count += 1
    return 100 * total / count


def best_and_worst(labels, options, key):
    """The option with the highest and the lowest score, e.g. key='model' over the model names."""
    scores = {}
    for option in options:
        scores[option] = mean_score(labels, sets_where(labels, **{key: option}))
    ranked = sorted(options, key=lambda option: scores[option])
    return ranked[-1], ranked[0]


@lru_cache(maxsize=1)
def choice_gaps():
    """The differences the overview quotes: between chunk types, between formats, and the largest
    difference each of the three choices makes (its best option minus its worst)."""
    labels = published_labels()
    models = sorted({model_of(name) for name in labels})

    path_vs_plain = gap(labels, sets_where(labels, chunks="with path"), sets_where(labels, chunks="plain"))
    enriched_vs_path = gap(labels, sets_where(labels, chunks="enriched"), sets_where(labels, chunks="with path"))
    enriched_vs_plain = gap(labels, sets_where(labels, chunks="enriched"), sets_where(labels, chunks="plain"))

    formats_vs_md = {}
    for format_name in FORMATS[1:]:
        formats_vs_md[format_name] = gap(labels, sets_where(labels, format_name=format_name),
                                         sets_where(labels, format_name="md"))
    best_format, worst_format = best_and_worst(labels, FORMATS, "format_name")
    best_model, worst_model = best_and_worst(labels, models, "model")

    return {
        "path_vs_plain": path_vs_plain,
        "enriched_vs_path": enriched_vs_path,
        "formats_vs_md": formats_vs_md,
        "largest": [
            dict(enriched_vs_plain, choice="Chunk type", a="enriched", b="plain"),
            dict(gap(labels, sets_where(labels, model=best_model), sets_where(labels, model=worst_model)),
                 choice="Model", a=best_model, b=worst_model),
            dict(gap(labels, sets_where(labels, format_name=best_format), sets_where(labels, format_name=worst_format)),
                 choice="Document format", a=best_format, b=worst_format),
        ],
    }
