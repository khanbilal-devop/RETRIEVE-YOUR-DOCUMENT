"""The four retrieval scores the benchmark authors use, worked out the same way as theirs.

    relevant : one True or False for each retrieved chunk, best chunk first
    expected : how many expected passages the question has (the authors call it total_relevant)
    k        : how many chunks to look at (we use 5)
"""

from math import log2


def scores(relevant, expected, k):
    top = relevant[:k]
    hits = 0
    for is_relevant in top:
        if is_relevant:
            hits += 1

    # Recall: the share of the expected passages that were found (never more than 1).
    recall = 0.0
    if expected > 0:
        recall = min(1.0, hits / expected)

    # Precision: the share of the k chunks that are relevant.
    precision = hits / k

    # MRR: 1 divided by the position of the first relevant chunk (0 if there is none).
    mrr = 0.0
    for position, is_relevant in enumerate(top, start=1):
        if is_relevant:
            mrr = 1 / position
            break

    # NDCG: a relevant chunk high in the list counts more than one low in the list.
    # Like the authors, only the first 'expected' relevant chunks count, and the best
    # possible list ("ideal") has them all at the top.
    dcg = 0.0
    counted = 0
    for position, is_relevant in enumerate(top, start=1):
        if is_relevant and counted < expected:
            dcg += 1 / log2(position + 1)
            counted += 1
    ideal = 0.0
    for position in range(1, counted + 1):
        ideal += 1 / log2(position + 1)
    ndcg = 0.0
    if ideal > 0:
        ndcg = dcg / ideal

    return {"recall": recall, "precision": precision, "mrr": mrr, "ndcg": ndcg}
