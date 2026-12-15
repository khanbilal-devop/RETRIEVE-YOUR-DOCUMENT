"""Merge the results of the three enrichment prompts into one enriched chunk.

For every model it reads the three result folders next to this one:

    ../summary_and_questions_enrichment/<model>/<Company>/md/<document>.json   (summary, questions)
    ../keyword_enrichment/<model>/<Company>/md/<document>.json                (keywords)
    ../related_words_enrichment/<model>/<Company>/md/<document>.json          (related words)

joins them by chunk id with the original chunk (its text, path, ids and locations), and writes:

    ./<model>/<Company>/md/<document>.json      the merged chunks, in reading order
    ./<model>/merge_info.json                   how many chunks are complete, and what is missing

Run it with:  python3 merge.py   (from any folder)

It finds every path from where this file sits, so the same file works in the repo
(experiments/enrichment/...) and on the cluster (~/expirements/enrichment/...). In both places
the original chunks are two folders above the enrichment folder: in output/chunks in the repo,
in data/chunks on the cluster.

Running it again writes the merged files again from the latest results. It never changes the
three result folders.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent                    # .../enrichment/merged_enriched_chunks
ENRICH = HERE.parent                                      # .../enrichment
CHUNKS_DIR = ENRICH.parent.parent / "output" / "chunks"   # output/chunks in the repo
if not CHUNKS_DIR.is_dir():
    CHUNKS_DIR = ENRICH.parent.parent / "data" / "chunks"  # ~/data/chunks on the cluster

# The three result folders, the fields each one gives, and the dropped list it keeps for review.
STAGES = [
    ("summary_and_questions_enrichment", ["summary", "questions"], None),
    ("keyword_enrichment", ["keywords"], "dropped_keywords"),
    ("related_words_enrichment", ["related_words"], "dropped_related_words"),
]
STAGE_NAMES = {
    "summary_and_questions_enrichment": "summary and questions",
    "keyword_enrichment": "keywords",
    "related_words_enrichment": "related words",
}


def find_models():
    """Every model that has results in at least one of the three folders."""
    models = set()
    for folder, _, _ in STAGES:
        stage_dir = ENRICH / folder
        if not stage_dir.is_dir():
            continue
        for model_dir in stage_dir.iterdir():
            # A model folder holds <Company>/md/<document>.json files. Scripts and job files are skipped.
            if model_dir.is_dir() and any(model_dir.glob("*/md/*.json")):
                models.add(model_dir.name)
    return sorted(models)


def load_stage(folder, model):
    """One model's results in one folder, as {document file: {chunk id: result}}."""
    documents = {}
    model_dir = ENRICH / folder / model
    for result_file in model_dir.glob("*/md/*.json"):
        results = json.loads(result_file.read_text(encoding="utf-8"))
        documents[result_file.relative_to(model_dir)] = {result["id"]: result for result in results}
    return documents


def merge_model(model):
    """Merge the three results of one model. Returns the counts that go into merge_info.json."""
    stages = {folder: load_stage(folder, model) for folder, _, _ in STAGES}
    counts = {
        "model": model,
        "documents": 0,
        "chunks": 0,
        "complete_chunks": 0,
        "missing": {STAGE_NAMES[folder]: {"no result": 0, "bad reply": 0} for folder, _, _ in STAGES},
        "ids_not_in_chunk_files": [],
    }

    # Every document that has a result in at least one of the three folders.
    documents = sorted(set().union(*[set(results) for results in stages.values()]))

    for document in documents:
        chunk_file = CHUNKS_DIR / document               # the same <Company>/md/<document>.json path
        if not chunk_file.exists():
            print(f"WARNING: no chunk file for {document}, skipped")
            continue
        original_chunks = json.loads(chunk_file.read_text(encoding="utf-8"))

        # The chunk ids that have a result in at least one folder.
        wanted = set()
        for results in stages.values():
            wanted |= set(results.get(document, {}))
        known = {chunk["id"] for chunk in original_chunks}
        counts["ids_not_in_chunk_files"] += sorted(wanted - known)

        merged = []
        for chunk in original_chunks:                    # reading order, as in the chunk file
            if chunk["id"] not in wanted:
                continue
            enrichment, missing = {}, []
            for folder, fields, dropped_field in STAGES:
                result = stages[folder].get(document, {}).get(chunk["id"])
                if result is None or "error" in result:
                    problem = "no result" if result is None else "bad reply"
                    counts["missing"][STAGE_NAMES[folder]][problem] += 1
                    missing.append(f"{STAGE_NAMES[folder]}: {problem}")
                    for field in fields:
                        enrichment[field] = None         # None means "nothing usable", [] means "the model gave none"
                    if dropped_field:
                        enrichment[dropped_field] = None
                    continue
                for field in fields:
                    enrichment[field] = result.get(field)
                if dropped_field:
                    enrichment[dropped_field] = result.get(dropped_field, [])

            # Put the fields in a fixed order: the four fields first, then the two dropped lists.
            order = ["summary", "questions", "keywords", "related_words", "dropped_keywords", "dropped_related_words"]
            enrichment = {field: enrichment.get(field) for field in order}

            merged.append({**chunk, "enrichment": enrichment, "missing": missing})
            counts["chunks"] += 1
            counts["complete_chunks"] += not missing

        out_file = HERE / model / document
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        counts["documents"] += 1

    (HERE / model / "merge_info.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    return counts


def main():
    models = find_models()
    if not models:
        print("no results found in the three folders, nothing to merge")
        return
    print(f"{'model':38} documents chunks complete  missing (summary+questions / keywords / related words)")
    for model in models:
        c = merge_model(model)
        gaps = " / ".join(str(sum(c["missing"][name].values())) for name in STAGE_NAMES.values())
        print(f"{model:38} {c['documents']:9} {c['chunks']:6} {c['complete_chunks']:8}  {gaps}")
        if c["ids_not_in_chunk_files"]:
            print(f"  WARNING: {len(c['ids_not_in_chunk_files'])} result ids are not in the chunk files (see merge_info.json)")
    print(f"merged files are in {HERE}")


if __name__ == "__main__":
    main()
