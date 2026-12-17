"""Compare what a pipeline run made with the published files of the same layer.

Each function returns one result for report.json: a title, a one-line summary, and a small table.
A difference is reported, not treated as an error: the run goes on and the page shows it.
"""

import json
from pathlib import Path

import numpy as np

from src.pipeline.sources import SOURCES

SAME_COSINE = 0.9999      # two vectors this close count as the same (float rounding differs by machine)
EXAMPLES = 3              # how many differing file names a summary names


def read_json_any(path):
    """A .json file as one value, a .jsonl file as a list of values."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def same_file(a, b):
    """True if two JSON files hold the same data (same bytes, or the same values)."""
    if a.read_bytes() == b.read_bytes():
        return True
    try:
        return read_json_any(a) == read_json_any(b)
    except (OSError, ValueError):
        return False


def layer_files(root, pattern):
    """Every file under root that matches pattern, by its path inside root."""
    root = Path(root)
    if not root.is_dir():
        return {}
    return {path.relative_to(root).as_posix(): path for path in root.glob(pattern) if path.is_file()}


def compare_folders(published_root, run_root, patterns):
    """Count the files that are the same, different, missing from the run, or only in the run."""
    published, made = {}, {}
    for pattern in patterns:
        published.update(layer_files(published_root, pattern))
        made.update(layer_files(run_root, pattern))
    counts = {"same": 0, "different": 0, "missing": 0, "extra": 0}
    examples = []
    for name, path in sorted(published.items()):
        if name not in made:
            counts["missing"] += 1
            examples.append(name + " (not made)")
        elif same_file(path, made[name]):
            counts["same"] += 1
        else:
            counts["different"] += 1
            examples.append(name)
    counts["extra"] = len(set(made) - set(published))
    return counts, examples[:EXAMPLES]


def files_result(title, published_root, run_root, sources, pattern_of):
    """One row per source: how many of its files match the published ones."""
    rows = []
    total = {"same": 0, "different": 0, "missing": 0, "extra": 0}
    notes = []
    for source in sources:
        counts, examples = compare_folders(published_root, run_root, pattern_of(source))
        rows.append([source, counts["same"], counts["different"], counts["missing"], counts["extra"]])
        for key in total:
            total[key] += counts[key]
        notes += [f"{source}: {name}" for name in examples]
    checked = total["same"] + total["different"] + total["missing"]
    summary = f"{total['same']:,} of {checked:,} files are the same as the published ones"
    if total["different"] or total["missing"]:
        summary += f"; {total['different']:,} differ, {total['missing']:,} were not made"
        if notes:
            summary += " (for example " + "; ".join(notes[:EXAMPLES]) + ")"
    return {"title": title, "summary": summary,
            "head": ["Source", "Same", "Different", "Not made", "Only in this run"], "rows": rows}


def registry_result(published_root, run_root, sources):
    """The registries: the list of accepted documents of each company and format.
    (rejected.jsonl is left out: it lists stray system files, which differ from one copy to another.)"""
    formats = []
    for source in sources:
        if SOURCES[source]["format"] not in formats:
            formats.append(SOURCES[source]["format"])
    return files_result("Registry (accepted documents)", published_root, run_root, formats,
                        lambda fmt: [f"*/{fmt}/registry.jsonl"])


def documents_result(title, published_root, run_root, sources):
    """Parsed documents or chunks: one JSON file per document, in <company>/<source folder>/."""
    return files_result(title, published_root, run_root, sources,
                        lambda source: [f"*/{SOURCES[source]['folder']}/*.json"])


def vectors_result(published_root, run_root, variant_folders, sources):
    """The vectors: the same chunk ids in the same order, and how close each vector is to the published one."""
    rows = []
    worst = 1.0
    problems = []
    for folder in variant_folders:
        for source in sources:
            name = source
            published = Path(published_root) / folder / name
            made = Path(run_root) / folder / name
            if not (made / "vectors.npy").is_file() or not (published / "vectors.npy").is_file():
                problems.append(f"{folder}/{name}: no vectors to compare")
                continue
            ids_same = (json.loads((made / "ids.json").read_text(encoding="utf-8"))
                        == json.loads((published / "ids.json").read_text(encoding="utf-8")))
            a = np.load(made / "vectors.npy")
            b = np.load(published / "vectors.npy")
            if not ids_same or a.shape != b.shape:
                rows.append([f"{folder}/{name}", len(a), "no", "-", "-"])
                problems.append(f"{folder}/{name}: other chunks than the published vectors")
                continue
            # Cosine similarity of each fresh vector with its published one.
            cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            lowest = float(cosine.min())
            worst = min(worst, lowest)
            same = int((cosine >= SAME_COSINE).sum())
            rows.append([f"{folder}/{name}", len(a), "yes", f"{same:,} of {len(a):,}", f"{lowest:.6f}"])
    summary = (f"every vector set has the same chunks; the lowest cosine similarity with a published vector "
               f"is {worst:.6f}") if rows and not problems else "; ".join(problems) or "no vectors were made"
    return {"title": "Vectors", "summary": summary,
            "head": ["Variant / source", "Chunks", "Same chunk ids", f"Vectors with cosine ≥ {SAME_COSINE}",
                     "Lowest cosine"],
            "rows": rows}


def chunk_ids(questions):
    """question id -> the chunk ids it found, in rank order."""
    return {item["id"]: [found["chunk_id"] for found in item.get("retrieved", [])] for item in questions}


def retrieval_result(published_root, run_root, sources, file_names):
    """For each retrieval file: how many questions found the same chunks, in the same order, as published.
    The summary leads with the top-5 files (the chunks the answers read); a top-50 list (the enriched
    search before reranking) is counted on its own."""
    rows = []
    same = {"top5": 0, "top50": 0}
    total = {"top5": 0, "top50": 0}
    for source in sources:
        for file_name in file_names:
            published = Path(published_root) / source / file_name
            made = Path(run_root) / source / file_name
            if not made.is_file() or not published.is_file():
                rows.append([f"{source}/{file_name}", 0, "-", "-"])
                continue
            fresh = chunk_ids(read_json_any(made)["questions"])
            old = chunk_ids(read_json_any(published)["questions"])
            same_order = sum(1 for qid, ids in fresh.items() if old.get(qid) == ids)
            same_set = sum(1 for qid, ids in fresh.items() if set(old.get(qid, [])) == set(ids))
            rows.append([f"{source}/{file_name}", len(fresh), f"{same_order:,}", f"{same_set:,}"])
            kind = "top50" if "top50" in file_name else "top5"
            same[kind] += same_order
            total[kind] += len(fresh)
    summary = (f"{same['top5']:,} of {total['top5']:,} questions ({percent(same['top5'], total['top5'])}) found the "
               "same top 5 chunks, in the same order, as the published retrieval (the chunks the answers read)")
    if total["top50"]:
        summary += (f"; before reranking, {same['top50']:,} of {total['top50']:,} top-50 lists "
                    f"({percent(same['top50'], total['top50'])}) were in the same order")
    return {"title": "Chunks found for each question", "summary": summary,
            "head": ["Source / file", "Questions", "Same chunks, same order", "Same chunks, any order"],
            "rows": rows}


def percent(part, whole):
    """12 of 20 -> '60.0%'; nothing to count -> '-'."""
    return f"{100 * part / whole:.1f}%" if whole else "-"
