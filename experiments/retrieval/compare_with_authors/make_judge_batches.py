"""Make the batches for the relevance judge (Claude Sonnet, instructions in judge_prompt.md).

Round 1 judges our chunks and round 2 the authors' chunks, on the same 100 questions
(25 for each of the 4 companies the authors cover).

  Round 1: for each question, the chunks our 4 systems put in their top 5.
  Round 2: for each question, the top 5 of both of the authors' runs. A chunk that shows up more
           than once is judged once. Two of our chunks from round 1 are mixed in as "anchors"
           (one the judge called relevant, if there is one, and one it did not), to check that
           round 2 judges the same way as round 1.

In both rounds the chunks of a question are shuffled and renamed c1, c2, ... so the judge cannot
tell which system found which chunk. The questions are split into 5 batches, and 2 questions of
each batch are judged again in the next batch, to check that the judge answers the same way twice.

Run it from the project folder, one round at a time:
    python3 experiments/retrieval/compare_with_authors/make_judge_batches.py 1
    python3 experiments/retrieval/compare_with_authors/make_judge_batches.py 2
Round 2 needs the labels of round 1 (round1/labels_1.json ... labels_5.json).

Each round writes into its own folder (round1/ or round2/):
    batch_1.txt ... batch_5.txt : what the judge reads
    key.json                    : what each chunk id is, and each system's top 5 as chunk ids
"""

import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                   # the project folder
DATASET = ROOT / "input"
AUTHORS_FOLDER = "bechmark/bechmark-agentic-references"  # spelt this way in the dataset

TOP_K = 5
QUESTIONS_PER_COMPANY = 25
BATCHES = 5
JUDGED_TWICE_PER_BATCH = 2
ROUND_1_SEED = 2026          # fixed seeds, so the same batches come out every time
ROUND_2_SEED = 2027

# Our 4 systems and their top-5 files (paths from the repo root).
# The first three are the older runs without the company filter. They were removed from the
# repo and are kept in git history: restore them with
#   git checkout 581fda5 -- data/retrieval/no_company_filter
OUR_SYSTEMS = {
    "ours, plain": "data/retrieval/no_company_filter/plain_chunks_top5.json",
    "ours, with path": "data/retrieval/no_company_filter/chunks_with_path_top5.json",
    "ours, enriched (reranked)": "data/retrieval/no_company_filter/enriched_chunks_reranked_top5.json",
    "ours, enriched + company filter": "output/retrieval/md/enriched_chunks_reranked_top5.json",
}

# The authors' 2 runs: the results file, and the folder and file ending of the chunk files.
AUTHORS_RUNS = {
    "authors, normal chunks": {
        "results": "benchmark_agentic_chunks_aggregated.json",
        "chunk_folder": "parsed-chunks",
        "chunk_file_end": "_prompt_chunks.json",
    },
    "authors, fewer-token chunks": {
        "results": "benchmark_agentic_chunks_less_tokens_aggregated.json",
        "chunk_folder": "parsed-chunks-less-tokens",
        "chunk_file_end": "_optimised_prompt_chunks.json",
    },
}

# How each company's chunk file name starts, by the company name the authors use.
CHUNK_FILE_START = {
    "Aventro Motors": "aventro",
    "Cendara University": "cendara",
    "CloudWay-24": "cloudway",
    "Velvera Technologies": "velvera",
    "ZX Bank": "zx_bank",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def question_key(company, question):
    """The authors and we write some names a little differently, so compare lower-case words only."""
    company = re.sub(r"[^a-z0-9]+", " ", company.lower()).strip()
    question = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    return company + " | " + question


def same_text(text):
    """The text with spaces and capitals evened out, to spot the same chunk twice."""
    return re.sub(r"\s+", " ", text).strip().lower()


def load_our_systems():
    """System name -> question id -> the question with its retrieved chunks."""
    systems = {}
    for name, file_name in OUR_SYSTEMS.items():
        systems[name] = {}
        for item in load_json(ROOT / file_name)["questions"]:
            systems[name][item["id"]] = item
    return systems


def load_authors_results(run):
    """Question key -> the authors' result for that question (the first one, if a question repeats)."""
    results = {}
    path = DATASET / AUTHORS_FOLDER / AUTHORS_RUNS[run]["results"]
    for result in load_json(path)["results"]:
        qkey = question_key(result["enterprise_name"], result["query"])
        if qkey not in results:
            results[qkey] = result
    return results


def read_from_dataset_git(path):
    """Read one file of the dataset as it is in the dataset's own git history.
    The authors' chunk folders were deleted from the dataset clone (input/), but git still has them.
    'git show HEAD:<path>' prints the file; it changes nothing on disk."""
    command = ["git", "-C", str(DATASET), "show", "HEAD:" + path]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def load_authors_chunks(run):
    """(start of the company's file name, document name) -> the full chunk texts of that document."""
    chunks = {}
    for start in CHUNK_FILE_START.values():
        path = AUTHORS_FOLDER + "/" + AUTHORS_RUNS[run]["chunk_folder"] + "/" + start + AUTHORS_RUNS[run]["chunk_file_end"]
        text = read_from_dataset_git(path)
        # One run saved a JSON list, the other one JSON record per line.
        if text.lstrip().startswith("["):
            records = json.loads(text)
        else:
            records = []
            for line in text.splitlines():
                if line.strip():
                    records.append(json.loads(line))
        for record in records:
            document = record.get("file_name") or record.get("filename")   # the two runs name it differently
            chunks.setdefault((start, document), []).extend(record["chunks"])
    return chunks


def find_full_text(chunks, company, document, preview):
    """The results file keeps only the first 200 characters of a chunk, followed by '...'.
    Find the full chunk. Look in the question's company first: the authors' search has no
    company filter, so a result can come from another company's document."""
    places = [CHUNK_FILE_START[company]]
    for start in CHUNK_FILE_START.values():
        if start not in places:
            places.append(start)
    for start in places:
        for text in chunks.get((start, document), []):
            if preview.endswith("...") and text.startswith(preview[:-3]):
                return text
            if text == preview:
                return text
    raise SystemExit("No full chunk found for: " + preview[:80])


def split_path(text, run):
    """The authors' chunks start with their heading path. Put it on the Path line, like ours.
    Fewer-token chunks: the whole first line is the path.
    Normal chunks: the path and the first words share the first line, so the path ends at the last ' > '."""
    first_line, _, rest = text.partition("\n")          # the first line, and everything after it
    if " > " not in first_line:
        return "", text.strip()
    if run == "authors, fewer-token chunks" and rest.strip():
        return first_line.strip(), rest.strip()
    path, _, start = first_line.rpartition(" > ")       # cut at the last ' > '
    return path.strip(), (start + "\n" + rest).strip()


def split_into_batches(question_ids):
    """Deal the questions into 5 batches (every 5th question), then copy the first 2 questions
    of each batch to the end of the next batch (the last batch gives its 2 to the first)."""
    batches = []
    for b in range(BATCHES):
        batches.append(question_ids[b::BATCHES])
    judged_twice = []
    for b in range(BATCHES):
        again = batches[b][:JUDGED_TWICE_PER_BATCH]
        judged_twice.extend(again)
        next_batch = (b + 1) % BATCHES
        batches[next_batch] = batches[next_batch] + again
    return batches, judged_twice


def write_batch(path, number, questions):
    """Write one batch as the plain text file the judge reads."""
    lines = [f"JUDGE BATCH {number}: {len(questions)} questions", ""]
    for q in questions:
        lines.append("=" * 70)
        lines.append(f"QUESTION {q['qid']}: {q['question']}")
        lines.append("EXPECTED PASSAGES:")
        for i, passage in enumerate(q["expected_passages"], start=1):
            lines.append(f"  [P{i}] {passage}")
        lines.append(f"CHUNKS TO JUDGE ({len(q['chunks'])}):")
        for chunk in q["chunks"]:
            lines.append("--- " + chunk["cid"])
            lines.append("Path: " + chunk["path"])
            lines.append("Text: " + chunk["text"])
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_round(folder, key, batch_questions):
    """Write the 5 batch files and key.json of one round."""
    folder.mkdir(exist_ok=True)
    for b, question_ids in enumerate(key["batches"], start=1):
        questions = []
        for qid in question_ids:
            questions.append(batch_questions[qid])
        write_batch(folder / f"batch_{b}.txt", b, questions)
    (folder / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", folder)


def read_labels(folder, key):
    """The judge's labels: question id -> chunk id (c1, c2, ...) -> True or False.
    A question judged twice keeps its labels from the first batch it is in.
    Also returns every set of labels a question got, to check the judge answers the same way twice."""
    labels = {}
    every_copy = {}
    for b, question_ids in enumerate(key["batches"], start=1):
        batch_labels = load_json(folder / f"labels_{b}.json")
        for qid in question_ids:
            given = batch_labels[qid]
            for chunk in key["questions"][qid]["chunks"]:
                if chunk not in given:
                    raise SystemExit(f"labels_{b}.json has no label for {qid} {chunk}")
            every_copy.setdefault(qid, []).append(given)
            if qid not in labels:
                labels[qid] = given
    return labels, every_copy


def judge_ids(names):
    """Shuffle the chunks of one question and give them the ids c1, c2, ..."""
    order = list(names)
    random.shuffle(order)
    ids = {}
    for i, name in enumerate(order, start=1):
        ids[name] = f"c{i}"
    return order, ids


def make_round_1():
    random.seed(ROUND_1_SEED)
    systems = load_our_systems()
    plain = systems["ours, plain"]
    normal = load_authors_results("authors, normal chunks")
    fewer = load_authors_results("authors, fewer-token chunks")

    # Pick 25 questions of each company, among the questions the authors have in both runs.
    by_company = {}
    for qid, item in plain.items():
        qkey = question_key(item["company"], item["question"])
        if qkey in normal and qkey in fewer:
            by_company.setdefault(item["company"], []).append(qid)
    picked = []
    for company in sorted(by_company):
        picked.extend(random.sample(sorted(by_company[company]), QUESTIONS_PER_COMPANY))
    random.shuffle(picked)

    key = {"questions": {}}
    batch_questions = {}
    for qid in picked:
        item = plain[qid]
        # Every chunk our 4 systems found for this question, each one once.
        found = {}                                       # our chunk id -> (path, text)
        for name in OUR_SYSTEMS:
            for chunk in systems[name][qid]["retrieved"]:
                if chunk["chunk_id"] not in found:
                    found[chunk["chunk_id"]] = (chunk["path"], chunk["text"])
        order, ids = judge_ids(found)

        # What the judge sees.
        expected = []
        for fact in item["supporting_facts"]:
            expected.append(fact["text"])
        chunks = []
        for chunk_id in order:
            chunks.append({"cid": ids[chunk_id], "path": found[chunk_id][0], "text": found[chunk_id][1]})
        batch_questions[qid] = {"qid": qid, "question": item["question"], "expected_passages": expected, "chunks": chunks}

        # What score.py needs: each system's top 5 as judge ids, and which ones copy a higher one.
        top5 = {}
        copy_of_higher = {}
        for name in OUR_SYSTEMS:
            top5[name] = []
            copy_of_higher[name] = []
            seen = []
            for chunk in systems[name][qid]["retrieved"][:TOP_K]:
                top5[name].append(ids[chunk["chunk_id"]])
                same_chunk = [chunk["doc_key"], same_text(chunk["text"])]   # same document, same text
                copy_of_higher[name].append(same_chunk in seen)
                seen.append(same_chunk)
        what_is = {}
        for chunk_id in order:
            what_is[ids[chunk_id]] = "ours: " + chunk_id
        key["questions"][qid] = {
            "company": item["company"],
            "question": item["question"],
            "expected_passages": len(item["supporting_facts"]),
            "chunks": what_is,
            "top5": top5,
            "copy_of_higher": copy_of_higher,
        }

    key["batches"], key["judged_twice"] = split_into_batches(picked)
    write_round(HERE / "round1", key, batch_questions)


def make_round_2():
    random.seed(ROUND_2_SEED)
    key1 = load_json(HERE / "round1" / "key.json")
    labels1, _ = read_labels(HERE / "round1", key1)
    systems = load_our_systems()
    results = {}
    full_chunks = {}
    for run in AUTHORS_RUNS:
        results[run] = load_authors_results(run)
        full_chunks[run] = load_authors_chunks(run)

    key = {"questions": {}, "batches": key1["batches"], "judged_twice": key1["judged_twice"]}
    batch_questions = {}
    for question_ids in key1["batches"]:
        for qid in question_ids:
            if qid in batch_questions:                  # a question judged twice is made once
                continue
            item = systems["ours, plain"][qid]
            qkey = question_key(item["company"], item["question"])

            # The authors' top 5 of both runs, as full texts. The same chunk is shown once.
            found = {}                                   # name -> (path, text)
            source = {}                                  # name -> the document it came from
            texts = {}                                   # run -> the 5 full texts, best first
            for run in AUTHORS_RUNS:
                result = results[run][qkey]
                if result["total_relevant"] != len(item["supporting_facts"]):
                    raise SystemExit(f"{qid}: the authors count a different number of expected passages")
                texts[run] = []
                for hit in result["search_results"][:TOP_K]:
                    text = find_full_text(full_chunks[run], result["enterprise_name"], hit["file_name"], hit["text"])
                    texts[run].append(text)
                    name = "authors | " + same_text(text)
                    if name not in found:
                        found[name] = split_path(text, run)
                        source[name] = hit["file_name"]

            # Two anchors: our chunks from round 1, one called relevant (if any) and one not.
            ours = {}                                    # our chunk id -> (path, text)
            for system in OUR_SYSTEMS:
                for chunk in systems[system][qid]["retrieved"]:
                    if chunk["chunk_id"] not in ours:
                        ours[chunk["chunk_id"]] = (chunk["path"], chunk["text"])
            round1_id = {}                               # our chunk id -> its id in round 1
            for cid, what in key1["questions"][qid]["chunks"].items():
                round1_id[what[len("ours: "):]] = cid
            relevant = []
            not_relevant = []
            for chunk_id in sorted(ours):
                if labels1[qid][round1_id[chunk_id]]:
                    relevant.append(chunk_id)
                else:
                    not_relevant.append(chunk_id)
            if relevant:
                anchors = random.sample(relevant, 1) + random.sample(not_relevant, 1)
            else:
                anchors = random.sample(not_relevant, 2)
            for chunk_id in anchors:
                found["ours | " + chunk_id] = ours[chunk_id]
                source["ours | " + chunk_id] = chunk_id

            order, ids = judge_ids(found)

            # What the judge sees.
            expected = []
            for fact in item["supporting_facts"]:
                expected.append(fact["text"])
            chunks = []
            for name in order:
                chunks.append({"cid": ids[name], "path": found[name][0], "text": found[name][1]})
            batch_questions[qid] = {"qid": qid, "question": item["question"], "expected_passages": expected, "chunks": chunks}

            # What score.py needs.
            top5 = {}
            copy_of_higher = {}
            gpt41_relevant = {}                          # the authors' own judge (GPT-4.1), for comparison
            for run in AUTHORS_RUNS:
                top5[run] = []
                copy_of_higher[run] = []
                gpt41_relevant[run] = []
                seen = []
                hits = results[run][qkey]["search_results"][:TOP_K]
                for hit, text in zip(hits, texts[run]):
                    top5[run].append(ids["authors | " + same_text(text)])
                    same_chunk = [hit["file_name"], same_text(text)]     # same document, same text
                    copy_of_higher[run].append(same_chunk in seen)
                    seen.append(same_chunk)
                    gpt41_relevant[run].append(bool(hit["relevant"]))
            what_is = {}
            for name in order:
                if name.startswith("ours | "):
                    what_is[ids[name]] = "ours: " + source[name]
                else:
                    what_is[ids[name]] = "authors: " + source[name]
            anchor_ids = {}                              # id in round 2 -> id in round 1
            for chunk_id in anchors:
                anchor_ids[ids["ours | " + chunk_id]] = round1_id[chunk_id]
            key["questions"][qid] = {
                "company": item["company"],
                "question": item["question"],
                "expected_passages": len(item["supporting_facts"]),
                "chunks": what_is,
                "top5": top5,
                "copy_of_higher": copy_of_higher,
                "gpt41_relevant": gpt41_relevant,
                "anchors": anchor_ids,
            }

    write_round(HERE / "round2", key, batch_questions)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2"):
        raise SystemExit("Say which round:  make_judge_batches.py 1   or   make_judge_batches.py 2")
    if sys.argv[1] == "1":
        make_round_1()
    else:
        make_round_2()
