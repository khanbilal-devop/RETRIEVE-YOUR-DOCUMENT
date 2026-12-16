# run_full.py
#
# What this script does:
#   Enrich EVERY chunk of the corpus with one model (the one named in model.txt): a summary,
#   questions, keywords and related words. It reuses the prompts and the checks of the three
#   scripts we already tested, so the results follow exactly the rules we scored.
#
# It is safe to run twice:
#   - each document is saved as soon as it is finished (in groups of 25 documents);
#   - on start it skips documents that already have a result file;
#   - if nothing is left to do, it stops BEFORE loading the model.
# So a second job picks up where the first one stopped.
#
# Two ways to run it:
#   normal  (default)   enrich the documents that have no result file yet.
#   repair  (REPAIR=1)  do NOT enrich anything new. Find the chunks whose summary and questions
#                       failed ("bad reply" in "missing") and ask the model again, for those only.
#
# A reply that cannot be read is no longer thrown away: the reason and the raw reply are saved
# in the chunk, under "failures" (or, after a repair, under "repaired").
#
# It enriches the chunks of every source in SOURCES: md, docx, pdf/pymupdf and pdf/docling.
# Results go to  ~/enrichment/results/<Company>/<source>/<document>.json  (the chunk, plus "enrichment"),
# the same place under results/ as the chunk file has under chunks/.
#
# The summary prompt shows the whole document. For md that is the original Markdown file, as before.
# For the other sources it is the document as that source's own parser read it: its chunks put back
# together in order. So each format is enriched only from its own parsing, and the formats can be compared.

import gc
import importlib.util
import json
import os
import time
from datetime import datetime
from pathlib import Path


def home(text):
    return Path(os.path.expanduser(text))


# ---- Settings ----------------------------------------------------------------------
MODEL_PATH = home(os.environ.get("MODEL_PATH", ""))                       # set by run_full.sbatch from model.txt
CHUNKS_DIR = home(os.environ.get("CHUNKS_DIR", "~/data/chunks"))          # the chunk files
DOCS_DIR = home(os.environ.get("DOCS_DIR", "~/data/document"))            # the original documents
SCRIPTS_DIR = home(os.environ.get("SCRIPTS_DIR", str(Path(__file__).resolve().parent / "steps")))   # the three tested scripts (steps/ next to this file)
OUT_DIR = home(os.environ.get("OUT_DIR", "~/enrichment/results"))         # where the results go
GROUP_DOCS = int(os.environ.get("GROUP_DOCS", "25"))                      # documents per group (saved together)
REPAIR = os.environ.get("REPAIR", "") == "1"                              # repair mode (see above)
SOURCES = os.environ.get("SOURCES", "md,docx,pdf/pymupdf,pdf/docling").split(",")   # the chunk folders to enrich
MAX_PROMPT_TOKENS = 30000                                                # the model accepts 32768 in all
SUMMARY_FAILED = "summary and questions: bad reply"                       # the text we look for in "missing"

# The three tested scripts. We import them to use their prompts and their checks.
SCRIPT_FILES = {
    "summary": "summary_questions.py",
    "keywords": "keywords.py",
    "related": "related_words.py",
}


def load_script(key):
    """Import one of the tested scripts from its file. Its main() does not run (it has the guard)."""
    path = SCRIPTS_DIR / SCRIPT_FILES[key]
    if not path.exists():
        raise SystemExit(f"cannot find {path}")
    spec = importlib.util.spec_from_file_location(f"tested_{key}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_chunk_file(path, base):
    """Read one chunk (or result) file and check that every chunk has the fields the prompts need.

    Stops the job with a clear message if the file is broken. This happens before the model is
    loaded, so a bad input costs seconds, not a GPU job. `base` is only used to name the file.
    """
    name = path.relative_to(base).as_posix()
    try:
        chunks = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{name}: not valid JSON ({error.msg} at line {error.lineno}). Fix the file or remove it.")
    except UnicodeDecodeError:
        raise SystemExit(f"{name}: not UTF-8 text. Fix the file or remove it.")
    if not isinstance(chunks, list):
        raise SystemExit(f"{name}: expected a list of chunks, found {type(chunks).__name__}.")
    for number, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise SystemExit(f"{name}, chunk {number}: expected an object, found {type(chunk).__name__}.")
        for field in ("id", "text", "path"):
            if not isinstance(chunk.get(field), str):
                raise SystemExit(f"{name}, chunk {number}: the '{field}' field is missing or not text.")
    return chunks


def save_json(path, data):
    """Write to a temporary file first, then rename. A job that is killed never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def diagnose(reply, finish_reason):
    """Say WHY a summary-and-questions reply could not be read. Used only for replies that failed."""
    if finish_reason == "length":
        return "the reply was cut off at the token limit"
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return "no JSON object in the reply"
    try:
        data = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as error:
        return f"invalid JSON: {error.msg} (at character {error.pos})"
    if not isinstance(data, dict) or "summary" not in data or "questions" not in data:
        return "the JSON has no summary key or no questions key"
    return "summary is not text or questions is not a list"


def load_model():
    """Load the model into vLLM with the same settings as the scored runs. Returns the engine and the load time."""
    import vllm
    from vllm import LLM

    print(f"vLLM {vllm.__version__}", flush=True)
    extra_settings = {}
    if "mistral" in MODEL_PATH.name.lower():
        extra_settings = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    start = time.time()
    llm = LLM(
        model=str(MODEL_PATH),
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        **extra_settings,
    )
    load_seconds = time.time() - start
    print(f"model loaded in {load_seconds:.0f}s", flush=True)
    return llm, load_seconds, vllm.__version__


def write_log(entry):
    """One line per job, appended to results/run_log.jsonl."""
    with open(OUT_DIR / "run_log.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"),
                              "model": MODEL_PATH.name, "slurm_job": os.environ.get("SLURM_JOB_ID"), **entry}) + "\n")


def check_model_marker():
    """One output folder holds one model only. Never mix two models in the same results."""
    marker = OUT_DIR / "MODEL.txt"
    if marker.exists() and marker.read_text().strip() != MODEL_PATH.name:
        raise SystemExit(f"{OUT_DIR} already holds results of {marker.read_text().strip()}, not {MODEL_PATH.name}. Stopping.")
    return marker


# ---- Finding the files and the whole-document text ----------------------------------------
def markdown_documents(clean):
    """The original Markdown files: {(company, cleaned name): file}."""
    return {(p.parent.parent.name, clean(p.stem)): p for p in DOCS_DIR.glob("*/md/*.md")}


def document_from_chunks(chunks):
    """The document as its own parser read it: the chunks in order, with the section path above
    each new section, like the headings of a document."""
    lines, last_path = [], None
    for chunk in chunks:
        if chunk.get("path") and chunk["path"] != last_path:
            lines.append(f"\n## {chunk['path']}")
            last_path = chunk["path"]
        lines.append(chunk["text"])
    return "\n".join(lines).strip()


def document_text(relative, chunks, markdown_files, clean):
    """The whole-document text for the summary prompt, or None if it cannot be found.
    `relative` is the chunk file's place under chunks/, for example Acme/pdf/docling/guide.json."""
    company, source = relative.parts[0], "/".join(relative.parts[1:-1])
    if source == "md":
        found = markdown_files.get((company, clean(relative.stem)))
        return found.read_text(encoding="utf-8") if found else None
    return document_from_chunks(chunks)


def find_chunk_files(folder):
    """Every chunk (or result) file of the chosen sources under `folder`, in order."""
    files = []
    for source in SOURCES:
        files += folder.glob(f"*/{source}/*.json")
    return sorted(files)


def find_pending(clean):
    """The chunk files not done yet. Returns (all chunk files, [(chunk file, document text)], files with no document)."""
    markdown_files = markdown_documents(clean)
    chunk_files = find_chunk_files(CHUNKS_DIR)
    pending, no_document = [], []
    for chunk_file in chunk_files:
        relative = chunk_file.relative_to(CHUNKS_DIR)
        if (OUT_DIR / relative).exists():
            continue                                                  # already done by an earlier job
        chunks = read_chunk_file(chunk_file, CHUNKS_DIR)                  # stops with a clear message if broken
        document = document_text(relative, chunks, markdown_files, clean)
        if document is None:
            no_document.append(chunk_file)
            print("NO DOCUMENT FOUND:", relative, flush=True)
            continue
        pending.append((chunk_file, document))
    return chunk_files, pending, no_document


# ---- Normal mode: enrich the documents that are not done yet --------------------------
def enrich(summary_mod, keywords_mod, related_mod):
    marker = check_model_marker()

    chunk_files, pending, no_document = find_pending(summary_mod.clean)

    print(f"model: {MODEL_PATH.name} | {len(chunk_files)} chunk files | done: {len(chunk_files) - len(pending) - len(no_document)}"
          f" | to do: {len(pending)} | no document: {len(no_document)}", flush=True)
    if not pending:
        print("Nothing left to do. Not loading the model.", flush=True)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    marker.write_text(MODEL_PATH.name + "\n")

    from vllm import SamplingParams
    job_start = time.time()
    llm, load_seconds, vllm_version = load_model()
    template_settings = {"enable_thinking": False} if "qwen3" in MODEL_PATH.name.lower() else None
    params = SamplingParams(temperature=0.0, max_tokens=1024)
    tokenizer = llm.get_tokenizer()

    def too_long(text):
        """True if this text alone would be too long for the model."""
        try:
            return len(tokenizer.encode(text)) > MAX_PROMPT_TOKENS
        except Exception:
            return len(text) // 3 > MAX_PROMPT_TOKENS               # rough guess if the tokenizer cannot say

    totals = {"documents": 0, "chunks": 0, "bad_replies": 0, "think_tags": 0, "long_documents": 0,
              "keywords_dropped": 0, "related_words_dropped": 0,
              "prompt_tokens": 0, "new_tokens": 0}
    generate_seconds = 0.0

    for start in range(0, len(pending), GROUP_DOCS):
        group = pending[start:start + GROUP_DOCS]
        conversations, plan = [], []       # plan[i] says what conversation i is: (file number, chunk number, kind)
        loaded = []
        for file_number, (chunk_file, document) in enumerate(group):
            chunks = read_chunk_file(chunk_file, CHUNKS_DIR)
            loaded.append(chunks)
            for chunk_number, chunk in enumerate(chunks):
                summary_message = summary_mod.make_user_message(document, chunk)
                if too_long(summary_message):                         # a very long document: leave the document out
                    totals["long_documents"] += 1
                    summary_message = summary_mod.make_user_message(
                        "(The whole document is too long to show. Use only the chunk and its path.)", chunk)
                for kind, system, message in (
                    ("summary", summary_mod.SYSTEM, summary_message),
                    ("keywords", keywords_mod.SYSTEM, keywords_mod.make_user_message(chunk)),
                    ("related", related_mod.SYSTEM, related_mod.make_user_message(chunk)),
                ):
                    conversations.append([{"role": "system", "content": system}, {"role": "user", "content": message}])
                    plan.append((file_number, chunk_number, kind))

        generate_start = time.time()
        outputs = llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs=template_settings)
        generate_seconds += time.time() - generate_start

        # Collect the replies of each chunk: {(file, chunk): {kind: (reply text, why it stopped)}}.
        replies = {}
        for (file_number, chunk_number, kind), output in zip(plan, outputs):
            text = output.outputs[0].text
            totals["prompt_tokens"] += len(output.prompt_token_ids)
            totals["new_tokens"] += len(output.outputs[0].token_ids)
            if "<think>" in text or "</think>" in text:
                totals["think_tags"] += 1
            replies.setdefault((file_number, chunk_number), {})[kind] = (text, output.outputs[0].finish_reason)

        # Read and check the replies, then save one file per document.
        for file_number, (chunk_file, _) in enumerate(group):
            merged = []
            for chunk_number, chunk in enumerate(loaded[file_number]):
                text = replies[(file_number, chunk_number)]
                enrichment = {"summary": None, "questions": None, "keywords": None, "related_words": None,
                              "dropped_keywords": None, "dropped_related_words": None}
                missing, failures = [], {}

                reply, finish = text["summary"]
                result = summary_mod.read_reply(reply)
                if "error" in result:
                    missing.append(SUMMARY_FAILED)
                    failures["summary and questions"] = {"reason": diagnose(reply, finish), "raw_reply": reply}
                else:
                    enrichment["summary"], enrichment["questions"] = result["summary"], result["questions"]

                reply, finish = text["keywords"]
                words = keywords_mod.read_reply(reply)
                if words is None:
                    missing.append("keywords: bad reply")
                    failures["keywords"] = {"reason": "the reply could not be read as JSON with a keywords list", "raw_reply": reply}
                else:
                    enrichment["keywords"], enrichment["dropped_keywords"] = keywords_mod.check_keywords(words, chunk)
                    totals["keywords_dropped"] += len(enrichment["dropped_keywords"])

                reply, finish = text["related"]
                words = related_mod.read_reply(reply)
                if words is None:
                    missing.append("related words: bad reply")
                    failures["related words"] = {"reason": "the reply could not be read as JSON with a related_words list", "raw_reply": reply}
                else:
                    enrichment["related_words"], enrichment["dropped_related_words"] = related_mod.check_related_words(words, chunk)
                    totals["related_words_dropped"] += len(enrichment["dropped_related_words"])

                totals["bad_replies"] += len(missing)
                record = {**chunk, "enrichment": enrichment, "missing": missing}
                if failures:
                    record["failures"] = failures                     # why it failed, and what the model wrote
                merged.append(record)
                totals["chunks"] += 1

            save_json(OUT_DIR / chunk_file.relative_to(CHUNKS_DIR), merged)   # saved: a later job will skip this document
            totals["documents"] += 1

        elapsed = time.time() - job_start
        print(f"saved {totals['documents']} of {len(pending)} documents | {totals['chunks']} chunks | {elapsed / 60:.1f} min", flush=True)

    print(f"finished this job. documents: {totals['documents']} | chunks: {totals['chunks']} | generating: {generate_seconds:.0f}s")
    print(f"bad replies: {totals['bad_replies']} | think tags: {totals['think_tags']} | long documents: {totals['long_documents']}")
    print(f"keywords dropped: {totals['keywords_dropped']} | related words dropped: {totals['related_words_dropped']}")
    if totals["think_tags"]:
        print("WARNING: some replies contain thinking tags, so thinking is NOT off for this model.")
    if no_document:
        print(f"WARNING: {len(no_document)} chunk files have no document and were skipped.")

    write_log({"mode": "enrich", "vllm": vllm_version, "load_seconds": round(load_seconds, 1),
               "generate_seconds": round(generate_seconds, 1), "total_seconds": round(time.time() - job_start, 1),
               "no_document": len(no_document), **totals})
    del llm
    gc.collect()


# ---- Repair mode: ask again, only for the chunks whose summary and questions failed ------
def repair(summary_mod):
    check_model_marker()

    # 1. Find the chunks to repair, in the result files that already exist.
    markdown_files = markdown_documents(summary_mod.clean)
    files = {}                                                        # {result file: its chunks}
    targets = []                                                      # (result file, position in file, document text)
    for result_file in find_chunk_files(OUT_DIR):
        records = read_chunk_file(result_file, OUT_DIR)                   # stops with a clear message if broken
        for position, record in enumerate(records):
            if SUMMARY_FAILED in record.get("missing", []):
                # The records hold the chunk fields too, so the document is built the same way as before.
                document = document_text(result_file.relative_to(OUT_DIR), records, markdown_files, summary_mod.clean)
                if document is None:
                    print("NO DOCUMENT FOUND:", result_file.relative_to(OUT_DIR), flush=True)
                    continue
                files[result_file] = records
                targets.append((result_file, position, document))

    print(f"model: {MODEL_PATH.name} | REPAIR mode | chunks to repair: {len(targets)}", flush=True)
    if not targets:
        print("Nothing to repair. Not loading the model.", flush=True)
        return

    from vllm import SamplingParams
    job_start = time.time()
    llm, load_seconds, vllm_version = load_model()
    template_settings = {"enable_thinking": False} if "qwen3" in MODEL_PATH.name.lower() else None
    tokenizer = llm.get_tokenizer()

    def too_long(text):
        try:
            return len(tokenizer.encode(text)) > MAX_PROMPT_TOKENS
        except Exception:
            return len(text) // 3 > MAX_PROMPT_TOKENS

    # 2. The same prompt as before, one conversation per chunk.
    conversations = []
    for result_file, position, document in targets:
        chunk = files[result_file][position]                          # the record holds the path and the text
        message = summary_mod.make_user_message(document, chunk)
        if too_long(message):
            message = summary_mod.make_user_message(
                "(The whole document is too long to show. Use only the chunk and its path.)", chunk)
        conversations.append([{"role": "system", "content": summary_mod.SYSTEM}, {"role": "user", "content": message}])

    # 3. Attempt 1: the same settings as before (temperature 0), but with room for a longer reply.
    #    At temperature 0 the same prompt gives the same reply, so if the reply was only cut off
    #    at the old limit of 1024 tokens, this fixes it.
    generate_start = time.time()
    first = llm.chat(conversations, SamplingParams(temperature=0.0, max_tokens=4096), use_tqdm=False,
                     chat_template_kwargs=template_settings)
    outcome = {}                                                      # {target number: (result, fixed by)}
    first_failure = {}                                                # {target number: (reason, raw reply)}
    retry = []
    for number, output in enumerate(first):
        reply = output.outputs[0].text
        result = summary_mod.read_reply(reply)
        if "error" in result:
            first_failure[number] = (diagnose(reply, output.outputs[0].finish_reason), reply)
            retry.append(number)
        else:
            outcome[number] = (result, "same prompt, temperature 0, longer reply limit (4096 tokens)")
            # Same prompt and temperature 0, so the only change is the limit: the old reply was cut off at 1024 tokens.
            first_failure[number] = ("the reply was cut off at the old limit of 1024 tokens (it reads fine with 4096)", None)

    # 4. Attempt 2, only for the chunks that still fail: ask 8 times with a little randomness
    #    and take the first reply that can be read.
    if retry:
        again = llm.chat([conversations[n] for n in retry],
                         SamplingParams(temperature=0.5, max_tokens=4096, n=8), use_tqdm=False,
                         chat_template_kwargs=template_settings)
        for number, output in zip(retry, again):
            for attempt, candidate in enumerate(output.outputs, start=1):
                result = summary_mod.read_reply(candidate.text)
                if "error" not in result:
                    outcome[number] = (result, f"temperature 0.5, attempt {attempt} of 8")
                    break
    generate_seconds = time.time() - generate_start

    # 5. Put the results into the chunks and save every changed file.
    for number, (result_file, position, _) in enumerate(targets):
        record = files[result_file][position]
        reason, raw_reply = first_failure.get(number, (None, None))
        if number in outcome:
            result, fixed_by = outcome[number]
            record["enrichment"]["summary"] = result["summary"]
            record["enrichment"]["questions"] = result["questions"]
            record["missing"] = [m for m in record["missing"] if m != SUMMARY_FAILED]
            record.pop("failures", None)
            record["repaired"] = {"first_failure": reason, "first_raw_reply": raw_reply, "fixed_by": fixed_by}
        else:
            record["failures"] = {"summary and questions": {"reason": reason + " (also failed on 8 more attempts)",
                                                            "raw_reply": raw_reply}}
    for result_file, records in files.items():
        save_json(result_file, records)

    fixed = len(outcome)
    print(f"\nrepaired {fixed} of {len(targets)} chunks | {(time.time() - job_start) / 60:.1f} min")
    for number, (result_file, position, _) in enumerate(targets):
        status = "FIXED" if number in outcome else "STILL FAILING"
        why = first_failure.get(number, ("-",))[0]
        print(f"  {status:13} {result_file.relative_to(OUT_DIR)} chunk #{position + 1} | first failure: {why}")
    write_log({"mode": "repair", "vllm": vllm_version, "load_seconds": round(load_seconds, 1),
               "generate_seconds": round(generate_seconds, 1), "total_seconds": round(time.time() - job_start, 1),
               "chunks_to_repair": len(targets), "chunks_repaired": fixed})
    del llm
    gc.collect()


def main():
    if MODEL_PATH == Path("."):
        # An empty MODEL_PATH becomes "." (the current folder), which exists, so check it first.
        raise SystemExit("MODEL_PATH is not set. run_full.sbatch sets it from model.txt.")
    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model folder not found: '{MODEL_PATH}'. Check model.txt.")
    summary_mod, keywords_mod, related_mod = load_script("summary"), load_script("keywords"), load_script("related")
    try:
        if REPAIR:
            repair(summary_mod)
        else:
            enrich(summary_mod, keywords_mod, related_mod)
    except OSError as error:
        # A full disk or a folder we may not write to. In normal mode the results folder and
        # MODEL.txt are written before the model loads, so this usually stops before any GPU time.
        raise SystemExit(f"cannot read or write the files: {error}")


if __name__ == "__main__":
    main()
