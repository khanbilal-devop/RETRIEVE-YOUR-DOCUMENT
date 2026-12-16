"""Layer 8: answer every benchmark question from its retrieved chunks (GPU, vLLM, one model per job).

For every question the model gets the question and its top 5 chunks, and is asked to answer from
those chunks only. The Slurm job src/answering/cluster/slurm/answer.sbatch sets MODEL_PATH.

Input:  one retrieval file (output/retrieval/<source>/<chunk type>_top5.json), uploaded to the cluster.
Output: <OUT_ROOT>/<model name>/<collection>_answers.json, one record per question,
        and one line per job in <OUT_ROOT>/<model name>/run_log.jsonl.

Saving: the answers are saved after every batch of BATCH_SIZE questions in a "partial" file.
If the job is cut off (time limit, crash), the next job reads the partial file and answers only
the questions that are left. The final answers file is written when all are done. If it already
exists, the script stops BEFORE loading the model.

Bad input (no model folder, an input file that is not a retrieval file, a broken partial file)
stops the job before the model is loaded, with a message that names the file and the fault.
The process is explained in src/answering/docs/answering.md.
"""

import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path


def home(text):
    return Path(os.path.expanduser(text))


# ---- Settings (the job file sets MODEL_PATH; the others have defaults) -----------------
MODEL_PATH = home(os.environ.get("MODEL_PATH", ""))
INPUT_FILE = home(os.environ.get("INPUT_FILE", "~/answering/input/plain_chunks_top5.json"))
OUT_ROOT = home(os.environ.get("OUT_ROOT", "~/answering/results"))
MAX_NEW_TOKENS = 600          # the longest answer we allow
BATCH_SIZE = 100              # answers are saved after every batch of this many questions

NO_ANSWER = "I could not find the answer in the provided documents."

# ---- The prompt -------------------------------------------------------------------------
# SYSTEM is the fixed rules. It is the same for every question.
SYSTEM = f"""You answer questions for a company help desk. You get a question and a few passages taken from the company's own documents.

Rules:
- Use only the passages. Do not use outside knowledge and do not guess.
- If the passages do not contain the answer, reply with exactly: "{NO_ANSWER}"
- If the passages answer only part of the question, give that part and say what is missing.
- Answer directly in plain words. Keep it short: usually 1 to 4 sentences. For steps or lists, use a short numbered or bulleted list.
- Keep names, numbers, dates and prices exactly as the passages give them.
- Some passages may repeat each other or be about something else. Ignore the ones that do not help.
- At the end, name the passages you used, like this: (Sources: [1], [3])"""


def make_user_message(item):
    """The part that changes: the question, then the five passages with where each one comes from."""
    lines = ["Question: " + item["question"], "", "Passages:"]
    for chunk in item["retrieved"]:
        lines.append("")
        lines.append("[" + str(chunk["rank"]) + "] Company: " + chunk["company"]
                     + " | Document: " + chunk["doc_key"] + " | Section: " + chunk["path"])
        lines.append(chunk["text"])
    return "\n".join(lines)


def save_json(path, data):
    """Write to a temporary file first, then rename. A job that is killed never leaves a half-written file.
    A write that fails (full disk, no permission) stops the job with a message that names the file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(path)
    except OSError as error:
        raise SystemExit(f"cannot write {path}: {error}")


def check_output_folder(folder):
    """Make the results folder and check it can be written, before the model is loaded."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SystemExit(f"cannot make the results folder {folder}: {error}")
    if not os.access(folder, os.W_OK):
        raise SystemExit(f"cannot write to the results folder {folder}. Set OUT_ROOT to a folder you can write.")


# The fields the input file must have: for the file, for each question, for each chunk.
FILE_FIELDS = ["collection", "top_k", "questions"]
QUESTION_FIELDS = ["id", "company", "type", "question", "retrieved"]
CHUNK_FIELDS = ["rank", "chunk_id", "company", "doc_key", "path", "text"]
# The fields that go into the prompt as text.
QUESTION_TEXT_FIELDS = ["company", "question"]
CHUNK_TEXT_FIELDS = ["company", "doc_key", "path", "text"]


def read_input(path):
    """Read one retrieval file and check it has everything the prompt and the answer record use.
    Stops with a message that names the file, the question and the missing field."""
    if not path.is_file():
        raise SystemExit(f"input file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SystemExit(f"{path} is not a valid JSON file ({error})")
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a retrieval file (an object with {', '.join(FILE_FIELDS)})")
    for field in FILE_FIELDS:
        if field not in data:
            raise SystemExit(f"{path}: the field '{field}' is missing")
    if not isinstance(data["questions"], list) or not data["questions"]:
        raise SystemExit(f"{path}: 'questions' must be a list with at least one question")

    seen = set()
    for n, item in enumerate(data["questions"]):
        where = f"{path}, question {item.get('id', n + 1) if isinstance(item, dict) else n + 1}"
        if not isinstance(item, dict):
            raise SystemExit(f"{where}: expected an object")
        for field in QUESTION_FIELDS:
            if field not in item:
                raise SystemExit(f"{where}: the field '{field}' is missing")
        for field in QUESTION_TEXT_FIELDS:
            if not isinstance(item[field], str):
                raise SystemExit(f"{where}: '{field}' must be text")
        if item["id"] in seen:
            raise SystemExit(f"{where}: this id appears twice")
        seen.add(item["id"])
        if not isinstance(item["retrieved"], list) or not item["retrieved"]:
            raise SystemExit(f"{where}: 'retrieved' must be a list with at least one chunk")
        for chunk in item["retrieved"]:
            if not isinstance(chunk, dict):
                raise SystemExit(f"{where}: a retrieved chunk is not an object")
            for field in CHUNK_FIELDS:
                if field not in chunk:
                    raise SystemExit(f"{where}: a retrieved chunk has no '{field}'")
            for field in CHUNK_TEXT_FIELDS:
                if not isinstance(chunk[field], str):
                    raise SystemExit(f"{where}: chunk {chunk['chunk_id']}: '{field}' must be text")
    return data


def read_partial(path, question_ids):
    """The answers saved by an earlier job that was cut off ([] if there is no partial file).
    They must belong to this input: an answer to a question the input does not have stops the job."""
    if not path.exists():
        return []
    try:
        answers = json.loads(path.read_text(encoding="utf-8"))["answers"]
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as error:
        raise SystemExit(f"{path} is broken ({type(error).__name__}). Delete it to answer every question again.")
    if not isinstance(answers, list) or not all(isinstance(a, dict) and "id" in a for a in answers):
        raise SystemExit(f"{path} is broken (its answers have no ids). Delete it to answer every question again.")
    foreign = [a["id"] for a in answers if a["id"] not in question_ids]
    if foreign:
        raise SystemExit(f"{path} has answers to {len(foreign)} questions that are not in the input file "
                         f"(first: {foreign[0]}). It belongs to another input. Delete it or use the right INPUT_FILE.")
    return answers


def make_answer(item, output):
    """Turn one model output into the record we save for a question."""
    return {
        "id": item["id"],
        "company": item["company"],
        "type": item["type"],
        "question": item["question"],
        "answer": output.outputs[0].text.strip(),
        "finish_reason": output.outputs[0].finish_reason,
        "retrieved_chunk_ids": [chunk["chunk_id"] for chunk in item["retrieved"]],
    }


def main():
    # Check the settings and the input before anything else, so a mistake costs seconds, not a GPU job.
    if MODEL_PATH == Path("."):
        raise SystemExit("MODEL_PATH is not set. The job file passes it: sbatch --export=ALL,MODEL_PATH=<model folder> ...")
    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model folder not found: '{MODEL_PATH}'")
    data = read_input(INPUT_FILE)
    questions = data["questions"]
    model_folder = OUT_ROOT / MODEL_PATH.name
    out_file = model_folder / (data["collection"] + "_answers.json")
    partial_file = model_folder / (data["collection"] + "_answers.partial.json")
    print(f"model: {MODEL_PATH.name} | questions: {len(questions)} | collection: {data['collection']}", flush=True)
    if out_file.exists():
        print(f"{out_file} already exists. Nothing to do. Not loading the model.", flush=True)
        return
    check_output_folder(model_folder)

    # Answers saved by an earlier job that was cut off. We keep them and answer only the rest.
    answers = read_partial(partial_file, {item["id"] for item in questions})
    done_ids = set(answer["id"] for answer in answers)
    todo = [item for item in questions if item["id"] not in done_ids]
    print(f"already answered: {len(answers)} | left to answer: {len(todo)}", flush=True)

    job_start = time.time()
    load_seconds = 0.0
    generate_seconds = 0.0
    vllm_version = None
    totals = {"prompt_tokens": 0, "new_tokens": 0}

    if todo:
        # ---- Load the model (the same settings as the enrichment runs) -----------------
        import vllm
        from vllm import LLM, SamplingParams

        vllm_version = vllm.__version__
        print(f"vLLM {vllm_version}", flush=True)
        extra_settings = {}
        if "mistral" in MODEL_PATH.name.lower():
            extra_settings = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
        template_settings = {"enable_thinking": False} if "qwen3" in MODEL_PATH.name.lower() else None

        llm = LLM(
            model=str(MODEL_PATH),
            dtype="bfloat16",
            max_model_len=32768,
            gpu_memory_utilization=0.90,
            **extra_settings,
        )
        load_seconds = time.time() - job_start
        print(f"model loaded in {load_seconds:.0f}s", flush=True)

        # ---- Answer in batches. Save after each batch. -------------------------------------
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start:start + BATCH_SIZE]
            conversations = []
            for item in batch:
                conversations.append([{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": make_user_message(item)}])

            generate_start = time.time()
            outputs = llm.chat(conversations, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS),
                               use_tqdm=False, chat_template_kwargs=template_settings)
            generate_seconds += time.time() - generate_start
            # One reply per question, or answers would go missing without a word.
            if len(outputs) != len(batch):
                raise SystemExit(f"the model gave {len(outputs)} replies for {len(batch)} questions. "
                                 "Stopping; the answers of earlier batches are kept in the partial file.")

            for item, output in zip(batch, outputs):
                answers.append(make_answer(item, output))
                totals["prompt_tokens"] += len(output.prompt_token_ids)
                totals["new_tokens"] += len(output.outputs[0].token_ids)

            save_json(partial_file, {"model": MODEL_PATH.name, "collection": data["collection"],
                                     "top_k": data["top_k"], "answers": answers})
            print(f"answered {len(answers)} of {len(questions)} (saved)", flush=True)

        del llm
        gc.collect()

    # ---- All done: write the final file in the order of the questions, then remove the partial one ----
    by_id = {answer["id"]: answer for answer in answers}
    final_answers = [by_id[item["id"]] for item in questions]
    save_json(out_file, {"model": MODEL_PATH.name, "collection": data["collection"],
                         "top_k": data["top_k"], "answers": final_answers})
    if partial_file.exists():
        partial_file.unlink()

    cut_off = sum(1 for a in final_answers if a["finish_reason"] == "length")      # hit the token limit
    think_tags = sum(1 for a in final_answers if "<think>" in a["answer"] or "</think>" in a["answer"])
    no_answer = sum(1 for a in final_answers if NO_ANSWER in a["answer"])
    print(f"saved {len(final_answers)} answers to {out_file}")
    print(f"generating: {generate_seconds:.0f}s | answers cut off at the limit: {cut_off}"
          f" | 'could not find' answers: {no_answer} | think tags: {think_tags}")
    if think_tags:
        print("WARNING: some answers contain thinking tags, so thinking is NOT off for this model.")

    write_log_line(model_folder / "run_log.jsonl", {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL_PATH.name,
        "vllm": vllm_version,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "collection": data["collection"],
        "questions": len(questions),
        "answered_by_earlier_jobs": len(final_answers) - len(todo),
        "answered_by_this_job": len(todo),
        "load_seconds": round(load_seconds, 1),
        "generate_seconds": round(generate_seconds, 1),
        "cut_off": cut_off,
        "think_tags": think_tags,
        "no_answer": no_answer,
        **totals,
    })


def write_log_line(path, record):
    """Add one line to the run log. A failed write stops with a message, after the answers are saved."""
    try:
        with open(path, "a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
    except OSError as error:
        raise SystemExit(f"the answers are saved, but the run log {path} cannot be written: {error}")


# True only when the file is started directly (python run_answer.py), not when another file imports it.
if __name__ == "__main__":
    main()
