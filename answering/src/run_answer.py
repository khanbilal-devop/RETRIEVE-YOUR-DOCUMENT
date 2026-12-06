# run_answer.py
#
# What this script does:
#   For every benchmark question, give the model the question and its top 5 retrieved chunks,
#   and ask it to answer from those chunks only. One model per job (the sbatch file sets MODEL_PATH).
#
# Input:  the file made by retrieve_top5.py (questions + their top 5 chunks).
# Output: <OUT_ROOT>/<model name>/<collection>_answers.json, one record per question.
#
# Saving: the answers are saved after every batch of BATCH_SIZE questions in a "partial" file.
# If the job is cut off (time limit, crash), the next job reads the partial file and answers
# only the questions that are left. The final answers file is written when all are done.
# If the final answers file already exists, the script stops BEFORE loading the model.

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
    """Write to a temporary file first, then rename. A job that is killed never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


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
    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model folder not found: '{MODEL_PATH}'")
    if not INPUT_FILE.exists():
        raise SystemExit(f"input file not found: {INPUT_FILE}")

    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    questions = data["questions"]
    model_folder = OUT_ROOT / MODEL_PATH.name
    out_file = model_folder / (data["collection"] + "_answers.json")
    partial_file = model_folder / (data["collection"] + "_answers.partial.json")
    print(f"model: {MODEL_PATH.name} | questions: {len(questions)} | collection: {data['collection']}", flush=True)
    if out_file.exists():
        print(f"{out_file} already exists. Nothing to do. Not loading the model.", flush=True)
        return

    # Answers saved by an earlier job that was cut off. We keep them and answer only the rest.
    answers = []
    if partial_file.exists():
        answers = json.loads(partial_file.read_text(encoding="utf-8"))["answers"]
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

    with open(model_folder / "run_log.jsonl", "a", encoding="utf-8") as log:   # one line per job
        log.write(json.dumps({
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
        }) + "\n")


if __name__ == "__main__":
    main()
