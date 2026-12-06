# run_answer.py
#
# What this script does:
#   For every benchmark question, give the model the question and its top 5 retrieved chunks,
#   and ask it to answer from those chunks only. One model per job (the sbatch file sets MODEL_PATH).
#
# Input:  the file made by retrieve_top5.py (questions + their top 5 chunks).
# Output: <OUT_ROOT>/<model name>/<collection>_answers.json, one record per question.
#
# It is safe to run twice: if the answers file already exists, it stops BEFORE loading the model.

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


def main():
    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model folder not found: '{MODEL_PATH}'")
    if not INPUT_FILE.exists():
        raise SystemExit(f"input file not found: {INPUT_FILE}")

    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    questions = data["questions"]
    out_file = OUT_ROOT / MODEL_PATH.name / (data["collection"] + "_answers.json")
    print(f"model: {MODEL_PATH.name} | questions: {len(questions)} | collection: {data['collection']}", flush=True)
    if out_file.exists():
        print(f"{out_file} already exists. Nothing to do. Not loading the model.", flush=True)
        return

    # ---- Load the model (the same settings as the enrichment runs) -------------------
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vLLM {vllm.__version__}", flush=True)
    extra_settings = {}
    if "mistral" in MODEL_PATH.name.lower():
        extra_settings = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    template_settings = {"enable_thinking": False} if "qwen3" in MODEL_PATH.name.lower() else None

    job_start = time.time()
    llm = LLM(
        model=str(MODEL_PATH),
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        **extra_settings,
    )
    load_seconds = time.time() - job_start
    print(f"model loaded in {load_seconds:.0f}s", flush=True)

    # ---- One conversation per question, then answer them all at once -------------------
    conversations = []
    for item in questions:
        conversations.append([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": make_user_message(item)}])

    generate_start = time.time()
    outputs = llm.chat(conversations, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS),
                       use_tqdm=False, chat_template_kwargs=template_settings)
    generate_seconds = time.time() - generate_start

    # ---- Collect the answers ---------------------------------------------------------------
    totals = {"questions": len(questions), "cut_off": 0, "think_tags": 0, "no_answer": 0,
              "prompt_tokens": 0, "new_tokens": 0}
    answers = []
    for item, output in zip(questions, outputs):
        text = output.outputs[0].text.strip()
        finish_reason = output.outputs[0].finish_reason
        totals["prompt_tokens"] += len(output.prompt_token_ids)
        totals["new_tokens"] += len(output.outputs[0].token_ids)
        if finish_reason == "length":
            totals["cut_off"] += 1                      # the answer hit the token limit
        if "<think>" in text or "</think>" in text:
            totals["think_tags"] += 1
        if NO_ANSWER in text:
            totals["no_answer"] += 1
        answers.append({
            "id": item["id"],
            "company": item["company"],
            "type": item["type"],
            "question": item["question"],
            "answer": text,
            "finish_reason": finish_reason,
            "retrieved_chunk_ids": [chunk["chunk_id"] for chunk in item["retrieved"]],
        })

    save_json(out_file, {"model": MODEL_PATH.name, "collection": data["collection"],
                         "top_k": data["top_k"], "answers": answers})

    print(f"saved {len(answers)} answers to {out_file}")
    print(f"generating: {generate_seconds:.0f}s | answers cut off at the limit: {totals['cut_off']}"
          f" | 'could not find' answers: {totals['no_answer']} | think tags: {totals['think_tags']}")
    if totals["think_tags"]:
        print("WARNING: some answers contain thinking tags, so thinking is NOT off for this model.")

    with open(OUT_ROOT / MODEL_PATH.name / "run_log.jsonl", "a", encoding="utf-8") as log:   # one line per job
        log.write(json.dumps({
            "time": datetime.now().isoformat(timespec="seconds"),
            "model": MODEL_PATH.name,
            "vllm": vllm.__version__,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "collection": data["collection"],
            "load_seconds": round(load_seconds, 1),
            "generate_seconds": round(generate_seconds, 1),
            **totals,
        }) + "\n")

    del llm
    gc.collect()


if __name__ == "__main__":
    main()
