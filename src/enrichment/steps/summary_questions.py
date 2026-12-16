# summary_questions.py
#
# What this script does:
#   For each of the 50 test chunks, ask the model for a summary and questions,
#   then save what it answers. One model per run.

# ---- 1. Imports --------------------------------------------------------------
# "import" means: bring in code that someone else already wrote, so we can use it.

import gc                    # Python itself. Used once at the end to tidy up memory.
import json                  # Python itself. Reads and writes JSON files.
import os                    # Python itself. Used to read settings from the computer.
import time                  # Python itself. Used to measure how long things take.
from pathlib import Path     # Python itself. A tidy way to work with file and folder paths.

# ---- 2. Settings -------------------------------------------------------------
# os.environ.get("NAME", "default") reads a setting called NAME. The job file sets it
# before it starts this script. If it is not set, we use the default after the comma.
# This is how the same script can run four different models: the job file says which one.
#
# os.path.expanduser turns "~" into your home folder (Python does not understand "~" alone).
# Path(...) turns the text into a path object. We can then use "/" to join paths,
# and things like .name (the last part of the path) and .parent (the folder above).

MODEL_PATH = Path(os.path.expanduser(os.environ.get("MODEL_PATH", "~/models/Qwen2.5-7B-Instruct")))
SAMPLE_FILE = Path(os.path.expanduser(os.environ.get("SAMPLE_FILE", "~/expirements/enrichment/sample50.json")))
CHUNKS_DIR = Path(os.path.expanduser("~/data/chunks"))     # where the chunk files are
DOCS_DIR = Path(os.path.expanduser("~/data/document"))     # where the original documents are
OUT_ROOT = Path(
    os.path.expanduser(os.environ.get("OUT_ROOT", "~/expirements/enrichment/summary_and_questions_enrichment"))
)

# Results go to <OUT_ROOT>/<model name>/<Company>/md/<document>.json
# MODEL_PATH.name is the model's folder name, for example "Qwen3-32B".
OUT_DIR = OUT_ROOT / MODEL_PATH.name

# ---- 3. The prompt -----------------------------------------------------------
# SYSTEM is the fixed rules. It is the same for every chunk.
# The text between the triple quotes is one long piece of text.

SYSTEM = """You help a search system. You get a whole document, and then one chunk (a piece) of it.
Use the document only to understand the chunk. Describe only what the chunk itself says.

Reply with only a JSON object that has two keys: "summary" and "questions".

"summary": one or two plain sentences, at most 40 words, that say what the chunk is about.
  - Give the actual facts or topic. Do not start with "The chunk", "This text",
    "This section" or anything like it.
  - Name the subject (the product, company, service or topic), so the summary
    makes sense on its own. You can take the name from the document or the section path.
  - Do not just repeat the chunk. Say it shorter.

"questions": up to 5 questions that a person could type into a search box and that
this chunk answers.
  - Each question must be fully answered by the chunk text. Never ask about anything
    the chunk does not say.
  - Each question must make sense on its own. Name the subject in the question.
    Never write "this section", "the chunk", "the document", "the text" or "the above".
  - Write them the way people really ask, in plain words, from different angles
    (what, how, how much, where, when, who). Do not ask the same thing twice in different words.
  - Five is the most, not a target. Give only as many as the chunk supports.
    If it supports just one question, give just one.
  - If the chunk has no real information (for example only a slogan or a thank-you line),
    give an empty list: []."""


def make_user_message(document, chunk):
    """The part of the prompt that changes: the document, then the path and the chunk.

    The order matters for vLLM's cache. Everything before the "----------" line is the
    same for all chunks of one document, so vLLM can reuse its work for that part.
    The f before the quotes lets us put values inside the text with {curly brackets}.
    """
    return f"""Whole document:
{document}

----------

Section path: {chunk['path']}

The chunk to describe:
{chunk['text']}"""


# ---- 4. Two small helper functions ---------------------------------------------
# A "def" defines our own function: a named piece of code we can use again.

def clean(name):
    """Make two file names comparable.

    The chunk file names and the document file names differ in small ways: capital
    letters, double spaces, and different kinds of dash. This removes those differences.
    """
    for dash in "\u2013\u2014\u2010\u2011":   # the long dashes
        name = name.replace(dash, "-")         # .replace is a Python text method
    return " ".join(name.lower().split())      # lower case, and one space between words


def read_reply(reply):
    """Turn the model's reply (text) into a dictionary. If we cannot, keep the raw reply."""
    # The model sometimes wraps its JSON in a code fence (three backticks).
    # .find("{") is the position of the first "{", .rfind("}") the position of the last "}".
    # Cutting between them throws the fence away.
    if not isinstance(reply, str):
        return {"error": "bad reply", "raw_reply": reply}                       # no text at all (for example None): nothing to read
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start : end + 1])   # json.loads: JSON text -> Python dictionary
        summary, questions = data["summary"], data["questions"]
        if not isinstance(summary, str) or not isinstance(questions, list):
            raise ValueError("wrong types")          # the keys are there, but the values are wrong
    except (json.JSONDecodeError, KeyError, ValueError):
        # "try / except" means: if something above fails, do this instead of crashing.
        return {"error": "bad reply", "raw_reply": reply}
    return {"summary": summary.strip(), "questions": [q for q in questions if isinstance(q, str)][:5]}


def main():
    # ---- 5. Read the sample ---------------------------------------------------------
    # The sample file has a list called "chunks". Each item says which file the chunk is in
    # and what its id is. .read_text() reads the whole file as text, json.loads makes it data.
    
    if not SAMPLE_FILE.is_file():
        raise SystemExit(f"sample file not found: {SAMPLE_FILE}. Set SAMPLE_FILE.")
    sample = json.loads(SAMPLE_FILE.read_text())["chunks"]
    
    # Group the wanted ids by chunk file: {chunk file: {id, id, ...}}.
    ids_by_file = {}
    for item in sample:
        chunk_file = CHUNKS_DIR / item["file"]                    # "/" joins path pieces
        ids_by_file.setdefault(chunk_file, set()).add(item["id"])  # a set holds each id once
    
    # The original documents, found by (company, cleaned name).
    # chunk_file.parent.parent.name is the company: the folder two levels above the file.
    documents = {(p.parent.parent.name, clean(p.stem)): p for p in DOCS_DIR.glob("*/md/*.md")}
    
    # ---- 6. Build one conversation per chunk -----------------------------------------
    # A "conversation" is a list of messages. Each message has a role:
    #   "system" = the fixed rules, "user" = what we are asking about this chunk.
    
    jobs = []            # for each chunk file: (the file, the chunks we want from it)
    conversations = []   # one conversation per chunk, in the same order as the jobs
    
    for chunk_file in sorted(ids_by_file):
        company = chunk_file.parent.parent.name
        document_file = documents.get((company, clean(chunk_file.stem)))
        if document_file is None:
            print("NO DOCUMENT FOUND:", company, "/", chunk_file.name, flush=True)
            continue                                  # skip this file, go on to the next one
    
        document = document_file.read_text()          # the whole document, as one piece of text
        if not chunk_file.is_file():
            print("NO CHUNK FILE FOUND:", chunk_file, flush=True)
            continue                                  # skip this file, go on to the next one
        all_chunks = json.loads(chunk_file.read_text())
        wanted = [c for c in all_chunks if c["id"] in ids_by_file[chunk_file]]   # only the sample ones
        jobs.append((chunk_file, wanted))
    
        for chunk in wanted:
            conversations.append(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": make_user_message(document, chunk)},
                ]
            )
    
    print(f"model: {MODEL_PATH.name} | {len(conversations)} chunks from {len(jobs)} documents", flush=True)
    if not conversations:
        # Nothing to ask: stop before spending minutes loading the model.
        raise SystemExit("no sample chunks found: check SAMPLE_FILE and CHUNKS_DIR. Not loading the model.")
    
    # ---- 7. Load the model into vLLM ----------------------------------------------------
    # vLLM is the library (installed in ~/vllm-env) that runs the model fast.
    # We import it here, after the work above, so a mistake in the sample file shows up
    # before we spend minutes loading the model.
    
    import vllm
    from vllm import LLM, SamplingParams     # LLM = the model engine. SamplingParams = how it writes.
    
    print(f"vLLM {vllm.__version__}", flush=True)
    
    # Mistral comes in its own file format. These three settings are what its model card says.
    extra_settings = {}
    if "mistral" in MODEL_PATH.name.lower():
        extra_settings = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    
    # Only Qwen3 has a "thinking mode" that has to be switched off. The other models have none.
    # This setting is passed into the chat format when the conversation is turned into tokens.
    template_settings = {"enable_thinking": False} if "qwen3" in MODEL_PATH.name.lower() else None
    
    load_start = time.time()
    llm = LLM(                              # this line loads the weights onto the GPU
        model=str(MODEL_PATH),              # the model folder
        dtype="bfloat16",                   # 2 bytes per weight, the format the models are stored in
        max_model_len=32768,                # the longest prompt plus reply we allow, in tokens
        gpu_memory_utilization=0.90,        # vLLM may use 90% of the GPU: the weights first, the rest for saved notes
        enable_prefix_caching=True,         # reuse the saved notes of text that several prompts share
        **extra_settings,                   # "**" adds the Mistral settings (nothing for the other models)
    )
    load_seconds = time.time() - load_start
    print(f"model loaded in {load_seconds:.0f}s", flush=True)
    
    # temperature=0 means "always pick the most likely next token", so the same input gives
    # the same reply every time. max_tokens=1024 is the longest reply we allow.
    params = SamplingParams(temperature=0.0, max_tokens=1024)
    
    # ---- 8. Generate ---------------------------------------------------------------------
    # llm.chat takes all the conversations at once. vLLM runs many of them at the same time.
    
    generate_start = time.time()
    outputs = llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs=template_settings)
    generate_seconds = time.time() - generate_start
    
    # ---- 9. Read the replies and save them -------------------------------------------------
    
    bad_replies = 0      # replies we could not read as JSON
    think_tags = 0       # replies that contain <think> (thinking mode was not off)
    prompt_tokens = 0
    new_tokens = 0
    position = 0         # which output we are on; outputs come back in the same order as the conversations
    
    for chunk_file, wanted in jobs:
        results = []
        for chunk in wanted:
            output = outputs[position]
            position += 1
            text = output.outputs[0].text                   # the model's reply, as text
            result = {"id": chunk["id"], **read_reply(text)}   # "**" copies the summary and questions in
            if "error" in result:
                bad_replies += 1
            if "<think>" in text or "</think>" in text:
                think_tags += 1
            prompt_tokens += len(output.prompt_token_ids)         # how many tokens we sent
            new_tokens += len(output.outputs[0].token_ids)        # how many tokens it wrote
            results.append(result)
    
        # Save one file per chunk file, in the same folders as the chunks.
        out_file = OUT_DIR / chunk_file.relative_to(CHUNKS_DIR)
        out_file.parent.mkdir(parents=True, exist_ok=True)         # make the folders if they are not there
        out_file.write_text(json.dumps(results, indent=2))         # json.dumps: data -> JSON text
    
    # ---- 10. Summary of this run -------------------------------------------------------------
    
    seconds_per_chunk = generate_seconds / len(conversations)
    print(f"finished. {len(conversations)} chunks | generating took {generate_seconds:.1f}s = {seconds_per_chunk:.2f} s per chunk")
    print(f"prompt tokens: {prompt_tokens} | new tokens: {new_tokens} | bad replies: {bad_replies} | think tags: {think_tags}")
    if think_tags:
        print("WARNING: some replies contain thinking tags, so thinking is NOT off for this model.")
    
    # A small record of the run, for the speed and size plots in the report.
    (OUT_DIR / "run_info.json").write_text(
        json.dumps(
            {
                "model": MODEL_PATH.name,
                "vllm": vllm.__version__,
                "chunks": len(conversations),
                "documents": len(jobs),
                "load_seconds": round(load_seconds, 1),
                "generate_seconds": round(generate_seconds, 1),
                "seconds_per_chunk": round(seconds_per_chunk, 3),
                "prompt_tokens": prompt_tokens,
                "new_tokens": new_tokens,
                "bad_replies": bad_replies,
                "think_tags": think_tags,
            },
            indent=2,
        )
    )
    
    del llm        # let vLLM shut its engine down cleanly before the script ends
    gc.collect()   # ask Python to free the memory now


if __name__ == "__main__":
    main()
