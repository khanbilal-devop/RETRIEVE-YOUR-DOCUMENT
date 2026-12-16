# related_words.py
#
# What this script does:
#   For each of the 50 test chunks, ask the model for "related words": other words a person
#   might type to find the chunk (synonyms, other names, spelled-out abbreviations).
#   Then CHECK every one: a related word must NOT already be in the chunk or its section
#   path. If it is, it adds nothing for search, so it is moved to "dropped_related_words".
#   One model per run.

# ---- 1. Imports --------------------------------------------------------------
# "import" means: bring in code that someone else already wrote, so we can use it.

import gc                    # Python itself. Used once at the end to tidy up memory.
import json                  # Python itself. Reads and writes JSON files.
import os                    # Python itself. Used to read settings from the computer.
import re                    # Python itself. "Regular expressions": a way to search text for patterns.
import time                  # Python itself. Used to measure how long things take.
from pathlib import Path     # Python itself. A tidy way to work with file and folder paths.

# ---- 2. Settings -------------------------------------------------------------
# os.environ.get("NAME", "default") reads a setting called NAME that the job file sets.
# If it is not set, we use the default after the comma. That is how one script runs all
# four models: the job file says which one.

MODEL_PATH = Path(os.path.expanduser(os.environ.get("MODEL_PATH", "~/models/Qwen2.5-7B-Instruct")))
SAMPLE_FILE = Path(os.path.expanduser(os.environ.get("SAMPLE_FILE", "~/expirements/enrichment/sample50.json")))
CHUNKS_DIR = Path(os.path.expanduser("~/data/chunks"))     # where the chunk files are
OUT_ROOT = Path(os.path.expanduser(os.environ.get("OUT_ROOT", "~/expirements/enrichment/related_words_enrichment")))

# Results go to <OUT_ROOT>/<model name>/<Company>/md/<document>.json
OUT_DIR = OUT_ROOT / MODEL_PATH.name

MAX_RELATED_WORDS = 8   # we keep at most this many related words per chunk

# ---- 3. The prompt -----------------------------------------------------------
# SYSTEM is the fixed rules. It is the same for every chunk.
# Note: this prompt does NOT get the whole document, only the chunk and its path.
# The document is where broad topic words came from last time.

SYSTEM = """You help a search system. You get one chunk (a piece) of a document, and the section path it sits in.
People often search with different words than the document uses. Your job is to list
other words they might type to find this chunk.

Reply with only a JSON object that has one key: "related_words".

"related_words": up to 8 words or short phrases (1 to 3 words) that mean the same as something
the chunk says, but are NOT written in the chunk or in the section path.
  - Give other ways to say the same thing: synonyms, common alternative names, spelled-out forms
    of abbreviations (and the other way round), British and American spellings, informal terms.
    For example: "boot" -> "trunk"; "EV" -> "electric vehicle"; "fees" -> "charges", "costs".
  - Each related word must mean the same as something this chunk really says.
  - Do not give broad topic words that would fit many other chunks too. For example
    "information", "contact", "service", "safety" or "features". These are only a few
    examples to give you the idea, not a complete list. Use your own judgement for others.
  - Do not add names, numbers or facts that are not in the chunk.
  - Do not repeat any word that is in the chunk or in the section path.
  - Eight is the most, not a target. Do not force it. Give only the words that are really
    good: one or two is fine, and none at all is fine too. If there are no good alternative
    words (for example the chunk is only an address, a list of numbers or a slogan),
    give an empty list: []."""


def make_user_message(chunk):
    """The part of the prompt that changes: the path and the chunk.

    The f before the quotes lets us put values inside the text with {curly brackets}.
    """
    return f"""Section path: {chunk['path']}

The chunk:
{chunk['text']}"""


# ---- 4. Helper functions ---------------------------------------------------------
# A "def" defines our own function: a named piece of code we can use again.

def read_reply(reply):
    """Turn the model's reply (text) into a list of words. Return None if we cannot read it."""
    # The model sometimes wraps its JSON in a code fence (three backticks).
    # Cutting from the first "{" to the last "}" throws the fence away.
    if not isinstance(reply, str):
        return None                       # no text at all (for example None): nothing to read
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start : end + 1])   # json.loads: JSON text -> Python dictionary
        words = data["related_words"]
        if not isinstance(words, list):
            raise ValueError("related_words is not a list")
    except (json.JSONDecodeError, KeyError, ValueError):
        # "try / except" means: if something above fails, do this instead of crashing.
        return None
    return [w.strip() for w in words if isinstance(w, str) and w.strip()]


def normal(text):
    """Lower case, and one single space between words. So 'Fuel  Type' and 'fuel type' match."""
    return " ".join(text.lower().split())


def appears_in(word, text):
    """True if the word is in the text as a whole word or phrase (capital letters do not matter).

    "Whole" means the word cannot sit inside a longer word: "car" must not match "cartridge".
    (?<!\\w) means "not right after a letter or digit", (?!\\w) means "not right before one".
    """
    pattern = r"(?<!\w)" + re.escape(normal(word)) + r"(?!\w)"
    return re.search(pattern, normal(text)) is not None


def check_related_words(words, chunk):
    """Split the model's related words into the ones we keep and the ones we drop."""
    # The reverse of the keyword check: here a word is dropped if it IS in the chunk
    # (or its path), because related words are meant to be DIFFERENT words.
    chunk_text = chunk["text"] + "\n" + chunk["path"]

    kept, dropped, seen = [], [], set()
    for word in words:
        key = normal(word)
        if key in seen:
            continue                      # the same word twice: skip it
        seen.add(key)
        if appears_in(word, chunk_text):
            dropped.append(word)          # already in the chunk: it adds nothing for search
        else:
            kept.append(word)
    return kept[:MAX_RELATED_WORDS], dropped


# ---- 5. The main program ---------------------------------------------------------
# Everything below is inside main(), and the last two lines of the file call it.
# vLLM may start extra processes that re-read this file. The guard at the bottom
# makes sure they do not run main() again. (This is the fix we made for Mistral.)

def main():
    # ---- 5a. Read the sample -------------------------------------------------------
    # The sample file lists the chunks to run: which file each is in, and its id.
    if not SAMPLE_FILE.is_file():
        raise SystemExit(f"sample file not found: {SAMPLE_FILE}. Set SAMPLE_FILE.")
    sample = json.loads(SAMPLE_FILE.read_text())["chunks"]

    # Group the wanted ids by chunk file: {chunk file: {id, id, ...}}.
    ids_by_file = {}
    for item in sample:
        chunk_file = CHUNKS_DIR / item["file"]                     # "/" joins path pieces
        ids_by_file.setdefault(chunk_file, set()).add(item["id"])   # a set holds each id once

    # ---- 5b. Build one conversation per chunk ----------------------------------------
    # A "conversation" is a list of messages. Each message has a role:
    #   "system" = the fixed rules, "user" = what we are asking about this chunk.
    jobs = []            # for each chunk file: (the file, the chunks we want from it)
    conversations = []   # one conversation per chunk, in the same order as the jobs

    for chunk_file in sorted(ids_by_file):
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
                    {"role": "user", "content": make_user_message(chunk)},
                ]
            )

    print(f"model: {MODEL_PATH.name} | {len(conversations)} chunks from {len(jobs)} documents", flush=True)
    if not conversations:
        # Nothing to ask: stop before spending minutes loading the model.
        raise SystemExit("no sample chunks found: check SAMPLE_FILE and CHUNKS_DIR. Not loading the model.")

    # ---- 5c. Load the model into vLLM -----------------------------------------------
    # We import vLLM here, after the work above, so a mistake in the sample file shows
    # up before we spend minutes loading the model.
    import vllm
    from vllm import LLM, SamplingParams     # LLM = the model engine. SamplingParams = how it writes.

    print(f"vLLM {vllm.__version__}", flush=True)

    # Mistral comes in its own file format. These three settings are what its model card says.
    extra_settings = {}
    if "mistral" in MODEL_PATH.name.lower():
        extra_settings = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")

    # Only Qwen3 has a "thinking mode" that has to be switched off. The other models have none.
    template_settings = {"enable_thinking": False} if "qwen3" in MODEL_PATH.name.lower() else None

    load_start = time.time()
    llm = LLM(                              # this line loads the weights onto the GPU
        model=str(MODEL_PATH),              # the model folder
        dtype="bfloat16",                   # 2 bytes per weight, the format the models are stored in
        max_model_len=32768,                # the longest prompt plus reply we allow, in tokens
        gpu_memory_utilization=0.90,        # vLLM may use 90% of the GPU
        enable_prefix_caching=True,         # reuse the saved notes of text that several prompts share
        **extra_settings,                   # "**" adds the Mistral settings (nothing for the others)
    )
    load_seconds = time.time() - load_start
    print(f"model loaded in {load_seconds:.0f}s", flush=True)

    # temperature=0 means "always pick the most likely next token", so the same input gives
    # the same reply every time. max_tokens=1024 is the longest reply we allow.
    params = SamplingParams(temperature=0.0, max_tokens=1024)

    # ---- 5d. Generate ---------------------------------------------------------------
    generate_start = time.time()
    outputs = llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs=template_settings)
    generate_seconds = time.time() - generate_start

    # ---- 5e. Read the replies, check the related words, save -------------------------
    bad_replies = think_tags = empty_lists = 0
    kept_total = dropped_total = prompt_tokens = new_tokens = 0
    position = 0     # outputs come back in the same order as the conversations

    for chunk_file, wanted in jobs:
        results = []
        for chunk in wanted:
            output = outputs[position]
            position += 1
            text = output.outputs[0].text                     # the model's reply, as text
            prompt_tokens += len(output.prompt_token_ids)
            new_tokens += len(output.outputs[0].token_ids)
            if "<think>" in text or "</think>" in text:
                think_tags += 1

            words = read_reply(text)
            if words is None:
                bad_replies += 1
                results.append({"id": chunk["id"], "error": "bad reply", "raw_reply": text})
                continue

            kept, dropped = check_related_words(words, chunk)
            kept_total += len(kept)
            dropped_total += len(dropped)
            if not kept:
                empty_lists += 1
            results.append({"id": chunk["id"], "related_words": kept, "dropped_related_words": dropped})

        # Save one file per chunk file, in the same folders as the chunks.
        out_file = OUT_DIR / chunk_file.relative_to(CHUNKS_DIR)
        out_file.parent.mkdir(parents=True, exist_ok=True)       # make the folders if needed
        out_file.write_text(json.dumps(results, indent=2))       # json.dumps: data -> JSON text

    # ---- 5f. Summary of this run -----------------------------------------------------
    seconds_per_chunk = generate_seconds / len(conversations)
    print(f"finished. {len(conversations)} chunks | generating took {generate_seconds:.1f}s = {seconds_per_chunk:.2f} s per chunk")
    print(f"related words kept: {kept_total} | dropped (already in the chunk): {dropped_total} | chunks with no related words: {empty_lists}")
    print(f"prompt tokens: {prompt_tokens} | new tokens: {new_tokens} | bad replies: {bad_replies} | think tags: {think_tags}")
    if think_tags:
        print("WARNING: some replies contain thinking tags, so thinking is NOT off for this model.")

    # A small record of the run, for the report.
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
                "related_words_kept": kept_total,
                "related_words_dropped": dropped_total,
                "chunks_without_related_words": empty_lists,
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
