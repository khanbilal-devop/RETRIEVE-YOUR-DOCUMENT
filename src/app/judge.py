"""A fresh run of the answer judge on the committed answers (output/answers/), with a judge model
picked on the command line or in .env: a Claude model through Anthropic's API, or any model served
by Ollama.

What it does for each question (the same steps as experiments/answering/judge_answers/):
  1. take the answers of all 84 answer sets, without their "(Sources: ...)" part
  2. an answer that is only our "could not find" sentence gets no_answer, without the judge
  3. the same text written by several sets is judged once; the texts are shuffled and named a1, a2, ...
  4. the judge reads the question, its supporting facts and the answers, and gives each answer
     one label (correct, partly, wrong, no_answer) with the rules of judge_prompt.md
The labels are saved after every question, so a run that stops can be started again and it
carries on where it stopped. The scores are then compared with the published labels on the
same questions.
"""

import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from src.app.published import (JUDGE, LABELS, POINTS, ROOT, chunks_of, model_of,
                               published_labels, read_json)

ANSWERS = ROOT / "output" / "answers"
RUNS = ROOT / "output" / "judge_runs"                    # one folder per judge model
SAMPLE_SEED = 5130                                       # the same questions every time
SHUFFLE_SEED = 2028

# The judge models one can pick. Ollama models are given as "ollama:<model>", e.g. ollama:qwen3:8b.
CLAUDE_JUDGES = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
# Claude Opus 5.5 and Sonnet 5.5 can hand a refused request to another model on the server side.
SERVER_FALLBACK = ["claude-opus-5-5", "claude-sonnet-5-5"]
OLLAMA_DEFAULT_HOST = "http://localhost:11434"

# The rules the published judge was given (judge_prompt.md), for one question at a time.
JUDGE_RULES = """You are an answer judge for a question-answering benchmark.

You get one question with its type, the SUPPORTING FACTS ([F1], [F2], ... - the passages of the company's documents that hold the answer, sometimes reworded or summarised), and ANSWERS TO JUDGE (a1, a2, ...). The answers were written by several question-answering systems and shuffled; you are not told which system wrote which answer.

Give every answer one label:
- correct: it answers the question with the main facts from the supporting facts, and says nothing that contradicts them. Leaving out a minor detail is fine.
- partly: it gets part of the answer right, but leaves out a main part the question asks for (for example 2 of 4 items of a list), or it also says something that contradicts the facts.
- wrong: its main point contradicts the facts, it is about a different item (another product, course, branch, plan or company), or it gives none of the main facts.
- no_answer: it says the documents do not hold the answer (in any wording) and gives none of the main facts.

Rules:
- Judge by meaning, not wording. A correct answer can use other words, another order, or a shorter form.
- The supporting facts are the only reference: do not use your own knowledge to decide what is true. Details that are not in the facts are fine unless they contradict them.
- Do not reward an answer for being longer. The main facts are the parts of the supporting facts that the question asks for; if the facts say more than the question asks, the rest is not needed.
- Yes/no questions (type Boolean): the answer's yes or no, said or clearly meant, must match the facts. A right yes/no with a wrong reason is partly.
- Why and how questions: the reasons or steps must match those in the facts.
- An answer that gives some of the facts and also says it could not find (part of) the answer is judged on the facts it gives.
- An answer that stops in the middle is judged on what is there.
- Compare each answer with the supporting facts, not with the other answers. Several answers to one question can get the same label.

Reply with JSON only: {"labels": [{"aid": "a1", "label": "correct"}, ...]}, one entry for every answer id."""

# The shape of the reply, so the model can only answer with known labels.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"aid": {"type": "string"}, "label": {"type": "string", "enum": LABELS}},
                "required": ["aid", "label"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


def batch_helpers():
    """The judge's own text helpers (make_answer_batches.py): load answers, drop Sources, merge copies."""
    sys.path.insert(0, str(JUDGE))
    import make_answer_batches as mb
    return mb


# ---------- the judge model ----------

def check_judge(judge):
    """Stop with a clear message if the judge model is not one we know."""
    if judge in CLAUDE_JUDGES:
        return
    if judge.startswith("ollama:") and len(judge) > len("ollama:"):
        return
    raise SystemExit(f"Unknown judge {judge!r}. Pick one of: {', '.join(CLAUDE_JUDGES)}, "
                     "or ollama:<model> (for example ollama:qwen3:8b).")


def ask_claude(model, question_text):
    """Ask a Claude model for the labels; returns the reply text (JSON)."""
    try:
        import anthropic
    except ImportError:
        raise SystemExit("The anthropic package is missing. Install it with: pip install anthropic")
    request = {
        "model": model,
        "max_tokens": 16000,
        "system": JUDGE_RULES,
        "messages": [{"role": "user", "content": question_text}],
        "output_config": {"format": {"type": "json_schema", "schema": REPLY_SCHEMA}},
    }
    try:
        client = anthropic.Anthropic()                   # reads ANTHROPIC_API_KEY (from .env) or an `ant auth login` profile
        if model in SERVER_FALLBACK:
            reply = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                fallbacks="default", **request)
        else:
            reply = client.messages.create(**request)
    except TypeError as error:
        # The client raises this before sending anything when it finds no key and no sign-in.
        if "authentication" not in str(error):
            raise
        raise SystemExit("No Anthropic API key found. Put it in .env as ANTHROPIC_API_KEY=<your key> "
                         "(copy .env.example to .env first), or, without Docker, run `ant auth login`.")
    except anthropic.AuthenticationError:
        raise SystemExit("Anthropic rejected the credentials. Check ANTHROPIC_API_KEY in .env "
                         "(or, without Docker, run `ant auth login`).")
    except anthropic.NotFoundError:
        raise SystemExit(f"Anthropic does not know the model {model!r}.")
    except anthropic.APIConnectionError:
        raise SystemExit("Could not reach Anthropic's API. Check the internet connection.")
    except anthropic.CredentialsError as error:
        # An `ant auth login` sign-in that cannot be used; the message names its file, never a key.
        raise SystemExit(f"Anthropic could not use your sign-in: {error} Put an API key in .env as "
                         "ANTHROPIC_API_KEY=<your key>, or run `ant auth login` again.")
    except anthropic.APIStatusError as error:
        # Any other refusal by the API, for example a credit balance that is too low.
        raise SystemExit(f"Anthropic's API answered with an error ({error.status_code}): {error.message} "
                         "The labels so far are saved; run the same command again to carry on.")
    if reply.stop_reason == "refusal":
        raise ValueError("the model declined this question")
    for block in reply.content:
        if block.type == "text":
            return block.text
    raise ValueError("the reply had no text")


def ask_ollama(model, question_text):
    """Ask a model served by Ollama for the labels; returns the reply text (JSON)."""
    # OLLAMA_HOST (from .env or the environment); empty means Ollama on this machine.
    host = (os.environ.get("OLLAMA_HOST") or OLLAMA_DEFAULT_HOST).rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    body = {
        "model": model,
        "stream": False,
        "format": REPLY_SCHEMA,
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": JUDGE_RULES}, {"role": "user", "content": question_text}],
    }
    request = urllib.request.Request(host + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise SystemExit(f"Ollama has no model {model!r}. Pull it first: ollama pull {model}")
        raise SystemExit(f"Ollama answered with an error ({error.code}).")
    except urllib.error.URLError:
        raise SystemExit(f"Could not reach Ollama at {host}. Start it with `ollama serve`, "
                         "or set OLLAMA_HOST in .env if it runs on another machine.")
    return data["message"]["content"]


def ask_judge(judge, question_text):
    """Send one question to the picked judge and return its reply text."""
    if judge.startswith("ollama:"):
        return ask_ollama(judge[len("ollama:"):], question_text)
    return ask_claude(judge, question_text)


def read_reply(reply_text, answer_ids):
    """Answer id -> label from the judge's reply. Raises ValueError if the reply is not usable."""
    try:
        data = json.loads(reply_text)
    except json.JSONDecodeError:
        raise ValueError("the reply is not JSON")
    labels = {}
    for item in data.get("labels", []):
        if item.get("aid") in answer_ids and item.get("label") in LABELS:
            labels[item["aid"]] = item["label"]
    missing = [aid for aid in answer_ids if aid not in labels]
    if missing:
        raise ValueError(f"no good label for {', '.join(missing)}")
    return labels


# ---------- one question ----------

def question_text(qid, info, judged):
    """The question as the judge reads it (the same layout as the published batches)."""
    lines = [f"QUESTION {qid} ({info['type']}): {info['question']}", "SUPPORTING FACTS:"]
    for i, fact in enumerate(info["supporting_facts"], start=1):
        lines.append(f"  [F{i}] {fact['text']}")
    lines.append(f"ANSWERS TO JUDGE ({len(judged)}):")
    for aid, text in judged:
        lines.append(f"----- ANSWER {aid} -----")
        lines.append(text)
    return "\n".join(lines)


def judge_question(judge, qid, info, answer_sets, answers, mb, rng):
    """Answer set -> label for one question. Asks the judge twice before giving up."""
    texts, written_by, no_answer = mb.collect(answer_sets, answers, qid)
    order = sorted(texts)
    rng.shuffle(order)
    judged = []
    by_aid = {}
    for number, same in enumerate(order, start=1):
        aid = f"a{number}"
        judged.append((aid, texts[same]))
        by_aid[aid] = written_by[same]

    labels = {}
    for name in no_answer:
        labels[name] = "no_answer"
    if not judged:
        return labels
    problem = None
    for _ in range(2):
        try:
            given = read_reply(ask_judge(judge, question_text(qid, info, judged)), list(by_aid))
            break
        except ValueError as error:
            problem = error
    else:
        raise ValueError(f"{qid}: {problem}")
    for aid, names in by_aid.items():
        for name in names:
            labels[name] = given[aid]
    return labels


# ---------- the run ----------

def answer_set_names():
    """All committed answer sets, as '<format>/<model>/<collection>'."""
    names = []
    for path in sorted(ANSWERS.glob("*/*/*_answers.json")):
        names.append(f"{path.parent.parent.name}/{path.parent.name}/{path.name[:-len('_answers.json')]}")
    if not names:
        raise SystemExit(f"No answer sets in {ANSWERS}. They are committed; restore them with git.")
    return names


def pick_questions(all_ids, how_many):
    """A fixed random sample of the questions (all of them for 'all' or a number that is too big)."""
    if how_many == "all" or int(how_many) >= len(all_ids):
        return sorted(all_ids)
    if int(how_many) < 1:
        raise SystemExit("--questions must be at least 1.")
    return sorted(random.Random(SAMPLE_SEED).sample(sorted(all_ids), int(how_many)))


def run_folder(judge):
    """output/judge_runs/<judge>, with ':' and '/' made safe for a folder name."""
    return RUNS / re.sub(r"[^A-Za-z0-9._-]", "_", judge)


def save_json(path, data):
    """Write JSON through a temporary file, so a stop in the middle never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_fresh_judge(judge, how_many, facts_file):
    """Judge the sampled questions (skipping ones done before), then write the scores. Returns the run folder."""
    check_judge(judge)
    mb = batch_helpers()
    info = {}
    for item in read_json(facts_file)["questions"]:
        info[item["id"]] = item
    question_ids = pick_questions(list(info), how_many)
    names = answer_set_names()
    answers, _ = mb.load_answers(names, question_ids)

    folder = run_folder(judge)
    labels_file = folder / "labels.json"
    labels = read_json(labels_file) if labels_file.exists() else {}
    to_do = [qid for qid in question_ids if qid not in labels]
    print(f"Fresh judge {judge}: {len(question_ids)} questions, {len(question_ids) - len(to_do)} done before, {len(to_do)} to judge.")

    failed = []
    for done, qid in enumerate(to_do, start=1):
        rng = random.Random(f"{SHUFFLE_SEED}-{qid}")         # the same order for a question every run
        try:
            labels[qid] = judge_question(judge, qid, info[qid], names, answers, mb, rng)
        except ValueError as error:
            failed.append(str(error))
            print(f"  skipped {error}")
            continue
        save_json(labels_file, labels)
        print(f"  {done}/{len(to_do)} {qid}")

    scores = score_run(judge, {qid: labels[qid] for qid in question_ids if qid in labels}, failed)
    save_json(folder / "scores.json", scores)
    print(f"Scores written to {folder / 'scores.json'}" + (f"; {len(failed)} questions skipped." if failed else "."))
    return folder


# ---------- scores ----------

def share(points):
    """Mean of a list of points, out of 100 (None for an empty list)."""
    if not points:
        return None
    return round(100 * sum(points) / len(points), 1)


def score_run(judge, fresh, failed):
    """Fresh against published scores, per model and per chunk type, on the judged questions."""
    published = published_labels()
    question_ids = sorted(fresh)
    groups = {}                                  # (kind, name) -> {"fresh": [...], "published": [...], "same": [...]}
    for qid in question_ids:
        for name, label in fresh[qid].items():
            old = published[name][qid]
            for key in [("model", model_of(name)), ("chunks", chunks_of(name)), ("all", "all")]:
                group = groups.setdefault(key, {"fresh": [], "published": [], "same": []})
                group["fresh"].append(POINTS[label])
                group["published"].append(POINTS[old])
                group["same"].append(1.0 if label == old else 0.0)
    rows = []
    for (kind, name), group in sorted(groups.items()):
        rows.append({"kind": kind, "name": name, "fresh": share(group["fresh"]),
                     "published": share(group["published"]), "same_label": share(group["same"])})
    return {"judge": judge, "questions": len(question_ids), "skipped": failed, "rows": rows}
