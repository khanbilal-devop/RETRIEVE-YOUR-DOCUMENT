"""The steps of a pipeline run, in order. Each step runs a layer's own runner as a separate process
(the same command the README gives for that layer), then compares its output with the published one.

A layer that needs a GPU cluster (enrichment, answering) is not run: the step uses the committed
result and its note says why.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.config.config import REPO_ROOT, RUN_OUTPUT_DIR
from src.pipeline import compare
from src.pipeline.evaluation import evaluate
from src.pipeline.sources import CHUNK_TYPES, SOURCES

PUBLISHED = REPO_ROOT / "output"          # the published results, read only
SERVER_WAIT_SECONDS = 180                 # how long to wait for Chroma and Qdrant to answer

# Why the two GPU layers are not run, as the page and the terminal say it.
ENRICHMENT_REASON = (
    "Not run here: enrichment has an LLM (Qwen2.5-32B) write a summary and questions for each of the "
    "11,984 chunks. It ran on one NVIDIA H200 GPU (141 GB) of Northeastern's Explorer cluster, with vLLM, "
    "as a Slurm job (src/enrichment/cluster/); a CPU would take weeks. The committed enriched chunks are "
    "copied into this run instead; the chunking step shows whether this run's chunks are the same ones "
    "they were made from.")
ANSWERING_REASON = (
    "Not run here: 7 answer models (7 to 32 billion weights) wrote 84 answer sets of 1,071 answers each, "
    "each on one H200 GPU of the Explorer cluster with vLLM (src/answering/). A CPU cannot run them in "
    "useful time. The results site uses the committed answers in output/answers/; the retrieval step "
    "shows how close this run's retrieval is to the retrieval those answers were given.")


class StepFailed(Exception):
    """A step that could not finish; the message says why and where its log is."""


@dataclass
class Step:
    key: str                     # short name, used in report.json
    layer: int                   # 0 = getting ready, 1 to 9 = the layers
    title: str
    how: str                     # run, or reused (a GPU layer)
    work: Callable               # work(run) -> list of results for the report


@dataclass
class Run:
    """What every step needs: the run folder, the options, and where to write the log."""
    run_dir: Path
    sources: list
    questions: str               # "all" or a number of questions
    judge: str                   # a judge model, or "" for none
    judge_questions: str
    log_path: Path = None

    def env(self, fresh_output=True):
        """The environment of a layer's process: its output goes to the run folder."""
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"                         # show each line at once
        if fresh_output:
            env[RUN_OUTPUT_DIR] = str(self.run_dir)
        if self.questions != "all":
            env["QUESTION_LIMIT"] = self.questions
        return env

    def command(self, arguments, fresh_output=True):
        """Run python <arguments> from the repo root; its output goes to the screen and the step's log."""
        shown = "python " + " ".join(arguments)
        print(f"$ {shown}", flush=True)
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(f"$ {shown}\n")
            log.flush()
            process = subprocess.Popen([sys.executable] + arguments, cwd=REPO_ROOT, env=self.env(fresh_output),
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()                            # show it at once, also in a log file
                log.write(line)
            code = process.wait()
        if code != 0:
            raise StepFailed(f"`{shown}` stopped with exit code {code}; its messages are in {self.log_path}")


# ---- the work of each step -------------------------------------------------------------------------

def get_dataset(run):
    """Clone the benchmark at its pinned commit, if it is not there yet."""
    run.command(["-m", "src.pipeline.prepare", "dataset"], fresh_output=False)
    return []


def get_models(run):
    """Download the pinned models, if they are not there yet."""
    run.command(["-m", "src.pipeline.prepare", "models"], fresh_output=False)
    return []


def ingestion(run):
    run.command(["-m", "src.ingestion.runner"])
    return [compare.registry_result(PUBLISHED / "registry", run.run_dir / "registry", run.sources)]


def parsing(run):
    for source in run.sources:
        run.command(["-m", "src.parsing.runner", "--source", SOURCES[source]["parsing"]])
    return [compare.documents_result("Parsed documents", PUBLISHED / "parsed", run.run_dir / "parsed", run.sources)]


def chunking(run):
    run.command(["-m", "src.chunking.runner"])
    return [compare.documents_result("Chunks", PUBLISHED / "chunks", run.run_dir / "chunks", run.sources)]


def enrichment(run):
    """Copy the committed enriched chunks into the run folder (the GPU layer is not run)."""
    target = run.run_dir / "enriched_chunks"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(PUBLISHED / "enriched_chunks", target)
    print(ENRICHMENT_REASON)
    return []


def embedding(run):
    for source in run.sources:
        run.command(["-m", "src.embedding.runner", "--source", SOURCES[source]["embedding"]])
    folders = ["plain_chunk", "plain_chunk_with_path", "summary_questions"]
    return [compare.vectors_result(PUBLISHED / "embeddings", run.run_dir / "embeddings", folders, run.sources)]


def wait_for(name, url):
    """Wait until a server answers at url, or stop the step with a message that says how to start it."""
    deadline = time.time() + SERVER_WAIT_SECONDS
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except Exception as error:
            if time.time() > deadline:
                raise StepFailed(f"{name} does not answer at {url} ({error}). With Docker it starts by itself "
                                 "(docker compose up); without Docker start it first (see the README).")
            time.sleep(3)


def indexing(run):
    from src.indexing.load_chroma import CHROMA_HOST, CHROMA_PORT
    from src.indexing.load_qdrant import QDRANT_URL
    wait_for("Chroma", f"http://{CHROMA_HOST}:{CHROMA_PORT}/api/v2/heartbeat")
    wait_for("Qdrant", f"{QDRANT_URL}/readyz")
    for source in run.sources:
        run.command(["-m", "src.indexing.runner", "--source", SOURCES[source]["embedding"]])
    return []


def retrieval(run):
    results = []
    for kind, modules, start, files in CHUNK_TYPES:
        for source in run.sources:
            collection = start + SOURCES[source]["collection"]
            for module in modules:
                run.command(["-m", module, collection])
        results.append(compare.retrieval_result(PUBLISHED / "retrieval", run.run_dir / "retrieval",
                                                run.sources, files))
        results[-1]["title"] = f"{kind}: " + results[-1]["title"]
    return results


def answering(run):
    print(ANSWERING_REASON)
    return []


def evaluation(run):
    with open(run.log_path, "a", encoding="utf-8") as log:
        result, _ = evaluate(run.run_dir / "evaluation", log)
    print(result["summary"])
    results = [result]
    # A fresh judge run of the committed answers, only when one was asked for (it costs API money).
    if run.judge:
        run.command(["-m", "src.app", "--fresh-judge", run.judge, "--questions", run.judge_questions, "--no-serve"],
                    fresh_output=False)
        results.append({"title": "Fresh judge run", "summary": f"{run.judge} judged {run.judge_questions} questions "
                        "of the committed answers again; the scores are on the Judge page", "head": [], "rows": []})
    return results


def all_steps():
    """Every step, in order."""
    return [
        Step("dataset", 0, "Get the benchmark (pinned commit)", "run", get_dataset),
        Step("models", 0, "Get the models (pinned versions)", "run", get_models),
        Step("ingestion", 1, "Ingestion", "run", ingestion),
        Step("parsing", 2, "Parsing", "run", parsing),
        Step("chunking", 3, "Chunking", "run", chunking),
        Step("enrichment", 4, "Enrichment", "reused", enrichment),
        Step("embedding", 5, "Embedding", "run", embedding),
        Step("indexing", 6, "Indexing", "run", indexing),
        Step("retrieval", 7, "Retrieval", "run", retrieval),
        Step("answering", 8, "Answering", "reused", answering),
        Step("evaluation", 9, "Evaluation", "run", evaluation),
    ]
