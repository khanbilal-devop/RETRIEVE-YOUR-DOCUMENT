"""Get what the layers read but git does not hold: the benchmark files and the models.

    python -m src.pipeline.prepare dataset    clone the benchmark into input/ (skipped if it is there)
    python -m src.pipeline.prepare models     download BGE-M3, the reranker and BM25 (skipped if there)

Both are pinned to one version, so every run reads the same files. The pipeline runs each as its own
process, because the model libraries read their settings (where the files go) when they are imported.
"""

import os
import subprocess
import sys

from src.config.config import REPO_ROOT, load_config, path_setting
from src.config.constants import DATASET_DIR, MODELS_DIR

# The benchmark: its repository and the commit our results were made from.
DATASET_REPO = "https://github.com/udayallu/RAG-Multi-Corpus.git"
DATASET_COMMIT = "39071af3f4dd25e59f5c59a6f9b6e8e99cd643b3"
INPUT_DIR = REPO_ROOT / "input"

# The models from Hugging Face: (name, commit, the files the code reads).
HUGGING_FACE_MODELS = [
    ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181",
     ["*.json", "pytorch_model.bin", "sentencepiece.bpe.model", "1_Pooling/*"]),
    ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
     ["*.json", "model.safetensors", "sentencepiece.bpe.model"]),
]


def get_dataset():
    """Clone the benchmark at its pinned commit, unless the dataset folder already holds files."""
    dataset_dir = path_setting(load_config(), DATASET_DIR)
    if dataset_dir.is_dir() and any(dataset_dir.iterdir()):
        print(f"the benchmark is already in {dataset_dir}")
        return 0
    # input/ exists but holds something else: do not clone over it.
    if INPUT_DIR.exists() and any(INPUT_DIR.iterdir()):
        print(f"error: {INPUT_DIR} exists but has no {dataset_dir.name}/ folder; "
              f"move it away, or clone {DATASET_REPO} there yourself", file=sys.stderr)
        return 1
    print(f"cloning {DATASET_REPO} into {INPUT_DIR} ...")
    for command in (["git", "clone", "--quiet", DATASET_REPO, str(INPUT_DIR)],
                    ["git", "-C", str(INPUT_DIR), "checkout", "--quiet", DATASET_COMMIT]):
        try:
            result = subprocess.run(command)
        except FileNotFoundError:
            print("error: git is not installed; install it, or clone the benchmark into input/ yourself",
                  file=sys.stderr)
            return 1
        if result.returncode != 0:
            print(f"error: {' '.join(command)} failed (is the internet reachable?)", file=sys.stderr)
            return 1
    print(f"the benchmark is in {dataset_dir} (commit {DATASET_COMMIT[:7]})")
    return 0


def get_models():
    """Download each model at its pinned commit into the project's models folder, unless it is there."""
    models_dir = path_setting(load_config(), MODELS_DIR)
    # This must come before the library is imported: it says where the files go.
    os.environ["HF_HOME"] = str(models_dir)
    from huggingface_hub import snapshot_download

    for name, commit, patterns in HUGGING_FACE_MODELS:
        try:
            snapshot_download(name, revision=commit, allow_patterns=patterns, local_files_only=True)
            print(f"{name} is already in {models_dir}")
        except Exception:
            # Not there yet: download it (BGE-M3 and the reranker are about 2 GB each).
            print(f"downloading {name} ({commit[:7]}) into {models_dir} ...")
            try:
                snapshot_download(name, revision=commit, allow_patterns=patterns)
            except Exception as error:
                print(f"error: could not download {name} ({type(error).__name__}: {error})", file=sys.stderr)
                return 1
    # BM25 (the keyword index): fastembed downloads it the first time it is loaded.
    from src.indexing.load_qdrant import load_bm25_model
    try:
        load_bm25_model()
    except Exception as error:
        print(f"error: could not get the BM25 model ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    print("BM25 is ready")
    return 0


def main(argv=None):
    """python -m src.pipeline.prepare dataset|models"""
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["dataset"]:
        return get_dataset()
    if argv == ["models"]:
        return get_models()
    print("usage: python -m src.pipeline.prepare dataset|models", file=sys.stderr)
    return 2


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
