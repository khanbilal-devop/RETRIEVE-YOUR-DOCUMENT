"""Shared settings: load default.yaml and resolve the paths in it.

Every layer reads its folders through ``path_setting(load_config(), <KEY>)``, with the key taken
from ``constants.py``. A relative path in the YAML is taken from the repo root, so the code works
from any working directory. A missing key raises a KeyError that names it. When the environment
variable RUN_OUTPUT_DIR is set (the pipeline does this), paths under output/ point into that folder.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from src.config.constants import PATHS

# The repo root: this file is src/config/config.py, so three folders up.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = REPO_ROOT / "default.yaml"
# Environment variable: a folder that takes the place of output/ (the pipeline sets it, so a fresh run
# writes its own copy of every layer's output and never writes over the published results).
RUN_OUTPUT_DIR = "RUN_OUTPUT_DIR"


# Not tied to any layer: any layer can call this to read default.yaml into a dict.
def load_config() -> dict:
    """Read default.yaml."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


# Not tied to any layer: turns any configured path into an absolute path.
def resolve_path(value: Path | str) -> Path:
    """Expand ``~``. A relative path is taken from the repo root, not the working directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


# Not tied to any layer: returns the path stored under `paths` for a key such as DATASET_DIR.
def path_setting(config: dict, name: str) -> Path:
    """Return ``paths.<name>`` from the config as a resolved path."""
    value = (config.get(PATHS) or {}).get(name)
    if value is None:
        raise KeyError(f"config is missing {PATHS}.{name}")
    return resolve_path(redirect_output(value))


# Not tied to any layer: sends a path under output/ to the run folder when RUN_OUTPUT_DIR is set.
def redirect_output(value: Path | str) -> Path | str:
    """``output/chunks`` becomes ``<RUN_OUTPUT_DIR>/chunks`` when RUN_OUTPUT_DIR is set; other paths stay."""
    run_dir = os.environ.get(RUN_OUTPUT_DIR, "")
    parts = Path(value).parts
    if not run_dir or not parts or parts[0] != "output":
        return value
    return Path(run_dir).joinpath(*parts[1:])
