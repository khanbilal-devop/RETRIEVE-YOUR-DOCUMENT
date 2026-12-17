"""Tests for the shared settings (src/config/config.py).

They check that default.yaml holds the paths the layers need, that a relative path is taken from
the repo root (not the working directory), that ~ is expanded, and that a missing key is a clear
KeyError. Most tests use a small made-up config, not default.yaml.
"""

import os
from pathlib import Path

import pytest

from src.config.config import REPO_ROOT, load_config, path_setting, resolve_path
from src.config.constants import DATASET_DIR, REGISTRY_DIR


def test_default_config_has_both_paths():
    config = load_config()
    assert path_setting(config, DATASET_DIR) == REPO_ROOT / "input" / "datasets"
    assert path_setting(config, REGISTRY_DIR) == REPO_ROOT / "output" / "registry"


def test_relative_path_starts_at_repo_root_not_working_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_path("registry") == REPO_ROOT / "registry"


def test_absolute_path_is_kept_and_tilde_is_expanded(tmp_path):
    assert resolve_path(tmp_path) == tmp_path
    assert resolve_path("~/data") == Path(os.path.expanduser("~/data"))


def test_missing_key_names_the_key():
    with pytest.raises(KeyError, match="paths.dataset_dir"):
        path_setting({}, DATASET_DIR)


def test_run_output_dir_moves_only_the_output_paths(tmp_path, monkeypatch):
    # The pipeline sets RUN_OUTPUT_DIR: output/ paths go to the run folder, the others stay.
    monkeypatch.setenv("RUN_OUTPUT_DIR", str(tmp_path))
    config = load_config()
    assert path_setting(config, REGISTRY_DIR) == tmp_path / "registry"
    assert path_setting(config, DATASET_DIR) == REPO_ROOT / "input" / "datasets"
    assert path_setting({"paths": {"registry_dir": "output"}}, REGISTRY_DIR) == tmp_path


def test_empty_run_output_dir_changes_nothing(monkeypatch):
    monkeypatch.setenv("RUN_OUTPUT_DIR", "")
    assert path_setting(load_config(), REGISTRY_DIR) == REPO_ROOT / "output" / "registry"
