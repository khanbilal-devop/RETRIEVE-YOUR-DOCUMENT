"""Tests for the checks at the start of src/answering/cluster/slurm/answer.sbatch.

The job file is run with bash (not Slurm), with HOME pointed at a temporary folder, so `cd ~/answering`
and every path stay inside it. Each test stops the job at one of its early checks, before any GPU
work, so nothing here needs a cluster. The tests skip if bash is not there.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

JOB = Path(__file__).resolve().parents[2] / "src" / "answering" / "cluster" / "slurm" / "answer.sbatch"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


def run_job(home, **env):
    """Run the job file with a clean environment. Returns (exit code, all output)."""
    settings = {"HOME": str(home), "PATH": "/usr/bin:/bin"}       # no nvidia-smi on this PATH
    settings.update(env)
    done = subprocess.run(["bash", str(JOB)], env=settings, capture_output=True, text=True, timeout=30)
    return done.returncode, done.stdout + done.stderr


@pytest.fixture
def home(tmp_path):
    """A home folder with ~/answering/run_answer.py and one model folder."""
    (tmp_path / "answering").mkdir()
    (tmp_path / "answering" / "run_answer.py").write_text("print('hello')\n")
    (tmp_path / "models" / "Qwen3-8B").mkdir(parents=True)
    return tmp_path


def test_an_unset_model_path_stops_the_job(home):
    code, out = run_job(home)
    assert code != 0 and "MODEL_PATH is not set" in out


def test_a_missing_model_folder_stops_the_job(home):
    code, out = run_job(home, MODEL_PATH=str(home / "models" / "Nope"))
    assert code == 1 and "model folder not found" in out


def test_an_empty_answer_script_stops_the_job_before_the_gpu_is_used(home):
    (home / "answering" / "run_answer.py").write_text("")
    code, out = run_job(home, MODEL_PATH=str(home / "models" / "Qwen3-8B"))
    assert code == 1 and "run_answer.py is empty, stopping before the GPU is used." in out


def test_a_node_without_an_h200_stops_the_job(home):
    code, out = run_job(home, MODEL_PATH=str(home / "models" / "Qwen3-8B"))
    assert code == 1 and "the GPU is not an H200 (found: '')" in out


def test_the_job_asks_slurm_for_one_h200_for_an_hour():
    text = JOB.read_text()
    assert "#SBATCH --gres=gpu:h200:1" in text and "#SBATCH --time=01:00:00" in text
    assert "~/vllm-env/bin/python ~/answering/run_answer.py" in text
