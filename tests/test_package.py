"""Tests for the project as a Python package.

They check that every folder of src/ that holds Python code has an __init__.py (so `src` and each
layer can be imported), and that the Python examples in the README's "Use the code from Python"
section run and print what the README says. The examples read the committed results, so that test
skips when they are not there.
"""

import contextlib
import io
import re
from pathlib import Path

import pytest

from src.config.config import REPO_ROOT

README = REPO_ROOT / "README.md"
EXAMPLE_HEADING = "## Use the code from Python"
PARSED_EXAMPLE = REPO_ROOT / "output" / "parsed" / "Aventro Motors" / "md" / "traction control.json"


def folders_without_init(root: Path) -> list[str]:
    """The folders under root (root included) that hold .py files but no __init__.py."""
    missing = []
    # Every folder that has at least one .py file in it.
    folders = sorted({path.parent for path in root.rglob("*.py") if "__pycache__" not in path.parts})
    for folder in folders:
        if not (folder / "__init__.py").is_file():
            missing.append(str(folder.relative_to(root.parent)))
    return missing


def readme_example(text: str) -> str:
    """The first ```python block after the example heading of the README."""
    start = text.find(EXAMPLE_HEADING)
    if start == -1:
        raise ValueError(f"README has no {EXAMPLE_HEADING!r} section")
    match = re.search(r"```python\n(.*?)```", text[start:], re.DOTALL)
    if match is None:
        raise ValueError(f"the {EXAMPLE_HEADING!r} section has no python block")
    return match.group(1)


# ---- every code folder is a package ------------------------------------------


def test_every_code_folder_of_src_has_an_init():
    assert folders_without_init(REPO_ROOT / "src") == []


def test_a_code_folder_without_init_is_named(tmp_path):
    # Negative case: a made-up package with one folder that lacks its __init__.py.
    package = tmp_path / "pkg"
    (package / "good").mkdir(parents=True)
    (package / "bad").mkdir()
    (package / "__init__.py").write_text("")
    (package / "good" / "__init__.py").write_text("")
    (package / "good" / "a.py").write_text("")
    (package / "bad" / "b.py").write_text("")
    assert folders_without_init(package) == [str(Path("pkg") / "bad")]


# ---- the README examples ------------------------------------------------------


@pytest.mark.skipif(not PARSED_EXAMPLE.is_file(), reason="the committed parsed documents are not there")
def test_readme_python_examples_run_and_print_what_the_readme_says(monkeypatch):
    code = readme_example(README.read_text(encoding="utf-8"))
    monkeypatch.chdir(REPO_ROOT)                      # the examples open files from the repo folder
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "README.md", "exec"), {})
    lines = printed.getvalue().splitlines()
    assert lines[0] == "Warranty"
    assert lines[1] == "13 chunks; the first is under: Traction Control > What is Traction Control?"
    assert lines[2] == str(REPO_ROOT / "output" / "chunks")
    assert lines[3] == "84.2"
    assert lines[4] == "{'gap': 25.7, 'low': 23.5, 'high': 28.0}"


def test_readme_without_the_example_section_is_a_clear_error():
    with pytest.raises(ValueError, match="no '## Use the code from Python' section"):
        readme_example("# A README\n\nNo examples here.\n")


def test_example_section_without_a_python_block_is_a_clear_error():
    with pytest.raises(ValueError, match="has no python block"):
        readme_example("## Use the code from Python\n\nOnly words.\n")
