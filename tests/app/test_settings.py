"""The settings file of a fresh judge run (src/app/settings.py: .env), and that a key put in it stays
out of git, out of the Docker image and out of every message."""

import fnmatch

import pytest

from src.app import settings
from src.app.published import ROOT

KEY = "sk-ant-test-not-a-real-key"


def write(tmp_path, text):
    """A .env file with this text, in the test's own folder."""
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


# ---------- reading the file ----------

def test_reads_names_and_values(tmp_path):
    path = write(tmp_path, "JUDGE_MODEL=claude-sonnet-5-5\nJUDGE_QUESTIONS=50\n")
    assert settings.read_settings_file(path) == {"JUDGE_MODEL": "claude-sonnet-5-5", "JUDGE_QUESTIONS": "50"}


def test_skips_comments_and_blank_lines(tmp_path):
    path = write(tmp_path, "# the judge\n\n   \n  # an indented comment\nJUDGE_MODEL=ollama:qwen3:8b\n")
    assert settings.read_settings_file(path) == {"JUDGE_MODEL": "ollama:qwen3:8b"}


@pytest.mark.parametrize("line, expected", [
    ('JUDGE_MODEL="claude-haiku-5-5"', {"JUDGE_MODEL": "claude-haiku-5-5"}),
    ("JUDGE_MODEL='claude-haiku-5-5'", {"JUDGE_MODEL": "claude-haiku-5-5"}),
    ("JUDGE_MODEL = claude-haiku-5-5 ", {"JUDGE_MODEL": "claude-haiku-5-5"}),
    ("export JUDGE_MODEL=claude-haiku-5-5", {"JUDGE_MODEL": "claude-haiku-5-5"}),
    ("JUDGE_MODEL=claude-haiku-5-5   # the cheap one", {"JUDGE_MODEL": "claude-haiku-5-5"}),
    ('JUDGE_MODEL="a # b"', {"JUDGE_MODEL": "a # b"}),
    ("JUDGE_MODEL=", {"JUDGE_MODEL": ""}),
    ("OLLAMA_HOST=http://192.168.1.20:11434", {"OLLAMA_HOST": "http://192.168.1.20:11434"}),
    ("ANTHROPIC_API_KEY=abc=def", {"ANTHROPIC_API_KEY": "abc=def"}),
])
def test_value_forms(tmp_path, line, expected):
    assert settings.read_settings_file(write(tmp_path, line + "\n")) == expected


def test_reads_a_file_with_a_byte_order_mark(tmp_path):
    path = tmp_path / ".env"
    path.write_bytes("﻿JUDGE_MODEL=claude-haiku-5-5\n".encode("utf-8"))
    assert settings.read_settings_file(path) == {"JUDGE_MODEL": "claude-haiku-5-5"}


@pytest.mark.parametrize("bad_line", [KEY, f"ANTHROPIC-API-KEY={KEY}", f"= {KEY}", f"ANTHROPIC API KEY={KEY}"])
def test_bad_line_stops_without_showing_it(tmp_path, bad_line):
    path = write(tmp_path, "JUDGE_MODEL=claude-haiku-5-5\n" + bad_line + "\n")
    with pytest.raises(SystemExit) as stop:
        settings.read_settings_file(path)
    message = str(stop.value)
    assert str(path) in message and "line 2" in message
    assert KEY not in message


def test_file_that_is_not_utf8_stops(tmp_path):
    path = tmp_path / ".env"
    path.write_bytes("JUDGE_MODEL=claude-haiku-5-5\n".encode("utf-16"))
    with pytest.raises(SystemExit, match="not UTF-8 text"):
        settings.read_settings_file(path)


# ---------- putting the settings into the environment ----------

def test_load_puts_the_settings_in_the_environment(tmp_path):
    path = write(tmp_path, f"JUDGE_MODEL=claude-haiku-5-5\nANTHROPIC_API_KEY={KEY}\n")
    environ = {}
    assert settings.load_settings(path, environ) == ["JUDGE_MODEL", "ANTHROPIC_API_KEY"]
    assert environ == {"JUDGE_MODEL": "claude-haiku-5-5", "ANTHROPIC_API_KEY": KEY}


def test_environment_wins_over_the_file(tmp_path, capsys):
    path = write(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nJUDGE_MODEL=claude-haiku-5-5\n")
    environ = {"ANTHROPIC_API_KEY": "sk-from-the-shell", "JUDGE_MODEL": "claude-haiku-5-5"}
    assert settings.load_settings(path, environ) == []
    assert environ["ANTHROPIC_API_KEY"] == "sk-from-the-shell"
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY is set in the environment" in err
    assert KEY not in err and "sk-from-the-shell" not in err
    assert "JUDGE_MODEL" not in err                      # the same value: nothing to say


def test_empty_values_change_nothing(tmp_path):
    path = write(tmp_path, "JUDGE_MODEL=\nJUDGE_QUESTIONS=\nANTHROPIC_API_KEY=\nOLLAMA_HOST=\n")
    environ = {"OLLAMA_HOST": "myhost:1234"}
    assert settings.load_settings(path, environ) == []
    assert environ == {"OLLAMA_HOST": "myhost:1234"}


def test_empty_environment_value_is_filled_from_the_file(tmp_path):
    environ = {"JUDGE_MODEL": ""}
    settings.load_settings(write(tmp_path, "JUDGE_MODEL=claude-haiku-5-5\n"), environ)
    assert environ == {"JUDGE_MODEL": "claude-haiku-5-5"}


def test_unknown_name_is_left_out_and_named_without_its_value(tmp_path, capsys):
    environ = {}
    assert settings.load_settings(write(tmp_path, f"ANTHROPIC_KEY={KEY}\n"), environ) == []
    assert environ == {}
    err = capsys.readouterr().err
    assert "ANTHROPIC_KEY" in err and KEY not in err


def test_missing_file_changes_nothing(tmp_path):
    environ = {}
    assert settings.load_settings(tmp_path / ".env", environ) == []
    assert environ == {}


def test_load_reads_the_settings_file_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SETTINGS_FILE", write(tmp_path, "JUDGE_QUESTIONS=7\n"))
    environ = {}
    settings.load_settings(environ=environ)
    assert environ == {"JUDGE_QUESTIONS": "7"}


# ---------- the template, git, Docker ----------

def test_template_names_every_setting_and_holds_no_value():
    template = settings.read_settings_file(ROOT / ".env.example")
    assert sorted(template) == sorted(settings.KEYS)
    assert all(value == "" for value in template.values())


def test_settings_file_is_ignored_by_git():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_settings_file_stays_out_of_the_docker_image():
    """.dockerignore leaves out everything, then lets back in named paths: none of them is .env."""
    lines = [line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()]
    patterns = [line for line in lines if line and not line.startswith("#")]
    assert patterns[0] == "*"
    for pattern in patterns:
        if pattern.startswith("!"):
            assert not fnmatch.fnmatch(".env", pattern[1:].rstrip("/")), pattern


def test_docker_compose_passes_every_setting():
    compose = (ROOT / "docker-compose.yml").read_text()
    for name in settings.KEYS:
        assert f"{name}: ${{{name}:-" in compose, name


def test_docker_uses_app_port_on_the_machine_and_in_the_container():
    """APP_PORT=8003 docker compose up: port 8003 outside and inside, so the printed address is right."""
    compose = (ROOT / "docker-compose.yml").read_text()
    assert '- "${APP_PORT:-8000}:${APP_PORT:-8000}"' in compose
    entrypoint = [line for line in (ROOT / "Dockerfile").read_text().splitlines() if line.startswith("ENTRYPOINT")]
    assert len(entrypoint) == 1 and "--port" not in entrypoint[0]
