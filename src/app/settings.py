"""The settings file of the results site and of a fresh judge run: .env at the top of the repository.

It names the port of the site, the judge model, how many questions to judge, the Anthropic API key,
where Ollama runs, and what a pipeline run covers (python -m src.pipeline):

    cp .env.example .env        # the committed template; then fill in what you need

.env is git-ignored and kept out of the Docker image, so a key put in it is never committed.
Docker compose reads the same file by itself, so one file works with and without Docker.
A setting that is already in the environment wins over the file, and an empty value counts as
not set. No value from the file is ever printed: a key must not end up in a log or a message.
"""

import os
import re
import sys

from src.app.published import ROOT

SETTINGS_FILE = ROOT / ".env"
KEYS = ["APP_PORT", "JUDGE_MODEL", "JUDGE_QUESTIONS", "ANTHROPIC_API_KEY", "OLLAMA_HOST",
        "PIPELINE_SOURCES", "PIPELINE_QUESTIONS", "PIPELINE_JUDGE"]      # the last three: python -m src.pipeline
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")          # what a setting name may look like


def clean_value(value):
    """The value without the spaces around it, its quotes, or a comment after it."""
    value = value.strip()
    # A quoted value is everything between the quotes.
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    # Otherwise a "#" after a space starts a comment, as in docker compose.
    return re.split(r"\s+#", value, maxsplit=1)[0]


def read_settings_file(path):
    """Name -> value from a .env file (NAME=value lines; blank lines and # comments are skipped).

    A line that is not NAME=value stops the run with the file and line number. The line itself
    is not shown, since it may hold a key.
    """
    try:
        # utf-8-sig also reads a file saved with a byte-order mark (Windows Notepad).
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        raise SystemExit(f"{path} is not UTF-8 text. Save it as UTF-8, or copy .env.example to .env "
                         "and fill it in again.")
    settings = {}
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        # Skip blank lines and comments.
        if not line or line.startswith("#"):
            continue
        # Allow the shell form "export NAME=value".
        if line.startswith("export "):
            line = line[len("export "):].strip()
        name, equals, value = line.partition("=")
        name = name.strip()
        if not equals or not NAME.match(name):
            raise SystemExit(f"{path}, line {number}: expected NAME=value, for example JUDGE_MODEL=claude-sonnet-5-5 "
                             "(the line is not shown, as it may hold a key).")
        settings[name] = clean_value(value)
    return settings


def load_settings(path=None, environ=None):
    """Put the settings of .env into the environment, where the judge reads them.

    A missing file changes nothing. Returns the names taken from the file (never the values).
    """
    path = SETTINGS_FILE if path is None else path
    environ = os.environ if environ is None else environ
    if not path.exists():
        return []
    taken = []
    for name, value in read_settings_file(path).items():
        # A name this project does not use is reported by its name only and left out.
        if name not in KEYS:
            print(f"Note: {path.name} has {name}, which is not a setting here ({', '.join(KEYS)}); it is left out.",
                  file=sys.stderr)
            continue
        # An empty value is the same as no line at all.
        if value == "":
            continue
        # A value already in the environment wins over the file.
        if environ.get(name):
            if environ[name] != value:
                print(f"Note: {name} is set in the environment, so the one in {path.name} is not used.",
                      file=sys.stderr)
            continue
        environ[name] = value
        taken.append(name)
    return taken
