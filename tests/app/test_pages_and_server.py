"""Tests for the pages of the results site, the web server and the command line (src/app/)."""

import errno
import json
import re
import socket
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from http.server import ThreadingHTTPServer

import pytest

from src.app import __main__ as app_main
from src.app import port_check, published, server, settings
from src.app.layout import NAV
from src.app.pages import PAGES, chunk_types, judge_checks, render


def charts_of(html):
    """Every SVG drawing in a page."""
    return re.findall(r"<svg.*?</svg>", html, flags=re.S)


@pytest.fixture(autouse=True)
def no_fresh_runs(tmp_path, monkeypatch):
    """Pages read no real fresh judge runs in these tests."""
    monkeypatch.setattr(judge_checks, "RUNS", tmp_path / "none")


def test_every_link_of_the_top_bar_has_a_page():
    assert [path for path, _ in NAV] == list(PAGES)


@pytest.mark.parametrize("path", list(PAGES))
def test_every_page_builds(path, small_results):
    html = render(path, small_results)
    assert html.startswith("<!DOCTYPE html>")
    assert html.count("<h1>") == 1
    for href, _ in NAV:                                         # the top bar links every page
        assert f'href="{href}"' in html
    assert f'href="{path}" aria-current="page"' in html         # and marks this one
    for svg in charts_of(html):                                 # every chart is well-formed
        ET.fromstring(svg)


def test_unknown_address_has_no_page(small_results):
    assert render("/secret", small_results) is None
    assert render("/index.html", small_results) == render("/", small_results)


def test_overview_shows_the_findings(small_results):
    html = render("/", small_results)
    assert "moves the score by 26.0 points, the model by 8.3, the file format by 3.6" in html
    assert "+25.7" in html and "−1.0 to +1.6: a tie" in html
    assert "+7.2" in html and "+5.1" in html
    assert "<b>89,964</b> judged answers" in html


def test_overview_without_the_newer_vs_bigger_comparison(small_results):
    small_results["answers"]["head_to_head"] = []
    html = render("/", small_results)
    assert "four times bigger" not in html and "+25.7" in html


def test_chunk_page_escapes_names_and_adds_up(small_results):
    html = render("/chunks", small_results)
    assert "ours, &lt;plain&gt;" in html                       # names are escaped
    assert "33.3% × 90.0 = <b>30.0</b>" in html                # share × score in the equation table
    assert "Our retrieval with the heading path ties" in html


def test_beyond_page_shows_the_examples(small_results):
    html = render("/beyond", small_results)
    assert "Is it &lt;blue&gt;?" in html and "Reading &lt;tables&gt;" in html
    assert "What it took:" in html and "✗ wrong" in html and "✓ correct" in html
    assert "No.\n(Sources: [1])" in html                       # blank lines are closed up
    assert "Only 5 temporal questions" in html


def test_beyond_page_without_examples(small_results):
    small_results["joined"]["examples"] = []
    html = render("/beyond", small_results)
    assert "What it took" not in html


def test_models_page_marks_a_tie(small_results):
    html = render("/models", small_results)
    assert "+0.3  tie" in html                                  # interval -0.1 to 0.6 holds 0
    assert 'class="hole"' in html                               # drawn as an open dot
    assert "8-bit &lt;weights&gt;" in html


def test_judge_page_without_runs(small_results):
    html = render("/judge", small_results)
    assert "No fresh run yet" in html
    assert "90.0%" in html and "9 of 10 answers" in html
    assert "cp .env.example .env" in html and "ANTHROPIC_API_KEY" in html


def test_judge_page_shows_a_fresh_run(tmp_path, monkeypatch, small_results):
    run = tmp_path / "claude-haiku-5-5"
    run.mkdir()
    (run / "scores.json").write_text(json.dumps({
        "judge": "claude-haiku-5-5", "questions": 3, "skipped": ["q2: oops"],
        "rows": [{"kind": "model", "name": "Qwen3-8B", "fresh": 70.0, "published": 72.0, "same_label": 80.0},
                 {"kind": "all", "name": "all", "fresh": 80.0, "published": 75.0, "same_label": 90.0}]}))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "scores.json").write_text("{")      # a run being written: left out
    monkeypatch.setattr(judge_checks, "RUNS", tmp_path)
    html = render("/judge", small_results)
    assert "claude-haiku-5-5: 3 questions, 1 skipped" in html
    assert "No fresh run yet" not in html
    assert html.index("All answers") < html.index("Qwen3-8B</text>")   # 'all' comes first


def test_method_page_picks_the_best_enrichment_model(small_results):
    html = render("/method", small_results)
    assert "Model A wrote the best enrichments" in html
    assert "= 84 answer sets" in html


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_serves_the_pages_and_404(monkeypatch, small_results):
    monkeypatch.setattr(server, "published_results", lambda: small_results)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        for path in ["/", "/chunks", "/judge?x=1"]:
            with urllib.request.urlopen(base + path) as response:
                assert response.status == 200
                assert response.headers["Content-Type"].startswith("text/html")
                assert b"<!DOCTYPE html>" in response.read()
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/secret")
        assert error.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_serve_on_a_used_port_stops():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(SystemExit, match=f"Port {port} is already in use"):
            server.serve("127.0.0.1", port)


def test_list_judges(capsys):
    app_main.main(["--list-judges"])
    out = capsys.readouterr().out
    assert "claude-sonnet-5-5" in out and "ollama:<model>" in out and "JUDGE_MODEL" in out


def test_bad_questions_option():
    with pytest.raises(SystemExit):
        app_main.read_args(["--questions", "ten"])


def test_fresh_judge_then_serve(monkeypatch):
    calls = []
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(port_check, "port_in_use", lambda port: False)
    monkeypatch.setattr(app_main, "run_fresh_judge", lambda *a: calls.append(("judge",) + a))
    monkeypatch.setattr(app_main, "serve", lambda host, port: calls.append(("serve", host, port)))
    app_main.main(["--fresh-judge", "ollama:qwen3:8b", "--questions", "5", "--port", "9001"])
    assert calls[0][:3] == ("judge", "ollama:qwen3:8b", "5")
    assert calls[1] == ("serve", "127.0.0.1", 9001)


def test_unknown_judge_stops_before_any_work(monkeypatch):
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(app_main, "run_fresh_judge", lambda *a: pytest.fail("no run for a bad judge"))
    with pytest.raises(SystemExit, match="Unknown judge"):
        app_main.main(["--fresh-judge", "gpt-5", "--no-serve"])


def test_no_serve_skips_the_server(monkeypatch):
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(app_main, "serve", lambda *a: pytest.fail("the server should not start"))
    app_main.main(["--no-serve"])


# ---------- the settings file (.env) on the command line ----------

def test_fresh_judge_without_a_model_takes_judge_model(monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "claude-haiku-5-5")
    args = app_main.read_args(["--fresh-judge", "--no-serve"])
    assert args.fresh_judge == "claude-haiku-5-5" and args.questions == "100"


def test_fresh_judge_without_any_model_stops(capsys):
    with pytest.raises(SystemExit):
        app_main.read_args(["--fresh-judge"])
    assert "JUDGE_MODEL in .env" in capsys.readouterr().err


def test_model_on_the_command_line_wins_over_judge_model(monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "claude-haiku-5-5")
    assert app_main.read_args(["--fresh-judge", "ollama:qwen3:8b"]).fresh_judge == "ollama:qwen3:8b"


def test_questions_come_from_judge_questions(monkeypatch):
    monkeypatch.setenv("JUDGE_QUESTIONS", "all")
    assert app_main.read_args([]).questions == "all"
    assert app_main.read_args(["--questions", "5"]).questions == "5"


def test_bad_judge_questions_stops(monkeypatch, capsys):
    monkeypatch.setenv("JUDGE_QUESTIONS", "ten")
    with pytest.raises(SystemExit):
        app_main.read_args([])
    assert "JUDGE_QUESTIONS" in capsys.readouterr().err


def test_main_reads_the_settings_file(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("JUDGE_MODEL=ollama:qwen3:8b\nJUDGE_QUESTIONS=3\nANTHROPIC_API_KEY=sk-ant-test-not-a-real-key\n")
    monkeypatch.setattr(settings, "SETTINGS_FILE", env_file)
    calls = []
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(app_main, "run_fresh_judge", lambda *a: calls.append(a[:2]))
    app_main.main(["--fresh-judge", "--no-serve"])
    assert calls == [("ollama:qwen3:8b", "3")]
    out = capsys.readouterr().out
    assert "Settings from .env: JUDGE_MODEL, JUDGE_QUESTIONS, ANTHROPIC_API_KEY" in out
    assert "sk-ant-test-not-a-real-key" not in out


def test_plain_run_never_judges(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("JUDGE_MODEL=claude-sonnet-5-5\n")
    monkeypatch.setattr(settings, "SETTINGS_FILE", env_file)
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(app_main, "run_fresh_judge", lambda *a: pytest.fail("no judge run without --fresh-judge"))
    monkeypatch.setattr(app_main, "serve", lambda *a: None)
    monkeypatch.setattr(port_check, "port_in_use", lambda port: False)
    app_main.main([])


# ---------- the port (APP_PORT, --port, --check-port) ----------

def test_port_comes_from_app_port_and_the_command_line_wins(monkeypatch):
    assert app_main.read_args([]).port == 8000
    monkeypatch.setenv("APP_PORT", "8003")
    assert app_main.read_args([]).port == 8003
    assert app_main.read_args(["--port", "9001"]).port == 9001


@pytest.mark.parametrize("value", ["eighty", "0", "70000"])
def test_bad_app_port_stops(monkeypatch, capsys, value):
    monkeypatch.setenv("APP_PORT", value)
    with pytest.raises(SystemExit):
        app_main.read_args([])
    assert "APP_PORT" in capsys.readouterr().err


def test_check_port_option_on_a_free_port(monkeypatch, capsys):
    monkeypatch.setattr(app_main, "published_results", lambda: pytest.fail("--check-port does nothing else"))
    monkeypatch.setattr(port_check, "port_in_use", lambda port: False)
    app_main.main(["--check-port", "--port", "9001"])
    assert "Port 9001 is free." in capsys.readouterr().out


def test_check_port_option_on_a_taken_port(monkeypatch):
    monkeypatch.setattr(port_check, "port_in_use", lambda port: True)
    monkeypatch.setenv("APP_PORT", "8003")
    with pytest.raises(SystemExit, match="Port 8003 is already in use"):
        app_main.main(["--check-port"])


def test_taken_port_stops_before_a_fresh_judge_run(monkeypatch):
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(port_check, "port_in_use", lambda port: True)
    monkeypatch.setattr(app_main, "run_fresh_judge", lambda *a: pytest.fail("no judge run when the site cannot start"))
    monkeypatch.setattr(app_main, "serve", lambda *a: pytest.fail("no server on a taken port"))
    with pytest.raises(SystemExit, match="already in use"):
        app_main.main(["--fresh-judge", "ollama:qwen3:8b"])


def test_no_serve_needs_no_free_port(monkeypatch):
    calls = []
    monkeypatch.setattr(app_main, "published_results", lambda: {})
    monkeypatch.setattr(port_check, "port_in_use", lambda port: pytest.fail("no port check without the site"))
    monkeypatch.setattr(app_main, "run_fresh_judge", lambda *a: calls.append(a[0]))
    app_main.main(["--fresh-judge", "ollama:qwen3:8b", "--no-serve"])
    assert calls == ["ollama:qwen3:8b"]


class StandInServer:
    """Stands in for ThreadingHTTPServer: serve_forever acts as if Ctrl+C was pressed at once."""

    def __init__(self, address, handler):
        self.address = address
        self.closed = False
        StandInServer.last = self

    def serve_forever(self):
        raise KeyboardInterrupt

    def server_close(self):
        self.closed = True


@pytest.mark.parametrize("host, shown", [("0.0.0.0", "localhost"), ("127.0.0.1", "localhost"),
                                         ("192.168.1.5", "192.168.1.5")])
def test_serve_prints_the_address_and_stops_cleanly_on_ctrl_c(monkeypatch, capsys, host, shown):
    monkeypatch.setattr(server, "ThreadingHTTPServer", StandInServer)
    server.serve(host, 8123)
    out = capsys.readouterr().out
    assert f"Results: http://{shown}:8123" in out and "Pages: /" in out and "Stopped." in out
    assert StandInServer.last.address == (host, 8123) and StandInServer.last.closed


def test_serve_names_the_address_when_the_server_cannot_start(monkeypatch):
    def refuse(address, handler):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(server, "ThreadingHTTPServer", refuse)
    with pytest.raises(SystemExit, match=r"Could not start the server on 127.0.0.1:80 .*Permission denied.*another --port"):
        server.serve("127.0.0.1", 80)


def test_the_formats_section_is_left_out_without_completeness_results():
    assert chunk_types.formats_section([]) == ""


def test_a_missing_completeness_file_is_left_out(monkeypatch, tmp_path):
    (tmp_path / "md_plain").mkdir()
    verdicts = {"q1": "complete", "q2": "complete", "q3": "partial", "q4": "missing"}
    (tmp_path / "md_plain" / "results.json").write_text(json.dumps({"questions": verdicts}))
    monkeypatch.setattr(published, "COMPLETENESS", tmp_path)
    assert published.completeness_summary() == [
        {"source": "md", "chunks": "plain", "n": 4, "complete": 50.0, "partial": 25.0, "missing": 25.0}]
