"""Tests for the results page, the web server and the command line (src/app/)."""

import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from src.app import __main__ as app_main
from src.app import page, server
from src.app.published import MODEL_NAMES

MODELS = list(MODEL_NAMES.values())


def small_results():
    """The smallest results dict the page can show."""
    score = {"score": 70.0, "low": 68.0, "high": 72.0}
    return {
        "answers": {
            "overall": {m: score for m in MODELS},
            "model_x_chunks": {m: {"plain": 60.0, "with path": 85.0, "enriched": 86.0} for m in MODELS},
            "model_x_format": {m: {f: 77.0 for f in page.FORMATS} for m in MODELS},
            "spreads": {"model": 8.3, "chunk_type": 26.0, "format": 3.6},
            "judge_checks": {"repeats_same": [9, 10]},
        },
        "retrieval": {"k": 5, "questions": 100,
                      "table": {"ours, <plain>": {"recall": 0.5, "precision": 0.1, "mrr": 0.4, "ndcg": 0.45}}},
        "completeness": [{"source": "md", "chunks": "plain", "n": 2, "complete": 50.0, "partial": 0.0, "missing": 50.0}],
        "enrichment": {"Model A": {"final_score": 90.0, "reading_score": 88.0, "rules_score": 95.0}},
    }


def test_page_has_every_section(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "RUNS", tmp_path / "none")
    html = page.build_page(small_results())
    assert html.startswith("<!DOCTYPE html>")
    for title in ["Answer quality", "By chunk type", "By document format", "Retrieval", "complete?",
                  "Enrichment model choice", "Fresh judge runs"]:
        assert title in html
    assert "None yet" in html
    assert "ours, &lt;plain&gt;" in html                       # names are escaped
    assert "90.0%" in html                                      # 9 of 10 judged the same twice


def test_page_shows_a_fresh_run(tmp_path, monkeypatch):
    run = tmp_path / "claude-haiku-5-5"
    run.mkdir()
    (run / "scores.json").write_text(json.dumps({
        "judge": "claude-haiku-5-5", "questions": 3, "skipped": ["q2: oops"],
        "rows": [{"kind": "all", "name": "all", "fresh": 80.0, "published": 75.0, "same_label": 90.0}]}))
    monkeypatch.setattr(page, "RUNS", tmp_path)
    html = page.build_page(small_results())
    assert "claude-haiku-5-5: 3 questions, 1 skipped" in html
    assert "None yet" not in html


def test_cell_formats():
    assert page.cell(None) == "-"
    assert page.cell(0.12345, 3) == "0.123"
    assert page.cell("<b>") == "&lt;b&gt;"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_serves_the_page_and_404(monkeypatch):
    monkeypatch.setattr(server, "published_results", small_results)
    monkeypatch.setattr(server, "build_page", lambda results: "<html>ok</html>")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            assert response.status == 200
            assert response.read() == b"<html>ok</html>"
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
        with pytest.raises(SystemExit, match="Is the port in use"):
            server.serve("127.0.0.1", port)


def test_list_judges(capsys):
    app_main.main(["--list-judges"])
    out = capsys.readouterr().out
    assert "claude-sonnet-5-5" in out and "ollama:<model>" in out


def test_bad_questions_option():
    with pytest.raises(SystemExit):
        app_main.read_args(["--questions", "ten"])


def test_fresh_judge_then_serve(monkeypatch):
    calls = []
    monkeypatch.setattr(app_main, "published_results", lambda: {})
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
