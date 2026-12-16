"""One command for the whole project: show the results on a small local website.

    python -m src.app                                         # published results at http://localhost:8000
    python -m src.app --fresh-judge claude-sonnet-5-5         # judge again (100 questions), then show
    python -m src.app --fresh-judge ollama:qwen3:8b --questions 50
    python -m src.app --list-judges

Every layer's results are committed (output/ and experiments/), so nothing has to be run again
to see them. The GPU layers (enrichment, answering) only run on the Slurm cluster; see the README.
"""

import argparse

from src.app.judge import CLAUDE_JUDGES, ROOT, check_judge, run_fresh_judge
from src.app.published import published_results
from src.app.server import serve

FACTS_FILE = ROOT / "output" / "retrieval" / "md" / "enriched_chunks_reranked_top5.json"   # questions and facts


def read_args(argv=None):
    """The command-line options."""
    parser = argparse.ArgumentParser(prog="python -m src.app", description="Show the project's results on a small local website.")
    parser.add_argument("--fresh-judge", metavar="MODEL",
                        help="judge the committed answers again with this model first (see --list-judges)")
    parser.add_argument("--questions", default="100",
                        help="how many questions a fresh judge run covers: a number or 'all' (default 100)")
    parser.add_argument("--host", default="127.0.0.1", help="address to serve on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port to serve on (default 8000)")
    parser.add_argument("--list-judges", action="store_true", help="list the judge models and stop")
    parser.add_argument("--no-serve", action="store_true", help="do the fresh judge run only, without the website")
    args = parser.parse_args(argv)
    if args.questions != "all" and not args.questions.isdigit():
        parser.error("--questions must be a number or 'all'")
    return args


def main(argv=None):
    args = read_args(argv)
    if args.list_judges:
        print("Claude (needs `ant auth login` or ANTHROPIC_API_KEY):")
        for name in CLAUDE_JUDGES:
            print("  " + name)
        print("Ollama (needs Ollama running): ollama:<model>, for example ollama:qwen3:8b")
        return
    published_results()                                   # stop early if a committed result is missing
    if args.fresh_judge:
        check_judge(args.fresh_judge)
        run_fresh_judge(args.fresh_judge, args.questions, FACTS_FILE)
    if not args.no_serve:
        serve(args.host, args.port)


if __name__ == "__main__":
    main()
