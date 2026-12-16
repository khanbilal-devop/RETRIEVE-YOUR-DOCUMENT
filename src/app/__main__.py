"""One command for the whole project: show the results on a small local website.

    python -m src.app                                         # published results at http://localhost:8000
    python -m src.app --fresh-judge                           # judge again with JUDGE_MODEL from .env, then show
    python -m src.app --fresh-judge claude-sonnet-5-5         # judge again (100 questions), then show
    python -m src.app --fresh-judge ollama:qwen3:8b --questions 50
    python -m src.app --list-judges

Every layer's results are committed (output/ and experiments/), so nothing has to be run again
to see them. A fresh judge run reads its settings (the judge model, the number of questions, the
Anthropic API key, where Ollama runs) from .env: copy .env.example to .env and fill it in.
The GPU layers (enrichment, answering) only run on the Slurm cluster; see the README.
"""

import argparse
import os

from src.app.judge import CLAUDE_JUDGES, ROOT, check_judge, run_fresh_judge
from src.app.published import published_results
from src.app.server import serve
from src.app.settings import load_settings

FACTS_FILE = ROOT / "output" / "retrieval" / "md" / "enriched_chunks_reranked_top5.json"   # questions and facts
DEFAULT_QUESTIONS = "100"


def read_args(argv=None):
    """The command-line options; the judge model and the number of questions can also come from .env."""
    parser = argparse.ArgumentParser(prog="python -m src.app", description="Show the project's results on a small local website.")
    parser.add_argument("--fresh-judge", metavar="MODEL", nargs="?", const="",
                        help="judge the committed answers again first, with this model or, without one, "
                             "JUDGE_MODEL from .env (see --list-judges)")
    parser.add_argument("--questions",
                        help="how many questions a fresh judge run covers: a number or 'all' "
                             "(default: JUDGE_QUESTIONS from .env, else 100)")
    parser.add_argument("--host", default="127.0.0.1", help="address to serve on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port to serve on (default 8000)")
    parser.add_argument("--list-judges", action="store_true", help="list the judge models and stop")
    parser.add_argument("--no-serve", action="store_true", help="do the fresh judge run only, without the website")
    args = parser.parse_args(argv)

    # --fresh-judge without a model takes the one in .env (JUDGE_MODEL).
    if args.fresh_judge == "":
        args.fresh_judge = os.environ.get("JUDGE_MODEL", "")
        if not args.fresh_judge:
            parser.error("give a judge model: --fresh-judge claude-sonnet-5-5, or set JUDGE_MODEL in .env "
                         "(copy .env.example to .env first; --list-judges shows the models)")
    # --questions not given: JUDGE_QUESTIONS from .env, else 100.
    if args.questions is None:
        args.questions = os.environ.get("JUDGE_QUESTIONS") or DEFAULT_QUESTIONS
    if args.questions != "all" and not args.questions.isdigit():
        parser.error("--questions (or JUDGE_QUESTIONS in .env) must be a number or 'all'")
    return args


def main(argv=None):
    taken = load_settings()                               # .env, if there is one (an environment variable wins)
    args = read_args(argv)
    if args.list_judges:
        print("Claude (needs ANTHROPIC_API_KEY in .env, or `ant auth login` without Docker):")
        for name in CLAUDE_JUDGES:
            print("  " + name)
        print("Ollama (needs Ollama running with the model pulled): ollama:<model>, for example ollama:qwen3:8b")
        print("Put the one you pick in .env as JUDGE_MODEL, or give it after --fresh-judge.")
        return
    published_results()                                   # stop early if a committed result is missing
    if args.fresh_judge:
        if taken:
            print(f"Settings from .env: {', '.join(taken)}")   # the names only, never the values
        check_judge(args.fresh_judge)
        run_fresh_judge(args.fresh_judge, args.questions, FACTS_FILE)
    if not args.no_serve:
        serve(args.host, args.port)


if __name__ == "__main__":
    main()
