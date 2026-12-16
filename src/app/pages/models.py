"""The models page: the ranking with intervals, the head-to-head comparisons, speed against score, and
how each model's answers were labelled."""

from src.app import charts
from src.app.layout import figure, is_tie, number, page, section, signed, span, table
from src.app.pages.common import LABEL_NAME, LABELS, ranked_models, shares_text

# Where each model's name goes in the speed chart, so the names do not overlap.
SPEED_LABELS = {"Qwen3-32B": {"anchor": "end", "dy": 16}, "Qwen3-32B-FP8": {"anchor": "end", "dy": -10},
                "Qwen3-30B-A3B": {"anchor": "end", "dy": -10}, "Qwen3-8B": {"anchor": "start", "dy": 14},
                "Mistral 24B": {"anchor": "start"}, "Qwen2.5-32B": {"anchor": "end"}, "Qwen2.5-7B": {"anchor": "start"}}


def ranking_section(answers):
    """The hero chart: each model's score with its 95% interval."""
    overall = answers["overall"]
    rows = []
    table_rows = []
    for model in ranked_models(overall):
        s = overall[model]
        interval = span(s["low"], s["high"])
        rows.append({"label": model, "value": s["score"], "low": s["low"], "high": s["high"],
                     "text": f"{number(s['score'])}  ({interval})",
                     "tip": f"{model}: score {number(s['score'])} (95% interval {interval})"})
        table_rows.append([model, number(s["score"]), interval])
    chart = charts.dot_chart(rows, 66, 82, [66, 70, 74, 78, 82], "Score of each model", label_width=170,
                             value_width=170)
    numbers = table(["Model", "Score", "95% interval"], table_rows)
    return section(
        "Four Qwen3 models tie at the top: the 32B, its 8-bit copy, the 30B mixture of experts and the 8B",
        "Score over each model's 12 answer sets (1,071 questions × 4 formats × 3 chunk types), with 95% intervals.",
        figure(chart, numbers, note="Paired, the differences between these four all hold 0 (see the next chart)."))


def head_to_head_section(answers):
    """Paired comparisons of two models: what a newer generation, 8-bit weights or size change."""
    rows = []
    table_rows = []
    for h in answers["head_to_head"]:
        tie = is_tie(h["low"], h["high"])
        interval = span(h["low"], h["high"], True)
        rows.append({"label": f"{h['a']} vs {h['b']}", "sub": h["what"], "value": h["gap"], "low": h["low"],
                     "high": h["high"], "hollow": tie, "text": f"{signed(h['gap'])}" + ("  tie" if tie else ""),
                     "tip": f"{h['a']} minus {h['b']}: {signed(h['gap'])} points (95% interval {interval})"})
        table_rows.append([f"{h['a']} minus {h['b']}", h["what"], signed(h["gap"]), interval, "tie" if tie else ""])
    chart = charts.dot_chart(rows, -2, 10, [-2, 0, 2, 4, 6, 8, 10], "Head-to-head differences between models",
                             fmt=lambda v: signed(v, 0), zero=0, zero_label="no difference",
                             label_width=290, value_width=90)
    numbers = table(["Models", "What differs", "Difference", "95% interval", ""], table_rows, 2)
    return section(
        "A newer generation adds 5 to 8 points; 8-bit weights, a mixture of experts and 4 times the size add nothing",
        "First model minus second, paired by question over all 1,071 questions and the 12 answer sets of each. "
        "An open dot is a tie: its 95% interval holds 0.",
        figure(chart, numbers))


def speed_section(answers):
    """Generation time against score: the fast models are as good as the slow ones."""
    speed = answers["speed"]
    points = []
    table_rows = []
    for model, s in speed.items():
        point = {"label": model, "x": s["gen_seconds"], "y": s["score"],
                 "tip": f"{model}: {number(s['gen_seconds'])} s for 1,071 answers, score {number(s['score'])}"}
        point.update(SPEED_LABELS.get(model, {}))
        points.append(point)
        table_rows.append([model, number(s["gen_seconds"]), number(s["load_seconds_median"]),
                           str(s["new_tok_q"]), number(s["score"])])
    chart = charts.scatter_chart(points, (0, 110), (68, 80), [0, 20, 40, 60, 80, 100], [68, 71, 74, 77, 80],
                                 "Seconds to generate 1,071 answers (average of a model's 12 runs)", "Score",
                                 "Generation time against score")
    numbers = table(["Model", "Generation seconds", "Loading seconds (median)", "New tokens per answer", "Score"],
                    table_rows)
    fast, slow = speed.get("Qwen3-30B-A3B"), speed.get("Qwen3-32B")
    heading = "The fastest models score as well as the slowest"
    if fast and slow:
        heading += (f": Qwen3-30B-A3B writes its answers in {fast['gen_seconds'] / slow['gen_seconds']:.0%} "
                    "of Qwen3-32B's time")
    return section(
        heading,
        "Time vLLM spent generating the 1,071 answers of a run, without loading the model, against the score. "
        "Runs were on the cluster's GPUs, so times are a rough guide.",
        figure(chart, numbers))


def labels_section(answers):
    """How each model's answers were labelled: cautious models say 'not found', bold ones answer wrong."""
    shares = answers["label_shares"]
    rows = []
    table_rows = []
    for model in ranked_models(answers["overall"]):
        s = shares[model]["all"]
        rows.append({"label": model, "shares": s, "end": number(answers["overall"][model]["score"]),
                     "tip": f"{model}: {shares_text(s)}"})
        table_rows.append([model] + [number(s.get(label, 0)) for label in LABELS])
    chart = charts.stacked_chart(rows, "Answer labels by model", label_width=150)
    numbers = table(["Model"] + [f"{LABEL_NAME[label].capitalize()} %" for label in LABELS], table_rows)
    cautious, bold = shares.get("Qwen2.5-32B", {}).get("all"), shares.get("Qwen3-8B", {}).get("all")
    deck = "Share of each label over all of a model's answers; the number after each bar is the score."
    if cautious and bold:
        deck = (f"Qwen2.5-32B says it cannot answer {cautious['no_answer']:.0f}% of the time and is wrong "
                f"{cautious['wrong']:.0f}% of the time; Qwen3-8B {bold['no_answer']:.0f}% and {bold['wrong']:.0f}%. "
                + deck)
    return section("Models fail differently: the older ones more often say they cannot answer, the newer ones "
                   "answer more and are wrong a little more often", deck,
                   figure(chart, numbers, charts.label_legend()))


def build(results):
    """The models page."""
    answers = results["answers"]
    lede = ("Seven open models answered every question from the same retrieved chunks, with the same prompt, "
            "greedy decoding (temperature 0) and vLLM on a GPU cluster: four Qwen3 models (32B, its 8-bit copy, "
            "the 30B mixture of experts and 8B), Mistral Small 24B, and two older Qwen2.5 models (32B and 7B).")
    body = (ranking_section(answers) + head_to_head_section(answers) + speed_section(answers)
            + labels_section(answers))
    return page("/models", "Models", "Models", "Four Qwen3 models tie at the top, and a newer generation beats "
                "a bigger model", lede, body)
