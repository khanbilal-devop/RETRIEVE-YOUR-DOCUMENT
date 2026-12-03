"""Draw the size-versus-quality chart from final_scores.json. Writes size_vs_quality.png.

Run from the project folder:  python3 experiments/enrichment/evaluation/make_chart.py
Left: model size (billions of parameters) against the final score.
Right: the four field scores of each model (reading score of each field).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
scores = json.loads((HERE / "final_scores.json").read_text(encoding="utf-8"))

# Size in billions of parameters, from the model names.
SIZE = {"Qwen2.5-7B-Instruct": 7, "Mistral-Small-3.2-24B-Instruct-2506": 24,
        "Qwen2.5-32B-Instruct": 32, "Qwen3-32B": 32}
SHORT = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Mistral-Small-3.2-24B-Instruct-2506": "Mistral-24B",
         "Qwen2.5-32B-Instruct": "Qwen2.5-32B", "Qwen3-32B": "Qwen3-32B"}
COLOR = {"Qwen2.5-7B-Instruct": "#c0504d", "Mistral-Small-3.2-24B-Instruct-2506": "#e8a33d",
         "Qwen2.5-32B-Instruct": "#2f6db5", "Qwen3-32B": "#5aa469"}
order = sorted(scores, key=lambda m: (SIZE[m], m))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

# Left: size against final score.
for m in order:
    ax1.scatter(SIZE[m], scores[m]["final_score"], s=260, color=COLOR[m], zorder=3, edgecolor="white", linewidth=1.5)
offsets = {"Qwen2.5-32B-Instruct": (-8, 14), "Qwen3-32B": (-8, -34)}
for m in order:
    dx, dy = offsets.get(m, (0, 14))
    ax1.annotate(f"{SHORT[m]}\n{scores[m]['final_score']:.1f}", (SIZE[m], scores[m]["final_score"]),
                 textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=10)
ax1.set_xlim(0, 40)
ax1.set_ylim(75, 100)
ax1.set_xlabel("Model size (billions of parameters)")
ax1.set_ylabel("Final score (70% reading + 30% rules)")
ax1.set_title("Size against quality")
ax1.grid(alpha=0.25, zorder=0)
for side in ("top", "right"):
    ax1.spines[side].set_visible(False)

# Right: reading score per field.
fields = ["summary", "questions", "keywords", "related_words"]
labels = ["Summary", "Questions", "Keywords", "Related words"]
width = 0.2
for i, m in enumerate(order):
    xs = [j + (i - 1.5) * width for j in range(len(fields))]
    vals = [scores[m]["reading_fields"][f] for f in fields]
    bars = ax2.bar(xs, vals, width, color=COLOR[m], label=f"{SHORT[m]} ({SIZE[m]}B)", zorder=3)
    for x, v in zip(xs, vals):
        ax2.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=8)
ax2.set_xticks(range(len(fields)))
ax2.set_xticklabels(labels)
ax2.set_ylim(50, 105)
ax2.set_xticks(range(len(fields)))
ax2.set_ylabel("Reading score (0 to 100)")
ax2.set_title("Where each model gains or loses")
ax2.grid(axis="y", alpha=0.25, zorder=0)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9, frameon=False)
for side in ("top", "right"):
    ax2.spines[side].set_visible(False)

fig.suptitle("Enrichment quality of four models on the same 50 chunks", fontsize=13, y=0.99)
fig.tight_layout()
fig.savefig(HERE / "size_vs_quality.png", dpi=170)
print("wrote size_vs_quality.png")
