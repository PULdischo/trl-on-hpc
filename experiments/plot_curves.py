"""Draw the learning curves for the docs: docs/img/learning_curves.png (+ _dark.png).

    pip install matplotlib                 # only needed for this script
    python experiments/plot_curves.py      # after: python experiments/learning_curves.py collect

Median CER per page (or line) is plotted, because a few repetition loops per run dominate
the corpus CER of page-level runs; experiments/results.csv has every metric.
"""

from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = Path(__file__).resolve().parent
OUT = EXP.parent / "docs" / "img"

# Reference palette (dataviz skill, references/palette.md): first three categorical slots,
# which validate for all pairs in both modes.
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#e6e6e6",
              "series": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"surface": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#333333",
             "series": ["#338ced", "#e76624", "#00a888"]},
}  # fmt: skip
PANELS = [
    ("es_handwriting", "Spanish handwriting, whole pages\n(CHURRO-DS, 60 test pages)", "pages"),
    ("en_print", "English print, whole pages\n(CHURRO-DS, 60 test pages)", "pages"),
    ("cremma_lines", "Medieval French manuscripts, lines\n(CREMMA, 836 test lines)", "lines"),
]


def load() -> dict:
    rows = list(csv.DictReader((EXP / "results.csv").open()))
    data: dict = {}
    for r in rows:
        if not r.get("cer_median"):
            continue
        model = "churro" if "churro" in r["model"] else "qwen"
        data.setdefault((r["curve"], model), {}).setdefault(int(r["train_examples"]), []).append(
            float(r["cer_median"])
        )
    for f in (EXP / "predictions" / "es_handwriting_ngram12").glob("*.summary.json"):
        s = json.loads(f.read_text())
        model = "churro_guard" if "churro" in f.name else "qwen_guard"
        n = int(f.name.split("_s")[0].split("n")[-1])
        data.setdefault(("es_handwriting", model), {}).setdefault(n, []).append(s["cer_median"])
    return data


def draw(theme: str, data: dict) -> Path:
    t = THEMES[theme]
    blue, orange, _ = t["series"]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": t["text"],
                         "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), facecolor=t["surface"])
    for ax, (curve, title, unit) in zip(axes, PANELS):
        ax.set_facecolor(t["surface"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.grid(axis="y", color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10.5, color=t["text"], loc="left")
        ax.set_xlabel(f"training {unit} (log scale)")

        # The loop guard (es_handwriting_ngram12) barely moves the median, by design: it fixes
        # the looping pages. Its effect is in experiments/retry_effect.csv, not on this chart.
        series = [("qwen", blue, "Qwen2.5-VL-3B, fine-tuned"), ("churro", orange, "CHURRO-3B, fine-tuned")]
        top = 0.0
        for key, color, label in series:
            pts = data.get((curve, key), {})
            if not pts:
                continue
            base = pts.get(0)
            sizes = sorted(n for n in pts if n)
            means = [st.mean(pts[n]) for n in sizes]
            top = max([top, *means, *(base or [])])
            if base and key.endswith("guard"):  # same untuned model as its partner series
                base = None
            if base:  # untuned model: a dashed reference line, labelled at its left end
                ax.axhline(base[0], color=color, linewidth=1.5, linestyle=(0, (4, 3)), alpha=0.9)
                v = base[0]
                below = key == "churro"  # keeps it clear of CHURRO-3B's fine-tuned point just above
                ax.annotate(f"{label.split(',')[0]} untuned: {v:.3f}" if v < 0.1 else
                            f"{label.split(',')[0]} untuned: {v:.2f}", (0.01, v),
                            xycoords=("axes fraction", "data"), xytext=(0, -12 if below else 4),
                            textcoords="offset points", fontsize=8.5, color=t["text2"])  # fmt: skip
            if sizes:
                ax.plot(sizes, means, color=color, linewidth=2, marker="o", markersize=7,
                        markeredgecolor=t["surface"], markeredgewidth=2, label=label, zorder=3)  # fmt: skip
                for n in sizes:  # individual seeds, where there are several
                    if len(pts[n]) > 1:
                        ax.scatter([n] * len(pts[n]), pts[n], s=22, facecolors="none", edgecolors=color,
                                   linewidths=1.2, zorder=2)  # fmt: skip
            elif base:
                ax.plot([], [], color=color, linewidth=1.5, linestyle=(0, (4, 3)), label=label)
        ax.set_ylim(0, top * 1.12)
        allx = sorted({n for (c, _), pts in data.items() if c == curve for n in pts if n})
        ax.set_xticks(allx)
        ax.set_xticklabels([f"{n:,}" for n in allx], rotation=0)
        ax.minorticks_off()
        ax.set_xlim(allx[0] / 1.5, allx[-1] * 1.5)
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles), frameon=False,
               fontsize=9.5, labelcolor=t["text"], bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    axes[0].set_ylabel("median CER per page/line (lower is better)")
    fig.text(0.01, 0.005, "Dashed line: the same model without fine-tuning. Hollow circles: runs with other "
             "random subsets (seeds). One A100; 3 epochs; LoRA r=16.", fontsize=8.5, color=t["text2"])  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    OUT.mkdir(exist_ok=True)
    path = OUT / ("learning_curves.png" if theme == "light" else "learning_curves_dark.png")
    fig.savefig(path, dpi=150, facecolor=t["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    d = load()
    for theme in THEMES:
        print("wrote", draw(theme, d))
