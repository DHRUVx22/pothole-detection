"""Draw the README figures from results/*.json.

    python -m potholes.figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import RESULTS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160,
})


def shortcut_figure() -> None:
    probe = json.loads((RESULTS / "audit.json").read_text())["linear_probe_auc"]
    protocols = ["random_split", "scene_held_out", "drive_held_out"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for band, colour, name in (("road", BLUE, "Road"), ("dashboard", ORANGE, "Dashboard only"), ("scene", AQUA, "Sky and trees only")):
        y = [probe[p][band]["mean"] for p in protocols]
        ax.plot(range(3), y, color=colour, lw=2, marker="o", ms=8, mec="white", mew=1.5, clip_on=False)
        ax.annotate(f"{name}  {y[-1]:.2f}", (2, y[-1]), xytext=(12, 0), textcoords="offset points", va="center")
    ax.axhline(0.5, color=SOFT, lw=1)
    ax.annotate("coin flip", (0, 0.5), xytext=(0, 5), textcoords="offset points", color=SOFT, fontsize=10)
    ax.set_xticks(range(3), ["Random split\n(as in 2024)", "New scenes", "New drives"])
    ax.set(ylim=(0.48, 1.0), xlim=(-0.1, 2.1), ylabel="ROC AUC of a linear probe")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Pixels that cannot show a pothole still predict the label", loc="left", fontsize=13, fontweight="bold")
    fig.savefig(RESULTS / "shortcut.png")
    plt.close(fig)


def comparison_figure() -> None:
    old = json.loads((RESULTS / "baseline_2024.json").read_text())
    new = json.loads((RESULTS / "metrics.json").read_text())
    held_old, held_new = old["same_recipe_drive_held_out"], new["drive_held_out"][new["final"]["run"]]
    keys = [("ROC AUC", "auc"), ("F1", "f1"), ("Recall", "recall"), ("Precision", "precision"), ("Accuracy", "accuracy")]
    panels = [
        ("New scenes, familiar drives", old["same_recipe_on_scene_split"], new["final"]["test"]),
        ("New drives (mean of 5 folds)", *({k: r[k]["mean"] for _, k in keys} for r in (held_old, held_new))),
    ]
    low = min(r[k] for _, a, b in panels for r in (a, b) for _, k in keys)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True, layout="constrained")
    for ax, (title, a, b) in zip(axes, panels):
        for i, (_, key) in enumerate(reversed(keys)):
            ax.plot([a[key], b[key]], [i, i], color=GRID, lw=3, zorder=1)
            for value, other, colour in ((a[key], b[key], ORANGE), (b[key], a[key], BLUE)):
                ax.scatter(value, i, s=80, color=colour, edgecolor="white", linewidth=1.5, zorder=2)
                side = 1 if value >= other else -1
                ax.annotate(f"{value:.2f}", (value, i), xytext=(9 * side, 0), textcoords="offset points", va="center", ha="left" if side > 0 else "right")
        ax.set_yticks(range(len(keys)), [n for n, _ in reversed(keys)], color=INK)
        ax.set(xlim=(low - 0.08, 1.04), ylim=(-0.6, len(keys) - 0.4))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c, label=n) for c, n in ((ORANGE, "2024 recipe"), (BLUE, "This project"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(RESULTS / "comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    shortcut_figure()
    comparison_figure()
