"""Render the Phase 3 PAD allocation budget curve from public aggregates."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from skinguard.data import load_json


def main():
    phase = Path("phase3")
    obj = load_json(phase / "results/h3_local.json")
    points = defaultdict(list)
    for group, rows in obj["h3"].items():
        for row in rows:
            points[group, row["policy"], row["budget"]].append(row["captured_fn"])
    for row in obj["references"]:
        points["reference", row["policy"], row["budget"]].append(row["captured_fn"])
    aggregate = [(group, strategy, b, len(values), mean(values), 15)
                 for (group, strategy, b), values in sorted(points.items())]
    with (phase / "results/h3_budget_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("study", "strategy", "vision_cap", "seeds", "capture_count", "fixed_original_fn"))
        writer.writerows(aggregate)
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    lines = [
        ("historical", "Fixed-first", "Historical fixed, DINO only", "#287076", "--"),
        ("historical", "Random", "Historical random, 20 seeds", "#5b7289", "--"),
        ("global", "Fixed-first", "Matched global fixed", "#b4462f", "-"),
        ("global", "Boundary", "Matched global boundary", "#8a58a1", "-"),
        ("global", "Random", "Matched global random, 20 seeds", "#c37624", "-"),
        ("reference", "C2", "Direct DINO ranking", "#153f3f", "-."),
    ]
    budgets = (0, 31, 62, 125)
    ax.axvline(62, color="#a5adb2", linewidth=1)
    for group, name, label, color, style in lines:
        ax.plot(budgets, [mean(points[group, name, b]) for b in budgets], marker="o",
                label=label, color=color, linestyle=style)
    ax.set(title="PAD retrospective allocation study, K=25",
           xlabel="Logical visual budget", ylabel="Original false negatives captured (out of 15)",
           xticks=budgets, ylim=(0, 10))
    ax.grid(axis="y", color="#e6eaec", linewidth=.75)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    (phase / "figures").mkdir(exist_ok=True)
    fig.savefig(phase / "figures/h3_budget_capture.png", dpi=165)


if __name__ == "__main__":
    main()
