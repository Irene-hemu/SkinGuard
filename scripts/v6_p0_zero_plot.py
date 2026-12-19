"""L removal, same cohort and folds for both models. No model selection."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    folder = Path("reports/v6_p0_9b")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for name, track, dx, color in [
        ("4B", "v6_p0_4b", -0.12, "#04796e"),
        ("9B", "v6_p0_9b", 0.12, "#a03e1f"),
    ]:
        d = pd.read_csv(Path("reports") / track / "zero_llm.csv")
        a = d[(d.subset == "all") & d.extra].sort_values("V")
        assert len(a) == 4
        for ax, key, title in zip(
            axes,
            ["fn", "fp", "brier"],
            ["Missed positives", "False positives", "Brier score"],
        ):
            y = a[key]
            ax.errorbar(
                [i + dx for i in range(4)],
                y,
                yerr=[y - a[key + "_lo"], a[key + "_hi"] - y],
                color=color,
                fmt="o",
                label=name,
                capsize=3,
                lw=1.4,
            )
            ax.set(
                xticks=range(4), xticklabels=a.V, title=title, xlabel="VLM weight (%)"
            )
            ax.axhline(0, linewidth=0.6, color="gray")
            ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Removing the text score  |  L = 0% minus L = 15%  |  paired 95% intervals",
        fontsize=13,
    )
    fig.savefig(folder / "zero_llm.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
