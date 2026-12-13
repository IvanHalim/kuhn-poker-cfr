"""Plot saved exact evaluations, without retraining or interpolating seed statistics."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    data = json.loads(args.report.read_text(encoding="utf-8"))
    styles = (("full_tree_cfr", "Full-tree CFR", "#17665d", "o"),
              ("cfr_plus", "CFR+", "#764898", "s"),
              ("chance_sampling", "Chance sampling", "#b4531b", "^"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharex=True, sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("exploitability_chips", "current_exploitability_chips"),
                                 ("Average policy", "Current policy")):
        for algorithm, label, color, marker in styles:
            rows = [r for r in data["summary"] if r["algorithm"] == algorithm]
            x = [r["state_visits"] for r in rows]
            stats = [r[metric] for r in rows]
            ax.plot(x, [s["mean"] for s in stats], label=label, color=color, marker=marker)
            if algorithm == "chance_sampling":
                ax.fill_between(x, [s["min"] for s in stats], [s["max"] for s in stats],
                                color=color, alpha=0.18)
        ax.set(xscale="log", yscale="log", xlabel="Visited states", title=title)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Exact exploitability (net chips per hand)")
    axes[0].legend(frameon=False)
    seeds = len(data["config"]["sample_seeds"])
    fig.suptitle(f"Kuhn learning curves at equal work\nChance sampling shows the mean and range over {seeds} seeds")
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
