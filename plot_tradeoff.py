"""Recall vs catalogue coverage for the ItemKNN popularity penalty sweep.

    python plot_tradeoff.py results/tradeoff.csv results/metrics.csv
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def main(tradeoff_csv="results/tradeoff.csv", metrics_csv="results/metrics.csv", out="results/tradeoff.png"):
    t = pd.read_csv(tradeoff_csv)
    m = pd.read_csv(metrics_csv)
    fig, axes = plt.subplots(1, t["cutoff"].nunique(), figsize=(12, 3.8), sharey=True)
    if not hasattr(axes, "__len__"):
        axes = [axes]
    for ax, (cutoff, g) in zip(axes, t.groupby("cutoff")):
        ax.plot(g["coverage"], g["recall"], "o-", label="ItemKNN + penalty")
        for _, r in g.iterrows():
            ax.annotate(f"β={r['pop_penalty']:g}", (r["coverage"], r["recall"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)
        for _, r in m[m["cutoff"] == cutoff].iterrows():
            if r["model"] != "itemknn":
                ax.plot(r["coverage"], r["recall"], "s", label=r["model"])
        ax.set_title(f"cutoff {cutoff}")
        ax.set_xlabel("catalogue coverage")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Recall@10")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
