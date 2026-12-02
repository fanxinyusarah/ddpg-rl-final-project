"""Plot the screening grid and the independent finalist learning curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_ranking(root, name):
    """Read one ranked stage."""
    with (root / name / "ranking.csv").open() as file:
        return list(csv.DictReader(file))


def plot_screen(root):
    """Compare late evaluation returns across all 36 screening configurations."""
    rows = read_ranking(root, "01-screen")
    levels_l2 = (0.0, .001, .01)
    levels_noise = (.1, .2, .4)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.7), layout="constrained", sharex=True, sharey=True)
    low, high = min(float(r["score_mean"]) for r in rows), max(float(r["score_mean"]) for r in rows)
    for ai, anchor in enumerate(("A", "B")):
        for bi, batch in enumerate((64, 128)):
            ax = axes[ai, bi]
            data = {
                (float(r["critic_l2"]), float(r["ou_sigma"])): float(r["score_mean"])
                for r in rows if r["config"].startswith(anchor + "__") and int(r["batch_size"]) == batch
            }
            values = np.array([[data[l2, noise] for noise in levels_noise] for l2 in levels_l2])
            image = ax.imshow(values, vmin=low, vmax=high, cmap="viridis")
            for i, j in np.ndindex(values.shape):
                color = "black" if values[i, j] >= low + .58 * (high - low) else "white"
                ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", color=color)
            ax.set_title(f"Anchor {anchor}, batch size {batch}")
            ax.set_xticks(range(3), ["0.1", "0.2", "0.4"])
            ax.set_yticks(range(3), ["0", "0.001", "0.01"])
    fig.supxlabel("OU noise scale")
    fig.supylabel("Critic L2 coefficient")
    fig.colorbar(image, ax=axes, shrink=.8, label="Mean of last five evaluations")
    for suffix in ("pdf", "png"):
        fig.savefig(root / f"screening_grid.{suffix}", dpi=180)
    plt.close(fig)


def plot_finalists(root):
    """Plot held-out scores and training-time evaluations for the two finalists."""
    rows = read_ranking(root, "03-confirm")
    fig, (curves, tests) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    paired = []
    labels = []
    for idx, row in enumerate(rows):
        folder = root / "03-confirm" / row["config"]
        metrics = [json.loads((folder / f"metrics_seed_{seed}.json").read_text()) for seed in range(5, 10)]
        x = np.array([e["episode"] for e in metrics[0]["evaluations"]])
        y = np.array([[np.mean(e["returns"]) for e in run["evaluations"]] for run in metrics])
        avg, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
        label = f"σ={row['ou_sigma']}, batch {row['batch_size']}"
        labels.append(label)
        (line,) = curves.plot(x, avg, label=label)
        curves.fill_between(x, avg - sd, avg + sd, color=line.get_color(), alpha=.16)
        returns = np.array([np.mean(run["test_returns"]) for run in metrics])
        tests.scatter(np.full(len(returns), idx), returns, color=line.get_color(), zorder=3)
        paired.append(returns)
    for pair in zip(*paired):
        tests.plot([0, 1], pair, color=".6", alpha=.65)
    curves.set(xlabel="Training episode", ylabel="Return", title="Periodic evaluation (mean ± 1 SD)")
    curves.legend(frameon=False)
    tests.set(xticks=[0,1], xticklabels=labels, ylabel="Mean held-out return",
              title="Final test by training seed", xlim=(-.3, 1.3))
    for ax in (curves, tests):
        ax.grid(alpha=.18)
    for suffix in ("pdf", "png"):
        fig.savefig(root / f"finalist_evaluations.{suffix}", dpi=180)
    plt.close(fig)


def main():
    """Create the summary figures from the committed rankings and metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    plot_screen(args.results)
    plot_finalists(args.results)


if __name__ == "__main__":
    main()
