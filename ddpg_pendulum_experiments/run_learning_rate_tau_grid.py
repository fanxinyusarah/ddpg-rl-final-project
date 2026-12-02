"""Complete a 2 × 2 × 3 Pendulum grid and rank configurations by late return."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from run_remaining_sweep import BASE, SEEDS, run_sweep


ACTOR_RATES = ("1e-4", "3e-4")
CRITIC_RATES = ("1e-3", "3e-4")
TARGET_RATES = ("0.001", "0.005", "0.01")
EXISTING = {
    ("1e-4", "1e-3", "0.001"): "baseline",
    ("1e-4", "1e-3", "0.005"): "tau=0.005",
    ("1e-4", "1e-3", "0.01"): "tau=0.01",
    ("3e-4", "1e-3", "0.005"): "actor_lr=3e-4",
    ("3e-4", "3e-4", "0.005"): "critic_lr=3e-4",
}
RANK_EPISODES = (260, 270, 280, 290, 300)


def grid_points():
    """Yield each parameter point with its directory and overrides."""
    for actor, critic, tau in product(ACTOR_RATES, CRITIC_RATES, TARGET_RATES):
        values = (actor, critic, tau)
        changes = {"actor_lr": float(actor), "critic_lr": float(critic), "tau": float(tau)}
        name = f"actor_lr={actor}__critic_lr={critic}__tau={tau}"
        yield values, name, changes


def score_point(folder, changes):
    """Check the common protocol and summarize the saved noise-free evaluations."""
    cfg = json.loads((folder / "config.json").read_text())
    expected = BASE | changes | {
        "env_id": "Pendulum-v1", "episodes": 300, "max_steps": 200,
        "train_seeds": list(SEEDS), "eval_every": 10, "eval_episodes": 5,
        "eval_seed_start": 10000, "gamma": 0.99, "batch_size": 64,
        "hidden": [400, 300], "buffer_size": 1000000, "ou_theta": 0.15,
    }
    for name, value in expected.items():
        if cfg[name] != value:
            raise ValueError(f"{folder}: {name} was {cfg[name]!r}, expected {value!r}")
    late_by_seed, final_by_seed = [], []
    for seed in SEEDS:
        data = json.loads((folder / f"metrics_seed_{seed}.json").read_text())
        checkpoints = {
            e["episode"]: mean(e["returns"])
            for e in data["evaluations"]
            if len(e["returns"]) == cfg["eval_episodes"]
        }
        if data["seed"] != seed or len(data["train_returns"]) != 300:
            raise ValueError(f"{folder}: invalid training record for seed {seed}")
        if tuple(checkpoints) != tuple(range(0, 301, 10)):
            raise ValueError(f"{folder}: incomplete evaluations for seed {seed}")
        late_by_seed.append(mean(checkpoints[episode] for episode in RANK_EPISODES))
        final_by_seed.append(checkpoints[300])
    return {
        "late_mean": mean(late_by_seed), "late_sd": stdev(late_by_seed),
        "late_mean_seed_0": late_by_seed[0], "late_mean_seed_1": late_by_seed[1],
        "late_mean_seed_2": late_by_seed[2],
        "episode_300_mean": mean(final_by_seed), "episode_300_sd": stdev(final_by_seed),
    }


def main():
    """Run the missing combinations, verify the results, and write a ranked table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    notebook = args.notebook.resolve()
    experiments = notebook.parent / "ddpg_pendulum_experiments"
    out = args.output.resolve() if args.output else experiments / "learning-rate-tau-grid"
    rows = []
    for values, _, changes in grid_points():
        if values in EXISTING:
            folder = experiments / EXISTING[values]
            rows.append(changes | {"source": str(folder.relative_to(experiments)), "run": "existing"}
                        | score_point(folder, changes))
    settings = [
        (name, changes) for values, name, changes in grid_points() if values not in EXISTING
    ]
    run_sweep(notebook, out, settings, args.jobs, "runtime.json")
    for name, changes in settings:
        folder = out / name
        rows.append(changes | {"source": str(folder), "run": "new"} | score_point(folder, changes))
    rows.sort(key=lambda row: (-row["late_mean"], row["late_sd"]))
    # Keep the artifact portable when it is written into the experiment directory.
    for index, row in enumerate(rows, 1):
        row["rank"] = index
        if row["run"] == "new":
            row["source"] = f"{out.name}/{Path(row['source']).name}"
        print(f"{index:2}  {row['actor_lr']:.0e}  {row['critic_lr']:.0e}  {row['tau']:g}  "
              f"{row['late_mean']:.2f} ± {row['late_sd']:.2f}  [{row['run']}]")
    fields = ["rank", *[key for key in rows[0] if key != "rank"]]
    with (out / "ranking.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
