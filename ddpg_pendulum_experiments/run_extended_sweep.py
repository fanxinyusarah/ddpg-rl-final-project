"""Screen a 36-point Pendulum grid, then rerun finalists on independent seeds."""

import argparse
import csv
import json
import math
import os
import platform
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from run_remaining_sweep import load_notebook


ANCHORS = {
    "A": {"actor_lr": 1e-4, "critic_lr": 3e-4, "tau": .005},
    "B": {"actor_lr": 3e-4, "critic_lr": 3e-4, "tau": .01},
}
WARMUP = 128
EVAL_SEEDS = tuple(range(10000, 10005))
TEST_SEEDS = tuple(range(21000, 21020))


def configurations():
    """Return the complete factorial design around both anchors."""
    return {
        f"{anchor}__l2={l2:g}__sigma={noise:g}__batch={batch}":
        settings | {"critic_l2": l2, "ou_sigma": noise, "batch_size": batch}
        for (anchor, settings), l2, noise, batch in product(
            ANCHORS.items(), (0, .001, .01), (.1, .2, .4), (64, 128)
        )
    }


@lru_cache(maxsize=1)
def notebook_scope(notebook):
    """Keep one notebook namespace per worker; each seed resets its RNGs."""
    _, scope = load_notebook(notebook)
    return scope


def train(notebook, stage, name, overrides, episodes, seeds, seed, scratch, confirm):
    """Train one run using the notebook and save its record under the stage."""
    scope = notebook_scope(notebook)
    folder = stage / name
    file = folder / f"metrics_seed_{seed}.json"
    if file.exists():
        return name, seed
    run_scratch = scratch / stage.name / name / f"seed_{seed}"
    run_scratch.mkdir(parents=True, exist_ok=True)
    scope.update(OUT=run_scratch, EVAL_SEEDS=EVAL_SEEDS)
    config = scope["Config"](
        **overrides, episodes=episodes, train_seeds=seeds, warmup_steps=WARMUP,
    )
    print(f"START {stage.name} {name} seed={seed}", flush=True)
    agent, result = scope["train_one_seed"](seed, config)
    if confirm:
        result["test_seeds"] = TEST_SEEDS
        result["test_returns"] = scope["evaluate"](agent, config, TEST_SEEDS).tolist()
        shutil.copy2(run_scratch / f"final_seed_{seed}.pt", folder)
    partial = file.with_suffix(".json.part")
    partial.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    partial.replace(file)
    return name, seed


def score(stage, name, settings, episodes, seeds, confirm):
    """Average the last five evaluation checkpoints, or final held-out tests."""
    per_seed = []
    late = []
    for seed in seeds:
        metrics = json.loads((stage / name / f"metrics_seed_{seed}.json").read_text())
        evaluations = metrics["evaluations"]
        assert metrics["seed"] == seed and len(metrics["train_returns"]) == episodes
        assert [row["episode"] for row in evaluations] == list(range(0, episodes + 1, 10))
        assert all(len(row["returns"]) == len(EVAL_SEEDS) for row in evaluations)
        late.append(mean(mean(row["returns"]) for row in evaluations[-5:]))
        if confirm:
            assert tuple(metrics["test_seeds"]) == TEST_SEEDS
            assert len(metrics["test_returns"]) == len(TEST_SEEDS)
            per_seed.append(mean(metrics["test_returns"]))
        else:
            per_seed.append(late[-1])
    if not all(map(math.isfinite, [*per_seed, *late])):
        raise ValueError(f"Nonfinite return in {stage.name}/{name}")
    return {
        "config": name, **settings, "episodes": episodes, "n_training_seeds": len(seeds),
        "score_mean": mean(per_seed), "score_sd": stdev(per_seed),
        "late_mean": mean(late), "late_sd": stdev(late),
        **{f"score_seed_{seed}": value for seed, value in zip(seeds, per_seed)},
    }


def run_stage(pool, notebook, root, stage_name, configs, episodes, seeds, scratch, confirm=False):
    """Train every common seed, then write a ranked CSV and retain raw metrics."""
    stage = root / stage_name
    stage.mkdir(parents=True, exist_ok=True)
    scope = notebook_scope(notebook)
    for name, overrides in configs.items():
        folder = stage / name
        folder.mkdir(exist_ok=True)
        cfg = scope["Config"](
            **overrides, episodes=episodes, train_seeds=seeds, warmup_steps=WARMUP,
        )
        config_path = folder / "config.json"
        expected = json.dumps(scope["asdict"](cfg), indent=2) + "\n"
        if config_path.exists() and config_path.read_text() != expected:
            raise ValueError(f"Saved configuration does not match {folder}")
        config_path.write_text(expected)
    print(f"STAGE {stage_name}: {len(configs)} configs x {len(seeds)} seeds x {episodes} episodes", flush=True)
    pending = [
        pool.submit(train, notebook, stage, name, overrides, episodes, seeds, seed, scratch, confirm)
        for seed in seeds for name, overrides in configs.items()
    ]
    for index, future in enumerate(as_completed(pending), 1):
        name, seed = future.result()
        print(f"DONE {stage_name} {index}/{len(pending)} {name} seed={seed}", flush=True)
    rows = [
        score(stage, name, settings, episodes, seeds, confirm)
        for name, settings in configs.items()
    ]
    rows.sort(key=lambda row: (-row["score_mean"], row["score_sd"]))
    with (stage / "ranking.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["rank", *rows[0]], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"rank": rank, **row} for rank, row in enumerate(rows, 1))
    for rank, row in enumerate(rows[:6], 1):
        print(f"RANK {stage_name} {rank}: {row['config']} {row['score_mean']:.2f} ± {row['score_sd']:.2f}", flush=True)
    return rows


def main():
    """Run the screening, shortlist, and independent confirmation stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    os.environ["MPLBACKEND"] = "Agg"
    notebook, root, scratch = (arg.resolve() for arg in (args.notebook, args.output, args.scratch))
    root.mkdir(parents=True, exist_ok=True)
    scope = notebook_scope(notebook)
    versions = {"python": platform.python_version(), "torch": scope["torch"].__version__,
                "gymnasium": scope["gym"].__version__, "numpy": scope["np"].__version__, "device":"cpu"}
    (root / "runtime.json").write_text(json.dumps(versions, indent=2) + "\n")
    all_configs = configurations()
    baseline_names = [f"{anchor}__l2=0.01__sigma=0.2__batch=64" for anchor in ANCHORS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        screening = run_stage(pool, notebook, root, "01-screen", all_configs, 150, (0, 1), scratch)
        short_names = dict.fromkeys([row["config"] for row in screening[:4]] + baseline_names)
        shortlist = {name: all_configs[name] for name in short_names}
        intermediate = run_stage(pool, notebook, root, "02-shortlist", shortlist, 300, (2, 3, 4), scratch)
        finalists = {row["config"]: all_configs[row["config"]] for row in intermediate[:2]}
        run_stage(pool, notebook, root, "03-confirm", finalists, 1000, (5, 6, 7, 8, 9), scratch, True)


if __name__ == "__main__":
    main()
