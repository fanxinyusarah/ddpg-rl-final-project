"""Compare two OU noise scales with the DDPG implementation in the project notebook."""

import argparse
import ast
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


SCALES = (0.2, 0.02)
SEEDS = tuple(range(5))
TEST_SEEDS = tuple(range(20_000, 20_020))
TRAINING_CONFIG = {
    "env_id": "Pendulum-v1",
    "episodes": 300,
    "max_steps": 200,
    "train_seeds": SEEDS,
    "hidden": (400, 300),
    "gamma": 0.99,
    "tau": 0.001,
    "actor_lr": 1e-4,
    "critic_lr": 1e-3,
    "critic_l2": 0.01,
    "batch_size": 64,
    "buffer_size": 1_000_000,
    "ou_theta": 0.15,
    "eval_every": 10,
    "eval_episodes": 5,
    "eval_seed_start": 10_000,
}


def load_notebook(path, out):
    """Load the notebook's definitions without running its original experiment."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    scope = {"__name__": "__experiment__"}
    wanted = {"Config", "DDPG", "Actor", "Critic", "ReplayBuffer", "OUNoise",
              "seed_everything", "init_linear", "evaluate", "train_one_seed"}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        body = ast.parse("".join(cell["source"])).body
        if any(isinstance(n, ast.Import) and any(a.name == "torch" for a in n.names) for n in body):
            selected = [n for n in body if isinstance(n, (ast.Import, ast.ImportFrom))]
        else:
            selected = [n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                        and n.name in wanted]
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    cfg = scope["Config"](**TRAINING_CONFIG)
    out.mkdir(parents=True, exist_ok=True)
    scope.update(
        DEVICE=scope["torch"].device("cpu"),
        OUT=out,
        EVAL_SEEDS=tuple(range(cfg.eval_seed_start, cfg.eval_seed_start + cfg.eval_episodes)),
        TEST_SEEDS=TEST_SEEDS,
    )
    scope["torch"].set_num_threads(1)
    return scope


def run_one(notebook, results, sigma, seed):
    """Train one seed at one noise scale and test on independent initial states."""
    scope = load_notebook(notebook, results / f"sigma_{sigma:g}")
    cfg = scope["Config"](**TRAINING_CONFIG, ou_sigma=sigma)
    agent, training = scope["train_one_seed"](seed, cfg)
    scores = scope["evaluate"](agent, cfg, scope["TEST_SEEDS"])
    row = {
        "sigma": sigma,
        "seed": seed,
        "test_returns": scores.tolist(),
        "test_mean": float(scores.mean()),
        "test_episode_sd": float(scores.std(ddof=1)),
        "eval_curve": training["evaluations"],
        "seconds": training["seconds"],
        "config": scope["asdict"](cfg) | {"test_seed_start": TEST_SEEDS[0], "test_episodes": len(TEST_SEEDS)},
        "versions": {
            "python": sys.version.split()[0],
            "torch": scope["torch"].__version__,
            "gymnasium": scope["gym"].__version__,
            "numpy": scope["np"].__version__,
        },
    }
    (scope["OUT"] / f"comparison_seed_{seed}.json").write_text(json.dumps(row, indent=2))
    print(f"Finished sigma={sigma:g} seed={seed}: test return {row['test_mean']:.1f}", flush=True)
    return row


def summarize(notebook, results, rows):
    """Save the matched-seed results and a figure of noise-free evaluation returns."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    scope = load_notebook(notebook, results)
    cfg = scope["Config"](**TRAINING_CONFIG)
    random_scores = scope["evaluate"](None, cfg, scope["TEST_SEEDS"], random_policy=True)
    random_eval = scope["evaluate"](None, cfg, scope["EVAL_SEEDS"], random_policy=True)
    report = {"random_test_mean": float(random_scores.mean()), "groups": [], "runs": rows}
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    for sigma in SCALES:
        subset = [row for row in rows if row["sigma"] == sigma]
        x = np.array([e["episode"] for e in subset[0]["eval_curve"]])
        y = np.array([[np.mean(e["returns"]) for e in row["eval_curve"]] for row in subset])
        mean, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
        line, = ax.plot(x, mean, label=rf"DDPG ($\sigma={sigma:g}$)")
        ax.fill_between(x, mean - sd, mean + sd, color=line.get_color(), alpha=0.18)
        scores = np.array([row["test_mean"] for row in subset])
        report["groups"].append({
            "sigma": sigma, "test_mean": float(scores.mean()), "test_seed_sd": float(scores.std(ddof=1)),
            "individual_test_means": scores.tolist(),
            "first_eval_at_or_above_minus_300": [
                int(x[reached[0]]) if len(reached := np.flatnonzero(curve >= -300)) else None
                for curve in y
            ],
        })
    ax.axhline(random_eval.mean(), ls="--", color="0.40", label="Random policy")
    ax.set(xlabel="Training episode", ylabel="Evaluation return per episode")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results / "pendulum_noise_learning_curves.pdf", bbox_inches="tight")
    fig.savefig(results / "pendulum_noise_learning_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (results / "noise_comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))


def main():
    """Parse file locations and train all matched configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path, help="Path to DDPG_Pendulum_Reproduction.ipynb")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=2, help="Number of CPU training processes")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [
            pool.submit(run_one, args.notebook.resolve(), args.results.resolve(), sigma, seed)
            for seed in SEEDS for sigma in SCALES
        ]
        rows = [task.result() for task in tasks]
    summarize(args.notebook, args.results, rows)


if __name__ == "__main__":
    main()
