"""Reproduce the Pendulum configurations using the project notebook."""

import argparse
import ast
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


BASE = {"actor_lr": 3e-4, "critic_lr": 1e-3, "tau": 0.005, "critic_l2": 0.01, "ou_sigma": 0.2}
SETTINGS = (
    ("critic_lr=3e-4", {"critic_lr": 3e-4}),
    ("critic_l2=0", {"critic_l2": 0.0}),
    ("critic_l2=0.001", {"critic_l2": 0.001}),
    ("ou_sigma=0.1", {"ou_sigma": 0.1}),
    ("ou_sigma=0.4", {"ou_sigma": 0.4}),
)
SEEDS = (0, 1, 2)
REPORT_CASES = dict(zip(
    ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"),
    (
        ("baseline", {"actor_lr": 1e-4, "tau": 0.001}),
        ("tau=0.005", {"actor_lr": 1e-4}),
        ("tau=0.01", {"actor_lr": 1e-4, "tau": 0.01}),
        ("actor_lr=3e-4", {}),
        ("actor_lr=3e-5", {"actor_lr": 3e-5}),
        *SETTINGS,
    ),
))


def load_notebook(notebook):
    """Load the notebook's training definitions without running its experiment."""
    definitions = {
        "Config", "Actor", "Critic", "ReplayBuffer", "OUNoise", "DDPG",
        "seed_everything", "init_linear", "evaluate", "train_one_seed",
    }
    scope = {"__name__": __name__}
    sources = [
        "".join(cell["source"])
        for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        if cell["cell_type"] == "code"
    ]
    for source in sources:
        nodes = [
            node for node in ast.parse(source).body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            or (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in definitions)
        ]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(notebook), "exec"), scope)
    scope["torch"].set_num_threads(1)
    scope["DEVICE"] = scope["torch"].device("cpu")
    return sources, scope


def train(notebook, out, overrides, seed):
    """Train one seed and save metrics and weights in the notebook's format."""
    _, scope = load_notebook(notebook)
    cfg = scope["Config"](**(BASE | overrides), episodes=300, train_seeds=SEEDS)
    scope["OUT"] = out
    scope["EVAL_SEEDS"] = tuple(range(cfg.eval_seed_start, cfg.eval_seed_start + cfg.eval_episodes))
    print(f"Starting {out.name}, seed {seed}", flush=True)
    scope["train_one_seed"](seed, cfg)
    print(f"Finished {out.name}, seed {seed}", flush=True)


def summarize(notebook, out, overrides):
    """Generate the plots, summaries, and two rollouts using the notebook's code."""
    sources, scope = load_notebook(notebook)
    cfg = scope["Config"](**(BASE | overrides), episodes=300, train_seeds=SEEDS)
    scope["OUT"] = out
    scope["cfg"] = cfg
    scope["display"] = lambda _value: None
    scope["results"] = {
        seed: json.loads((out / f"metrics_seed_{seed}.json").read_text())
        for seed in SEEDS
    }
    (out / "config.json").write_text(json.dumps(scope["asdict"](cfg), indent=2))
    plot = next(source for source in sources if "Final raw training return" in source)
    exec(compile(plot, str(notebook), "exec"), scope)
    scope["plt"].close("all")

    env = scope["gym"].make(cfg.env_id)
    try:
        model = scope["DDPG"](3, env.action_space.low, env.action_space.high, cfg)
        weight = scope["torch"].load(out / "final_seed_0.pt", map_location="cpu", weights_only=True)
        model.actor.load_state_dict(weight["actor"])
    finally:
        env.close()
    scope["agents"] = {0: model}
    animation = next(source for source in sources if "DEMO_ENV_SEEDS =" in source)
    exec(compile(animation, str(notebook), "exec"), scope)


def main():
    """Run the selected configurations and record the environment versions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path, default=Path("ddpg_pendulum_experiments"))
    parser.add_argument("--jobs", type=int, default=3, help="Number of CPU workers")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", choices=REPORT_CASES,
                           help="Run a report configuration. Repeat to select several.")
    selection.add_argument("--all-report-configs", action="store_true",
                           help="Run all ten report configurations.")
    args = parser.parse_args()
    notebook, out = args.notebook.resolve(), args.output.resolve()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    settings = SETTINGS
    if args.all_report_configs:
        settings = tuple(REPORT_CASES.values())
    elif args.case:
        settings = tuple(REPORT_CASES[case] for case in dict.fromkeys(args.case))
    if any((out / name).exists() for name, _ in settings):
        parser.error("choose an output directory without the selected configuration folders")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    out.mkdir(parents=True, exist_ok=True)
    remaining = {name: len(SEEDS) for name, _ in settings}
    for name, _ in settings:
        (out / name).mkdir()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {
            pool.submit(train, notebook, out / name, changes, seed): (name, changes)
            for seed in SEEDS for name, changes in settings
        }
        for job in as_completed(jobs):
            job.result()
            name, changes = jobs[job]
            remaining[name] -= 1
            if not remaining[name]:
                summarize(notebook, out / name, changes)
    _, scope = load_notebook(notebook)
    versions = {
        "python": platform.python_version(),
        "torch": scope["torch"].__version__,
        "gymnasium": scope["gym"].__version__,
        "numpy": scope["np"].__version__,
        "device": "cpu",
    }
    (out / "remaining_sweep_runtime.json").write_text(json.dumps(versions, indent=2) + "\n")


if __name__ == "__main__":
    main()
