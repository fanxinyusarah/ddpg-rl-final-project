# Pendulum-v1 report configurations

The report sweeps ten configurations. Each uses three training seeds (0, 1, and 2), 300 episodes and up to 200 steps per episode. At episode 0 and every 10 training episodes, each agent is evaluated without OU noise from the same five initial-state seeds (10000–10004).

| Report ID | Saved folder | Setting changed relative to its parent |
| --- | --- | --- |
| C1 | [baseline](baseline/) | Reference |
| C2 | [tau=0.005](tau=0.005/) | C1 → target update rate 0.005 |
| C3 | [tau=0.01](tau=0.01/) | C1 → target update rate 0.01 |
| C4 | [actor_lr=3e-4](actor_lr=3e-4/) | C2 → actor learning rate 0.0003 |
| C5 | [actor_lr=3e-5](actor_lr=3e-5/) | C2 → actor learning rate 0.00003 |
| C6 | [critic_lr=3e-4](critic_lr=3e-4/) | C4 → critic learning rate 0.0003 |
| C7 | [critic_l2=0](critic_l2=0/) | C4 → critic weight decay 0 |
| C8 | [critic_l2=0.001](critic_l2=0.001/) | C4 → critic weight decay 0.001 |
| C9 | [ou_sigma=0.1](ou_sigma=0.1/) | C4 → OU noise scale 0.1 |
| C10 | [ou_sigma=0.4](ou_sigma=0.4/) | C4 → OU noise scale 0.4 |

Each folder holds the complete `config.json`, three seed metrics and checkpoints, `learning_curves.png`, `summary.txt`, and two HTML rollout animations for the seed-0 policy. The demonstration starts are environment seeds 30000 and 30001. Download and open the HTML files locally to play them.

- **Train** is the raw return from training episode 300, summarized across the three seeds.
- **Eval** averages five noise-free rollouts within each trained agent, then summarizes across the three agents.
- The table and plots show mean ± sample standard deviation. Training curves use a trailing 10-episode moving average.

## Run the sweep

Install the [project dependencies](../README.md#install), then run from the repository root:

```sh
python ddpg_pendulum_experiments/run_remaining_sweep.py \
  DDPG_Pendulum_Reproduction.ipynb --all-report-configs \
  --output runs/report-sweep --jobs 2
```

Use `--case` instead of `--all-report-configs` to select one or more configurations. Without either option, the historical runner still runs C6–C10. The script rejects an output directory containing any selected configuration folder. The original runtime versions for C6–C10 are in [remaining_sweep_runtime.json](remaining_sweep_runtime.json).
