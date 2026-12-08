# DDPG on Pendulum-v1

CSCI-SHU 375 Reinforcement Learning final project, NYU Shanghai. We implement Deep Deterministic Policy Gradient (DDPG) in PyTorch and evaluate continuous torque control in Gymnasium's Pendulum-v1. The report compares policies trained with and without critic weight decay.

**Start here:** [DDPG implementation](DDPG_Pendulum_Reproduction.ipynb) · [Experiment configurations](ddpg_pendulum_experiments/README.md) · [Results and videos](ddpg_pendulum_results/README.md) · [Report source](report/main.tex)

## Install

Use Python 3.11. The report sweep runs on CPU.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the initial sweep

From the repository root, run C4 and C7 with the three training seeds used in the initial sweep:

```sh
python ddpg_pendulum_experiments/run_remaining_sweep.py \
  DDPG_Pendulum_Reproduction.ipynb --case C4 --case C7 \
  --output runs/report-comparison --jobs 2
```

To reproduce all ten configurations in the report appendix, replace `--case C4 --case C7` with `--all-report-configs` and use a new output directory. To read through the implementation interactively, open the notebook and select the project Python environment. The notebook on `main` is configured for the five-seed suboptimal run.

Each configuration in the initial sweep uses three independent training seeds (0–2) and 300 episodes of up to 200 steps. Every 10 episodes, and before training, the runner evaluates each agent without exploration noise on five fixed reset seeds (10000–10004). It writes the per-seed metrics, model weights, configuration, learning curve, and two demonstration rollouts.

| Initial sweep configuration | Critic weight decay | Final evaluation return | Saved run |
| --- | ---: | ---: | --- |
| C4 | 0.01 | −100.05 ± 0.94 | [Configuration, results, and rollouts](ddpg_pendulum_experiments/actor_lr=3e-4/) |
| C7 | 0 | −110.04 ± 10.76 | [Configuration, results, and rollouts](ddpg_pendulum_experiments/critic_l2=0/) |

Returns are means ± sample standard deviations across training seeds. The report's [budget pilot figure](report/images/1000_episodes.png) shows the separate 1,000-episode run used to choose the 300-episode budget. The main report comparison uses a separate rerun on five training seeds in one CPU environment. See the [results guide](ddpg_pendulum_results/README.md#final-report-comparison) for those scores and the final figure.

## Repository contents

| Location | Contents |
| --- | --- |
| [DDPG_Pendulum_Reproduction.ipynb](DDPG_Pendulum_Reproduction.ipynb) | Actor, critic, target networks, replay, OU exploration, training and noise-free evaluation. |
| [ddpg_pendulum_experiments/](ddpg_pendulum_experiments/) | The ten report configurations and their reproducible runs. |
| [report/](report/) | LaTeX source and figure assets. See [report sync notes](docs/REPORT_SYNC.md) for Overleaf. |
| [ddpg_pendulum_results/](ddpg_pendulum_results/) | Earlier notebook outputs, the four report rollout videos, and a guide to the final comparison. |
| [experiments/](experiments/) | Earlier environment checks and the separate OU noise study. |

### Additional searches

The [exploratory experiments guide](docs/EXPLORATORY_EXPERIMENTS.md) describes the design, results, and evaluation protocol for both searches.

| Branch | Experiment |
| --- | --- |
| [Learning-rate and target-rate grid](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-lr-tau-grid) | 12 configurations across actor learning rate, critic learning rate, and target update rate. |
| [Extended hyperparameter search](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-extended-sweep) | 36 screening configurations across critic weight decay, OU noise scale, and batch size, followed by independent confirmation of two finalists. |
