# Pendulum-v1 learning-rate and target-rate grid

This exploratory branch tests 12 DDPG hyperparameter configurations. It crosses actor learning rates of 0.0001 and 0.0003, critic learning rates of 0.001 and 0.0003, and target update rates of 0.001, 0.005, and 0.01. Five configurations reuse saved runs and seven were trained for this grid.

The [experiment guide](ddpg_pendulum_experiments/learning-rate-tau-grid/README.md) describes the scoring protocol, the leading configurations, and how to rerun the grid. The [ranking CSV](ddpg_pendulum_experiments/learning-rate-tau-grid/ranking.csv) includes the late-training score, episode-300 score, and source directory for every configuration.

## Browse the branch

| Location | Contents |
| --- | --- |
| [DDPG notebook](DDPG_Pendulum_Reproduction.ipynb) | Shared model, replay buffer, training, and evaluation implementation. |
| [Grid runner](ddpg_pendulum_experiments/run_learning_rate_tau_grid.py) | Runs seven combinations and combines them with five compatible saved runs. |
| [Grid results](ddpg_pendulum_experiments/learning-rate-tau-grid/) | Rankings, runtime, configurations, seed logs, checkpoints, and saved rollouts for the new runs. |
| [Earlier tuning results](ddpg_pendulum_experiments/) | Saved runs reused to complete the grid. |

Install the packages in [requirements.txt](requirements.txt) in a Python 3.11 environment to rerun the grid on CPU. The two strongest late-training configurations were carried forward to the [extended search](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-extended-sweep). The [main branch](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/main) contains the final report and its C1–C10 experiment.
