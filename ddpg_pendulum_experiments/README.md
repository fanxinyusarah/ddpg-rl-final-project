# Pendulum-v1 parameter sweep

Each configuration has its own directory, named for the parameter value varied. The notebook's **Parameter Tuning** table lists the complete configurations and both summaries.

The five additional runs use the previously tested actor learning rate \(3 \times 10^{-4}\) and target update rate \(\tau=0.005\). Each changes one setting relative to that reference: the critic learning rate, critic weight decay, or OU noise scale. Each configuration uses training seeds 0, 1, and 2 for 300 episodes of 200 environment steps. Every 10 episodes, we evaluate without exploration noise on the same five initial-state seeds (10000–10004).

- **Train** in the table is the raw return from the last training episode, summarized across the three seeds.
- **Eval** is the mean of five no-noise rollouts per trained model, summarized across the three models. The table uses sample standard deviation.
- Each directory contains the settings, three seed logs and checkpoints, the learning curves, and two example rollouts from the seed-0 model.

Run the five added configurations again from the repository root with Python 3.11. Install PyTorch 2.7.1, NumPy 2.1.3, Gymnasium 1.2.2 with classic-control extras, Matplotlib, and IPython. The versions used for these results are recorded in [remaining_sweep_runtime.json](remaining_sweep_runtime.json).

~~~sh
python ddpg_pendulum_experiments/run_remaining_sweep.py \
  DDPG_Pendulum_Reproduction.ipynb --output ddpg_pendulum_experiments_rerun
~~~

## Learning-rate and target-rate grid

The [12-configuration grid](learning-rate-tau-grid/) varies the actor
learning rate, critic learning rate, and target update rate together.
It ranks configurations by average evaluation return over the last five
checkpoints of the 300-episode screening run.
