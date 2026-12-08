# DDPG on Pendulum-v1

Each agent trained for 300 episodes with a 200-step cap. Training seeds were 0 through 4. At episode 0 and every 10 episodes, each agent was evaluated without exploration noise on the same five reset seeds, 10000 through 10004. Curves show the mean and one sample standard deviation across trained agents. Returns were smoothed over the previous ten episodes for the training curve. Final training returns in the table use raw episode-300 returns.

All ten runs in this folder were executed on one CPU environment. The report demonstrations use the original sweep's saved seed-0 checkpoints for [C4](../../ddpg_pendulum_experiments/actor_lr=3e-4/final_seed_0.pt) and [C7](../../ddpg_pendulum_experiments/critic_l2=0/final_seed_0.pt). The original rollout URLs and checkpoint comparisons are recorded in `provenance.json`. The numeric comparison uses the trained agents recorded in the metrics files.

## Episode-300 returns

Values are the mean and sample standard deviation across five training seeds.

| Configuration | Raw training return | Noise-free evaluation return |
| --- | ---: | ---: |
| Well-performing (critic weight decay 0.01) | −146.84 ± 58.51 | −99.88 ± 1.18 |
| Suboptimal (critic weight decay 0) | −229.63 ± 160.62 | −108.81 ± 8.34 |

See the [PDF figure](training_evaluation_5seeds.pdf), [per-seed returns](final_returns.csv), [runtime and checkpoint details](provenance.json), and [rollout verification](rollout_verification.json).
