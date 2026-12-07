# Pendulum-v1 exploration noise experiment

We used the DDPG implementation in the [original notebook](../../DDPG_Pendulum_Reproduction.ipynb) to compare two Ornstein–Uhlenbeck noise scales. The only training setting varied was the noise scale. Each setting used the same five training seeds (0–4), with 300 episodes and 60,000 environment steps per seed. Periodic evaluation used five fixed initial states, with exploration noise disabled. Final evaluation used 20 separate initial states.

| Policy | Final mean return | SD across training seeds |
| --- | ---: | ---: |
| DDPG, sigma = 0.2 | −141.1 | 1.3 |
| DDPG, sigma = 0.02 | −143.2 | 3.6 |
| Uniform random actions | −1212.4 | |

The median first evaluation at or above a return of −300 was episode 50 with the default noise and episode 60 with reduced noise. With lower noise, seed 2 fell from −210.6 at episode 70 to −540.0 at episode 80, then recovered to −134.2 at episode 90. The final returns were similar.

![Mean evaluation return by noise scale, with one standard deviation across seeds](pendulum_noise_learning_curves.png)

## Reproduce the experiment

The reported runs used CPU, Python 3.12.7, Gymnasium 1.4.0, PyTorch 2.15.0, NumPy 2.5.5, and Matplotlib 3.11.2. In an environment with these packages and IPython installed, run the following from the repository root:

```sh
python experiments/pendulum-ou-noise/run_noise_experiment.py \
  DDPG_Pendulum_Reproduction.ipynb --results pendulum-ou-noise-rerun --jobs 2
```

The runner uses the model and training definitions from the existing notebook. It writes new outputs to the requested results directory.

- [Result data](noise_comparison.json) contains all ten evaluation curves and the final return from each test episode.
- [Full run archive](all_runs.zip) contains the training log, training rewards and losses, final evaluations, configuration, and actor and critic checkpoints for each run.
- [Learning curves as a vector PDF](pendulum_noise_learning_curves.pdf) show the results from this standalone noise study.
