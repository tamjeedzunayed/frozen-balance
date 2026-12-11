# frozen-balance

4900I project, stub D. Robots carry a package on a beam in VMAS Balance, and
every so often one of them freezes for k steps (its action gets replaced by zero
force). All robots share one MAPPO policy. MAPPO is written in PyTorch on top of
VMAS, no BenchMARL.

I started with 4 robots and 200-step episodes (those runs are in
`runs/4robots_200steps/`), but most episodes just ran out of time, and with 4
robots and longer episodes the freezes barely hurt. So the default is now 3
robots (the VMAS default) and 400 steps.

## Setup

    python -m venv ~/.venvs/4900i
    source ~/.venvs/4900i/Scripts/activate
    pip install torch
    pip install -r requirements.txt
    pytest

## Running

Phases go in this order: 1 baselines, 2 critic and critic + masking, 3 full
method and the true flag version, 4 ablations.

    python scripts/run_experiments.py --phase 1 --quick --seeds 0   # quick check that everything runs
    python scripts/run_experiments.py --phase 1 --seeds 0 1 2
    python scripts/run_experiments.py --phase 2 --seeds 0 1 2
    python scripts/run_experiments.py --phase 3 --seeds 0 1 2
    python scripts/run_experiments.py --phase 4 --seeds 0 1 2

`--jobs N` runs N (preset, seed) jobs at the same time, logs go in
`runs/logs/`. On my laptop 8 jobs on CPU get about 35k frames/s vs 8k for one
job. The GPU was slower unless I used a lot more envs, so I stayed on CPU.
Options the runner doesn't know (like `--n-agents 3 --max-steps 400`) get passed
on to training.

Or one at a time:

    python -m freezemarl.train --preset baseline --seed 0
    python -m freezemarl.evaluate runs/baseline_s0 --p 0 0.01 0.02 0.05 0.1 0.2 --k 5 10 20
    python -m freezemarl.plot --runs runs --out results
    python scripts/render.py runs/baseline_s0 --p 0.05 --k 20

Settings and presets are in `freezemarl/config.py`. Any setting can be changed
from the command line, e.g. `--package-mass 10`.

Each run is saved in `runs/<preset>_s<seed>/` (config.json, train_log.csv,
model.pt, eval.csv).

## Final runs

The default is 6M frames, but everything was still improving there, so the
final results use 12M:

    F="--total-frames 12000000 --out-dir runs_12M --results-dir results_12M --threads 1"
    python scripts/run_experiments.py --phase 1 2 --presets baseline baseline_freeze critic --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 10 $F
    python scripts/run_experiments.py --phase 3 --seeds 0 1 2 3 4 --jobs 10 $F
    python scripts/run_experiments.py --phase 8 --presets nogru_no_teammates --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --jobs 15 $F
    python scripts/run_experiments.py --phase 13 --presets noteam_bonus50 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --jobs 15 $F
    python scripts/run_experiments.py --phase 19 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 20 $F

    python scripts/summarize.py runs_12M
    python scripts/compare_seeds.py runs_12M baseline_freeze noteam_bonus50

Keep `--threads 1`, the same seed gives a different run with a different number
of threads. `experiments/` has the summary tables and plots for each batch I
kept. Models aren't in git.

Mean success at 12M, 200 episodes per (p, k) cell. p > 0 is the mean over all
the cells with freezes.

| preset | | seeds | p = 0 | p > 0 |
|---|---|---|---|---|
| baseline | MAPPO, no freezes in training | 10 | 0.451 | 0.276 |
| baseline_freeze | MAPPO trained with freezes | 10 | 0.338 | 0.238 |
| critic | + freeze-aware critic | 10 | 0.356 | 0.261 |
| full | all 3 changes | 5 | 0.336 | 0.245 |
| full_flag | full + true teammate flag | 5 | 0.378 | 0.294 |
| nogru_no_teammates | full without gru and teammate list ("best") | 15 | 0.462 | 0.366 |
| noteam_bonus50 | best + 50 for reaching the goal | 15 | 0.523 | 0.424 |
| baseline_freeze_prevact_bonus50 | baseline_freeze + prev action + bonus | 10 | 0.595 | 0.409 |

## Where things are

- freezes, observations, reward: `freezemarl/freeze_env.py`
- actor (deepsets, gru, freeze head) and critic: `freezemarl/networks.py`
- gae and the masked ppo loss: `freezemarl/ppo.py`
- training loop: `freezemarl/train.py`
- evaluation over p and k: `freezemarl/evaluate.py`
- settings and presets: `freezemarl/config.py` (change 1 is `critic_freeze_info`,
  change 2 `mask_frozen_loss`, change 3 `teammate_obs`, `prev_action_obs`,
  `recurrent`, `aux_freeze_head`)
- significance tests: `scripts/compare_seeds.py`
