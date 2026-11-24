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
