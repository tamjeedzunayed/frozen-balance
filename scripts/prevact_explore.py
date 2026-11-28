# does the prev action input carry the exploration noise to the next step?

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezemarl.checkpoint import load_checkpoint  # noqa: E402
from freezemarl.freeze_env import FrozenBalance  # noqa: E402

CLIMBS = (0.3, 0.6)


@torch.no_grad()
def run(path: str, n: int, reps: int, seed: int) -> dict:
    def factory(cfg):
        cfg.device = "cpu"
        return FrozenBalance.from_config(cfg, num_envs=n, seed=seed)

    cfg, env, actor, _ = load_checkpoint(path, factory, "cpu")
    env.set_freeze_distribution(0.0, 0.0, cfg.train_k_choices)
    A, D, u = env.n_agents, env.base_obs_dim, env.u_range
    at_climb = np.full((len(CLIMBS), reps, n), np.nan)  # package x when it has climbed c
    num = torch.zeros(2)
    den = torch.zeros(2)
    succ, fell = [], []
    for r in range(reps):
        env.reseed(seed)
        ob = env.reset()
        torch.manual_seed(10_000 + r)  # same layouts, different action noise
        h = actor.initial_state(n * A, "cpu")
        start = env.scenario.package.state.pos.clone()
        active = torch.ones(n, dtype=torch.bool)
        prev_mean = prev_act = None
        s_ep = torch.zeros(n, dtype=torch.bool)
        f_ep = torch.zeros(n, dtype=torch.bool)
        for t in range(env.max_steps):
            o = ob.obs.reshape(n * A, -1)
            team = ob.team.reshape(n * A, A - 1, -1) if ob.team is not None else None
            starts = ob.starts.repeat_interleave(A)
            h_in = h
            dist, _, h = actor.step(o, team, h_in, starts)
            mean = dist.mean
            if cfg.prev_action_obs and prev_mean is not None:
                o2 = o.clone()
                o2[:, D:D + 2] = prev_mean  # as if last step had no noise
                mean2 = actor.step(o2, team, h_in, starts)[0].mean
                rows = active.repeat_interleave(A)
                eps = (prev_act - prev_mean)[rows]
                num += ((mean - mean2)[rows] * eps).sum(0)
                den += (eps * eps).sum(0)
            pos = env.scenario.package.state.pos
            climbed = pos[:, 1] - start[:, 1]
            for i, c in enumerate(CLIMBS):
                hit = (active & (climbed >= c)).numpy() & np.isnan(at_climb[i, r])
                at_climb[i, r, hit] = pos[hit, 0].numpy()
            a = dist.sample()
            ob, _, done, info = env.step(a.view(n, A, -1))
            prev_mean, prev_act = mean.clamp(-u, u), a.clamp(-u, u)
            s_ep |= active & info["success"]
            f_ep |= active & info["fell"]
            active &= ~done
            if not active.any():
                break
        succ.append(s_ep.float().mean().item())
        fell.append(f_ep.float().mean().item())
    spread = []
    for i in range(len(CLIMBS)):
        x = at_climb[i]
        ok = (~np.isnan(x)).sum(0) >= 2
        spread.append(float(np.nanstd(x[:, ok], axis=0, ddof=1).mean()))
    gain = (num / den.clamp(min=1e-12)).tolist() if cfg.prev_action_obs else [math.nan, math.nan]
    return dict(std=actor.log_std.exp().mean().item(), gain_x=gain[0], gain_y=gain[1],
                spread03=spread[0], spread06=spread[1], success=float(np.mean(succ)), fell=float(np.mean(fell)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--episodes", type=int, default=200, help="layouts")
    parser.add_argument("--reps", type=int, default=6, help="noisy repeats of each layout")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.checkpoints:
        r = run(path, args.episodes, args.reps, args.seed)
        print(f"{path}  std {r['std']:.3f}  carry x {r['gain_x']:.3f} y {r['gain_y']:.3f}  "
              f"spread@0.3 {r['spread03']:.4f} spread@0.6 {r['spread06']:.4f}  "
              f"sampled success {r['success']:.3f} fell {r['fell']:.3f}", flush=True)


if __name__ == "__main__":
    main()
