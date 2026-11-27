# save full eval episodes to .npz
# python scripts/record_episodes.py runs_12M/baseline_freeze_s0 --out traj/baseline_freeze_s0_p0.npz

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezemarl.checkpoint import load_checkpoint  # noqa: E402
from freezemarl.freeze_env import FrozenBalance  # noqa: E402


@torch.no_grad()
def record(run: str, p: float, k: int, n: int, seed: int) -> dict:
    def factory(cfg):
        cfg.device = "cpu"
        return FrozenBalance.from_config(cfg, num_envs=n, seed=seed)

    cfg, env, actor, _ = load_checkpoint(run, factory, "cpu")
    A, sc, T = env.n_agents, env.scenario, env.max_steps
    env.set_freeze_distribution(p, p, (k,))
    env.reseed(seed)
    ob = env.reset()
    h = actor.initial_state(n * A, "cpu")

    keys = ("pkg", "pkg_vel", "line", "line_rot", "line_vel", "line_angvel", "agents", "agents_vel", "act", "frozen")
    buf = {key: [] for key in keys}
    goal = sc.package.goal.state.pos.clone()
    end_step = torch.full((n,), T, dtype=torch.long)
    outcome = torch.zeros(n, dtype=torch.long)  # 0 timed out, 1 success, 2 fell
    active = torch.ones(n, dtype=torch.bool)
    for t in range(T):
        team = ob.team.reshape(n * A, A - 1, -1) if ob.team is not None else None
        dist, _, h = actor.step(ob.obs.reshape(n * A, -1), team, h, ob.starts.repeat_interleave(A))
        a = dist.mean.view(n, A, -1)
        buf["pkg"].append(sc.package.state.pos.clone())
        buf["pkg_vel"].append(sc.package.state.vel.clone())
        buf["line"].append(sc.line.state.pos.clone())
        buf["line_rot"].append(sc.line.state.rot.squeeze(-1).clone())
        buf["line_vel"].append(sc.line.state.vel.clone())
        buf["line_angvel"].append(sc.line.state.ang_vel.squeeze(-1).clone())
        buf["agents"].append(torch.stack([ag.state.pos for ag in env.agents], 1).clone())
        buf["agents_vel"].append(torch.stack([ag.state.vel for ag in env.agents], 1).clone())
        buf["act"].append(a.clamp(-env.u_range, env.u_range).clone())
        buf["frozen"].append(ob.frozen.clone())
        ob, _, done, info = env.step(a)
        ended = done & active
        end_step[ended] = t + 1
        outcome[ended & info["success"]] = 1
        outcome[ended & info["fell"]] = 2
        active &= ~done
        if not active.any():
            break
    out = {key: torch.stack(v).numpy() for key, v in buf.items()}  # [T', N, ...]; steps after an env's end are junk
    out.update(goal=goal.numpy(), end_step=end_step.numpy(), outcome=outcome.numpy(),
               u_range=np.float32(env.u_range), dt=np.float32(env.dt), line_length=np.float32(sc.line_length),
               run=f"{cfg.run_name}_s{cfg.seed}", p=np.float32(p), k=np.int64(k))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--out", required=True)
    parser.add_argument("--p", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = record(args.run, args.p, args.k, args.episodes, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    o = out["outcome"]
    print(f"{out['run']} p={args.p} k={args.k}: success {np.mean(o == 1):.3f} fell {np.mean(o == 2):.3f} -> {args.out}")


if __name__ == "__main__":
    main()
