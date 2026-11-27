# how episodes end (success / fall / timeout)
# python scripts/failure_modes.py runs_12M/critic_s0

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezemarl.checkpoint import load_checkpoint  # noqa: E402
from freezemarl.freeze_env import FrozenBalance  # noqa: E402


def analyse(run: str, p: float, k: int, n: int, seed: int) -> dict:
    def factory(cfg):
        cfg.device = "cpu"
        return FrozenBalance.from_config(cfg, num_envs=n, seed=seed)

    cfg, env, actor, _ = load_checkpoint(run, factory, "cpu")
    A, sc = env.n_agents, env.scenario
    env.set_freeze_distribution(p, p, (k,))
    env.reseed(seed)
    ob = env.reset()
    h = actor.initial_state(n * A, "cpu")
    start = env.package_dist().clone()
    to_goal = sc.package.goal.state.pos - sc.package.state.pos
    unit = to_goal / to_goal.norm(dim=-1, keepdim=True)

    active = torch.ones(n, dtype=torch.bool)
    succ_t = torch.zeros(n, dtype=torch.long)
    fell = torch.zeros(n, dtype=torch.bool)
    speed_sum, steps = torch.zeros(n), torch.zeros(n)
    sat_sum, sat_n = 0.0, 0
    final_rel = torch.zeros(n, 2)
    final_y = torch.zeros(n)
    passed = torch.zeros(n, dtype=torch.bool)  # got to goal height at some point
    for t in range(env.max_steps):
        team = ob.team.reshape(n * A, A - 1, -1) if ob.team is not None else None
        with torch.no_grad():
            dist, _, h = actor.step(ob.obs.reshape(n * A, -1), team, h, ob.starts.repeat_interleave(A))
        a = dist.mean.view(n, A, -1)
        free = active.unsqueeze(-1) & ~ob.frozen
        sat_sum += float((a.abs() >= env.u_range).float().mean(-1)[free].sum())
        sat_n += int(free.sum())
        speed_sum += torch.where(active, (sc.package.state.vel * unit).sum(-1), torch.zeros(n))
        steps += active.float()
        rel = sc.package.goal.state.pos - sc.package.state.pos
        final_rel = torch.where(active.unsqueeze(-1), rel, final_rel)  # last position before the episode ended
        final_y = torch.where(active, sc.package.state.pos[:, 1], final_y)
        passed |= active & (rel[:, 1] <= 0)
        ob, _, done, info = env.step(a)
        ended = done & active
        succ_t[ended & info["success"]] = t + 1
        fell |= ended & info["fell"]
        active &= ~done
        if not active.any():
            break

    success = succ_t > 0
    timed_out = ~success & ~fell
    q = torch.quantile(start, torch.tensor([0.25, 0.5, 0.75])).tolist()
    edges = [0.0] + q + [float("inf")]
    by_dist = [float(success[(start >= lo) & (start < hi)].float().mean()) for lo, hi in zip(edges[:-1], edges[1:])]
    out = {
        "run": f"{cfg.run_name}_s{cfg.seed}",
        "p": p,
        "k": k,
        "success": float(success.float().mean()),
        "fell": float(fell.float().mean()),
        "timed_out": float(timed_out.float().mean()),
        "success_step_median": float(succ_t[success].float().median()) if success.any() else float("nan"),
        "success_by_step_200": float(((succ_t > 0) & (succ_t <= 200)).float().mean()),
        "success_dist_q1": by_dist[0],
        "success_dist_q2": by_dist[1],
        "success_dist_q3": by_dist[2],
        "success_dist_q4": by_dist[3],
        "speed_toward_goal": float((speed_sum / steps.clamp(min=1)).mean()),
        "action_saturated": sat_sum / max(sat_n, 1),
        "timeout_dx_median": float(final_rel[timed_out, 0].abs().median()) if timed_out.any() else float("nan"),
        "timeout_dy_median": float(final_rel[timed_out, 1].median()) if timed_out.any() else float("nan"),
        "timeout_dist_median": float(final_rel[timed_out].norm(dim=-1).median()) if timed_out.any() else float("nan"),
        "timeout_above_goal": float((final_rel[timed_out, 1] < -0.1).float().mean()) if timed_out.any() else float("nan"),
        "timeout_passed_goal_height": float(passed[timed_out].float().mean()) if timed_out.any() else float("nan"),
        "timeout_package_y_median": float(final_y[timed_out].median()) if timed_out.any() else float("nan"),
        "start_dist_quartiles": "/".join(f"{x:.2f}" for x in q),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--p", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--csv", default=None, help="also write one row per run to this file")
    args = parser.parse_args()
    torch.set_num_threads(1)

    rows = []
    for run in args.runs:
        r = analyse(run, args.p, args.k, args.episodes, args.seed)
        rows.append(r)
        print(f"{r['run']} p={r['p']} k={r['k']}: success {r['success']:.2f} (median step {r['success_step_median']:.0f},"
              f" {r['success_by_step_200']:.2f} by step 200), fell {r['fell']:.2f}, timed out {r['timed_out']:.2f}")
        print(f"   success by start-distance quartile ({r['start_dist_quartiles']}): {r['success_dist_q1']:.2f}"
              f" {r['success_dist_q2']:.2f} {r['success_dist_q3']:.2f} {r['success_dist_q4']:.2f};"
              f" speed toward goal {r['speed_toward_goal']:.3f}; saturated action parts {r['action_saturated']:.2f}")
        print(f"   timed out, goal - package at the end: |dx| {r['timeout_dx_median']:.2f}, dy {r['timeout_dy_median']:+.2f},"
              f" distance {r['timeout_dist_median']:.2f} (overlap needs < 0.10)")
        print(f"   of those, ended > 0.1 above the goal {r['timeout_above_goal']:.2f}, passed its height at some point"
              f" {r['timeout_passed_goal_height']:.2f}; package height at the end, median {r['timeout_package_y_median']:.2f}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
