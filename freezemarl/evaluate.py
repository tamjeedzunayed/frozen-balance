# python -m freezemarl.evaluate runs/baseline_s0 --p 0 0.05 0.2 --k 5 20

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .freeze_env import FrozenBalance, expected_frozen_fraction

EVAL_FIELDS = [
    "run_name", "seed", "p", "k", "episodes", "expected_frozen_frac", "frozen_frac",
    "success", "progress", "fell", "return", "time_to_goal", "mean_tilt", "tilt_after_freeze",
    "recovery_steps", "det_acc_self", "det_acc_team", "det_latency", "det_miss_rate",
]
TILT_WINDOW = 10  # tilt averaged over this many steps after a freeze starts
CONTACT_GAP = 0.02  # counts as back under the beam


def gap_to_beam(env: FrozenBalance) -> torch.Tensor:
    # robot edge to beam, [N, A]
    # closest point on the beam, used for how long a robot takes to get back after its freeze
    sc = env.scenario
    centre = sc.line.state.pos  # [N, 2]
    rot = sc.line.state.rot.squeeze(-1)
    direction = torch.stack([rot.cos(), rot.sin()], dim=-1)
    half = sc.line_length / 2
    pos = torch.stack([a.state.pos for a in env.agents], dim=1)  # [N, A, 2]
    rel = pos - centre.unsqueeze(1)
    along = (rel * direction.unsqueeze(1)).sum(-1).clamp(-half, half)
    closest = centre.unsqueeze(1) + along.unsqueeze(-1) * direction.unsqueeze(1)
    return (pos - closest).norm(dim=-1) - sc.agent_radius


@torch.no_grad()
def evaluate_cell(env: FrozenBalance, actor, p: float, k: int, stochastic: bool = False, seed: int = 1000) -> dict:
    N, A = env.num_envs, env.n_agents
    dev = env.device
    # fixed p and k, one episode per env, only each env's first episode counts
    env.set_freeze_distribution(p, p, (k,))
    # same start layouts for every (p, k) cell and every model, so it's fair
    env.reseed(seed)
    ob = env.reset()
    h = actor.initial_state(N * A, dev)
    start_dist = env.package_dist()
    closest_dist = start_dist.clone()  # closest the package got

    active = torch.ones(N, dtype=torch.bool, device=dev)  # still in its first episode
    ep_return = torch.zeros(N, device=dev)
    success = torch.zeros(N, dtype=torch.bool, device=dev)
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    time_to_goal = torch.full((N,), float("nan"), device=dev)
    frozen_steps = torch.zeros(N, device=dev)
    steps = torch.zeros(N, device=dev)
    tilt_sum = tilt_n = 0.0
    post_tilt_sum = post_tilt_n = 0.0
    post_window = torch.zeros(N, dtype=torch.long, device=dev)
    was_frozen = torch.zeros(N, A, dtype=torch.bool, device=dev)
    # steps until the robot is back under the beam after a freeze
    recovering = torch.full((N, A), -1, dtype=torch.long, device=dev)
    recovery_times: list[int] = []
    # aux head detection
    det_correct_self = det_correct_team = det_total = 0.0
    freeze_age = torch.zeros(N, A, dtype=torch.long, device=dev)
    detected = torch.zeros(N, A, dtype=torch.bool, device=dev)
    latencies: list[int] = []
    misses = 0

    for _ in range(env.max_steps):
        frozen = ob.frozen
        flat_team = ob.team.reshape(N * A, A - 1, -1) if ob.team is not None else None
        dist, aux, h = actor.step(ob.obs.reshape(N * A, -1), flat_team, h, ob.starts.repeat_interleave(A))
        action = dist.sample() if stochastic else dist.mean  # mean by default, noise is for exploring

        act_mask = active.unsqueeze(-1)
        new_freeze = frozen & ~was_frozen
        ended_freeze = was_frozen & ~frozen
        # tilt right after a freeze begins
        post_window[(new_freeze.any(-1)) & active] = TILT_WINDOW
        tilt = env.beam_tilt()
        tilt_sum += tilt[active].sum().item()
        tilt_n += int(active.sum())
        in_window = (post_window > 0) & active
        post_tilt_sum += tilt[in_window].sum().item()
        post_tilt_n += int(in_window.sum())
        post_window = (post_window - 1).clamp(min=0)

        # recovery after a freeze ends
        gap = gap_to_beam(env)
        recovering[ended_freeze & act_mask] = 0
        back = (recovering >= 0) & (gap < CONTACT_GAP)
        recovery_times += recovering[back & act_mask].tolist()
        recovering[back] = -1
        recovering[recovering >= 0] += 1

        if aux is not None:
            probs = aux.sigmoid().view(N, A, 2)
            m = act_mask.expand(-1, A)
            det_correct_self += ((probs[..., 0] > 0.5) == frozen)[m].float().sum().item()
            det_correct_team += ((probs[..., 1] > 0.5) == ob.teammate_frozen)[m].float().sum().item()
            det_total += m.sum().item()
            # latency: first step of a freeze where the robot thinks it's frozen
            freeze_age[new_freeze] = 0
            detected[new_freeze] = False
            hit = frozen & ~detected & (probs[..., 0] > 0.5) & m
            latencies += freeze_age[hit].tolist()
            detected |= hit
            misses += int((ended_freeze & ~detected & m).sum())
            freeze_age[frozen] += 1

        was_frozen = frozen.clone()
        frozen_steps += (frozen.any(-1) & active).float()
        ob, reward, done, info = env.step(action.view(N, A, -1))
        steps += active.float()
        ep_return += torch.where(active, reward, torch.zeros_like(reward))
        closest_dist = torch.where(active, torch.minimum(closest_dist, info["package_dist"]), closest_dist)
        ended = done & active
        success |= info["success"] & ended
        fell |= info["fell"] & ended
        time_to_goal = torch.where(info["success"] & ended, steps, time_to_goal)
        active &= ~done
        # env just reset, no ongoing freeze
        was_frozen[done] = False
        recovering[done] = -1
        if not active.any():
            break

    n_freezes = len(latencies) + misses
    ttg = time_to_goal[~time_to_goal.isnan()]
    # closest approach, not final pos (team often overshoots). fall = 0
    progress = ((start_dist - closest_dist) / start_dist.clamp(min=1e-6)).clamp(0, 1)
    progress = torch.where(fell, torch.zeros_like(progress), progress)
    return {
        "p": p,
        "k": k,
        "episodes": N,
        "expected_frozen_frac": round(expected_frozen_fraction(p, k), 4),
        "frozen_frac": round((frozen_steps / steps.clamp(min=1)).mean().item(), 4),
        "success": round(success.float().mean().item(), 4),
        "progress": round(progress.mean().item(), 4),
        "fell": round(fell.float().mean().item(), 4),
        "return": round(ep_return.mean().item(), 3),
        "time_to_goal": round(ttg.mean().item(), 2) if ttg.numel() else "",
        "mean_tilt": round(tilt_sum / max(tilt_n, 1), 4),
        "tilt_after_freeze": round(post_tilt_sum / post_tilt_n, 4) if post_tilt_n else "",
        "recovery_steps": round(sum(recovery_times) / len(recovery_times), 2) if recovery_times else "",
        "det_acc_self": round(det_correct_self / det_total, 4) if det_total else "",
        "det_acc_team": round(det_correct_team / det_total, 4) if det_total else "",
        "det_latency": round(sum(latencies) / len(latencies), 2) if latencies else "",
        "det_miss_rate": round(misses / n_freezes, 4) if n_freezes else "",
    }


def evaluate_run(run: str | Path, ps, ks, episodes: int, device: str, seed: int, stochastic: bool,
                 out_name: str = "eval.csv") -> list[dict]:
    def factory(cfg):
        cfg.device = device
        return FrozenBalance.from_config(cfg, num_envs=episodes, seed=seed)

    cfg, env, actor, _ = load_checkpoint(run, factory, device)
    rows = []
    for k in ks:
        for p in ps:
            row = {"run_name": cfg.run_name, "seed": cfg.seed, **evaluate_cell(env, actor, p, k, stochastic, seed)}
            rows.append(row)
            print(
                f"[eval] {cfg.run_name} s{cfg.seed} p={p:<5} k={k:<3} success {row['success']:.3f} "
                f"progress {row['progress']:.3f} fell {row['fell']:.3f} frozen {row['frozen_frac']:.3f} return {row['return']:.1f}"
            )
    run_path = Path(run)
    out = (run_path if run_path.is_dir() else run_path.parent) / out_name
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[eval] wrote {out}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run folders (or model.pt files) to evaluate")
    parser.add_argument("--p", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1000, help="evaluation seed (differs from training seeds)")
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of using the mean")
    parser.add_argument("--out-name", default="eval.csv", help="file name for the results, inside each run folder")
    args = parser.parse_args()
    for run in args.runs:
        evaluate_run(run, args.p, args.k, args.episodes, args.device, args.seed, args.stochastic, args.out_name)


if __name__ == "__main__":
    main()
