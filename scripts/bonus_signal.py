# what the success bonus does to the advantages (same episodes, two rewards)

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezemarl.checkpoint import load_checkpoint  # noqa: E402
from freezemarl.freeze_env import FrozenBalance  # noqa: E402
from freezemarl.networks import mlp  # noqa: E402


@torch.no_grad()
def collect(path: str, n: int, seed: int, bonus: float | None):
    def factory(cfg):
        cfg.device = "cpu"
        cfg.success_bonus = 0.0  # the env returns the task reward only; the bonus is added below
        return FrozenBalance.from_config(cfg, num_envs=n, seed=seed)

    cfg, env, actor, _ = load_checkpoint(path, factory, "cpu")
    bonus = cfg.reward_scale * (bonus if bonus is not None else 50.0)
    A = env.n_agents
    env.set_freeze_distribution(cfg.train_p_min, cfg.train_p_max, cfg.train_k_choices)
    env.reseed(seed)
    ob = env.reset()
    h = actor.initial_state(n * A, "cpu")
    goal = env.scenario.package.goal.state.pos.clone()
    start = env.scenario.package.state.pos.clone()
    crit, rew, succ, alive, tilt, term_crit, trunc = [], [], [], [], [], [], []
    active = torch.ones(n, dtype=torch.bool)
    for _ in range(env.max_steps):
        team = ob.team.reshape(n * A, A - 1, -1) if ob.team is not None else None
        dist, _, h = actor.step(ob.obs.reshape(n * A, -1), team, h, ob.starts.repeat_interleave(A))
        crit.append(ob.critic.clone())
        tilt.append(env.beam_tilt().clone())
        alive.append(active.clone())
        ob, r, done, info = env.step(dist.sample().view(n, A, -1))
        rew.append(r * cfg.reward_scale)
        succ.append(info["success"].float())
        term_crit.append(info["terminal_critic"])
        trunc.append(info["truncated"])
        active = active & ~done
        if not active.any():
            break
    out = {k: torch.stack(v) for k, v in dict(crit=crit, rew=rew, succ=succ, alive=alive, tilt=tilt,
                                               term_crit=term_crit, trunc=trunc).items()}
    out.update(goal=goal, start=start, bonus=bonus, gamma=cfg.gamma, lam=cfg.gae_lambda, hidden=cfg.hidden)
    return out


def returns_to_go(r: torch.Tensor, alive: torch.Tensor, gamma: float) -> torch.Tensor:
    G = torch.zeros_like(r)
    run = torch.zeros(r.shape[1])
    for t in reversed(range(r.shape[0])):
        run = torch.where(alive[t], r[t] + gamma * run, torch.zeros_like(run))
        G[t] = run
    return G


def fit_value(x: torch.Tensor, y: torch.Tensor, hidden: int, steps: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    net = nn.Sequential(mlp(x.shape[-1], hidden), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        idx = torch.randint(len(x), (4096,))
        loss = ((net(x[idx]).squeeze(-1) - y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def gae(r, v, v_next, alive, gamma, lam):
    adv = torch.zeros_like(r)
    run = torch.zeros(r.shape[1])
    for t in reversed(range(r.shape[0])):
        delta = r[t] + gamma * v_next[t] - v[t]
        run = torch.where(alive[t], delta + gamma * lam * run, torch.zeros_like(run))  # run is 0 after an episode's end
        adv[t] = run
    return adv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--bonus", type=float, default=None, help="bonus size before reward scaling (default 50)")
    parser.add_argument("--fit-steps", type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(1)

    d = collect(args.checkpoint, args.envs, args.seed, args.bonus)
    T, N = d["rew"].shape
    alive = d["alive"]
    r0 = d["rew"]
    r1 = r0 + d["bonus"] * d["succ"]
    x = d["crit"][alive]
    out = {}
    for name, r in (("task reward", r0), ("task + bonus", r1)):
        G = returns_to_go(r, alive, d["gamma"])
        net = fit_value(x, G[alive], d["hidden"], args.fit_steps, args.seed)
        with torch.no_grad():
            v = net(d["crit"]).squeeze(-1)
            v_term = net(d["term_crit"]).squeeze(-1)
        # next value: V(next) while running, 0 after success/fall, V(terminal) after timeout
        v_next = torch.cat([v[1:], torch.zeros(1, N)])
        ends = alive & ~torch.cat([alive[1:], torch.zeros(1, N, dtype=torch.bool)])
        v_next = torch.where(ends, v_term * d["trunc"].float(), v_next)
        adv = gae(r, v, v_next, alive, d["gamma"], d["lam"])
        resid = (G - v)[alive]
        out[name] = dict(adv=adv, G=G, v=v, resid_var=float(resid.var()), adv_std=float(adv[alive].std()))

    a0, a1 = out["task reward"]["adv"][alive], out["task + bonus"]["adv"][alive]
    corr = float(torch.corrcoef(torch.stack([a0, a1]))[0, 1])
    succ_rate = float(d["succ"].sum(0).clamp(max=1).mean())
    print(f"{Path(args.checkpoint)}: {N} episodes, success {succ_rate:.3f}")
    for name, o in out.items():
        print(f"  {name:13s}: return-to-go not explained by the fitted value: var {o['resid_var']:.4f};"
              f" GAE advantage std {o['adv_std']:.4f}")
    print(f"  advantage std ratio (bonus / task only) {out['task + bonus']['adv_std'] / out['task reward']['adv_std']:.2f};"
          f" correlation of the two advantages {corr:.2f}")
    print(f"  -> after normalising, the task-reward part of the bonus run's advantage has weight about {corr:.2f}"
          f" ({corr ** 2:.0%} of its variance); the rest comes from the bonus")

    # per episode: bonus part of the advantage vs tilt
    extra = (out["task + bonus"]["adv"] / out["task + bonus"]["adv_std"] - out["task reward"]["adv"] / out["task reward"]["adv_std"])
    al = alive.float()
    ep_extra = (extra * al).sum(0) / al.sum(0)
    ep_tilt = (d["tilt"] * al).sum(0) / al.sum(0)
    ep_succ = d["succ"].sum(0).clamp(max=1)
    dx0 = (d["goal"][:, 0] - d["start"][:, 0]).abs()
    print("  per episode, layouts grouped by sideways distance to the goal at the start:")
    print("    |dx0|        episodes  success  corr(mean tilt, bonus part of normalised advantage)  mean tilt (deg): successes / failures")
    for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 2.5)):
        m = (dx0 >= lo) & (dx0 < hi)
        c = float(torch.corrcoef(torch.stack([ep_tilt[m], ep_extra[m]]))[0, 1])
        s, f = m & (ep_succ > 0), m & (ep_succ == 0)
        ts = float(ep_tilt[s].mean().rad2deg()) if s.any() else float("nan")
        tf = float(ep_tilt[f].mean().rad2deg()) if f.any() else float("nan")
        print(f"    {lo:.1f}-{hi:<4.1f}     {int(m.sum()):8d}  {float(ep_succ[m].mean()):7.3f}  {c:+52.2f}  {ts:6.1f} / {tf:5.1f}")


if __name__ == "__main__":
    main()
