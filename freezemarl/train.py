# python -m freezemarl.train --preset baseline --seed 0

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .checkpoint import build_models, run_dir_for, save_checkpoint
from .config import PRESETS, Config, add_config_args, config_from_args
from .freeze_env import FrozenBalance
from .ppo import clipped_policy_loss, compute_gae, masked_mean

LOG_FIELDS = [
    "rollout", "frames", "seconds", "train_p_max",
    "episodes", "return", "success", "fell", "ep_len", "frozen_frac",
    "policy_loss", "value_loss", "entropy", "aux_loss", "aux_acc", "approx_kl", "clip_frac",
    "flag_loss", "flag_acc",
]


class ValueNorm:
    # running mean/std of the value targets (mappo paper)
    # so the critic's targets stay about the same size as returns grow
    # class since it keeps stats between updates. normalize() the targets, denormalize() the critic's output
    def __init__(self, beta: float = 0.999, eps: float = 1e-5):
        self.beta, self.eps = beta, eps
        self.mean = self.sq = self.weight = 0.0

    def update(self, x: torch.Tensor) -> None:
        b = self.beta
        self.mean = b * self.mean + (1 - b) * x.mean().item()
        self.sq = b * self.sq + (1 - b) * (x ** 2).mean().item()
        self.weight = b * self.weight + (1 - b)  # bias correction

    def stats(self) -> tuple[float, float]:
        if self.weight == 0:
            return 0.0, 1.0
        m = self.mean / self.weight
        return m, max(self.sq / self.weight - m * m, self.eps) ** 0.5

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        m, s = self.stats()
        return (x - m) / s

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        m, s = self.stats()
        return x * s + m


def collect_rollout(env: FrozenBalance, actor, critic, cfg: Config, ob, h, vnorm: ValueNorm | None = None):
    def V(x):
        v = critic(x)
        return vnorm.denormalize(v) if vnorm is not None else v

    # run the current policy for T steps in every env and keep what ppo needs
    N, A, T = env.num_envs, env.n_agents, cfg.rollout_len
    buf: dict[str, list] = {k: [] for k in (
        "obs", "team", "critic_in", "starts", "frozen", "team_frozen",
        "act", "logp", "value", "reward", "done", "bootstrap",
    )}
    h0 = h.clone()
    for _ in range(T):
        flat_obs = ob.obs.reshape(N * A, -1)  # each robot is just another row in the batch for the shared actor
        flat_team = ob.team.reshape(N * A, A - 1, -1) if ob.team is not None else None
        starts = ob.starts.repeat_interleave(A)
        with torch.no_grad():
            dist, _, h = actor.step(flat_obs, flat_team, h, starts)
            act = dist.sample()
            logp = dist.log_prob(act).sum(-1)
            value = V(ob.critic)
        next_ob, reward, done, info = env.step(act.view(N, A, -1))
        with torch.no_grad():
            bootstrap = V(info["terminal_critic"]) * info["truncated"].float()  # 0 unless time ran out

        buf["obs"].append(ob.obs)
        buf["team"].append(ob.team)
        buf["critic_in"].append(ob.critic)
        buf["starts"].append(ob.starts)
        buf["frozen"].append(ob.frozen.float())
        buf["team_frozen"].append(ob.teammate_frozen.float())
        buf["act"].append(act.view(N, A, -1))
        buf["logp"].append(logp.view(N, A))
        buf["value"].append(value)
        buf["reward"].append(reward * cfg.reward_scale)
        buf["done"].append(done.float())
        buf["bootstrap"].append(bootstrap)
        ob = next_ob

    with torch.no_grad():
        last_value = V(ob.critic)
    data = {k: (torch.stack(v) if v[0] is not None else None) for k, v in buf.items()}
    data["h0"] = h0
    data["last_value"] = last_value
    return data, ob, h


def ppo_update(actor, critic, optimizer, data, cfg: Config, n_agents: int, vnorm: ValueNorm | None = None) -> dict:
    T, N = data["reward"].shape
    A = n_agents
    adv, ret = compute_gae(
        data["reward"], data["value"], data["done"], data["bootstrap"],
        data["last_value"], cfg.gamma, cfg.gae_lambda,
    )
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalised over the rollout, usual ppo thing
    if vnorm is not None:
        vnorm.update(ret)
        ret = vnorm.normalize(ret)  # the critic learns the scaled targets
    params = list(actor.parameters()) + list(critic.parameters())
    bce = nn.BCEWithLogitsLoss()
    stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "aux_loss", "aux_acc", "approx_kl", "clip_frac",
                             "flag_loss", "flag_acc")}
    mb_size = max(1, N // cfg.minibatches)

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(N, device=adv.device)
        for start in range(0, N, mb_size):
            e = perm[start:start + mb_size]
            n = e.numel()
            # whole env sequences so the gru sees each chunk in order
            obs = data["obs"][:, e].reshape(T, n * A, -1)
            team = data["team"][:, e].reshape(T, n * A, A - 1, -1) if data["team"] is not None else None
            h0 = data["h0"].view(N, A, -1)[e].reshape(n * A, -1)
            starts = data["starts"][:, e].repeat_interleave(A, dim=1)
            act = data["act"][:, e].reshape(T, n * A, -1)
            old_logp = data["logp"][:, e].reshape(T, n * A)
            frozen = data["frozen"][:, e].reshape(T, n * A)
            team_frozen = data["team_frozen"][:, e].reshape(T, n * A)
            # shared reward -> same advantage for every robot, frozen ones too, which is why change 2 masks them
            adv_mb = adv[:, e].repeat_interleave(A, dim=1)

            mean, aux_logits = actor.sequence(obs, team, h0, starts)
            dist = actor.dist(mean)
            new_logp = dist.log_prob(act).sum(-1)
            entropy = dist.entropy().sum(-1)
            weight = (1.0 - frozen) if cfg.mask_frozen_loss else torch.ones_like(frozen)  # change 2

            policy_weight = weight * (1.0 + cfg.freeze_upweight * team_frozen) if cfg.freeze_upweight else weight
            policy_loss = clipped_policy_loss(new_logp, old_logp, adv_mb, cfg.clip_eps, policy_weight)
            ent = masked_mean(entropy, weight)
            value = critic(data["critic_in"][:, e])
            value_loss = ((value - ret[:, e]) ** 2).mean()  # critic fits the gae returns
            # actor and critic are separate nets but get one loss and one optimizer
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent

            if aux_logits is not None:
                # change 3, the labels come from the env so this only works in training
                labels = torch.stack([frozen, team_frozen], dim=-1)
                aux_loss = bce(aux_logits, labels)
                loss = loss + cfg.aux_coef * aux_loss
                stats["aux_loss"].append(aux_loss.item())
                stats["aux_acc"].append(((aux_logits > 0).float() == labels).float().mean().item())

            if cfg.pred_flag:
                flag_logits = actor.last_flag_logits  # [T, n*A, A-1], set in actor.sequence
                flag_labels = team[..., -1]
                flag_loss = bce(flag_logits, flag_labels)
                loss = loss + cfg.aux_coef * flag_loss
                stats["flag_loss"].append(flag_loss.item())
                stats["flag_acc"].append(((flag_logits > 0).float() == flag_labels).float().mean().item())

            optimizer.zero_grad()
            loss.backward()
            if cfg.separate_clip:
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            else:
                nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                # only for logging, how far each update moved the policy
                log_ratio = new_logp - old_logp
                stats["approx_kl"].append(((log_ratio.exp() - 1) - log_ratio).mean().item())
                stats["clip_frac"].append(((log_ratio.exp() - 1).abs() > cfg.clip_eps).float().mean().item())
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(ent.item())

    return {k: (float(np.mean(v)) if v else float("nan")) for k, v in stats.items()}


def train(cfg: Config) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(cfg.to_json())

    env = FrozenBalance.from_config(cfg, num_envs=cfg.num_envs, seed=cfg.seed)
    actor, critic = build_models(cfg, env, device)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg.lr)
    vnorm = ValueNorm() if cfg.value_norm else None

    frames_per_rollout = cfg.rollout_len * cfg.num_envs
    n_rollouts = max(1, cfg.total_frames // frames_per_rollout)
    print(f"[train] {run_dir.name}: {n_rollouts} rollouts x {frames_per_rollout} frames on {device}")

    log_file = open(run_dir / "train_log.csv", "w", newline="")
    writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
    writer.writeheader()

    def p_max_at(rollout: int) -> float:
        if cfg.freeze_curriculum <= 0:
            return cfg.train_p_max
        return cfg.train_p_max * min(1.0, rollout / (cfg.freeze_curriculum * n_rollouts))

    env.set_freeze_distribution(cfg.train_p_min, p_max_at(0), cfg.train_k_choices)
    ob = env.reset()
    h = actor.initial_state(env.num_envs * env.n_agents, device)
    t_start = time.time()
    try:
        for rollout in range(n_rollouts):
            p_max = p_max_at(rollout)
            env.set_freeze_distribution(min(cfg.train_p_min, p_max), p_max, cfg.train_k_choices)
            if cfg.lr_anneal:
                for group in optimizer.param_groups:
                    group["lr"] = cfg.lr * (1.0 - rollout / n_rollouts)
            data, ob, h = collect_rollout(env, actor, critic, cfg, ob, h, vnorm)
            stats = ppo_update(actor, critic, optimizer, data, cfg, env.n_agents, vnorm)
            if cfg.obs_norm:  # after the update, so collection and update used the same statistics
                actor.obs_norm.update(data["obs"])
                critic.in_norm.update(data["critic_in"])
            ep = env.pop_episode_stats()

            if rollout % cfg.log_every == 0 or rollout == n_rollouts - 1:
                row = {
                    "rollout": rollout,
                    "frames": (rollout + 1) * frames_per_rollout,
                    "seconds": round(time.time() - t_start, 1),
                    "train_p_max": round(p_max, 4),
                    "episodes": len(ep["return"]),
                    **{k: (round(float(np.mean(ep[k])), 4) if ep[k] else "") for k in
                       ("return", "success", "fell", "ep_len", "frozen_frac")},
                    **{k: round(v, 5) for k, v in stats.items()},
                }
                writer.writerow(row)
                log_file.flush()
                print(
                    f"[{rollout:4d}/{n_rollouts}] frames {row['frames']:>9,} "
                    f"return {row['return']!s:>8} success {row['success']!s:>6} "
                    f"fell {row['fell']!s:>6} frozen {row['frozen_frac']!s:>6} "
                    f"kl {stats['approx_kl']:.4f}"
                )
            if (rollout + 1) % cfg.save_every == 0:
                save_checkpoint(run_dir / "model.pt", cfg, env, actor, critic, (rollout + 1) * frames_per_rollout)
            done_frames = (rollout + 1) * frames_per_rollout
            if cfg.snapshot_frames and (done_frames + frames_per_rollout) // cfg.snapshot_frames > done_frames // cfg.snapshot_frames:
                (run_dir / "snapshots").mkdir(exist_ok=True)
                save_checkpoint(run_dir / "snapshots" / f"model_{done_frames}.pt", cfg, env, actor, critic, done_frames)
    finally:
        log_file.close()
    save_checkpoint(run_dir / "model.pt", cfg, env, actor, critic, n_rollouts * frames_per_rollout)
    print(f"[train] saved {run_dir / 'model.pt'}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), help="named method/ablation (see config.py)")
    add_config_args(parser)
    train(config_from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
