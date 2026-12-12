from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    bootstrap: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # gae = discounted sum of td errors, higher lambda means less bias but more variance
    # bootstrap = V(final obs) when cut off by the time limit, else 0
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(T)):
        not_done = 1.0 - dones[t]  # after a done, next_value belongs to the reset episode so drop it
        target = rewards[t] + gamma * (next_value * not_done + bootstrap[t])
        delta = target - values[t]
        gae = delta + gamma * lam * not_done * gae
        adv[t] = gae
        next_value = values[t]
    return adv, adv + values  # returns = adv + V, the critic's targets


def masked_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x * weight).sum() / weight.sum().clamp(min=1.0)


def clipped_policy_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    clip_eps: float,
    weight: torch.Tensor,
) -> torch.Tensor:
    # clipping means nothing is gained by moving the ratio past 1 +- eps, so updates stay near the old policy
    # weight 0 on frozen steps when masking (change 2), a frozen robot's action did nothing anyway
    ratio = (new_logp - old_logp).exp()
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -masked_mean(torch.min(surr1, surr2), weight)
