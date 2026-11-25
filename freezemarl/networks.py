# actor and critic

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal


def mlp(in_dim: int, hidden: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    dim = in_dim
    for _ in range(layers):
        mods += [nn.Linear(dim, hidden), nn.Tanh()]
        dim = hidden
    return nn.Sequential(*mods)


class TeammateEncoder(nn.Module):
    # deepsets: same net on each teammate, then mean
    def __init__(self, teammate_dim: int, hidden: int):
        super().__init__()
        self.phi = mlp(teammate_dim, hidden, layers=2)

    def forward(self, teammates: torch.Tensor) -> torch.Tensor:
        # teammates: [B, n_teammates, teammate_dim] -> [B, hidden]
        return self.phi(teammates).mean(dim=-2)


class Actor(nn.Module):
    # shared policy: mlp -> (gru) -> gaussian
    # aux head predicts [me frozen, any teammate frozen]
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int,
        teammate_dim: int = 0,
        recurrent: bool = False,
        aux_head: bool = False,
        init_log_std: float = -0.5,
        pred_flag: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.recurrent = recurrent
        self.team_enc = TeammateEncoder(teammate_dim, hidden) if teammate_dim else None
        # pred_flag: cut off the true flag, predict it, use the (detached) prediction
        self.pred_flag = pred_flag
        self.flag_head = nn.Sequential(mlp(teammate_dim - 1, hidden, layers=2), nn.Linear(hidden, 1)) if pred_flag else None
        self.last_flag_logits: torch.Tensor | None = None
        body_in = obs_dim + (hidden if teammate_dim else 0)
        self.body = mlp(body_in, hidden, layers=2)
        self.gru = nn.GRUCell(hidden, hidden) if recurrent else None
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))
        self.aux = nn.Linear(hidden, 2) if aux_head else None
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        nn.init.zeros_(self.mu.bias)

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    def _features(self, obs: torch.Tensor, teammates: torch.Tensor | None) -> torch.Tensor:
        x = obs
        if self.team_enc is not None:
            if self.flag_head is not None:
                feats = teammates[..., :-1]  # drop the true flag
                logits = self.flag_head(feats).squeeze(-1)
                self.last_flag_logits = logits
                teammates = torch.cat([feats, logits.detach().sigmoid().unsqueeze(-1)], dim=-1)
            x = torch.cat([x, self.team_enc(teammates)], dim=-1)
        return self.body(x)

    def step(self, obs, teammates, h, starts):
        # starts resets the gru memory
        z = self._features(obs, teammates)
        if self.gru is not None:
            h = h * (1.0 - starts).unsqueeze(-1)
            h = self.gru(z, h)
            z = h
        mean = self.mu(z)
        aux = self.aux(z) if self.aux is not None else None
        return self.dist(mean), aux, h

    def dist(self, mean: torch.Tensor) -> Normal:
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def sequence(self, obs, teammates, h0, starts):
        # whole rollout chunk at once, for training
        if self.gru is None:
            z = self._features(obs, teammates)
            return self.mu(z), (self.aux(z) if self.aux is not None else None)
        z_all = self._features(obs, teammates)  # the MLP part runs on all steps at once
        h = h0
        outs = []
        for t in range(obs.shape[0]):
            h = h * (1.0 - starts[t]).unsqueeze(-1)
            h = self.gru(z_all[t], h)
            outs.append(h)
        z = torch.stack(outs)
        return self.mu(z), (self.aux(z) if self.aux is not None else None)


class CentralCritic(nn.Module):
    # input is every robot's obs (+ freeze status for change 1)
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(mlp(in_dim, hidden, layers=2), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
