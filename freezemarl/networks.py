# actor and critic

from __future__ import annotations

import math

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


class TanhNormal:
    # gaussian squashed by tanh into [-scale, scale] like benchmarl
    # entropy is the pre-tanh one
    # same methods as Normal so train.py can use either one
    def __init__(self, loc: torch.Tensor, std: torch.Tensor, scale: float):
        self.base = Normal(loc, std)
        self.scale = scale

    @property
    def mean(self) -> torch.Tensor:
        return torch.tanh(self.base.loc) * self.scale

    def sample(self) -> torch.Tensor:
        return torch.tanh(self.base.sample()) * self.scale

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        y = (action / self.scale).clamp(-1 + 1e-6, 1 - 1e-6)
        u = torch.atanh(y)
        # change of variables: a = scale * tanh(u), da/du = scale * (1 - y^2)
        return self.base.log_prob(u) - torch.log1p(-y * y) - math.log(self.scale)

    def entropy(self) -> torch.Tensor:
        return self.base.entropy()


class RunningNorm(nn.Module):
    # keeps inputs around mean 0 std 1
    # running mean/std, in buffers so it saves with the model
    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-8):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.clip = clip
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        # merge this batch's mean/var into the running ones (parallel variance formula)
        x = x.reshape(-1, x.shape[-1]).float()
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + b_n
        self.mean += delta * b_n / total
        self.var = (self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / total) / total
        self.count = total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


class TeammateEncoder(nn.Module):
    # teammate list -> one fixed size vector for the actor
    # deepsets: same net on each teammate, then mean
    # the mean doesn't care about teammate order or how many there are
    def __init__(self, teammate_dim: int, hidden: int):
        super().__init__()
        self.phi = mlp(teammate_dim, hidden, layers=2)

    def forward(self, teammates: torch.Tensor) -> torch.Tensor:
        # teammates: [B, n_teammates, teammate_dim] -> [B, hidden]
        return self.phi(teammates).mean(dim=-2)


class Actor(nn.Module):
    # the policy. all the optional bits live in here and presets turn them on
    # step() is for acting, sequence() reruns a whole rollout in the ppo update
    # shared policy: mlp -> (gru) -> gaussian
    # one set of weights for all robots (parameter sharing), each runs it on its own obs
    # aux head predicts [me frozen, any teammate frozen]. only used for the loss, but since it
    # shares the body it should push the features to pick up on freezes (change 3)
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
        obs_norm: bool = False,
        tanh_actions: bool = False,
        act_scale: float = 1.0,
    ):
        super().__init__()
        self.tanh_actions = tanh_actions
        self.act_scale = act_scale
        self.hidden = hidden
        self.obs_norm = RunningNorm(obs_dim) if obs_norm else None  # own observation only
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
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))  # learned, same for every state
        self.aux = nn.Linear(hidden, 2) if aux_head else None
        # tiny init so actions start near 0 and early exploring is all from the std
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        nn.init.zeros_(self.mu.bias)

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    def _features(self, obs: torch.Tensor, teammates: torch.Tensor | None) -> torch.Tensor:
        x = self.obs_norm(obs) if self.obs_norm is not None else obs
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
        # gru remembers past steps, e.g. pushed for a few steps and nothing happened
        z = self._features(obs, teammates)
        if self.gru is not None:
            h = h * (1.0 - starts).unsqueeze(-1)
            h = self.gru(z, h)
            z = h
        mean = self.mu(z)
        aux = self.aux(z) if self.aux is not None else None
        return self.dist(mean), aux, h

    def dist(self, mean: torch.Tensor):
        std = self.log_std.exp().expand_as(mean)
        if self.tanh_actions:
            return TanhNormal(mean, std, self.act_scale)
        return Normal(mean, std)

    def sequence(self, obs, teammates, h0, starts):
        # whole rollout chunk at once, for training
        # gru has to rerun the chunk in order from the saved h0 to get the memory it had when collecting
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
    # value function, just for advantages during training
    # input is every robot's obs (+ freeze status for change 1)
    # one value for the whole team since the reward is shared
    def __init__(self, in_dim: int, hidden: int, obs_norm: bool = False):
        super().__init__()
        self.in_norm = RunningNorm(in_dim) if obs_norm else None
        self.net = nn.Sequential(mlp(in_dim, hidden, layers=2), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_norm is not None:
            x = self.in_norm(x)
        return self.net(x).squeeze(-1)
