# VMAS balance + random robot freezes
# a frozen robot still sees everything and picks actions, its force just gets zeroed for k steps

from __future__ import annotations

from dataclasses import dataclass

import torch
import vmas

ACT_DIM = 2


def expected_frozen_fraction(p: float, k: int) -> float:
    # long-run frozen fraction when max_frozen = 1
    # free stretch lasts 1/p steps on average, then k frozen, so k / (1/p + k) = kp / (1 + kp)
    return k * p / (1.0 + k * p)


@dataclass
class Observation:
    # what the env returns each step, actor / critic / losses each grab what they need
    # frozen and teammate_frozen are just labels for the mask and aux head, the policy doesn't see them
    obs: torch.Tensor  # [N, A, obs_dim]
    team: torch.Tensor | None  # [N, A, A-1, team_dim] or None
    critic: torch.Tensor  # [N, critic_dim] every robot's obs for the central critic
    starts: torch.Tensor  # [N] 1 on first step
    frozen: torch.Tensor  # [N, A] frozen next step
    teammate_frozen: torch.Tensor  # [N, A] another robot frozen


class FrozenBalance:
    # wraps vmas balance and adds freezes. has to be a class since it remembers stuff between steps,
    # like who's frozen and for how long, each env's p and k, last action, episode stats
    def __init__(
        self,
        num_envs: int,
        n_agents: int = 3,
        package_mass: float = 5.0,
        max_steps: int = 400,
        max_frozen: int = 1,
        teammate_obs: bool = False,
        teammate_flag: bool = False,
        prev_action_obs: bool = False,
        teammate_accel: bool = False,
        own_accel: bool = False,
        prev_obs: bool = False,
        time_obs: bool = False,
        critic_freeze_info: bool = False,
        beam_level_coef: float = 0.0,
        success_bonus: float = 0.0,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ):
        self.num_envs = num_envs
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.max_frozen = max_frozen
        self.teammate_obs = teammate_obs
        self.teammate_flag = teammate_flag
        self.prev_action_obs = prev_action_obs
        self.teammate_accel = teammate_accel
        self.own_accel = own_accel
        self.prev_obs = prev_obs
        self.time_obs = time_obs
        self.critic_freeze_info = critic_freeze_info
        self.beam_level_coef = beam_level_coef
        self.success_bonus = success_bonus
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 12345)

        self.env = vmas.make_env(
            scenario="balance",
            num_envs=num_envs,
            device=self.device,
            continuous_actions=True,
            max_steps=max_steps,
            seed=seed,
            n_agents=n_agents,
            package_mass=package_mass,
        )
        self.scenario = self.env.scenario
        self.agents = self.env.agents
        self.u_range = float(self.agents[0].u_range)
        self.base_obs_dim = self.env.observation_space[0].shape[0]

        N, A = num_envs, n_agents
        self.obs_dim = (self.base_obs_dim + (ACT_DIM if prev_action_obs else 0) + (2 if own_accel else 0)
                        + (self.base_obs_dim if prev_obs else 0) + (1 if time_obs else 0))
        self.act_dim = ACT_DIM
        # teammate: rel pos (2), rel vel (2), [accel (2)], [flag (1), last]
        self.team_dim = (4 + (2 if teammate_accel else 0) + (1 if teammate_flag else 0)) if teammate_obs else 0
        self.dt = float(self.env.world.dt)
        self.critic_dim = A * self.base_obs_dim + (2 * A if critic_freeze_info else 0) + (1 if time_obs else 0)

        # remaining[e, i] > 0 -> robot i in env e is frozen for that many more steps
        self.remaining = torch.zeros(N, A, dtype=torch.long, device=self.device)
        self.freeze_k = torch.ones(N, A, dtype=torch.long, device=self.device)  # length of the current freeze
        self.ep_p = torch.zeros(N, device=self.device)  # this episode's freeze probability
        self.ep_k = torch.ones(N, dtype=torch.long, device=self.device)  # this episode's freeze length
        self.prev_action = torch.zeros(N, A, ACT_DIM, device=self.device)
        self.prev_vel = torch.zeros(N, A, 2, device=self.device)  # for teammate_accel / own_accel
        self.prev_base = torch.zeros(N, A, self.base_obs_dim, device=self.device)  # for prev_obs
        self.set_freeze_distribution(0.0, 0.0, (1,))

        # for logging
        self.ep_return = torch.zeros(N, device=self.device)
        self.ep_len = torch.zeros(N, device=self.device)
        self.ep_frozen_steps = torch.zeros(N, device=self.device)
        self._finished: dict[str, list[float]] = {k: [] for k in ("return", "success", "fell", "ep_len", "frozen_frac")}
        self._base_obs: list[torch.Tensor] | None = None
        self._starts = torch.ones(N, device=self.device)

    @classmethod
    def from_config(cls, cfg, num_envs: int, seed: int) -> "FrozenBalance":
        return cls(
            num_envs=num_envs,
            n_agents=cfg.n_agents,
            package_mass=cfg.package_mass,
            max_steps=cfg.max_steps,
            max_frozen=cfg.max_frozen,
            teammate_obs=cfg.teammate_obs,
            teammate_flag=cfg.teammate_flag,
            prev_action_obs=cfg.prev_action_obs,
            teammate_accel=getattr(cfg, "teammate_accel", False),
            own_accel=getattr(cfg, "own_accel", False),
            prev_obs=getattr(cfg, "prev_obs", False),
            time_obs=getattr(cfg, "time_obs", False),
            critic_freeze_info=cfg.critic_freeze_info,
            beam_level_coef=cfg.beam_level_coef,
            success_bonus=getattr(cfg, "success_bonus", 0.0),
            device=cfg.device,
            seed=seed,
        )

    # freezes
    def set_freeze_distribution(self, p_min: float, p_max: float, k_choices) -> None:
        self.p_min, self.p_max = float(p_min), float(p_max)
        self.k_choices = torch.as_tensor(list(k_choices), dtype=torch.long, device=self.device)

    def _sample_episode_freeze(self, env_mask: torch.Tensor) -> None:
        # new p and k each episode so training covers lots of freeze rates
        n = int(env_mask.sum())
        if n == 0:
            return
        u = torch.rand(n, device=self.device, generator=self.generator)
        self.ep_p[env_mask] = self.p_min + (self.p_max - self.p_min) * u
        idx = torch.randint(len(self.k_choices), (n,), device=self.device, generator=self.generator)
        self.ep_k[env_mask] = self.k_choices[idx]

    def _maybe_start_freezes(self, frozen_this_step: torch.Tensor) -> None:
        # start a freeze with prob p where there's room
        # with max_frozen = 1 that's only after a step where nobody was frozen
        can_start = frozen_this_step.sum(-1) < self.max_frozen
        u = torch.rand(self.num_envs, device=self.device, generator=self.generator)
        start = can_start & (u < self.ep_p)
        if not start.any():
            return
        # pick a random unfrozen robot
        scores = torch.rand(self.num_envs, self.n_agents, device=self.device, generator=self.generator)
        scores[frozen_this_step | (self.remaining > 0)] = -1.0
        chosen = scores.argmax(-1)
        envs = start.nonzero(as_tuple=True)[0]
        self.remaining[envs, chosen[envs]] = self.ep_k[envs]
        self.freeze_k[envs, chosen[envs]] = self.ep_k[envs]

    # observations
    def _teammates(self, frozen: torch.Tensor, accel: torch.Tensor | None = None) -> torch.Tensor:
        # other robots' rel pos / vel (+ flag), [N, A, A-1, team_dim], no ids
        # relative to the robot itself, so the shared net works the same for every robot
        pos = torch.stack([a.state.pos for a in self.agents], dim=1)  # [N, A, 2]
        vel = torch.stack([a.state.vel for a in self.agents], dim=1)
        feats = [pos.unsqueeze(1) - pos.unsqueeze(2), vel.unsqueeze(1) - vel.unsqueeze(2)]  # [N, i, j, 2]
        if accel is not None:
            feats.append(accel.unsqueeze(1).expand(-1, self.n_agents, -1, -1))  # teammate j's own acceleration
        if self.teammate_flag:
            feats.append(frozen.float().unsqueeze(1).expand(-1, self.n_agents, -1).unsqueeze(-1))
        full = torch.cat(feats, dim=-1)  # [N, A(self), A(other), team_dim]
        others = ~torch.eye(self.n_agents, dtype=torch.bool, device=self.device)
        return full[:, others].view(self.num_envs, self.n_agents, self.n_agents - 1, -1)

    def _critic_input(self, base_obs: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
        # critic only runs in training so it's allowed to see everything (ctde)
        parts = [base_obs.reshape(self.num_envs, -1)]
        if self.critic_freeze_info:
            # change 1 adds who's frozen and how much of the freeze is left
            parts += [frozen.float(), self.remaining.float() / self.freeze_k.float().clamp(min=1)]
        if self.time_obs:
            parts.append(self._time_fraction().unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def _time_fraction(self) -> torch.Tensor:
        return self.ep_len / self.max_steps

    def _observe(self) -> Observation:
        base = torch.stack(self._base_obs, dim=1)  # [N, A, base_obs_dim]
        frozen = self.remaining > 0
        others = frozen.sum(-1, keepdim=True) - frozen.long()
        accel = None
        if self.teammate_accel or self.own_accel:
            vel = torch.stack([a.state.vel for a in self.agents], dim=1)
            accel = (vel - self.prev_vel) / self.dt  # 0 on an episode's first step
            self.prev_vel = vel.clone()
        parts = [base]
        if self.prev_action_obs:
            parts.append(self.prev_action)
        if self.own_accel:
            parts.append(accel)
        if self.prev_obs:
            parts.append(self.prev_base)  # same as base on an episode's first step
            self.prev_base = base.clone()
        if self.time_obs:
            parts.append(self._time_fraction().view(-1, 1, 1).expand(-1, self.n_agents, 1))
        obs = torch.cat(parts, dim=-1) if len(parts) > 1 else base
        return Observation(
            obs=obs,
            team=self._teammates(frozen, accel if self.teammate_accel else None) if self.teammate_obs else None,
            critic=self._critic_input(base, frozen),
            starts=self._starts.clone(),
            frozen=frozen,
            teammate_frozen=others > 0,
        )

    def reseed(self, seed: int) -> None:
        # same seed -> same start layouts
        self.env.seed(seed)
        self.generator.manual_seed(seed + 12345)

    def package_dist(self) -> torch.Tensor:
        return (self.scenario.package.state.pos - self.scenario.package.goal.state.pos).norm(dim=-1)

    def beam_tilt(self) -> torch.Tensor:
        # radians from horizontal, [N]
        rot = self.scenario.line.state.rot.squeeze(-1) % torch.pi
        return torch.minimum(rot, torch.pi - rot)

    # reset / step
    def reset(self) -> Observation:
        self._base_obs = self.env.reset()
        all_envs = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._reset_state(all_envs)
        return self._observe()

    def _reset_state(self, env_mask: torch.Tensor) -> None:
        self.remaining[env_mask] = 0
        self.prev_action[env_mask] = 0.0
        self.ep_return[env_mask] = 0.0
        self.ep_len[env_mask] = 0.0
        self.ep_frozen_steps[env_mask] = 0.0
        self._sample_episode_freeze(env_mask)
        self._starts = env_mask.float()
        if self.teammate_accel or self.own_accel:
            vel = torch.stack([a.state.vel for a in self.agents], dim=1)
            self.prev_vel[env_mask] = vel[env_mask]
        if self.prev_obs:
            self.prev_base[env_mask] = torch.stack(self._base_obs, dim=1)[env_mask]

    def step(self, action: torch.Tensor):
        # envs that finish get reset straight away, info has the finished episode
        action = action.clamp(-self.u_range, self.u_range)
        frozen = self.remaining > 0  # frozen during this step
        # the actual freeze. policy still picks an action, it just never gets applied
        applied = action.masked_fill(frozen.unsqueeze(-1), 0.0)
        base_obs, rews, dones, _ = self.env.step([applied[:, i] for i in range(self.n_agents)])

        fell = self.scenario.on_the_ground.clone().bool()
        success = self.env.world.is_overlapping(self.scenario.package, self.scenario.package.goal).clone().bool()
        reward = rews[0].clone()  # same team reward for everyone
        if self.beam_level_coef:
            reward = reward - self.beam_level_coef * self.beam_tilt()
        if self.success_bonus:
            reward = reward + self.success_bonus * success.float()
        # hitting the time limit isn't a real ending, so gae still bootstraps from the last value
        truncated = dones & ~fell & ~success

        self.prev_action = action  # commanded not applied, if you pushed and didn't move you're probably frozen
        self.ep_return += rews[0]
        self.ep_len += 1
        self.ep_frozen_steps += frozen.any(-1).float()
        self.remaining = (self.remaining - 1).clamp(min=0)
        self._maybe_start_freezes(frozen)

        self._base_obs = base_obs
        # need the last obs for the time limit bootstrap before the reset below overwrites it
        terminal_critic = self._critic_input(torch.stack(base_obs, dim=1), self.remaining > 0)
        info = {
            "frozen": frozen,
            "fell": fell & dones,
            "success": success & dones,
            "truncated": truncated,
            "terminal_critic": terminal_critic,
            "package_dist": self.package_dist(),  # before reset -> final distance
            "ep_return": self.ep_return.clone(),
            "ep_len": self.ep_len.clone(),
        }

        if dones.any():
            self._record_finished(dones, success, fell)
            for e in dones.nonzero(as_tuple=True)[0].tolist():
                self.env.reset_at(e, return_observations=False)
            self._base_obs = self.env.get_from_scenario(
                get_observations=True, get_rewards=False, get_infos=False, get_dones=False
            )[0]
            self._reset_state(dones)
        else:
            self._starts = torch.zeros(self.num_envs, device=self.device)
        return self._observe(), reward, dones, info

    # logging
    def _record_finished(self, dones, success, fell) -> None:
        d = dones
        self._finished["return"] += self.ep_return[d].tolist()
        self._finished["success"] += success[d].float().tolist()
        self._finished["fell"] += fell[d].float().tolist()
        self._finished["ep_len"] += self.ep_len[d].tolist()
        self._finished["frozen_frac"] += (self.ep_frozen_steps[d] / self.ep_len[d].clamp(min=1)).tolist()

    def pop_episode_stats(self) -> dict[str, list[float]]:
        out = self._finished
        self._finished = {k: [] for k in out}
        return out
