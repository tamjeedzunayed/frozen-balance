# save / load runs

from __future__ import annotations

from pathlib import Path

import torch

from .config import Config
from .networks import Actor, CentralCritic


def run_dir_for(cfg: Config) -> Path:
    return Path(cfg.out_dir) / f"{cfg.run_name}_s{cfg.seed}"


def build_models(cfg: Config, env, device) -> tuple[Actor, CentralCritic]:
    actor = Actor(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        hidden=cfg.hidden,
        teammate_dim=env.team_dim,
        recurrent=cfg.recurrent,
        aux_head=cfg.aux_freeze_head,
        init_log_std=cfg.init_log_std,
        pred_flag=getattr(cfg, "pred_flag", False),
        obs_norm=getattr(cfg, "obs_norm", False),
        tanh_actions=getattr(cfg, "tanh_actions", False),
        act_scale=env.u_range,
    ).to(device)
    critic = CentralCritic(env.critic_dim, cfg.hidden, obs_norm=getattr(cfg, "obs_norm", False)).to(device)
    return actor, critic


def save_checkpoint(path: Path, cfg: Config, env, actor, critic, frames: int) -> None:
    torch.save(
        {
            "config": cfg.to_json(),
            "frames": frames,
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
        },
        path,
    )


def load_checkpoint(path: str | Path, env_factory, device="cpu"):
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config.from_json(ckpt["config"])
    env = env_factory(cfg)
    actor, critic = build_models(cfg, env, device)
    actor.load_state_dict(ckpt["actor"])
    critic.load_state_dict(ckpt["critic"])
    actor.eval()
    critic.eval()
    return cfg, env, actor, critic
