# all settings + presets

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class Config:
    # all the settings for a run, one Config = one run
    # gets saved as config.json with the model, presets below just change a few fields

    # run
    run_name: str = "debug"
    seed: int = 0
    device: str = "cpu"
    out_dir: str = "runs"

    # env
    n_agents: int = 3  # vmas default, with 4 freezes barely matter
    package_mass: float = 5.0  # raise to make freezes hurt more
    max_steps: int = 400  # 200 was too short
    num_envs: int = 128  # parallel environments per rollout

    # freezes in training: p ~ U[train_p_min, train_p_max], k from train_k_choices
    train_p_min: float = 0.0
    train_p_max: float = 0.0
    train_k_choices: tuple[int, ...] = (5, 10, 20)
    # ramp train_p_max up from 0 over this fraction of training (0 = off)
    freeze_curriculum: float = 0.0
    max_frozen: int = 1  # max robots frozen at once

    # policy inputs
    teammate_obs: bool = False  # teammate list (change 3)
    teammate_flag: bool = False  # backup 1
    prev_action_obs: bool = False  # own previous action
    teammate_accel: bool = False  # teammate accel in the list
    own_accel: bool = False  # own accel as input
    prev_obs: bool = False  # prev obs as input
    time_obs: bool = False  # elapsed fraction as input
    pred_flag: bool = False  # predict the teammate flag instead of using the true one

    # model
    hidden: int = 128
    recurrent: bool = False  # gru (change 3)

    # changes
    critic_freeze_info: bool = False  # change 1
    mask_frozen_loss: bool = False  # change 2
    aux_freeze_head: bool = False  # change 3: aux freeze head
    aux_coef: float = 0.5
    beam_level_coef: float = 0.0  # backup 2: tilt penalty
    success_bonus: float = 0.0  # extra reward for reaching the goal

    # ppo
    total_frames: int = 6_000_000  # total env steps
    rollout_len: int = 100  # steps per env per rollout
    lr: float = 3e-4
    reward_scale: float = 0.1  # balance reward is 100x distance
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    minibatches: int = 4
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    init_log_std: float = -0.5
    value_norm: bool = False  # value normalisation (mappo paper)
    separate_clip: bool = False  # separate grad clipping for actor / critic
    freeze_upweight: float = 0.0  # upweight policy loss when a teammate is frozen
    lr_anneal: bool = False  # lr -> 0 linearly
    obs_norm: bool = False  # running norm on actor obs and critic input
    tanh_actions: bool = False  # tanh instead of env clipping

    # logging
    log_every: int = 1  # rollouts
    save_every: int = 50  # rollouts
    # also save a snapshot every this many frames (0 = off)
    snapshot_frames: int = 0

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Config":
        data = json.loads(text)
        data["train_k_choices"] = tuple(data["train_k_choices"])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


# presets

_FREEZE_TRAINING = dict(train_p_min=0.0, train_p_max=0.2)
_CRITIC = dict(**_FREEZE_TRAINING, critic_freeze_info=True)
# full method, all 3 changes + training with freezes
_FULL = dict(
    **_FREEZE_TRAINING,
    critic_freeze_info=True,
    mask_frozen_loss=True,
    teammate_obs=True,
    prev_action_obs=True,
    recurrent=True,
    aux_freeze_head=True,
)

_NOGRU = {**_FULL, "recurrent": False}
_NOTEAM = {**_NOGRU, "teammate_obs": False}  # = nogru_no_teammates, "best" in the report

PRESETS: dict[str, dict] = {
    # baselines
    "baseline": dict(),  # no freezes in training
    "baseline_freeze": dict(**_FREEZE_TRAINING),  # trained with freezes
    # cheap changes first
    "critic": dict(**_CRITIC),
    "critic_mask": dict(**_FREEZE_TRAINING, critic_freeze_info=True, mask_frozen_loss=True),
    # full method
    "full": dict(**_FULL),
    # backup 1 / upper bound: true flag
    "full_flag": dict(**_FULL, teammate_flag=True),
    # ablations
    "full_no_critic": {**_FULL, "critic_freeze_info": False},
    "full_no_mask": {**_FULL, "mask_frozen_loss": False},
    "full_no_aux": {**_FULL, "aux_freeze_head": False},
    "full_no_gru": {**_FULL, "recurrent": False},
    "full_no_teammates": {**_FULL, "teammate_obs": False},
    "full_no_freeze_training": {**_FULL, "train_p_min": 0.0, "train_p_max": 0.0},
    # other stuff on top of critic (full didn't beat baseline_freeze)
    "critic_epochs10": {**_CRITIC, "ppo_epochs": 10},  # more PPO passes over each rollout
    "critic_vnorm": {**_CRITIC, "value_norm": True},  # value normalisation
    "critic_bonus": {**_CRITIC, "success_bonus": 20.0},  # reward for actually reaching the goal
    "critic_curriculum": {**_CRITIC, "freeze_curriculum": 0.5},  # ramp freezes up over the first half
    "critic_hard": {**_CRITIC, "train_p_max": 0.4},  # train on more freezes than evaluated
    "critic_beam": {**_CRITIC, "beam_level_coef": 0.25},  # backup 2: keep the beam level
    "critic_sepclip": {**_CRITIC, "separate_clip": True},  # value loss can't shrink the policy's update
    "critic_gamma995": {**_CRITIC, "gamma": 0.995},  # longer horizon
    "critic_upweight": {**_CRITIC, "freeze_upweight": 2.0},  # learn more from steps with a teammate frozen
    "critic_beam005": {**_CRITIC, "beam_level_coef": 0.05},  # 0.25 was too cautious
    # full_flag beat baseline_freeze at 12M but full didn't. try without the true flag
    "full_accel": {**_FULL, "teammate_accel": True},
    "full_predflag": {**_FULL, "teammate_accel": True, "teammate_flag": True, "pred_flag": True},
    # full_no_gru was best at 12M, take one part out at a time
    "nogru_no_critic": {**_NOGRU, "critic_freeze_info": False},
    "nogru_no_mask": {**_NOGRU, "mask_frozen_loss": False},
    "nogru_no_aux": {**_NOGRU, "aux_freeze_head": False},
    "nogru_no_teammates": {**_NOGRU, "teammate_obs": False},
    "nogru_no_prevact": {**_NOGRU, "prev_action_obs": False},
    "nogru_no_freeze_training": {**_NOGRU, "train_p_min": 0.0, "train_p_max": 0.0},
    "nogru_flag": {**_NOGRU, "teammate_flag": True},
    # nogru_no_teammates was best at 12M, which part matters?
    "noteam_no_mask": {**_NOTEAM, "mask_frozen_loss": False},
    "noteam_no_aux": {**_NOTEAM, "aux_freeze_head": False},
    "noteam_no_prevact": {**_NOTEAM, "prev_action_obs": False},
    "critic_prevact": {**_CRITIC, "prev_action_obs": True},
    # still going up at 12M, generic ppo stuff:
    "noteam_anneal": {**_NOTEAM, "lr_anneal": True},
    "noteam_obsnorm": {**_NOTEAM, "obs_norm": True},
    "noteam_mb16": {**_NOTEAM, "minibatches": 16},
    "noteam_h256": {**_NOTEAM, "hidden": 256},
    # benchmarl mappo settings for vmas (gamma 0.95 not 0.9, episodes are 400 steps)
    "noteam_tanh": {**_NOTEAM, "tanh_actions": True},
    "noteam_lambda09": {**_NOTEAM, "gae_lambda": 0.9},
    "noteam_gamma095": {**_NOTEAM, "gamma": 0.95},
    # aux head only helps with prev action, try other weights
    "noteam_aux025": {**_NOTEAM, "aux_coef": 0.25},
    "noteam_aux1": {**_NOTEAM, "aux_coef": 1.0},
    "noteam_aux2": {**_NOTEAM, "aux_coef": 2.0},
    "noteam_aux01": {**_NOTEAM, "aux_coef": 0.1},  # added after phase 11
    # lr anneal hurt, try bigger lr. lambda 0.98. own accel / prev obs as inputs
    "noteam_lr6e4": {**_NOTEAM, "lr": 6e-4},
    "noteam_lr1e3": {**_NOTEAM, "lr": 1e-3},
    "noteam_lambda098": {**_NOTEAM, "gae_lambda": 0.98},
    "noteam_ownaccel": {**_NOTEAM, "own_accel": True},
    "noteam_prevobs": {**_NOTEAM, "prev_obs": True},
    # most fails time out right next to the goal, reward barely pays for the last bit
    "noteam_bonus20": {**_NOTEAM, "success_bonus": 20.0},
    "noteam_bonus50": {**_NOTEAM, "success_bonus": 50.0},
    "noteam_bonus100": {**_NOTEAM, "success_bonus": 100.0},
    # entropy bonus, action std is ~0.07 by 24M
    "noteam_ent001": {**_NOTEAM, "entropy_coef": 0.001},
    "noteam_ent01": {**_NOTEAM, "entropy_coef": 0.01},
    # bonus 50 + aux 0.25
    "noteam_aux025_bonus50": {**_NOTEAM, "aux_coef": 0.25, "success_bonus": 50.0},
    # elapsed time as input (most fails are timeouts)
    "noteam_time": {**_NOTEAM, "time_obs": True},
    # bonus size, and bonus on plain mappo
    "noteam_bonus35": {**_NOTEAM, "success_bonus": 35.0},
    "noteam_bonus70": {**_NOTEAM, "success_bonus": 70.0},
    "baseline_freeze_bonus50": dict(**_FREEZE_TRAINING, success_bonus=50.0),
    # bonus doesn't help plain mappo but helps the best preset, which part does it need?
    "critic_bonus50": {**_CRITIC, "success_bonus": 50.0},
    "noteam_no_aux_bonus50": {**_NOTEAM, "aux_freeze_head": False, "success_bonus": 50.0},
    "noteam_no_prevact_bonus50": {**_NOTEAM, "prev_action_obs": False, "success_bonus": 50.0},
    # bonus only works with prev action, does prev action do the same for plain mappo?
    "baseline_freeze_prevact": dict(**_FREEZE_TRAINING, prev_action_obs=True),
    "baseline_freeze_prevact_bonus50": dict(**_FREEZE_TRAINING, prev_action_obs=True, success_bonus=50.0),
}


def _parse_bool(text: str) -> bool:
    if text.lower() in ("1", "true", "yes", "y"):
        return True
    if text.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {text!r}")


def add_config_args(parser: argparse.ArgumentParser) -> None:
    # one --flag per config field
    for f in dataclasses.fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            parser.add_argument(flag, type=_parse_bool, default=None, metavar="BOOL")
        elif f.name == "train_k_choices":
            parser.add_argument(flag, type=int, nargs="+", default=None)
        else:
            kind = {"int": int, "float": float, "str": str}[str(f.type)]
            parser.add_argument(flag, type=kind, default=None)


def config_from_args(args: argparse.Namespace) -> Config:
    # defaults < preset < command line
    overrides: dict = {}
    preset = getattr(args, "preset", None)
    if preset:
        if preset not in PRESETS:
            raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        overrides.update(PRESETS[preset])
        overrides.setdefault("run_name", preset)
    for f in dataclasses.fields(Config):
        value = getattr(args, f.name, None)
        if value is not None:
            overrides[f.name] = tuple(value) if f.name == "train_k_choices" else value
    return Config(**overrides)
