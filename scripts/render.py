# gif of one rollout, frozen robot in orange
# python scripts/render.py runs/baseline_s0 --p 0.05 --k 20

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from freezemarl.checkpoint import build_models, load_checkpoint  # noqa: E402
from freezemarl.config import Config  # noqa: E402
from freezemarl.evaluate import gap_to_beam  # noqa: E402
from freezemarl.freeze_env import FrozenBalance  # noqa: E402

ORANGE = (0.88, 0.48, 0.18)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", help="run folder or model.pt")
    parser.add_argument("--untrained", action="store_true", help="use a freshly initialised policy")
    parser.add_argument("--p", type=float, default=0.05)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=None, help="output .gif (default: <run>/rollout_p<p>_k<k>.gif)")
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    import imageio.v2 as imageio

    def factory(cfg):
        cfg.device = "cpu"
        return FrozenBalance.from_config(cfg, num_envs=1, seed=args.seed)

    if args.untrained:
        cfg = Config(run_name="untrained")
        env = factory(cfg)
        actor, _ = build_models(cfg, env, "cpu")
        out = Path(args.out or f"rollout_untrained_p{args.p}_k{args.k}.gif")
    else:
        if not args.run:
            parser.error("give a run folder, or --untrained")
        cfg, env, actor, _ = load_checkpoint(args.run, factory, "cpu")
        run_dir = Path(args.run) if Path(args.run).is_dir() else Path(args.run).parent
        out = Path(args.out or run_dir / f"rollout_p{args.p}_k{args.k}.gif")

    env.set_freeze_distribution(args.p, args.p, (args.k,))
    ob = env.reset()
    A = env.n_agents
    normal_colors = [a.color for a in env.agents]
    h = actor.initial_state(A, "cpu")
    frames = []
    with torch.no_grad():
        for t in range(env.max_steps):
            for i, agent in enumerate(env.agents):
                agent.color = ORANGE if bool(ob.frozen[0, i]) else normal_colors[i]
            frames.append(env.env.render(mode="rgb_array", env_index=0))
            team = ob.team.reshape(A, A - 1, -1) if ob.team is not None else None
            dist, _, h = actor.step(ob.obs.reshape(A, -1), team, h, ob.starts.repeat_interleave(A))
            gaps = " ".join(f"{g:.3f}" for g in gap_to_beam(env)[0].tolist())
            print(f"t={t:3d} frozen={ob.frozen[0].int().tolist()} gap_to_beam=[{gaps}]")
            ob, _, done, info = env.step(dist.mean.view(1, A, -1))
            if done.any():
                outcome = "reached the goal" if info["success"].any() else "fell" if info["fell"].any() else "ran out of time"
                print(f"episode ended at t={t + 1}: {outcome}")
                break
    imageio.mimsave(out, frames, duration=1000 / args.fps)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
