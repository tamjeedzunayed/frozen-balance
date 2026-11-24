# train + eval presets phase by phase (phases in PHASES)

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PHASES = {
    1: ["baseline", "baseline_freeze"],
    2: ["critic", "critic_mask"],
    3: ["full", "full_flag"],
    4: ["full_no_critic", "full_no_mask", "full_no_aux", "full_no_gru", "full_no_teammates",
        "full_no_freeze_training"],
}


def run(cmd: list[str], dry: bool) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, nargs="+", required=True, choices=sorted(PHASES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--total-frames", type=int, default=None, help="override training length")
    parser.add_argument("--episodes", type=int, default=200, help="evaluation episodes per (p, k) cell")
    parser.add_argument("--p", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--quick", action="store_true", help="tiny runs to test the pipeline")
    parser.add_argument("--skip-trained", action="store_true", help="don't retrain runs that have a model.pt")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--results-dir", default="results", help="where the plots go")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()

    py = sys.executable
    frames = 50_000 if args.quick else args.total_frames
    episodes = 16 if args.quick else args.episodes
    for phase in args.phase:
        for preset in PHASES[phase]:
            for seed in args.seeds:
                run_dir = Path(args.out_dir) / f"{preset}_s{seed}"
                train = [py, "-m", "freezemarl.train", "--preset", preset, "--seed", str(seed),
                         "--device", args.device, "--out-dir", args.out_dir]
                if frames:
                    train += ["--total-frames", str(frames)]
                if args.quick:
                    train += ["--num-envs", "32", "--save-every", "1000"]
                if not (args.skip_trained and (run_dir / "model.pt").exists()):
                    run(train, args.dry_run)
                evaluate = [py, "-m", "freezemarl.evaluate", str(run_dir), "--device", args.device,
                            "--episodes", str(episodes), "--p", *map(str, args.p), "--k", *map(str, args.k)]
                run(evaluate, args.dry_run)
    run([py, "-m", "freezemarl.plot", "--runs", args.out_dir, "--out", args.results_dir], args.dry_run)


if __name__ == "__main__":
    main()
