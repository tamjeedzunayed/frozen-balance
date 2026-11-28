# train + eval presets phase by phase (phases in PHASES)

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PHASES = {
    1: ["baseline", "baseline_freeze"],
    2: ["critic", "critic_mask"],
    3: ["full", "full_flag"],
    4: ["full_no_critic", "full_no_mask", "full_no_aux", "full_no_gru", "full_no_teammates",
        "full_no_freeze_training"],
    5: ["critic_epochs10", "critic_vnorm", "critic_bonus", "critic_curriculum", "critic_hard", "critic_beam"],
    6: ["critic_sepclip", "critic_gamma995", "critic_upweight", "critic_beam005"],
    7: ["full_accel", "full_predflag"],
    8: ["nogru_no_critic", "nogru_no_mask", "nogru_no_aux", "nogru_no_teammates", "nogru_no_prevact",
        "nogru_no_freeze_training", "nogru_flag"],
    9: ["noteam_no_mask", "noteam_no_aux", "noteam_no_prevact", "critic_prevact"],
    10: ["noteam_anneal", "noteam_obsnorm", "noteam_mb16", "noteam_h256", "noteam_tanh", "noteam_lambda09",
         "noteam_gamma095"],
    11: ["noteam_aux025", "noteam_aux1", "noteam_aux2", "noteam_aux01"],
    12: ["noteam_lr6e4", "noteam_lr1e3", "noteam_lambda098", "noteam_ownaccel", "noteam_prevobs"],
    13: ["noteam_bonus20", "noteam_bonus50", "noteam_bonus100"],
    14: ["noteam_ent001", "noteam_ent01"],
    15: ["noteam_aux025_bonus50"],
    16: ["noteam_time"],
    17: ["noteam_bonus35", "noteam_bonus70", "baseline_freeze_bonus50"],
    18: ["critic_bonus50", "noteam_no_aux_bonus50", "noteam_no_prevact_bonus50"],
    19: ["baseline_freeze_prevact", "baseline_freeze_prevact_bonus50"],
}


def default_threads(jobs: int) -> int:
    physical = max(1, (os.cpu_count() or 2) // 2)  # assumes 2 hardware threads per core
    return max(1, physical // jobs)


def run_job(name: str, commands: list[list[str]], log_path: Path | None, threads: int | None, dry: bool) -> bool:
    env = dict(os.environ, PYTHONUNBUFFERED="1")  # so the log updates live
    if threads:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(threads)
    if dry:
        for cmd in commands:
            print("$ " + " ".join(cmd), flush=True)
        return True
    start = time.time()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[start] {name}  (log: {log_path})", flush=True)
    log = open(log_path, "w") if log_path is not None else None
    try:
        for cmd in commands:
            if log is None:
                print("$ " + " ".join(cmd), flush=True)
            else:
                log.write("$ " + " ".join(cmd) + "\n")
                log.flush()
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT if log else None)
            if result.returncode != 0:
                print(f"[FAILED] {name}: exit code {result.returncode} from {cmd[2]}", flush=True)
                return False
    finally:
        if log is not None:
            log.close()
    print(f"[done] {name} in {(time.time() - start) / 60:.1f} min", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, nargs="+", required=True, choices=sorted(PHASES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--presets", nargs="+", default=None, help="only run these presets from the chosen phases")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--jobs", type=int, default=1, help="how many (preset, seed) jobs run at the same time")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads per job (default: physical cores / jobs, or torch's default for 1 job)")
    parser.add_argument("--total-frames", type=int, default=None, help="override training length")
    parser.add_argument("--episodes", type=int, default=200, help="evaluation episodes per (p, k) cell")
    parser.add_argument("--p", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--quick", action="store_true", help="tiny runs to test the pipeline")
    parser.add_argument("--skip-trained", action="store_true", help="don't retrain runs that have a model.pt")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--results-dir", default="results", help="where the plots go")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args, train_extra = parser.parse_known_args()

    py = sys.executable
    frames = 50_000 if args.quick else args.total_frames
    episodes = 16 if args.quick else args.episodes
    threads = args.threads or (default_threads(args.jobs) if args.jobs > 1 else None)

    jobs = []
    for phase in args.phase:
        for preset in PHASES[phase]:
            if args.presets and preset not in args.presets:
                continue
            for seed in args.seeds:
                name = f"{preset}_s{seed}"
                run_dir = Path(args.out_dir) / name
                commands = []
                train = [py, "-m", "freezemarl.train", "--preset", preset, "--seed", str(seed),
                         "--device", args.device, "--out-dir", args.out_dir, *train_extra]
                if frames:
                    train += ["--total-frames", str(frames)]
                if args.quick:
                    train += ["--num-envs", "32", "--save-every", "1000"]
                if not (args.skip_trained and (run_dir / "model.pt").exists()):
                    commands.append(train)
                commands.append([py, "-m", "freezemarl.evaluate", str(run_dir), "--device", args.device,
                                 "--episodes", str(episodes), "--p", *map(str, args.p), "--k", *map(str, args.k)])
                log_path = Path(args.out_dir) / "logs" / f"{name}.log" if args.jobs > 1 else None
                jobs.append((name, commands, log_path))

    if args.jobs > 1:
        print(f"{len(jobs)} jobs, {args.jobs} at a time, {threads} CPU threads each", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        ok = list(pool.map(lambda j: run_job(*j, threads, args.dry_run), jobs))

    failed = [name for (name, _, _), good in zip(jobs, ok) if not good]
    run_job("plot", [[py, "-m", "freezemarl.plot", "--runs", args.out_dir, "--out", args.results_dir]],
            None, None, args.dry_run)
    if failed:
        raise SystemExit(f"{len(failed)} job(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
