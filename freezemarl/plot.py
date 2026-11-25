# python -m freezemarl.plot --runs runs --out results

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "baseline": "Baseline (trained without freezes)",
    "baseline_freeze": "Baseline (retrained with freezes)",
    "critic": "+ freeze-aware critic",
    "critic_mask": "+ critic + loss masking",
    "full": "Full method",
    "full_flag": "Full + true flag (upper bound)",
    "critic_epochs10": "critic + 10 PPO epochs",
    "critic_vnorm": "critic + value normalisation",
    "critic_bonus": "critic + success bonus",
    "critic_curriculum": "critic + freeze curriculum",
    "critic_hard": "critic + harder freezes (p up to 0.4)",
    "critic_beam": "critic + beam-level penalty",
    "critic_sepclip": "critic + separate gradient clipping",
    "critic_gamma995": "critic + gamma 0.995",
    "critic_upweight": "critic + upweight freeze steps",
    "critic_beam005": "critic + small beam-level penalty",
    "full_accel": "Full + teammate acceleration",
    "full_predflag": "Full + predicted teammate flag",
    "nogru_no_critic": "No GRU, no critic freeze info",
    "nogru_no_mask": "No GRU, no masked loss",
    "nogru_no_aux": "No GRU, no detection head",
    "nogru_no_teammates": "No GRU, no teammate inputs",
    "nogru_no_prevact": "No GRU, no previous action",
    "nogru_no_freeze_training": "No GRU, no freeze training",
    "nogru_flag": "No GRU + true teammate flag",
}


def load_rows(runs_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(runs_dir.glob("*/eval.csv")):
        with open(path) as f:
            rows += list(csv.DictReader(f))
    return rows


def mean_ci(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = sum(values) / n
    if n < 2:
        return m, 0.0
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def aggregate(rows, methods, metric, x_key):
    # {method: {k: [(x, mean, ci, n_seeds)]}}
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if methods and r["run_name"] not in methods:
            continue
        if r.get(metric, "") in ("", None):
            continue
        groups[r["run_name"]][int(r["k"])][float(r["p"])].append((float(r[metric]), float(r[x_key])))
    out: dict = {}
    for method, by_k in groups.items():
        out[method] = {}
        for k, by_p in by_k.items():
            pts = []
            for p in sorted(by_p):
                vals = [v for v, _ in by_p[p]]
                xs = [x for _, x in by_p[p]]
                m, ci = mean_ci(vals)
                pts.append((sum(xs) / len(xs), m, ci, len(vals)))
            out[method][k] = pts
    return out


def plot_metric(rows, methods, metric, x_key, xlabel, out_path: Path) -> None:
    data = aggregate(rows, methods, metric, x_key)
    if not data:
        print(f"[plot] no data for {metric}")
        return
    ks = sorted({k for by_k in data.values() for k in by_k})
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), sharey=True, squeeze=False)
    order = [m for m in (methods or LABELS) if m in data] + [m for m in data if m not in (methods or LABELS)]
    for ax, k in zip(axes[0], ks):
        for method in order:
            pts = data[method].get(k)
            if not pts:
                continue
            xs, ms, cis, ns = zip(*pts)
            label = f"{LABELS.get(method, method)} (n={max(ns)})"
            ax.plot(xs, ms, marker="o", label=label)
            ax.fill_between(xs, [m - c for m, c in zip(ms, cis)], [m + c for m, c in zip(ms, cis)], alpha=0.2)
        ax.set_title(f"freeze length k = {k}")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(metric.replace("_", " "))
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results")
    parser.add_argument("--methods", nargs="*", default=None, help="run names to include, in legend order")
    parser.add_argument("--metrics", nargs="*", default=["fell", "tilt_after_freeze", "recovery_steps"])
    args = parser.parse_args()

    rows = load_rows(Path(args.runs))
    if not rows:
        raise SystemExit(f"no eval.csv files under {args.runs}/ (run freezemarl.evaluate first)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for main_metric in ("success", "progress"):
        plot_metric(rows, args.methods, main_metric, "p", "freeze probability p", out / f"{main_metric}_vs_p.png")
        plot_metric(rows, args.methods, main_metric, "frozen_frac", "fraction of steps with a robot frozen",
                    out / f"{main_metric}_vs_frozen_frac.png")
    for metric in args.metrics:
        plot_metric(rows, args.methods, metric, "p", "freeze probability p", out / f"{metric}_vs_p.png")


if __name__ == "__main__":
    main()
