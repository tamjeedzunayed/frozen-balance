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
    "full_no_critic": "Full, no critic freeze info",
    "full_no_mask": "Full, no masked loss",
    "full_no_aux": "Full, no detection head",
    "full_no_gru": "Full without the GRU",
    "full_no_teammates": "Full, no teammate inputs",
    "full_no_freeze_training": "Full, no freeze training",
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
    "noteam_no_mask": "No GRU/teammates, no masked loss",
    "noteam_no_aux": "No GRU/teammates, no detection head",
    "noteam_no_prevact": "No GRU/teammates, no previous action",
    "critic_prevact": "critic + previous action",
    "noteam_anneal": "Best + learning-rate decay",
    "noteam_obsnorm": "Best + observation normalisation",
    "noteam_mb16": "Best + 16 minibatches",
    "noteam_h256": "Best + wider network (256)",
    "noteam_tanh": "Best + tanh-squashed actions",
    "noteam_lambda09": "Best + GAE lambda 0.9",
    "noteam_gamma095": "Best + gamma 0.95",
    "noteam_aux025": "Best, detection loss weight 0.25",
    "noteam_aux1": "Best, detection loss weight 1",
    "noteam_aux2": "Best, detection loss weight 2",
    "noteam_aux01": "Best, detection loss weight 0.1",
    "noteam_lr6e4": "Best, learning rate 6e-4",
    "noteam_lr1e3": "Best, learning rate 1e-3",
    "noteam_lambda098": "Best + GAE lambda 0.98",
    "noteam_ownaccel": "Best + own acceleration",
    "noteam_prevobs": "Best + previous observation",
    "noteam_bonus20": "Best + success bonus 20",
    "noteam_bonus50": "Best + success bonus 50",
    "noteam_bonus100": "Best + success bonus 100",
    "noteam_ent001": "Best + entropy bonus 0.001",
    "noteam_ent01": "Best + entropy bonus 0.01",
    "noteam_aux025_bonus50": "Best, detection weight 0.25 + success bonus 50",
    "noteam_time": "Best + time input",
    "noteam_bonus35": "Best + success bonus 35",
    "noteam_bonus70": "Best + success bonus 70",
    "baseline_freeze_bonus50": "MAPPO, retrained with freezes + success bonus 50",
    "critic_bonus50": "Freeze-aware critic + success bonus 50",
    "noteam_no_aux_bonus50": "Best without detection head + success bonus 50",
    "noteam_no_prevact_bonus50": "Best without previous action + success bonus 50",
    "baseline_freeze_prevact": "MAPPO, retrained with freezes + previous action",
    "baseline_freeze_prevact_bonus50": "MAPPO, retrained with freezes + previous action + bonus 50",
}


REFERENCE = "baseline_freeze"
# same colour for a method in every figure
FIXED_COLORS = {"baseline": "tab:blue", "critic": "tab:orange", "full": "tab:green", "full_flag": "tab:red",
                "full_no_gru": "tab:purple", "nogru_no_teammates": "black"}

# groups of related methods, one set of figures each
GROUPS = {
    "1_main": ("Main comparison", ["baseline", "baseline_freeze", "critic", "full", "full_flag"]),
    "2_no_gru": ("The full method with and without the GRU",
                 ["baseline_freeze", "critic", "full", "full_no_gru", "full_flag"]),
    "3_detection": ("Other ways to tell the policy about frozen teammates",
                    ["baseline_freeze", "full", "full_flag", "full_accel", "full_predflag"]),
    "4_gru_ablations": ("Full method (GRU), one part removed",
                        ["baseline_freeze", "full", "full_no_critic", "full_no_mask", "full_no_aux",
                         "full_no_teammates", "full_no_freeze_training"]),
    "5_nogru_ablations": ("Full method without the GRU, one part removed",
                          ["baseline_freeze", "full_no_gru", "nogru_no_critic", "nogru_no_mask", "nogru_no_aux",
                           "nogru_no_teammates"]),
    "6_nogru_more": ("Full method without the GRU, more variants",
                     ["baseline_freeze", "full_no_gru", "nogru_no_prevact", "nogru_no_freeze_training", "nogru_flag"]),
    "10_noteam_ablations": ("No GRU and no teammate inputs, one part removed",
                            ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_no_mask", "noteam_no_aux",
                             "noteam_no_prevact", "critic_prevact"]),
    "11_best_ppo": ("Best preset (no GRU, no teammates) with other PPO settings",
                    ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_anneal", "noteam_obsnorm",
                     "noteam_mb16", "noteam_h256"]),
    "12_best_ppo2": ("Best preset with settings from BenchMARL's MAPPO",
                     ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_tanh", "noteam_lambda09",
                      "noteam_gamma095"]),
    "13_best_aux_weight": ("Best preset with other detection-loss weights (default 0.5)",
                           ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_aux01", "noteam_aux025",
                            "noteam_aux1", "noteam_aux2"]),
    "14_best_lr_inputs": ("Best preset with a larger learning rate, lambda 0.98, or more own inputs",
                          ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_lr6e4", "noteam_lr1e3",
                           "noteam_lambda098", "noteam_ownaccel", "noteam_prevobs"]),
    "15_best_bonus": ("Best preset with a training bonus for reaching the goal",
                      ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_bonus20", "noteam_bonus35",
                       "noteam_bonus50", "noteam_bonus70", "noteam_bonus100", "baseline_freeze_bonus50"]),
    "18_bonus_parts": ("Success bonus 50 on the best preset, on parts of it, and on plain MAPPO",
                       ["baseline_freeze", "baseline_freeze_bonus50", "critic", "critic_bonus50",
                        "noteam_no_aux_bonus50", "noteam_no_prevact_bonus50", "noteam_bonus50"]),
    "19_mappo_prevact_bonus": ("Plain MAPPO with the previous action and the success bonus",
                               ["baseline_freeze", "baseline_freeze_bonus50", "baseline_freeze_prevact",
                                "baseline_freeze_prevact_bonus50"]),
    "16_best_entropy": ("Best preset with an entropy bonus (default 0)",
                        ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_ent001", "noteam_ent01"]),
    "17_best_latest": ("Best preset: success bonus, detection weight 0.25, both, time input",
                         ["baseline_freeze", "critic", "nogru_no_teammates", "noteam_aux025", "noteam_bonus50",
                          "noteam_aux025_bonus50", "noteam_time"]),
    "7_critic_training": ("critic with other training settings",
                          ["baseline_freeze", "critic", "critic_epochs10", "critic_vnorm", "critic_sepclip",
                           "critic_gamma995"]),
    "8_critic_reward": ("critic with other rewards or loss weights",
                        ["baseline_freeze", "critic", "critic_bonus", "critic_beam", "critic_beam005",
                         "critic_upweight"]),
    "9_critic_freezes": ("critic with other freeze settings in training",
                         ["baseline_freeze", "critic", "critic_mask", "critic_curriculum", "critic_hard"]),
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


def plot_metric(rows, methods, metric, x_key, xlabel, out_path: Path, title: str | None = None,
                reference: str | None = None) -> None:
    data = aggregate(rows, methods, metric, x_key)
    if not data:
        print(f"[plot] no data for {metric}")
        return
    ks = sorted({k for by_k in data.values() for k in by_k})
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4.6), sharey=True, squeeze=False)
    order = [m for m in (methods or LABELS) if m in data] + [m for m in data if m not in (methods or LABELS)]
    # other methods get the leftover colours
    free = iter(["tab:brown", "tab:pink", "tab:olive", "tab:cyan", "navy", "goldenrod", "magenta", "teal", "lime"])
    used = set(FIXED_COLORS.values())
    color_of = {}
    for m in order:
        if m == reference:
            color_of[m] = "0.45"
        elif m in FIXED_COLORS:
            color_of[m] = FIXED_COLORS[m]
        else:
            c = next(free)
            while c in used:
                c = next(free)
            used.add(c)
            color_of[m] = c
    for ax, k in zip(axes[0], ks):
        for method in order:
            pts = data[method].get(k)
            if not pts:
                continue
            xs, ms, cis, ns = zip(*pts)
            label = f"{LABELS.get(method, method)} (n={max(ns)})"
            if method == reference:  # thin grey dashed line, no band
                ax.plot(xs, ms, ls="--", lw=1.2, color=color_of[method], label=label + ", reference")
                continue
            ax.plot(xs, ms, marker="o", ms=4, color=color_of[method], label=label)
            ax.fill_between(xs, [m - c for m, c in zip(ms, cis)], [m + c for m, c in zip(ms, cis)],
                            color=color_of[method], alpha=0.12)
        ax.set_title(f"freeze length k = {k}")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(metric.replace("_", " "))
    # legend under the panels
    handles, labels = {}, []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in handles:
                handles[lab] = h
                labels.append(lab)
    rows = math.ceil(len(labels) / 3)
    fig.legend([handles[lab] for lab in labels], labels, loc="lower center", ncol=min(3, len(labels)), fontsize=9,
               frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06 * rows + 0.02, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--context", nargs="*", default=[],
                        help="more run folders whose runs are added to the figures (seeds pooled), but only to "
                             "groups that --runs already has methods for. For comparing a batch with methods "
                             "trained in an earlier one")
    parser.add_argument("--out", default="results")
    parser.add_argument("--methods", nargs="*", default=None, help="run names to include, in legend order")
    parser.add_argument("--metrics", nargs="*", default=["fell", "tilt_after_freeze", "recovery_steps"])
    args = parser.parse_args()

    rows = load_rows(Path(args.runs))
    own = {r["run_name"] for r in rows}
    # context runs only if --runs doesn't have them
    have_runs = {(r["run_name"], r["seed"]) for r in rows}
    rows += [r for d in args.context for r in load_rows(Path(d)) if (r["run_name"], r["seed"]) not in have_runs]
    if not rows:
        raise SystemExit(f"no eval.csv files under {args.runs}/ (run freezemarl.evaluate first)")
    out = Path(args.out)
    if args.methods:
        plot_set(rows, args.methods, args.metrics, out)
        return
    have = {r["run_name"] for r in rows}
    grouped = set()
    for name, (title, methods) in GROUPS.items():
        grouped.update(methods)
        main_methods = GROUPS["1_main"][1]
        # skip groups that only repeat the main figure
        adds = name == "1_main" or any(m in own and m not in main_methods for m in methods)
        if adds and sum(m in own for m in methods if m != REFERENCE) >= 2:
            plot_set(rows, [m for m in methods if m in have], args.metrics, out / name, title, REFERENCE)
    other = sorted(own - grouped)
    if other:
        plot_set(rows, ([REFERENCE] if REFERENCE in have else []) + other, args.metrics, out / "other",
                 "Other methods", REFERENCE)


def plot_set(rows, methods, metrics, out: Path, title: str | None = None, reference: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for main_metric in ("success", "progress"):
        plot_metric(rows, methods, main_metric, "p", "freeze probability p", out / f"{main_metric}_vs_p.png",
                    title, reference)
        plot_metric(rows, methods, main_metric, "frozen_frac", "fraction of steps with a robot frozen",
                    out / f"{main_metric}_vs_frozen_frac.png", title, reference)
    for metric in metrics:
        plot_metric(rows, methods, metric, "p", "freeze probability p", out / f"{metric}_vs_p.png", title, reference)


if __name__ == "__main__":
    main()
