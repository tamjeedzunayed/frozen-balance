# batch 09 figures: figures.py <traj folder> [prevact_explore output]
import csv, glob, os, re, statistics as st, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("experiments/09_mappo_prevact/figures")
OUT.mkdir(parents=True, exist_ok=True)
NO, YES, REF, GRID, INK2 = "#2a78d6", "#eb6834", "#8a8984", "#e6e6e3", "#52514e"
# colour = bonus, dashed = no prev action
CELLS = [  # label, preset, runs, colour, line style
    ("MAPPO", "baseline_freeze", [f"runs_12M/baseline_freeze_s{s}" for s in range(10)], NO, "--"),
    ("+ bonus", "baseline_freeze_bonus50", [f"runs_24M/baseline_freeze_bonus50_s{s}" for s in range(10)], YES, "--"),
    ("+ prev action", "baseline_freeze_prevact", [f"runs_12M/baseline_freeze_prevact_s{s}" for s in range(10)], NO, "-"),
    ("+ prev action + bonus", "baseline_freeze_prevact_bonus50",
     [f"runs_12M/baseline_freeze_prevact_bonus50_s{s}" for s in range(10)], YES, "-"),
]
BEST_B = ("Best + bonus", "noteam_bonus50", [f"runs_12M/noteam_bonus50_s{s}" for s in range(15)], REF, ":")
PS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)


def style(ax):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def eval_rows(run):
    run = Path(run)
    f = run / "snapshots" / "eval_12M.csv" if "runs_24M" in run.parts else run / "eval.csv"
    return list(csv.DictReader(open(f)))


def by_p(run):
    rows = eval_rows(run)
    return [st.mean(float(r["success"]) for r in rows if float(r["p"]) == p) for p in PS]


# 1. success vs p
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(PS))
for label, _, runs, col, ls in CELLS + [BEST_B]:
    m = np.mean([by_p(r) for r in runs], axis=0)
    ax.plot(x, m, color=col, ls=ls, lw=2, marker="o", ms=4, label=f"{label} ({len(runs)} seeds)")
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_xticks(x, [f"{p:g}" for p in PS])
ax.set_xlabel("freeze probability p (mean over k = 5, 10, 20)"); ax.set_ylabel("success (12M, mean over seeds)")
ax.set_ylim(0, 0.65); style(ax)
ax.set_title("Plain MAPPO retrained with freezes: only previous action + bonus together helps", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(OUT / "success_vs_p.png", dpi=130); plt.close(fig)

# 2. per-seed success, p > 0 and p = 0
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
for ax, key, title in ((axes[0], "p>0", "success over p > 0"), (axes[1], "p=0", "success at p = 0")):
    for i, (label, _, runs, col, ls) in enumerate(CELLS + [BEST_B]):
        vals = []
        for r in runs:
            rows = eval_rows(r)
            vals.append(st.mean(float(x["success"]) for x in rows if float(x["p"]) > 0) if key == "p>0"
                        else [float(x["success"]) for x in rows if float(x["p"]) == 0][0])
        jit = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(i + jit, vals, s=22, color=col, alpha=0.85, edgecolor="white", lw=0.6,
                   marker="o" if ls == "-" else ("s" if ls == "--" else "D"))
        ax.plot([i - 0.25, i + 0.25], [st.mean(vals)] * 2, color="#0b0b0b", lw=1.4)
    ax.set_xticks(range(5), ["MAPPO", "+ bonus", "+ prev\naction", "+ prev action\n+ bonus", "Best +\nbonus"], fontsize=8)
    ax.set_title(title, fontsize=9, loc="left"); style(ax)
axes[0].set_ylabel("success (12M), one dot per seed")
fig.suptitle("With both, every seed is above every plain MAPPO seed (squares = no previous action, diamonds = Best + bonus)", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "seeds_12M.png", dpi=130); plt.close(fig)

# 3. steering over training (snapshots)
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
snap_runs = {"MAPPO": [f"runs_24M/baseline_freeze_s{s}" for s in range(3)]}
for ax, (label, _, runs, col, ls) in zip(axes, CELLS):
    runs = snap_runs.get(label, runs)
    curves = []
    for d in runs:
        rows = [r for r in csv.DictReader(open(Path(d) / "snapshot_p0.csv")) if int(r["frames"]) <= 12e6]
        fx = [int(r["frames"]) / 1e6 for r in rows]; fy = [float(r["slope"]) for r in rows]
        ax.plot(fx, fy, color=col, lw=0.8, alpha=0.45, ls=ls)
        curves.append(fy)
    ax.plot(fx, np.mean(curves, axis=0), color=col, lw=2.4, ls=ls)
    ax.set_title(f"{label} ({len(runs)} seeds)", fontsize=9, loc="left"); ax.set_xlabel("training frames (M)"); style(ax)
axes[0].set_ylabel("steering at p = 0\n(travel direction per degree to goal)"); axes[0].set_ylim(-0.1, 1.0)
fig.suptitle("Steering during training (thin: seeds, thick: mean). With the previous action it comes by 4.5M; "
             "with the bonus as well it keeps rising", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "steering_over_training.png", dpi=130); plt.close(fig)

# 4. lined up vs height still to climb (p = 0 recordings)
tdir = sys.argv[1]
H = [0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.12]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for label, preset, runs, col, ls in CELLS + [BEST_B]:
    win = {h: [] for h in H}
    for f in glob.glob(os.path.join(tdir, f"{preset}_s*_p0.npz")):
        d = np.load(f); e = d["end_step"]; g = d["goal"]
        for i in range(len(e)):
            pk = d["pkg"][:int(e[i]), i]; dyr = g[i, 1] - pk[:, 1]
            for h in H:
                idx = np.nonzero(dyr <= h)[0]
                win[h].append(bool(len(idx)) and abs(pk[idx[0], 0] - g[i, 0]) < 0.1)
    y = [np.mean(win[h]) for h in H]
    ax.plot(H, y, color=col, ls=ls, lw=2, marker="o", ms=3.5, label=label)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.invert_xaxis(); ax.set_xlim(0.63, 0.08)
ax.set_xlabel("height still to climb to the goal"); ax.set_ylabel("share of episodes within 0.1 sideways of the goal")
ax.set_title("p = 0: with both, the package is lined up more often from mid-climb on", fontsize=10, loc="left"); style(ax)
fig.tight_layout(); fig.savefig(OUT / "lined_up_vs_height.png", dpi=130); plt.close(fig)

# 5. noise carry and spread (from prevact_explore.py output)
if len(sys.argv) > 2:
    pat = re.compile(r"(runs_\w+)/(\w+)_s(\d+)/snapshots/model_(\d+)\.pt\s+std ([\d.]+)\s+carry x (\S+) y (\S+)\s+"
                     r"spread@0.3 ([\d.]+) spread@0.6 ([\d.]+)")
    rec = {}
    for line in open(sys.argv[2]):
        m = pat.search(line)
        if m:
            rec.setdefault(m.group(2), {}).setdefault(int(m.group(4)), []).append(
                (float(m.group(6)), float(m.group(9))))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for label, preset, _, col, ls in CELLS:
        if preset not in rec: continue
        fr = sorted(rec[preset]); xm = [f / 1e6 for f in fr]
        sp = [np.mean([v[1] for v in rec[preset][f]]) for f in fr]
        axes[1].plot(xm, sp, color=col, ls=ls, lw=2, marker="o", ms=4, label=label)
        if "prev" in label:
            cg = [np.mean([v[0] for v in rec[preset][f]]) for f in fr]
            axes[0].plot(xm, cg, color=col, ls=ls, lw=2, marker="o", ms=4, label=label)
    axes[0].set_ylabel("carry gain, sideways\n(share of last step's noise repeated)"); axes[0].set_ylim(0, 1)
    axes[1].set_ylabel("spread of the package's sideways position\nafter climbing 0.6 (same layout, new noise)")
    for ax in axes:
        ax.set_xlabel("training frames (M)"); style(ax); ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Does the previous-action input carry exploration noise forward?", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / "noise_carry.png", dpi=130); plt.close(fig)
print("figures in", OUT)
