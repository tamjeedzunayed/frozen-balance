# batch 08 figures: figures.py <traj folder>
import csv, glob, os, statistics as st, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("experiments/08_bonus_on_mappo/figures")
NO, YES = "#2a78d6", "#eb6834"  # without / with the success bonus
GRID = "#e6e6e3"

def style(ax):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

# 1. steering over training
def snap(d, key):
    rows = list(csv.DictReader(open(Path(d) / "snapshot_p0.csv")))
    return [int(r["frames"]) / 1e6 for r in rows], [float(r[key]) for r in rows]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, gridspec_kw={"width_ratios": [1, 1, 0.45]})
for ax, (title, runs, col) in zip(axes, [
        ("MAPPO retrained with freezes (3 seeds)", [f"runs_24M/baseline_freeze_s{s}" for s in range(3)], NO),
        ("MAPPO retrained with freezes + bonus 50 (10 seeds)", [f"runs_24M/baseline_freeze_bonus50_s{s}" for s in range(10)], YES)]):
    for d in runs:
        x, y = snap(d, "slope"); ax.plot(x, y, color=col, lw=1.2, alpha=0.75)
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel("training frames (millions)"); style(ax)
    ax.axvline(12, color="#9a9a96", lw=0.8, ls=":")
ax = axes[2]
for d, ls in (("runs_6M_snap/nogru_no_teammates_s0", "-"), ("runs_6M_snap/noteam_bonus50_s0", "--")):
    x, y = snap(d, "slope"); ax.plot(x, y, color=NO if ls == "-" else YES, lw=1.6, ls=ls, label="Best" if ls == "-" else "Best + bonus 50")
ax.set_title("With previous action (seed 0)", fontsize=9, loc="left"); ax.set_xlabel("frames (M)"); style(ax)
ax.legend(fontsize=7, frameon=False, loc="lower right")
axes[0].set_ylabel("steering at p = 0\n(direction of travel per degree to the goal)")
axes[0].set_ylim(-0.1, 0.9)
fig.suptitle("Steering during training: the bonus runs swing more, and some seeds stay low for a long time", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "steering_over_training.png", dpi=130); plt.close(fig)

# 2. per-seed p=0 success at 12M, with and without the bonus
def p0(d):
    for r in csv.DictReader(open(d)):
        if float(r["p"]) == 0: return float(r["success"])
pairs = [("MAPPO, retrained\nwith freezes", [f"runs_12M/baseline_freeze_s{s}/eval.csv" for s in range(10)],
          [f"runs_24M/baseline_freeze_bonus50_s{s}/snapshots/eval_12M.csv" for s in range(10)]),
         ("+ freeze-aware\ncritic", glob.glob("runs_12M/critic_s*/eval.csv"), glob.glob("runs_12M/critic_bonus50_s*/eval.csv")),
         ("Best without\nprevious action", glob.glob("runs_12M/noteam_no_prevact_s*/eval.csv"), glob.glob("runs_12M/noteam_no_prevact_bonus50_s*/eval.csv")),
         ("Best (with\nprevious action)", glob.glob("runs_12M/nogru_no_teammates_s*/eval.csv"), glob.glob("runs_12M/noteam_bonus50_s*/eval.csv"))]
fig, ax = plt.subplots(figsize=(8.2, 4.2))
rng = np.random.default_rng(0)
for i, (label, a, b) in enumerate(pairs):
    for j, (files, col) in enumerate(((a, NO), (b, YES))):
        v = [p0(f) for f in files]; x = i * 2.6 + j
        ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=22, color=col, alpha=0.8, edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([x - 0.3, x + 0.3], [st.mean(v)] * 2, color="#3d3d3a", lw=2, zorder=4)
        ax.text(x, 0.02, f"n={len(v)}", ha="center", fontsize=7, color="#6b6b67")
ax.set_xticks([i * 2.6 + 0.5 for i in range(len(pairs))]); ax.set_xticklabels([p[0] for p in pairs], fontsize=8)
ax.set_ylabel("success at p = 0 (one dot per seed, 12M frames)"); ax.set_ylim(0, 0.85); style(ax); ax.grid(axis="x", visible=False)
ax.scatter([], [], color=NO, s=22, label="without bonus"); ax.scatter([], [], color=YES, s=22, label="with success bonus 50")
ax.plot([], [], color="#3d3d3a", lw=2, label="mean"); ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)
ax.set_title("The bonus clearly raises the mean only when the policy also sees its previous action", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(OUT / "seeds_p0_12M.png", dpi=130); plt.close(fig)

# 3. lined up mid-climb vs late, with and without the bonus
tdir = sys.argv[1]
def lined(p, hs=(0.4, 0.12)):
    win = {h: [] for h in hs}
    for f in glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz")):
        d = np.load(f)
        for i in range(len(d["end_step"])):
            n = int(d["end_step"][i]); pk = d["pkg"][:n, i]; g = d["goal"][i]; dyr = g[1] - pk[:, 1]
            for h in hs:
                idx = np.nonzero(dyr <= h)[0]; win[h].append(bool(len(idx)) and abs(pk[idx[0], 0] - g[0]) < 0.1)
    return [np.mean(win[h]) for h in hs]
sets = [("MAPPO, retrained with freezes", "baseline_freeze", "baseline_freeze_bonus50"),
        ("+ freeze-aware critic", "critic", "critic_bonus50"),
        ("Best without previous action", "noteam_no_prevact", "noteam_no_prevact_bonus50"),
        ("Best (with previous action)", "nogru_no_teammates", "noteam_bonus50")]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
for ax, (title, a, b) in zip(axes, sets):
    ys = {}
    for p, col, lab in ((a, NO, "without bonus"), (b, YES, "with bonus 50")):
        ys[col] = lined(p); ax.plot([0, 1], ys[col], color=col, lw=2, marker="o", ms=5, label=lab)
    for k, (xpos, ha) in enumerate(((-0.05, "right"), (1.05, "left"))):
        lo, hi = sorted((ys[NO][k], ys[YES][k]))
        if hi - lo < 0.012:  # nearly equal: one label
            ax.text(xpos, hi, f"{hi:.2f}", fontsize=7, va="center", ha=ha, color="#3d3d3a")
        else:
            for v in (lo, hi):
                ax.text(xpos, v, f"{v:.2f}", fontsize=7, va="center", ha=ha, color="#3d3d3a")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["0.4 below\nthe goal", "0.12 below"], fontsize=8); ax.set_xlim(-0.35, 1.35)
    ax.set_title(title, fontsize=8.5, loc="left"); style(ax)
axes[0].set_ylabel("share of episodes lined up\n(within 0.1 sideways), p = 0"); axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle("The bonus steepens the late correction everywhere, but without the previous action it costs alignment before that",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "lined_up_with_without_bonus.png", dpi=130); plt.close(fig)
print("saved figures to", OUT)
