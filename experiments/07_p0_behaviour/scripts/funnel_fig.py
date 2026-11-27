# funnel figure, p=0
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
tdir, out = sys.argv[1], sys.argv[2]
SERIES = [("baseline", "MAPPO, trained without freezes"), ("baseline_freeze", "MAPPO, retrained with freezes"),
          ("nogru_no_teammates", "Best"), ("noteam_bonus50", "Best + success bonus 50"),
          ("noteam_no_aux_bonus50", "Best without detection head + bonus 50")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
H = np.array([1.2, 1.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.axvspan(0.4, 0.12, color="#f2f1ee", zorder=0)
ax.text(0.26, 0.6, "last 0.4 of the climb:\nmost of the gap opens here", ha="center", fontsize=8, color="#6b6b67")
for (p, label), c in zip(SERIES, COLORS):
    win = {h: [] for h in H}; succ = []; seeds = 0
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz"))):
        d = np.load(f); e = d["end_step"]; g = d["goal"]; seeds += 1
        for i in range(len(e)):
            n = int(e[i]); pk = d["pkg"][:n, i]; dyr = g[i, 1] - pk[:, 1]
            succ.append(int(d["outcome"][i]) == 1)
            for h in H:
                idx = np.nonzero(dyr <= h)[0]
                win[h].append(bool(len(idx)) and abs(pk[idx[0], 0] - g[i, 0]) < 0.10)
    ys = [np.mean(win[h]) for h in H]
    ax.plot(H, ys, color=c, lw=2, marker="o", ms=4, label=f"{label} ({seeds} seeds): success {np.mean(succ):.2f}")
ax.set_xlim(1.25, 0.05)
ax.set_ylim(0, 0.65)
ax.set_xlabel("height the package still has to climb to the goal")
ax.set_ylabel("share of episodes within 0.1 sideways of the goal")
ax.grid(color="#e6e6e3", lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Where the success gap opens (no freezes, same 200 layouts per seed)", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(out, dpi=130); print("saved", out)
