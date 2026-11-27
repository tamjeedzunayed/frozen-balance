# heading figure, p=0, all seeds
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
tdir, out = sys.argv[1], sys.argv[2]
SERIES = [("baseline", "MAPPO, trained without freezes"), ("baseline_freeze", "MAPPO, retrained with freezes"),
          ("nogru_no_teammates", "Best"), ("noteam_bonus50", "Best + success bonus 50"),
          ("noteam_no_aux_bonus50", "Best without detection head + bonus 50")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
B = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot([0, 60], [0, 60], color="#9a9a96", lw=1.2, ls="--")
ax.text(47, 50, "travels straight at the goal", color="#6b6b67", fontsize=8, rotation=33)
for (p, label), c in zip(SERIES, COLORS):
    req, hd, seeds = [], [], 0
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz"))):
        d = np.load(f); e = d["end_step"]; g = d["goal"]; seeds += 1
        for i in range(len(e)):
            n = int(e[i]); pk = d["pkg"][:n, i]; pv = d["pkg_vel"][:n, i]
            dx = g[i, 0] - pk[:, 0]; dy = g[i, 1] - pk[:, 1]
            m = (dy > 0.2) & (np.arange(n) > 20) & (np.linalg.norm(pv, axis=-1) > 0.01)
            req.append(np.degrees(np.arctan2(np.abs(dx[m]), dy[m])))
            hd.append(np.degrees(np.arctan2(pv[m, 0] * np.sign(dx[m]), pv[m, 1])))
    req = np.concatenate(req); hd = np.concatenate(hd)
    xs, ys = [], []
    for lo, hi in zip(B[:-1], B[1:]):
        b = (req >= lo) & (req < hi)
        if b.sum() > 50: xs.append((lo + hi) / 2); ys.append(np.median(hd[b]))
    ax.plot(xs, ys, color=c, lw=2, marker="o", ms=4, label=f"{label} ({seeds} seeds)")
ax.set_xlabel("angle from straight up to the goal, as seen from the package (degrees)")
ax.set_ylabel("angle of the package's actual motion (degrees, median)")
ax.set_xlim(0, 60); ax.set_ylim(0, 60)
ax.grid(color="#e6e6e3", lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Every model steers less than it needs to (no freezes, 200 layouts per seed)", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(out, dpi=130); print("saved", out)
