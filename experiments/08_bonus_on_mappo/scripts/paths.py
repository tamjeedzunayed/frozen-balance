# package paths on the same layouts, all seeds
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
tdir, out = sys.argv[1], sys.argv[2]
presets = sys.argv[3].split(",")
eps = [int(x) for x in sys.argv[4].split(",")]
title = sys.argv[5] if len(sys.argv) > 5 else ""
data = {p: ([np.load(os.path.join(tdir, f"{p}_p0.npz"))] if os.path.exists(os.path.join(tdir, f"{p}_p0.npz"))
            else [np.load(f) for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz")))]) for p in presets}
col = {0: "tab:blue", 1: "tab:green", 2: "tab:red"}
fig, axes = plt.subplots(len(presets), len(eps), figsize=(2.3 * len(eps), 2.6 * len(presets)), squeeze=False)
for r, p in enumerate(presets):
    for c, e in enumerate(eps):
        ax = axes[r, c]
        ns = 0
        for d in data[p]:
            n = int(d["end_step"][e]); pk = d["pkg"][:n, e]; o = int(d["outcome"][e])
            ax.plot(pk[:, 0], pk[:, 1], color=col[o], lw=0.8, alpha=0.7)
            ax.plot(pk[-1, 0], pk[-1, 1], "o", color=col[o], ms=2.5)
            ns += o == 1
        d = data[p][0]
        g = d["goal"][e]
        ax.add_patch(plt.Circle(g, 0.1, color="green", alpha=0.15))  # overlap zone (centre within 0.1)
        ax.plot(*g, "g+", ms=8)
        ax.plot(*d["pkg"][0, e], "ks", ms=4)
        ln = d["line"][0, e]; ax.plot([ln[0] - 0.4, ln[0] + 0.4], [ln[1], ln[1]], "k-", lw=2, alpha=0.4)
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"layout {e}: {ns}/{len(data[p])} seeds", fontsize=8)
        if c == 0: ax.set_ylabel(p, fontsize=8)
fig.suptitle(title + "  (green = reached goal, blue = timed out, red = fell; shaded = overlap zone; grey bar = beam at start)", fontsize=9)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("saved", out)
