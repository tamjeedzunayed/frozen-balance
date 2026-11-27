import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
ep = int(sys.argv[1]); t = int(sys.argv[2]); out = sys.argv[3]; files = sys.argv[4:]
fig, axs = plt.subplots(1, len(files), figsize=(4.5 * len(files), 3.2))
for ax, f in zip(np.atleast_1d(axs), files):
    d = np.load(f); pk = d["pkg"][t, ep]; ln = d["line"][t, ep]; rot = d["line_rot"][t, ep]; ag = d["agents"][t, ep]
    dirn = np.array([np.cos(rot), np.sin(rot)]); half = 0.4
    ax.plot([ln[0] - half * dirn[0], ln[0] + half * dirn[0]], [ln[1] - half * dirn[1], ln[1] + half * dirn[1]], "k-", lw=2)
    ax.plot(*ln, "k+", ms=8)
    ax.add_patch(Circle(pk, 0.05, color="red", alpha=0.8))
    for i, a in enumerate(ag):
        ax.add_patch(Circle(a, 0.03, color="tab:blue", alpha=0.8)); ax.text(a[0], a[1], str(i), fontsize=7, ha="center", va="center", color="w")
        act = d["act"][t, ep, i]; ax.arrow(a[0], a[1], 0.1 * act[0], 0.1 * act[1], width=0.003, head_width=0.015, color="tab:orange")
    v = d["pkg_vel"][t, ep]; ax.arrow(pk[0], pk[1], 3 * v[0], 3 * v[1], width=0.003, head_width=0.015, color="purple")
    along = [float(((a - ln) * dirn).sum()) for a in ag]; palong = float(((pk - ln) * dirn).sum())
    ax.set_xlim(ln[0] - 0.5, ln[0] + 0.5); ax.set_ylim(ln[1] - 0.25, ln[1] + 0.25); ax.set_aspect("equal")
    ax.set_title(f"{d['run']} t={t}: tilt {np.degrees(min(rot % np.pi, np.pi - rot % np.pi)):.0f} deg\nrobots along beam {', '.join(f'{x:+.2f}' for x in along)}; package {palong:+.2f}", fontsize=8)
fig.suptitle("orange = commanded force, purple = package velocity (x3), + = beam centre", fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=110)
