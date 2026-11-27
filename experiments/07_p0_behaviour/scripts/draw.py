# frames from recorded episodes + gif
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import imageio.v2 as imageio

ep = int(sys.argv[1]); out = sys.argv[2]; files = sys.argv[3:]
D = [np.load(f) for f in files]
names = [str(d["run"]) for d in D]
OUT = {0: "ran out of time", 1: "reached the goal", 2: "fell"}

def draw(ax, d, t, trail=True):
    n = int(d["end_step"][ep]); t = min(t, n - 1)
    g = d["goal"][ep]; pk = d["pkg"][t, ep]; ln = d["line"][t, ep]; rot = d["line_rot"][t, ep]; ag = d["agents"][t, ep]
    half = float(d["line_length"]) / 2
    dirn = np.array([np.cos(rot), np.sin(rot)])
    ax.add_patch(Circle(g, 0.10, color="green", alpha=0.12)); ax.add_patch(Circle(g, 0.05, color="limegreen", alpha=0.6))
    if trail: ax.plot(d["pkg"][:t + 1, ep, 0], d["pkg"][:t + 1, ep, 1], color="red", lw=0.6, alpha=0.5)
    ax.plot([ln[0] - half * dirn[0], ln[0] + half * dirn[0]], [ln[1] - half * dirn[1], ln[1] + half * dirn[1]], "k-", lw=2)
    ax.add_patch(Circle(pk, 0.05, color="red"))
    for i, a in enumerate(ag):
        ax.add_patch(Circle(a, 0.03, color="tab:blue"))
        act = d["act"][t, ep, i]
        ax.arrow(a[0], a[1], 0.08 * act[0], 0.08 * act[1], width=0.004, head_width=0.02, color="tab:orange", alpha=0.8)
    ax.axhline(-1.03, color="grey", lw=3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    tilt = np.degrees(min(rot % np.pi, np.pi - rot % np.pi))
    ax.set_title(f"t={t}  tilt {tilt:.0f} deg  |dx| {abs(g[0]-pk[0]):.2f}", fontsize=7)

def lims(d):
    n = int(d["end_step"][ep]); xs = np.concatenate([d["pkg"][:n, ep, 0], d["agents"][:n, ep, :, 0].ravel(), [d["goal"][ep, 0]]])
    return xs.min() - 0.5, xs.max() + 0.5
lo = min(lims(d)[0] for d in D); hi = max(lims(d)[1] for d in D)
times = sorted(set([0, 40, 80, 120, 160, 200, 240, 280, 320, 360] + [int(d["end_step"][ep]) - 1 for d in D]))
times = [t for t in times if t < max(int(d["end_step"][ep]) for d in D)]
fig, axes = plt.subplots(len(D), len(times), figsize=(1.6 * len(times), 2.0 * len(D) + 0.4), squeeze=False)
for r, d in enumerate(D):
    for c, t in enumerate(times):
        ax = axes[r, c]
        if t <= int(d["end_step"][ep]) - 1:
            draw(ax, d, t); ax.set_xlim(lo, hi); ax.set_ylim(-1.08, 1.05)
        else:
            ax.axis("off")
    axes[r, 0].set_ylabel(f"{names[r]}\n{OUT[int(d['outcome'][ep])]} (step {int(d['end_step'][ep])})", fontsize=7)
fig.suptitle(f"Layout {ep}, no freezes. Red = package (+ path), green = goal (pale ring = overlap zone), blue = robots, orange = commanded force", fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)
# gif
frames = []
T = max(int(d["end_step"][ep]) for d in D)
for t in range(0, T, 4):
    f2, axs = plt.subplots(1, len(D), figsize=(3.2 * len(D), 3.4))
    for ax, d in zip(np.atleast_1d(axs), D):
        draw(ax, d, t); ax.set_xlim(lo, hi); ax.set_ylim(-1.08, 1.05)
        ax.set_xlabel(f"{d['run']}: {OUT[int(d['outcome'][ep])] if t >= int(d['end_step'][ep]) - 1 else '...'}", fontsize=7)
    f2.tight_layout(); f2.canvas.draw()
    frames.append(np.asarray(f2.canvas.buffer_rgba())[..., :3].copy()); plt.close(f2)
imageio.mimsave(out.replace(".png", ".gif"), frames, duration=60, loop=0)
print("saved", out)
