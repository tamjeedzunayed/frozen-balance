# direction of travel vs direction to goal (deg from vertical)
import glob, os, sys
import numpy as np
tdir = sys.argv[1]
P = ["baseline", "baseline_freeze", "critic", "critic_prevact", "noteam_no_prevact", "noteam_no_aux", "nogru_no_teammates", "baseline_freeze_bonus50", "noteam_bonus50", "noteam_no_aux_bonus50"]
B = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60]
print("median |heading of package velocity| for each |bearing to goal| bin (steps with package > 0.2 below the goal)")
print(f"{'preset':24s} " + " ".join(f"{lo:>2d}-{hi:<3d}" for lo, hi in zip(B[:-1], B[1:])) + " | slope  |tilt| p50 p90 p99  | fell")
for p in P:
    req, hd, tl = [], [], []; fell = []
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz"))):
        d = np.load(f); e = d["end_step"]; g = d["goal"]
        fell.append(np.mean(d["outcome"] == 2))
        for i in range(len(e)):
            n = int(e[i]); pk = d["pkg"][:n, i]; pv = d["pkg_vel"][:n, i]
            dx = g[i, 0] - pk[:, 0]; dy = g[i, 1] - pk[:, 1]
            m = (dy > 0.2) & (np.arange(n) > 20) & (np.linalg.norm(pv, axis=-1) > 0.01)
            if not m.any(): continue
            r = np.degrees(np.arctan2(np.abs(dx[m]), dy[m]))
            h = np.degrees(np.arctan2(pv[m, 0] * np.sign(dx[m]), pv[m, 1]))  # + = toward the goal's side
            req.append(r); hd.append(h)
            rot = d["line_rot"][:n, i] % np.pi; tl.append(np.degrees(np.minimum(rot, np.pi - rot))[20:])
    req = np.concatenate(req); hd = np.concatenate(hd); tl = np.concatenate(tl)
    cells = []
    for lo, hi in zip(B[:-1], B[1:]):
        b = (req >= lo) & (req < hi); cells.append(f"{np.median(hd[b]):6.1f}" if b.sum() > 50 else "   -  ")
    small = req < 35; slope = np.polyfit(req[small], hd[small], 1)[0]
    print(f"{p:24s} " + " ".join(cells) + f" | {slope:5.2f}  {np.percentile(tl,50):5.1f} {np.percentile(tl,90):4.1f} {np.percentile(tl,99):4.1f}  | {np.mean(fell):.3f}")
