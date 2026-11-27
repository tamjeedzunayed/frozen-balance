# sideways error vs height left to climb
import glob, os, sys
import numpy as np
tdir = sys.argv[1]
P = ["baseline", "baseline_freeze", "critic", "critic_prevact", "noteam_no_prevact", "nogru_no_teammates", "noteam_bonus50", "noteam_no_aux_bonus50"]
H = [1.2, 0.9, 0.6, 0.4, 0.2, 0.1, 0.0]
print("median |x_pkg - x_goal| when the package is still h below the goal's height (episodes that got that high)")
print(f"{'preset':24s} " + " ".join(f"h={h:<4}" for h in H) + "  | at goal height: |err|<0.1  overshoot-side  undershoot-side | climb speed  side speed@far  tilt p90")
for p in P:
    errs = {h: [] for h in H}; within = []; over = []; under = []; vy = []; vxs = []; tilt90 = []
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz"))):
        d = np.load(f)
        g = d["goal"]; e = d["end_step"]
        for i in range(len(e)):
            n = int(e[i]); pk = d["pkg"][:n, i]; pv = d["pkg_vel"][:n, i]
            dyr = g[i, 1] - pk[:, 1]
            for h in H:
                idx = np.nonzero(dyr <= h)[0]
                if len(idx): errs[h].append(abs(pk[idx[0], 0] - g[i, 0]))
            idx = np.nonzero(dyr <= 0)[0]
            dx0 = g[i, 0] - pk[0, 0]
            if len(idx):
                err = (pk[idx[0], 0] - g[i, 0]) * (np.sign(dx0) if abs(dx0) > 0.05 else 1.0)
                within.append(abs(err) < 0.1); over.append(err >= 0.1); under.append(err <= -0.1)
            vy.append(np.median(pv[:, 1]))
            far = np.abs(g[i, 0] - pk[:, 0]) > 0.3
            if far.any(): vxs.append(np.mean(np.abs(pv[far, 0])))
            rot = d["line_rot"][:n, i] % np.pi; tl = np.minimum(rot, np.pi - rot); tilt90.append(np.percentile(tl, 90))
    print(f"{p:24s} " + " ".join(f"{np.median(errs[h]):6.3f}" for h in H)
          + f"  | {np.mean(within):10.2f} {np.mean(over):15.2f} {np.mean(under):16.2f} | {np.mean(vy):11.4f} {np.mean(vxs):14.4f} {np.mean(tilt90):8.3f}")
