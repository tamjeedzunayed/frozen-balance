# share of episodes within 0.1 sideways of the goal at each height
import glob, os, sys
import numpy as np
tdir = sys.argv[1]
P = ["baseline", "baseline_freeze", "critic", "nogru_no_teammates", "baseline_freeze_bonus50", "noteam_bonus50", "noteam_no_aux_bonus50"]
H = [1.0, 0.6, 0.4, 0.25, 0.12]
print("share of ALL episodes that got to h below the goal's height while within 0.10 sideways of it")
print(f"{'preset':24s} " + " ".join(f"h={h:<5}" for h in H) + " | success | of those in the window at h=0.12: succeeded  |  never got to h=0.12")
for p in P:
    win = {h: [] for h in H}; succ = []; conv = []; never = []
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz"))):
        d = np.load(f); e = d["end_step"]; g = d["goal"]
        for i in range(len(e)):
            n = int(e[i]); pk = d["pkg"][:n, i]
            dyr = g[i, 1] - pk[:, 1]; o = int(d["outcome"][i])
            for h in H:
                idx = np.nonzero(dyr <= h)[0]
                win[h].append(bool(len(idx)) and abs(pk[idx[0], 0] - g[i, 0]) < 0.10)
            idx = np.nonzero(dyr <= 0.12)[0]
            never.append(len(idx) == 0)
            if len(idx) and abs(pk[idx[0], 0] - g[i, 0]) < 0.10: conv.append(o == 1)
            succ.append(o == 1)
    print(f"{p:24s} " + " ".join(f"{np.mean(win[h]):7.3f}" for h in H) + f" | {np.mean(succ):7.3f} | {np.mean(conv):38.3f}  | {np.mean(never):20.3f}")
