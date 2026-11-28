# late correction, success, falls at p=0 with/without bonus
import glob, os, sys
import numpy as np
tdir = sys.argv[1]
H = [0.6, 0.4, 0.25, 0.12]
def summary(p):
    win = {h: [] for h in H}; succ = []; fell = []; easy = []; far = []
    files = sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz")))
    for f in files:
        d = np.load(f); e = d["end_step"]; g = d["goal"]
        for i in range(len(e)):
            n = int(e[i]); pk = d["pkg"][:n, i]; dyr = g[i, 1] - pk[:, 1]; o = int(d["outcome"][i])
            for h in H:
                idx = np.nonzero(dyr <= h)[0]; win[h].append(bool(len(idx)) and abs(pk[idx[0], 0] - g[i, 0]) < 0.1)
            succ.append(o == 1); fell.append(o == 2)
            dx0 = abs(g[i, 0] - pk[0, 0])
            if dx0 < 0.2: easy.append(o == 1)
            elif dx0 > 0.4: far.append(o == 1)
    return len(files), [np.mean(win[h]) for h in H], np.mean(succ), np.mean(fell), np.mean(easy), np.mean(far)
print("12M models, p=0. Share lined up within 0.1 sideways at h below the goal; success on easy (<0.2) and far (>0.4) layouts")
print(f"{'preset':26s} seeds " + " ".join(f"h={h:<5}" for h in H) + "  gain 0.4->0.12 | success  falls  easy   far")
for p in ["baseline_freeze", "baseline_freeze_bonus50", "baseline_freeze_prevact", "baseline_freeze_prevact_bonus50",
          "nogru_no_teammates", "noteam_bonus50", "noteam_no_aux_bonus50"]:
    n, w, s, fl, ea, fa = summary(p)
    print(f"{p:26s} {n:5d} " + " ".join(f"{x:7.3f}" for x in w) + f"  {w[3]-w[1]:+14.3f} | {s:7.3f} {fl:6.3f} {ea:5.2f} {fa:5.2f}")
