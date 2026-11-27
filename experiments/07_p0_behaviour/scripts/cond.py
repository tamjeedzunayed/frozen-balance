# p=0.1 k=20: nobody frozen vs during a freeze
import glob, os, sys
import numpy as np
P = ["baseline", "baseline_freeze", "critic", "critic_prevact", "noteam_no_prevact", "nogru_no_teammates", "noteam_bonus50"]
print(f"{'preset':22s} | steering slope: p=0 | p=0.1 calm | p=0.1 frozen | tilt p90 calm/frozen | lift by unfrozen robots calm/frozen | success  fell")
def slope(req, hd):
    m = req < 35
    return np.polyfit(req[m], hd[m], 1)[0]
for p in P:
    out = {}
    for tag, pat in (("p0", f"traj/{p}_s*_p0.npz"), ("f", f"traj_f/{p}_s*_p0.1k20.npz")):
        acc = {c: dict(req=[], hd=[], tilt=[], up=[]) for c in ("calm", "frozen")}; succ = []; fell = []
        for f in sorted(glob.glob(os.path.join(sys.argv[1], pat))):
            d = np.load(f); e = d["end_step"]; g = d["goal"]
            succ.append(np.mean(d["outcome"] == 1)); fell.append(np.mean(d["outcome"] == 2))
            for i in range(len(e)):
                n = int(e[i]); pk = d["pkg"][:n, i]; pv = d["pkg_vel"][:n, i]; fr = d["frozen"][:n, i]
                anyf = fr.any(-1)
                recent = np.convolve(anyf.astype(float), np.ones(10), mode="full")[:n] > 0  # frozen now or in the last 9 steps
                dx = g[i, 0] - pk[:, 0]; dy = g[i, 1] - pk[:, 1]
                ok = (dy > 0.2) & (np.arange(n) > 20) & (np.linalg.norm(pv, axis=-1) > 0.01)
                rot = d["line_rot"][:n, i] % np.pi; tl = np.degrees(np.minimum(rot, np.pi - rot))
                up = np.where(~fr, d["act"][:n, i, :, 1], np.nan)
                for c, m in (("calm", ok & ~recent), ("frozen", ok & anyf)):
                    if not m.any(): continue
                    acc[c]["req"].append(np.degrees(np.arctan2(np.abs(dx[m]), dy[m])))
                    acc[c]["hd"].append(np.degrees(np.arctan2(pv[m, 0] * np.sign(dx[m]), pv[m, 1])))
                    acc[c]["tilt"].append(tl[m]); acc[c]["up"].append(np.nanmean(up[m], -1))
        out[tag] = ({c: {k: np.concatenate(v) for k, v in a.items()} for c, a in acc.items() if a["req"]}, np.mean(succ), np.mean(fell))
    a0, _, _ = out["p0"]; af, s, fl = out["f"]
    print(f"{p:22s} | {slope(a0['calm']['req'], a0['calm']['hd']):19.2f} | {slope(af['calm']['req'], af['calm']['hd']):10.2f} | {slope(af['frozen']['req'], af['frozen']['hd']):12.2f} |"
          f" {np.percentile(af['calm']['tilt'], 90):9.1f} / {np.percentile(af['frozen']['tilt'], 90):5.1f}  |"
          f" {np.mean(af['calm']['up']):22.3f} / {np.mean(af['frozen']['up']):5.3f}     | {s:6.3f} {fl:6.3f}")
