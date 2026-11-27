# where the robots sit under the beam vs tilt
import glob, os, sys
import numpy as np
tdir = sys.argv[1]
P = ["baseline", "baseline_freeze", "critic", "critic_prevact", "noteam_no_prevact", "nogru_no_teammates", "noteam_bonus50", "noteam_no_aux_bonus50"]
print(f"{'preset':24s} {'spread':>7s} {'|shift|':>8s} {'corr(shift,tilt)':>17s} {'|act_x|':>8s} {'act_x sign flips/100 steps':>27s} {'act_up':>7s} {'up<0.9 frac':>11s} {'robot gap>0.05':>14s}")
for p in P:
    sp, sh, cs, ax, fl, au, lowup, gap = [], [], [], [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz"))):
        d = np.load(f); e = d["end_step"]
        for i in range(0, len(e), 2):
            n = int(e[i])
            if n < 30: continue
            rot = d["line_rot"][:n, i]; ln = d["line"][:n, i]; ag = d["agents"][:n, i]; act = d["act"][:n, i]
            direc = np.stack([np.cos(rot), np.sin(rot)], -1)
            along = ((ag - ln[:, None]) * direc[:, None]).sum(-1)  # [n, 3] robot positions along the beam
            perp = (ag - ln[:, None])[..., 0] * direc[:, None, 1] - (ag - ln[:, None])[..., 1] * direc[:, None, 0]
            st = np.arctan2(np.sin(rot), np.cos(rot)); st = (st + np.pi / 2) % np.pi - np.pi / 2  # signed tilt
            sp.append(along.std(-1).mean()); shift = along.mean(-1); sh.append(np.abs(shift).mean())
            if shift.std() > 1e-6 and st.std() > 1e-6: cs.append(np.corrcoef(shift, st)[0, 1])
            ax.append(np.abs(act[..., 0]).mean())
            sgn = np.sign(act[..., 0]); fl.append((sgn[1:] != sgn[:-1]).mean() * 100)
            au.append(act[..., 1].mean()); lowup.append((act[..., 1] < 0.9).mean())
            gap.append((np.abs(perp) > 0.03 + 0.05).mean())
    print(f"{p:24s} {np.mean(sp):7.3f} {np.mean(sh):8.3f} {np.mean(cs):17.2f} {np.mean(ax):8.3f} {np.mean(fl):27.1f} {np.mean(au):7.3f} {np.mean(lowup):11.3f} {np.mean(gap):14.3f}")
