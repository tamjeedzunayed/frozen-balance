# per episode features from record_episodes output
import glob, os, re, sys
import numpy as np

PKG_R = 0.05  # VMAS Sphere() default radius for the package and the goal


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def features(d):
    T, N = d["pkg"].shape[:2]
    e = d["end_step"]  # episode covers recorded steps 0..e-1 (state before each step)
    g = d["goal"]
    half = float(d["line_length"]) / 2
    rows = []
    for i in range(N):
        n = int(e[i])
        pk = d["pkg"][:n, i]; pv = d["pkg_vel"][:n, i]; ln = d["line"][:n, i]; rot = d["line_rot"][:n, i]
        ag = d["agents"][:n, i]; act = d["act"][:n, i]
        rel = g[i] - pk  # goal - package
        dist = np.linalg.norm(rel, axis=-1)
        direc = np.stack([np.cos(rot), np.sin(rot)], -1)
        off = pk - ln
        along = (off * direc).sum(-1)
        perp = off[:, 0] * direc[:, 1] - off[:, 1] * direc[:, 0]
        tilt = np.minimum(rot % np.pi, np.pi - rot % np.pi)
        # signed tilt: + when the beam's right end is higher
        stilt = np.arctan2(np.sin(rot), np.cos(rot)); stilt = np.where(stilt > np.pi / 2, stilt - np.pi, stilt)
        stilt = np.where(stilt < -np.pi / 2, stilt + np.pi, stilt)
        on_line = (np.abs(perp) < PKG_R + 0.015) & (np.abs(along) <= half + 0.01)
        reach_h = np.nonzero(pk[:, 1] >= g[i, 1])[0]
        t_h = int(reach_h[0]) if len(reach_h) else -1
        # robots relative to beam: vertical offset below the beam at their x
        speed = np.linalg.norm(pv, axis=-1)
        rows.append(dict(
            ep=i, outcome=int(d["outcome"][i]), end=n,
            gx=g[i, 0], gy=g[i, 1], px0=pk[0, 0], py0=pk[0, 1], lx0=ln[0, 0],
            dx0=rel[0, 0], dy0=rel[0, 1], d0=dist[0], along0=along[0],
            closest=dist.min(), t_closest=int(dist.argmin()),
            t_height=t_h, dx_at_height=abs(rel[t_h, 0]) if t_h >= 0 else np.nan,
            max_y=pk[:, 1].max(), overshoot=pk[:, 1].max() - g[i, 1],
            final_dx=abs(rel[-1, 0]), final_dy=rel[-1, 1],
            on_line_frac=on_line.mean(), on_line_end=bool(on_line[-1]),
            along_absmax=np.abs(along).max() / half,
            tilt_mean=tilt.mean(), tilt_max=tilt.max(), tilt_end=tilt[-1],
            speed_end=speed[-1], vy_end=pv[-1, 1], vx_end=pv[-1, 0],
            vy_mean=pv[:, 1].mean(), vx_toward=(pv[:, 0] * np.sign(rel[:, 0])).mean(),
            line_vx_mean=np.abs(d["line_vel"][:n, i, 0]).mean(),
            act_up=act[:, :, 1].mean(), act_x_abs=np.abs(act[:, :, 0]).mean(),
            act_sat=(np.abs(act) >= float(d["u_range"]) - 1e-6).mean(),
            # does the package's lateral velocity point toward the goal's x?
            frac_x_toward=(np.sign(pv[:, 0]) == np.sign(rel[:, 0])).mean(),
        ))
    return rows


if __name__ == "__main__":
    import csv
    tdir = sys.argv[1]
    rows_all = []
    ref = None
    files = sorted(glob.glob(os.path.join(tdir, "*_p0.npz")))
    for f in files:
        d = load(f)
        m = re.match(r"(.+)_s(\d+)_p0\.npz", os.path.basename(f))
        lay = np.concatenate([d["goal"], d["pkg"][0], d["line"][0], d["agents"][0].reshape(len(d["goal"]), -1)], 1)
        if ref is None:
            ref = lay
        assert np.allclose(lay, ref, atol=1e-6), f"layout differs: {f} max diff {np.abs(lay - ref).max()}"
        for r in features(d):
            r["preset"] = m.group(1)
            r["seed"] = int(m.group(2))
            rows_all.append(r)
    print(f"all {len(files)} runs start from identical layouts (goal, package, beam, robots)")
    out = os.path.join(tdir, "features_p0.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_all[0]))
        w.writeheader()
        w.writerows(rows_all)
    print("wrote", out, len(rows_all))
