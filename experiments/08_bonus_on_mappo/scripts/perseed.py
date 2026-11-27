# per seed behaviour at p=0
import glob, os, sys
import numpy as np
tdir = sys.argv[1]
P = sys.argv[2].split(",")
def stats(d):
    e = d["end_step"]; g = d["goal"]; req = []; hd = []; tl = []; up = []; lined = []; easy = []; far = []
    for i in range(len(e)):
        n = int(e[i]); pk = d["pkg"][:n, i]; pv = d["pkg_vel"][:n, i]
        dx = g[i, 0] - pk[:, 0]; dy = g[i, 1] - pk[:, 1]
        m = (dy > 0.2) & (np.arange(n) > 20) & (np.linalg.norm(pv, axis=-1) > 0.01)
        req.append(np.degrees(np.arctan2(np.abs(dx[m]), dy[m]))); hd.append(np.degrees(np.arctan2(pv[m, 0] * np.sign(dx[m]), pv[m, 1])))
        rot = d["line_rot"][:n, i] % np.pi; tl.append(np.degrees(np.minimum(rot, np.pi - rot))[20:])
        up.append(d["act"][:n, i, :, 1].mean())
        idx = np.nonzero(dy <= 0.12)[0]; lined.append(bool(len(idx)) and abs(pk[idx[0], 0] - g[i, 0]) < 0.1)
        dx0 = abs(g[i, 0] - pk[0, 0]); s = int(d["outcome"][i]) == 1
        (easy if dx0 < 0.2 else far if dx0 > 0.4 else []).append(s)
    req = np.concatenate(req); hd = np.concatenate(hd); tl = np.concatenate(tl)
    k = req < 35
    return dict(succ=np.mean(d["outcome"] == 1), fell=np.mean(d["outcome"] == 2), slope=np.polyfit(req[k], hd[k], 1)[0],
                tilt50=np.percentile(tl, 50), tilt90=np.percentile(tl, 90), up=np.mean(up), lined=np.mean(lined),
                easy=np.mean(easy), far=np.mean(far))
print(f"{'run':32s} {'succ':>5s} {'fell':>5s} {'slope':>5s} {'tilt50':>6s} {'tilt90':>6s} {'up':>5s} {'lined@.12':>9s} {'easy(<0.2)':>10s} {'far(>0.4)':>9s}")
for p in P:
    for f in sorted(glob.glob(os.path.join(tdir, f"{p}_s*_p0.npz")), key=lambda x: int(x.rsplit("_s", 1)[1].split("_")[0])):
        r = stats(np.load(f))
        print(f"{os.path.basename(f)[:-7]:32s} {r['succ']:5.2f} {r['fell']:5.3f} {r['slope']:5.2f} {r['tilt50']:6.1f} {r['tilt90']:6.1f} {r['up']:5.2f} {r['lined']:9.2f} {r['easy']:10.2f} {r['far']:9.2f}")
    print()
