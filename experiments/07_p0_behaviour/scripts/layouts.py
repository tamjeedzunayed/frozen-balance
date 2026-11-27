import csv, sys, collections
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
P = ["baseline", "baseline_freeze", "critic", "nogru_no_teammates", "noteam_bonus50", "noteam_no_aux_bonus50"]
lay = {}
S = collections.defaultdict(lambda: collections.defaultdict(list))  # preset -> ep -> [succ per seed]
for r in rows:
    ep = int(float(r["ep"]))
    lay[ep] = {k: float(r[k]) for k in ("gx", "gy", "px0", "py0", "lx0", "dx0", "dy0", "d0", "along0")}
    S[r["preset"]][ep].append(float(r["outcome"]) == 1.0)
eps = sorted(lay)
succ = {p: np.array([np.mean(S[p][e]) for e in eps]) for p in P}
dx = np.array([abs(lay[e]["dx0"]) for e in eps]); dy = np.array([lay[e]["dy0"] for e in eps])
ratio = dx / dy
print("per-layout success (fraction of seeds), correlation between presets:")
print(" " * 24 + " ".join(f"{p[:10]:>10s}" for p in P))
for a in P:
    print(f"{a:24s}" + " ".join(f"{np.corrcoef(succ[a], succ[b])[0,1]:10.2f}" for b in P))
print("\nlayouts never solved by any seed of any of these presets:", int(sum(all(succ[p][i] == 0 for p in P) for i in range(len(eps)))),
      "; solved by every seed of every preset:", int(sum(all(succ[p][i] == 1 for p in P) for i in range(len(eps)))))

def table(name, x, edges):
    print(f"\nsuccess by {name} (episodes per bin in brackets)")
    print(f"{'bin':>14s} {'n':>4s} " + " ".join(f"{p[:12]:>12s}" for p in P))
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (x >= lo) & (x < hi)
        print(f"{lo:6.2f}-{hi:<7.2f} {b.sum():4d} " + " ".join(f"{succ[p][b].mean():12.3f}" for p in P))
table("|dx0| = sideways distance package->goal at start", dx, [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.2, 2.1])
table("dy0 = height to climb", dy, [0.85, 1.1, 1.35, 1.6, 1.95])
table("|dx0| / dy0", ratio, [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 2.5])
# reachable by time? package rises ~0.044/s, 40 s episode -> ~1.76 max climb
print("\nheight needed vs episode: goal y range", dy.min().round(2), dy.max().round(2))
