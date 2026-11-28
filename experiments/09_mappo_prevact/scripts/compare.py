# batch 09 tables
import csv
import random
import statistics as st
from pathlib import Path

CELLS = {
    "MAPPO": [f"runs_12M/baseline_freeze_s{s}" for s in range(10)],
    "+ bonus": [f"runs_24M/baseline_freeze_bonus50_s{s}" for s in range(10)],  # 12M = its 12M snapshot
    "+ prev action": [f"runs_12M/baseline_freeze_prevact_s{s}" for s in range(10)],
    "+ prev action + bonus": [f"runs_12M/baseline_freeze_prevact_bonus50_s{s}" for s in range(10)],
}
REF = {"Best": [f"runs_12M/nogru_no_teammates_s{s}" for s in range(15)],
       "Best + bonus": [f"runs_12M/noteam_bonus50_s{s}" for s in range(15)]}


def eval_file(run):
    run = Path(run)
    return run / "snapshots" / "eval_12M.csv" if "runs_24M" in run.parts else run / "eval.csv"


def ev(run):
    rows = list(csv.DictReader(open(eval_file(run))))
    return {"p>0": st.mean(float(r["success"]) for r in rows if float(r["p"]) > 0),
            "p=0": [float(r["success"]) for r in rows if float(r["p"]) == 0][0],
            "falls p>0": st.mean(float(r["fell"]) for r in rows if float(r["p"]) > 0),
            "falls p=0": [float(r["fell"]) for r in rows if float(r["p"]) == 0][0]}


def perm(a, b, n=100000, rng=random.Random(0)):
    obs = st.mean(b) - st.mean(a)
    pool = a + b
    c = 0
    for _ in range(n):
        rng.shuffle(pool)
        c += abs(st.mean(pool[len(a):]) - st.mean(pool[:len(a)])) >= abs(obs) - 1e-12
    return c / n


def boot_interaction(a, b, c, d, n=20000, rng=random.Random(1)):
    # bootstrap CI for (d - c) - (b - a)
    vals = []
    for _ in range(n):
        m = [st.mean(rng.choices(x, k=len(x))) for x in (a, b, c, d)]
        vals.append((m[3] - m[2]) - (m[1] - m[0]))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


data = {k: [ev(r) for r in v] for k, v in {**CELLS, **REF}.items()}
print("== 12M, mean (sd over seeds)")
print(f"{'variant':24s} {'seeds':>5s} " + " ".join(f"{m:>16s}" for m in ("p>0", "p=0", "falls p>0", "falls p=0")))
for k, rows in data.items():
    print(f"{k:24s} {len(rows):5d} " + " ".join(
        f"{st.mean(r[m] for r in rows):8.3f} ({st.stdev(r[m] for r in rows):.3f})" for m in ("p>0", "p=0", "falls p>0", "falls p=0")))

print("\n== differences (permutation p, unpaired)")
for m in ("p>0", "p=0", "falls p>0"):
    g = {k: [r[m] for r in data[k]] for k in data}
    for a, b in (("MAPPO", "+ prev action"), ("MAPPO", "+ bonus"), ("+ prev action", "+ prev action + bonus"),
                 ("MAPPO", "+ prev action + bonus"), ("+ prev action", "Best"), ("+ prev action + bonus", "Best + bonus")):
        print(f"  {m:10s} {a:22s} -> {b:22s}: {st.mean(g[b]) - st.mean(g[a]):+.3f} (p={perm(g[a], g[b]):.3f})")
    lo, hi = boot_interaction(g["MAPPO"], g["+ bonus"], g["+ prev action"], g["+ prev action + bonus"])
    inter = (st.mean(g["+ prev action + bonus"]) - st.mean(g["+ prev action"])) - (st.mean(g["+ bonus"]) - st.mean(g["MAPPO"]))
    print(f"  {m:10s} bonus effect with prev action minus without: {inter:+.3f} (95% bootstrap {lo:+.3f} to {hi:+.3f})\n")

EXTRA = {"Best no aux + bonus": [f"runs_12M/noteam_no_aux_bonus50_s{s}" for s in range(5)],
         "critic + prev action": [f"runs_12M/critic_prevact_s{s}" for s in range(5)]}
print("== success by p (mean over k and seeds); last columns: p=0.2 as a share of p=0, and k=20 at p=0.2")
ps = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
print(f"{'variant':24s} " + " ".join(f"{p:>6g}" for p in ps) + "  0.2/0  p.2k20")
byp = {}
for k, runs in {**CELLS, **REF, **EXTRA}.items():
    per = []
    for r in runs:
        rows = list(csv.DictReader(open(eval_file(r))))
        per.append({p: st.mean(float(x["success"]) for x in rows if float(x["p"]) == p) for p in ps}
                   | {"k20": [float(x["success"]) for x in rows if float(x["p"]) == 0.2 and int(float(x["k"])) == 20][0]})
    byp[k] = per
    m = {p: st.mean(d[p] for d in per) for p in (*ps, "k20")}
    print(f"{k:24s} " + " ".join(f"{m[p]:6.3f}" for p in ps) + f"  {m[0.2] / m[0.0]:5.2f}  {m['k20']:6.3f}")
for a, b in (("+ prev action + bonus", "Best + bonus"),):
    for p in (0.1, 0.2, "k20"):
        ga, gb = [d[p] for d in byp[a]], [d[p] for d in byp[b]]
        print(f"  p={p}: {a} -> {b}: {st.mean(gb) - st.mean(ga):+.3f} (p={perm(ga, gb):.3f})")
ra = [d[0.2] / d[0.0] for d in byp["+ prev action + bonus"]]
rb = [d[0.2] / d[0.0] for d in byp["Best + bonus"]]
print(f"  p=0.2 as share of p=0, per seed: {st.mean(ra):.2f} vs {st.mean(rb):.2f} (p={perm(ra, rb):.3f})\n")

print("== per seed, success p>0 / p=0")
for k, rows in data.items():
    print(f"  {k:24s} " + "  ".join(f"{r['p>0']:.2f}/{r['p=0']:.2f}" for r in rows))

marks = [1.5e6, 3e6, 4.5e6, 6e6, 7.5e6, 9e6, 10.5e6, 12e6]
for field in ("success", "fell", "value_loss"):
    print(f"\n== training {field}, mean over seeds, 20-rollout windows ending at " + ", ".join(f"{m / 1e6:g}M" for m in marks))
    for k, runs in {**CELLS, **REF}.items():
        cs = []
        for d in runs:
            rows = [r for r in csv.DictReader(open(Path(d) / "train_log.csv")) if r.get(field) not in (None, "", "nan")]
            cs.append([st.mean(float(r[field]) for r in rows if m - 20 * 12800 < int(r["frames"]) <= m) for m in marks])
        print(f"  {k:24s} " + " ".join(f"{st.mean(c[i] for c in cs):6.3f}" for i in range(len(marks))))

snap_runs = dict(CELLS)
snap_runs["MAPPO"] = [f"runs_24M/baseline_freeze_s{s}" for s in range(3)]  # the only plain runs with snapshots
print("\n== snapshots: steering slope at p=0, mean over seeds (and how many seeds are below 0.35), by frames")
for k, runs in snap_runs.items():
    have = [d for d in runs if (Path(d) / "snapshot_p0.csv").exists()]
    if not have:
        continue
    tab = [{int(r["frames"]): float(r["slope"]) for r in csv.DictReader(open(Path(d) / "snapshot_p0.csv"))} for d in have]
    frames = sorted(f for f in tab[0] if f <= 12e6)
    print(f"  {k:24s} ({len(have)} seeds) " + " ".join(
        f"{f / 1e6:.1f}M {st.mean(t[f] for t in tab):.2f}[{sum(t[f] < 0.35 for t in tab)}]" for f in frames))
    sw = [st.mean(abs(b - a) for a, b in zip(v, v[1:])) for v in ([t[f] for f in frames] for t in tab)]
    drops = [sum(1 for a, b in zip(v, v[1:]) if b < a - 0.15) for v in ([t[f] for f in frames] for t in tab)]
    print(f"  {'':24s} mean |change| between snapshots (to 12M) {st.mean(sw):.3f}; drops > 0.15 per run {st.mean(drops):.1f}")
