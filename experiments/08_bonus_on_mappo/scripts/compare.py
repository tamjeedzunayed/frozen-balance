# batch 08 tables (needs runs_12M, runs_24M, runs_6M_snap)
import csv
import random
import statistics as st
from pathlib import Path

import torch


def window_mean(d, field, marks, width=20 * 12800):
    rows = [r for r in csv.DictReader(open(Path(d) / "train_log.csv")) if r.get(field) not in (None, "", "nan")]
    return [st.mean(float(r[field]) for r in rows if m - width < int(r["frames"]) <= m) for m in marks]


def ev(path):
    rows = list(csv.DictReader(open(path)))
    return (st.mean(float(r["success"]) for r in rows if float(r["p"]) > 0),
            [float(r["success"]) for r in rows if float(r["p"]) == 0][0],
            st.mean(float(r["fell"]) for r in rows if float(r["p"]) > 0),
            [float(r["fell"]) for r in rows if float(r["p"]) == 0][0])


def perm(a, b, n=100000, rng=random.Random(0)):
    obs = st.mean(b) - st.mean(a)
    pool = a + b
    c = 0
    for _ in range(n):
        rng.shuffle(pool)
        c += abs(st.mean(pool[len(a):]) - st.mean(pool[:len(a)])) >= abs(obs) - 1e-12
    return c / n


# 1. training curves, bonus x previous action (12M runs)
marks = [1.5e6, 3e6, 4.5e6, 6e6, 9e6, 12e6]
groups = [("no prevact, no bonus", ["baseline_freeze", "critic", "noteam_no_prevact"]),
          ("no prevact, bonus 50", ["baseline_freeze_bonus50", "critic_bonus50", "noteam_no_prevact_bonus50"]),
          ("prevact, no bonus", ["critic_prevact", "nogru_no_teammates", "noteam_no_aux"]),
          ("prevact, bonus 50", ["noteam_bonus50", "noteam_no_aux_bonus50"])]
for field in ("success", "fell", "value_loss", "entropy"):
    print(f"\n== training {field}, runs_12M, mean over seeds, 20-rollout windows ending at "
          + ", ".join(f"{m / 1e6:g}M" for m in marks))
    for g, names in groups:
        for n in names:
            ds = sorted(Path("runs_12M").glob(f"{n}_s*"))
            cs = [window_mean(d, field, marks) for d in ds]
            print(f"  {g:22s} {n:26s} n={len(ds):2d} " + " ".join(f"{st.mean(c[i] for c in cs):7.3f}" for i in range(len(marks))))

# 2. MAPPO with / without the bonus at 12M (10 seeds each) and 24M
A12 = {s: ev(f"runs_12M/baseline_freeze_s{s}/eval.csv") for s in range(10)}
B12 = {s: ev(f"runs_24M/baseline_freeze_bonus50_s{s}/snapshots/eval_12M.csv") for s in range(10)}
A24 = {s: ev(f"runs_24M/baseline_freeze_s{s}/eval.csv") for s in range(3)}
B24 = {s: ev(f"runs_24M/baseline_freeze_bonus50_s{s}/eval.csv") for s in range(10)}
names = ["success p>0", "success p=0", "falls p>0", "falls p=0"]
for tag, A, B in (("12M", A12, B12), ("24M", A24, B24)):
    print(f"\n== {tag}: MAPPO retrained with freezes ({len(A)} seeds) vs + bonus 50 ({len(B)} seeds)")
    for i, nm in enumerate(names):
        a, b = [v[i] for v in A.values()], [v[i] for v in B.values()]
        sa = st.stdev(a) if len(a) > 1 else 0
        print(f"  {nm:12s}: {st.mean(a):.3f} (sd {sa:.3f}) vs {st.mean(b):.3f} (sd {st.stdev(b):.3f});"
              f" diff {st.mean(b) - st.mean(a):+.3f}, permutation p={perm(a, b):.3f}")
    print("  per seed, success p>0 / p=0:")
    print("    plain: " + "  ".join(f"s{s} {v[0]:.2f}/{v[1]:.2f}" for s, v in A.items()))
    print("    bonus: " + "  ".join(f"s{s} {v[0]:.2f}/{v[1]:.2f}" for s, v in B.items()))
ref = [ev(f"runs_24M/nogru_no_teammates_s{s}/eval.csv") for s in range(5)]
print(f"\nreference, Best at 24M (5 seeds): success p>0 {st.mean(r[0] for r in ref):.3f}, p=0 {st.mean(r[1] for r in ref):.3f}")

# 3. the bonus on each base preset, 12M
print("\n== the bonus on each base preset, 12M (success p>0 / p=0, falls p>0)")
for a, b in (("critic", "critic_bonus50"), ("noteam_no_prevact", "noteam_no_prevact_bonus50"),
             ("nogru_no_teammates", "noteam_bonus50"), ("noteam_no_aux", "noteam_no_aux_bonus50")):
    A = [ev(d / "eval.csv") for d in sorted(Path("runs_12M").glob(f"{a}_s*"))]
    B = [ev(d / "eval.csv") for d in sorted(Path("runs_12M").glob(f"{b}_s*"))]
    print(f"  {a:20s} ({len(A):2d}) -> {b:26s} ({len(B):2d}): p>0 {st.mean(x[0] for x in A):.3f} -> {st.mean(x[0] for x in B):.3f}"
          f" (p={perm([x[0] for x in A], [x[0] for x in B]):.3f}); p=0 {st.mean(x[1] for x in A):.3f} -> {st.mean(x[1] for x in B):.3f};"
          f" sd at p=0 {st.stdev(x[1] for x in A):.3f} -> {st.stdev(x[1] for x in B):.3f}; falls {st.mean(x[2] for x in A):.3f} -> {st.mean(x[2] for x in B):.3f}")

# 4. snapshots: steering, far-goal success, action std
runs = ([Path(f"runs_24M/baseline_freeze_s{i}") for i in range(3)] + [Path(f"runs_24M/baseline_freeze_bonus50_s{i}") for i in range(10)]
        + [Path("runs_6M_snap/nogru_no_teammates_s0"), Path("runs_6M_snap/noteam_bonus50_s0")])
allf = sorted({int(r["frames"]) for d in runs for r in csv.DictReader(open(d / "snapshot_p0.csv"))})
for key in ("slope", "success", "easy", "far"):
    print(f"\n== snapshots, {key} at p=0 (columns: millions of frames)")
    print(f"{'run':30s} " + " ".join(f"{f / 1e6:5.1f}" for f in allf))
    for d in runs:
        rows = {int(r["frames"]): r for r in csv.DictReader(open(d / "snapshot_p0.csv"))}
        print(f"{d.name:30s} " + " ".join(f"{float(rows[f][key]):5.2f}" if f in rows else "    ." for f in allf))
print("\n== snapshots, action std (mean over both action parts)")
print(f"{'run':30s} " + " ".join(f"{f / 1e6:5.1f}" for f in allf))
for d in runs:
    vals = []
    for f in allf:
        p = d / "snapshots" / f"model_{f}.pt"
        if p.exists():
            sd = torch.load(p, map_location="cpu", weights_only=False)["actor"]
            vals.append(f"{float(sd[[k for k in sd if 'log_std' in k][0]].exp().mean()):5.3f}")
        else:
            vals.append("    .")
    print(f"{d.name:30s} " + " ".join(vals))


def swings(d):
    rows = list(csv.DictReader(open(Path(d) / "snapshot_p0.csv")))
    s = [float(r["slope"]) for r in rows]
    return st.mean(abs(b - a) for a, b in zip(s, s[1:])), sum(1 for a, b in zip(s, s[1:]) if b < a - 0.15)


print("\n== how much steering swings between consecutive 1.5M snapshots (to 24M)")
for name, seeds in (("baseline_freeze", range(3)), ("baseline_freeze_bonus50", range(10))):
    v = [swings(f"runs_24M/{name}_s{s}") for s in seeds]
    print(f"  {name:26s} ({len(v):2d} seeds): mean |change| {st.mean(x[0] for x in v):.3f} (per seed "
          f"{' '.join(f'{x[0]:.2f}' for x in v)}); drops of more than 0.15: {sum(x[1] for x in v) / len(v):.1f} per run")
