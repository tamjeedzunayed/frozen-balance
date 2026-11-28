# summarise prevact_explore output
import random
import re
import statistics as st
import sys

pat = re.compile(r"runs_\w+/(\w+)_s(\d+)/snapshots/model_(\d+)\.pt\s+std ([\d.]+)\s+carry x (\S+) y (\S+)\s+"
                 r"spread@0.3 ([\d.]+) spread@0.6 ([\d.]+)\s+sampled success ([\d.]+) fell ([\d.]+)")
R = {}
for line in open(sys.argv[1]):
    m = pat.search(line)
    if m:
        R.setdefault(m.group(1), {}).setdefault(int(m.group(3)), []).append(dict(
            seed=int(m.group(2)), std=float(m.group(4)), cx=float(m.group(5)), cy=float(m.group(6)),
            s3=float(m.group(7)), s6=float(m.group(8)), succ=float(m.group(9)), fell=float(m.group(10))))


def perm(a, b, n=20000, rng=random.Random(0)):
    obs = st.mean(b) - st.mean(a)
    pool = a + b
    c = 0
    for _ in range(n):
        rng.shuffle(pool)
        c += abs(st.mean(pool[len(a):]) - st.mean(pool[:len(a)])) >= abs(obs) - 1e-12
    return c / n


order = ["baseline_freeze", "baseline_freeze_bonus50", "baseline_freeze_prevact", "baseline_freeze_prevact_bonus50"]
print("p = 0, 200 eval layouts x 6 noisy repeats (sampled actions). carry = share of last step's noise repeated in this")
print("step's mean action; spread = std over repeats of the package's sideways position after climbing 0.3 / 0.6.")
print(f"{'preset':34s} {'frames':>8s}  n  std   carry_x  carry_y  spread@0.3 spread@0.6  sampled_succ")
for p in order:
    for f in sorted(R[p]):
        v = R[p][f]
        print(f"{p:34s} {f / 1e6:7.1f}M {len(v):2d} {st.mean(x['std'] for x in v):.3f}  {st.mean(x['cx'] for x in v):7.3f}"
              f"  {st.mean(x['cy'] for x in v):7.3f}  {st.mean(x['s3'] for x in v):9.4f}  {st.mean(x['s6'] for x in v):9.4f}"
              f"  {st.mean(x['succ'] for x in v):9.3f}")
print("\nspread@0.6, with vs without the previous action (bonus and no bonus pooled), unpaired permutation p:")
for f in sorted(R[order[0]]):
    a = [x["s6"] for p in order[:2] for x in R[p][f]]
    b = [x["s6"] for p in order[2:] for x in R[p][f]]
    print(f"  {f / 1e6:.1f}M: without {st.mean(a):.4f} (n={len(a)})  with {st.mean(b):.4f} (n={len(b)})"
          f"  ratio {st.mean(b) / st.mean(a):.2f}  p={perm(a, b):.3f}")
print("\nper seed carry_x at " + " / ".join(f"{f / 1e6:g}M" for f in sorted(R[order[2]])) + ":")
for p in order[2:]:
    for s in range(10):
        print(f"  {p:34s} s{s} " + "  ".join(f"{[x['cx'] for x in R[p][f] if x['seed'] == s][0]:5.2f}" for f in sorted(R[p])))
