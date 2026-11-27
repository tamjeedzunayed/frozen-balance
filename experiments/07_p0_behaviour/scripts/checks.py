import csv, statistics as st
from pathlib import Path
import torch
R = Path("runs_12M")
P = ["baseline", "baseline_freeze", "critic", "nogru_no_teammates", "noteam_bonus50", "noteam_no_aux_bonus50"]
print("deterministic eval grid (eval.csv), success mean over seeds, k=10 row; falls at p=0")
print(f"{'preset':24s} " + " ".join(f"p={p:<5}" for p in (0, .01, .02, .05, .1, .2)))
for name in P:
    ds = sorted(R.glob(f"{name}_s*"))
    vals = {p: [] for p in (0.0, .01, .02, .05, .1, .2)}
    for d in ds:
        for r in csv.DictReader(open(d / "eval.csv")):
            if int(r["k"]) == 10: vals[float(r["p"])].append(float(r["success"]))
    print(f"{name:24s} " + " ".join(f"{st.mean(v):7.3f}" for v in vals.values()))
print("\nsampled actions (eval_stoch_p0.csv) vs mean action, p=0 and p=0.05,k=10")
for name in P:
    ds = [d for d in sorted(R.glob(f"{name}_s*")) if (d / "eval_stoch_p0.csv").exists()]
    if not ds: continue
    s0, s5, d0, d5, f0 = [], [], [], [], []
    for d in ds:
        for r in csv.DictReader(open(d / "eval_stoch_p0.csv")):
            (s0 if float(r["p"]) == 0 else s5).append(float(r["success"]))
            if float(r["p"]) == 0: f0.append(float(r["fell"]))
        for r in csv.DictReader(open(d / "eval.csv")):
            if int(r["k"]) == 10 and float(r["p"]) in (0.0, 0.05): (d0 if float(r["p"]) == 0 else d5).append(float(r["success"]))
    print(f"{name:24s} p=0: sampled {st.mean(s0):.3f} (fell {st.mean(f0):.3f}) vs mean {st.mean(d0):.3f} | p=0.05: sampled {st.mean(s5):.3f} vs mean {st.mean(d5):.3f}")
print("\ntraining log: success and fall rate over the last 20 rollouts (sampled actions, freezes as in training); action std")
for name in P:
    ss, ff, sd = [], [], []
    for d in sorted(R.glob(f"{name}_s*")):
        rows = [r for r in csv.DictReader(open(d / "train_log.csv")) if r["success"]][-20:]
        ss.append(st.mean(float(r["success"]) for r in rows)); ff.append(st.mean(float(r["fell"]) for r in rows))
        sdict = torch.load(d / "model.pt", map_location="cpu", weights_only=False)["actor"]
        k = [k for k in sdict if "log_std" in k]
        sd.append(float(sdict[k[0]].exp().mean()) if k else float("nan"))
    print(f"{name:24s} train success {st.mean(ss):.3f}  fell {st.mean(ff):.3f}  action std {st.mean(sd):.3f}")
