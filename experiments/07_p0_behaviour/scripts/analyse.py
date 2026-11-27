import csv, sys, collections
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k, v in r.items():
        if k not in ("preset",):
            try: r[k] = float(v)
            except ValueError: r[k] = float(v == "True")
P = ["baseline", "baseline_freeze", "critic", "critic_prevact", "noteam_no_prevact", "noteam_no_aux", "nogru_no_teammates",
     "baseline_freeze_bonus50", "noteam_bonus50", "noteam_no_aux_bonus50"]
by = collections.defaultdict(list)
for r in rows: by[r["preset"]].append(r)

def m(rs, k): return np.mean([r[k] for r in rs]) if rs else float("nan")
def md(rs, k):
    v = [r[k] for r in rs if not np.isnan(r[k])]
    return np.median(v) if v else float("nan")

print("== outcome per preset (mean over all seed x episode)")
print(f"{'preset':26s} {'n':>4s} {'succ':>5s} {'fell':>5s} {'tout':>5s} | succ: step  onLineEnd speedEnd tiltEnd | tout: closest overshoot dxAtHeight finalDx finalDy passedH")
for p in P:
    rs = by[p]; s = [r for r in rs if r["outcome"] == 1]; t = [r for r in rs if r["outcome"] == 0]
    print(f"{p:26s} {len(rs)//200:4d} {np.mean([r['outcome']==1 for r in rs]):5.3f} {np.mean([r['outcome']==2 for r in rs]):5.3f} {np.mean([r['outcome']==0 for r in rs]):5.3f} |"
          f" {md(s,'end'):5.0f} {m(s,'on_line_end'):9.2f} {md(s,'speed_end'):8.3f} {md(s,'tilt_end'):7.3f} |"
          f" {md(t,'closest'):7.3f} {md(t,'overshoot'):9.3f} {md(t,'dx_at_height'):10.3f} {md(t,'final_dx'):7.3f} {md(t,'final_dy'):7.3f} {np.mean([r['t_height']>=0 for r in t]):7.2f}")

print("\n== behaviour (all episodes, mean)")
keys = ["vy_mean", "vx_toward", "frac_x_toward", "tilt_mean", "act_up", "act_x_abs", "act_sat", "line_vx_mean", "along_absmax", "on_line_frac"]
print(f"{'preset':26s} " + " ".join(f"{k:>12s}" for k in keys))
for p in P:
    print(f"{p:26s} " + " ".join(f"{m(by[p], k):12.4f}" for k in keys))
