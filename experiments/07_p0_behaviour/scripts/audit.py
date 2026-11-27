# per seed: frames, config diffs, p=0 numbers
import csv, json, statistics as st, sys
from pathlib import Path
import torch
R = Path("runs_12M")
presets = ["baseline", "baseline_freeze", "critic", "nogru_no_teammates", "noteam_bonus50", "noteam_no_aux_bonus50"]
base = None
for name in presets:
    rows = []
    for d in sorted(R.glob(f"{name}_s*"), key=lambda p: int(p.name.rsplit("_s", 1)[1])):
        cfg = json.loads((d / "config.json").read_text())
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        ev = {(float(r["p"]), int(r["k"])): r for r in csv.DictReader(open(d / "eval.csv"))}
        r0 = ev[(0.0, 5)]
        rows.append((cfg["seed"], ck["frames"], cfg["total_frames"], float(r0["success"]), float(r0["fell"]),
                     float(r0["progress"]), r0["time_to_goal"], int(r0["episodes"])))
        if base is None:
            base = cfg
    print(f"\n== {name} ({len(rows)} seeds)")
    diffs = {k: v for k, v in json.loads((sorted(R.glob(f'{name}_s*'))[0] / 'config.json').read_text()).items()
             if base.get(k) != v and k not in ("run_name", "seed")}
    print("   config vs baseline:", diffs)
    print("   frames in model.pt:", sorted({r[1] for r in rows}), " total_frames:", sorted({r[2] for r in rows}), " eval episodes:", sorted({r[7] for r in rows}))
    print("   p=0 success per seed:", " ".join(f"s{r[0]}:{r[3]:.2f}" for r in rows))
    s = [r[3] for r in rows]
    print(f"   p=0 success mean {st.mean(s):.3f} sd {st.stdev(s):.3f} min {min(s):.2f} max {max(s):.2f};"
          f" fell {st.mean(r[4] for r in rows):.3f}; progress {st.mean(r[5] for r in rows):.3f};"
          f" time_to_goal {st.mean(float(r[6]) for r in rows if r[6]):.0f}")
