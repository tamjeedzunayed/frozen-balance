# p=0 behaviour for each snapshot -> <run>/snapshot_p0.csv

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_episodes import record  # noqa: E402

FIELDS = ["frames", "success", "fell", "slope", "tilt50", "tilt90", "lined", "easy", "far"]


def behaviour(d: dict) -> dict:
    e, g = d["end_step"], d["goal"]
    req, hd, tl, lined, easy, far = [], [], [], [], [], []
    for i in range(len(e)):
        n = int(e[i])
        pk, pv = d["pkg"][:n, i], d["pkg_vel"][:n, i]
        dx, dy = g[i, 0] - pk[:, 0], g[i, 1] - pk[:, 1]
        m = (dy > 0.2) & (np.arange(n) > 20) & (np.linalg.norm(pv, axis=-1) > 0.01)
        req.append(np.degrees(np.arctan2(np.abs(dx[m]), dy[m])))
        hd.append(np.degrees(np.arctan2(pv[m, 0] * np.sign(dx[m]), pv[m, 1])))
        rot = d["line_rot"][:n, i] % np.pi
        tl.append(np.degrees(np.minimum(rot, np.pi - rot))[20:])
        idx = np.nonzero(dy <= 0.12)[0]
        lined.append(bool(len(idx)) and abs(pk[idx[0], 0] - g[i, 0]) < 0.1)
        dx0, s = abs(g[i, 0] - pk[0, 0]), int(d["outcome"][i]) == 1
        if dx0 < 0.2:
            easy.append(s)
        elif dx0 > 0.4:
            far.append(s)
    req, hd, tl = np.concatenate(req), np.concatenate(hd), np.concatenate(tl)
    k = req < 35
    return {"success": np.mean(d["outcome"] == 1), "fell": np.mean(d["outcome"] == 2),
            "slope": np.polyfit(req[k], hd[k], 1)[0] if k.sum() > 10 else float("nan"),
            "tilt50": np.percentile(tl, 50), "tilt90": np.percentile(tl, 90), "lined": np.mean(lined),
            "easy": np.mean(easy), "far": np.mean(far)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for run in map(Path, args.runs):
        out = run / "snapshot_p0.csv"
        done = {int(r["frames"]) for r in csv.DictReader(open(out))} if out.exists() else set()
        rows = list(csv.DictReader(open(out))) if out.exists() else []
        for snap in sorted((run / "snapshots").glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
            frames = int(snap.stem.split("_")[1])
            if frames in done:
                continue
            b = behaviour(record(str(snap), 0.0, 5, args.episodes, 1000))
            rows.append({"frames": frames, **{k: round(float(v), 4) for k, v in b.items()}})
            print(f"{run.name} {frames / 1e6:5.1f}M: " + " ".join(f"{k} {float(v):.3f}" for k, v in b.items()), flush=True)
        rows.sort(key=lambda r: int(r["frames"]))
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
