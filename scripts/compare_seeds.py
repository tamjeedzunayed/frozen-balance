# permutation test on the per-seed means
# python scripts/compare_seeds.py runs_12M baseline_freeze critic

from __future__ import annotations

import argparse
import itertools
import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load  # noqa: E402


def seed_values(by_seed: dict, metric: str, ps: list[float] | None = None) -> list[float]:
    # per seed mean over the p > 0 cells (or ps)
    keep = (lambda p: p > 0) if ps is None else (lambda p: any(abs(p - q) < 1e-9 for q in ps))
    out = []
    for seed in sorted(by_seed):
        vals = [float(r[metric]) for r in by_seed[seed] if keep(float(r["p"])) and r.get(metric, "") != ""]
        if vals:
            out.append(st.mean(vals))
    return out


def permutation_p(a: list[float], b: list[float], max_exact: int = 200_000, draws: int = 100_000) -> float:
    pooled = a + b
    n, na = len(pooled), len(a)
    real = abs(st.mean(a) - st.mean(b))
    total = sum(pooled)

    def diff(idx) -> float:
        sa = sum(pooled[i] for i in idx)
        return abs(sa / na - (total - sa) / (n - na))

    if math.comb(n, na) <= max_exact:
        splits = list(itertools.combinations(range(n), na))
        hits = sum(diff(idx) >= real - 1e-12 for idx in splits)
        return hits / len(splits)
    rng = random.Random(0)
    hits = sum(diff(rng.sample(range(n), na)) >= real - 1e-12 for _ in range(draws))
    return (hits + 1) / (draws + 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", help="runs folder, e.g. runs_12M")
    parser.add_argument("presets", nargs="+", help="presets to compare, every pair")
    parser.add_argument("--metric", default="success")
    parser.add_argument("--p", default=None, help="comma-separated p values to average over, e.g. 0.1,0.2 (default: all p > 0)")
    parser.add_argument("--out", default=None, help="also save the table to this Markdown file")
    parser.add_argument("--file", default="eval.csv", help="which results file in each run folder")
    args = parser.parse_args()

    ps = [float(q) for q in args.p.split(",")] if args.p else None
    data = load([args.dir], file=args.file)
    values = {}
    for name in args.presets:
        if name not in data:
            raise SystemExit(f"no runs of {name} under {args.dir}")
        values[name] = seed_values(data[name], args.metric, ps)

    cells = "p > 0" if ps is None else "p in {" + ", ".join(f"{q:g}" for q in ps) + "}"
    lines = [f"**{args.metric}**, mean over the {cells} cells, one value per seed", "",
             "| preset | seeds | mean ± sd | per seed |", "|---|---|---|---|"]
    for name, v in values.items():
        sd = st.stdev(v) if len(v) > 1 else 0.0
        lines.append(f"| {name} | {len(v)} | {st.mean(v):.3f} ± {sd:.3f} | {' / '.join(f'{x:.3f}' for x in v)} |")
    lines += ["", "| A | B | A − B | permutation p (two-sided) |", "|---|---|---|---|"]
    for a, b in itertools.combinations(args.presets, 2):
        d = st.mean(values[a]) - st.mean(values[b])
        lines.append(f"| {a} | {b} | {d:+.3f} | {permutation_p(values[a], values[b]):.3f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
