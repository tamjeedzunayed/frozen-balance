# python scripts/summarize.py runs_12M

from __future__ import annotations

import argparse
import csv
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezemarl.config import PRESETS  # noqa: E402

CELLS = [(5, 0.0), (5, 0.2), (10, 0.1), (20, 0.05), (20, 0.2)]


def load(dirs: list[str], merge: bool = False, file: str = "eval.csv") -> dict:
    # {label: {seed: [rows]}}, merge pools the same preset across folders
    out: dict = defaultdict(lambda: defaultdict(list))
    for d in dirs:
        for path in sorted(Path(d).glob(f"*/{file}")):
            m = re.fullmatch(r"(.+)_s(\d+)", path.parent.name)
            if not m:
                continue
            label = m.group(1) if merge or len(dirs) == 1 else f"{Path(d).name}/{m.group(1)}"
            with open(path) as f:
                out[label][int(m.group(2))] += list(csv.DictReader(f))
    return out


def order_key(label: str):
    name = label.split("/")[-1]
    names = list(PRESETS)
    return (label.rsplit("/", 1)[0] if "/" in label else "", names.index(name) if name in names else len(names), name)


def fmt(values: list[float]) -> str:
    if not values:
        return "–"
    sd = st.stdev(values) if len(values) > 1 else 0.0
    return f"{st.mean(values):.3f} ± {sd:.3f}"


def table(data: dict, metric: str) -> str:
    head = ["preset", "seeds"] + [f"k={k} p={p}" for k, p in CELLS] + ["mean of p>0", "per seed (p>0)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label in sorted(data, key=order_key):
        by_seed = data[label]
        cells = []
        for k, p in CELLS:
            vals = [float(r[metric]) for rows in by_seed.values() for r in rows
                    if int(r["k"]) == k and float(r["p"]) == p and r.get(metric, "") != ""]
            cells.append(fmt(vals))
        seed_means = []
        for seed in sorted(by_seed):
            vals = [float(r[metric]) for r in by_seed[seed] if float(r["p"]) > 0 and r.get(metric, "") != ""]
            if vals:
                seed_means.append((seed, st.mean(vals)))
        if all(c == "–" for c in cells) and not seed_means:
            continue
        overall = fmt([v for _, v in seed_means])
        per_seed = " / ".join(f"{v:.3f}" for _, v in seed_means)
        lines.append("| " + " | ".join([label, str(len(by_seed))] + cells + [overall, per_seed]) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--metrics", nargs="+", default=["success", "progress", "fell"])
    parser.add_argument("--out", default=None, help="also save the tables to this Markdown file")
    parser.add_argument("--merge", action="store_true", help="pool the same preset across directories")
    parser.add_argument("--only", nargs="+", default=None, help="only these presets")
    parser.add_argument("--file", default="eval.csv", help="which results file in each run folder")
    args = parser.parse_args()
    data = load(args.dirs, args.merge, args.file)
    if args.only:
        data = {k: v for k, v in data.items() if k.split("/")[-1] in args.only}
    if not data:
        raise SystemExit(f"no <preset>_s<seed>/{args.file} found under {args.dirs}")
    text = "\n\n".join(f"**{m}** (mean ± sd over seeds)\n\n{table(data, m)}" for m in args.metrics) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
