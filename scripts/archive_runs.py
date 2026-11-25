# copy a batch of runs to experiments/<name>/, zip the models to archive/

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = {".json", ".csv", ".log", ".txt", ".md"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", help="runs folder to archive, e.g. runs_12M")
    parser.add_argument("--name", required=True, help="folder name under experiments/")
    parser.add_argument("--note", default="", help="what this batch was for (goes in NOTES.md)")
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()

    src = Path(args.runs)
    dest = ROOT / "experiments" / args.name
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.rglob("*"):
        if f.is_file() and f.suffix in KEEP:
            target = dest / "runs" / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            n += 1
    print(f"[archive] copied {n} files to {dest / 'runs'}")

    py = sys.executable
    subprocess.run([py, "-m", "freezemarl.plot", "--runs", str(src), "--out", str(dest / "plots")], cwd=ROOT, check=True)
    subprocess.run([py, str(ROOT / "scripts" / "summarize.py"), str(src), "--out", str(dest / "summary.md"),
                    "--metrics", "success", "progress", "fell", "det_acc_self", "det_acc_team", "det_latency"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    notes = dest / "NOTES.md"
    if args.note and not notes.exists():
        notes.write_text(f"# {args.name}\n\nSource folder: `{src.as_posix()}`\n\n{args.note}\n", encoding="utf-8")

    if not args.no_zip:
        (ROOT / "archive").mkdir(exist_ok=True)
        path = shutil.make_archive(str(ROOT / "archive" / args.name), "zip", root_dir=src)
        print(f"[archive] zipped {src} (models included) to {path}")


if __name__ == "__main__":
    main()
