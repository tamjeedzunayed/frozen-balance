# copy a batch of runs to experiments/<name>/, zip the models to archive/

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = {".json", ".csv", ".log", ".txt", ".md"}


def preset_of(path: Path, src: Path) -> str | None:
    for part in path.relative_to(src).parts:
        m = re.fullmatch(r"(.+)_s\d+(\.log)?", part)
        if m:
            return m.group(1)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", help="runs folder to archive, e.g. runs_12M")
    parser.add_argument("--name", required=True, help="folder name under experiments/")
    parser.add_argument("--note", default="", help="what this batch was for (goes in NOTES.md)")
    parser.add_argument("--presets", nargs="+", default=None, help="only archive these presets' runs")
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()

    src = Path(args.runs)
    dest = ROOT / "experiments" / args.name
    dest.mkdir(parents=True, exist_ok=True)

    def wanted(f: Path) -> bool:
        if args.presets is None:
            return True
        return preset_of(f, src) in args.presets

    n = 0
    for f in src.rglob("*"):
        if f.is_file() and f.suffix in KEEP and wanted(f):
            target = dest / "runs" / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            n += 1
    print(f"[archive] copied {n} files to {dest / 'runs'}")

    py = sys.executable
    plot = [py, "-m", "freezemarl.plot", "--out", str(dest / "plots")]
    plot += ["--runs", str(src)] if args.presets is None else ["--runs", str(dest / "runs"), "--context", str(src)]
    subprocess.run(plot, cwd=ROOT, check=True)
    table_src = src if args.presets is None else dest / "runs"
    subprocess.run([py, str(ROOT / "scripts" / "summarize.py"), str(table_src), "--out", str(dest / "summary.md"),
                    "--metrics", "success", "progress", "fell", "det_acc_self", "det_acc_team", "det_latency"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    notes = dest / "NOTES.md"
    if args.note and not notes.exists():
        notes.write_text(f"# {args.name}\n\nSource folder: `{src.as_posix()}`\n\n{args.note}\n", encoding="utf-8")

    if not args.no_zip:
        (ROOT / "archive").mkdir(exist_ok=True)
        if args.presets is None:
            path = shutil.make_archive(str(ROOT / "archive" / args.name), "zip", root_dir=src)
        else:
            path = ROOT / "archive" / f"{args.name}.zip"
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                for f in src.rglob("*"):
                    if f.is_file() and wanted(f):
                        z.write(f, f.relative_to(src))
        print(f"[archive] zipped {src} (models included) to {path}")


if __name__ == "__main__":
    main()
