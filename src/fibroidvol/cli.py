"""Command line: fibroidvol demo | case | batch"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from . import phantom
from .measure import number_fibroids, summarise
from .render import save_3d, save_overlay
from .scan import find_cases, load_case
from .split import MAX_BRIDGE

FIBROID_COLUMNS = ["case_id", "fibroid", "volume_ml", "ellipsoid_ml", "ellipsoid_error_percent",
                   "solidity", "max_diameter_mm", "d1_mm", "d2_mm", "d3_mm", "slices", "parts_in_lump"]


def run_case(seg_path: Path, out: Path, min_ml: float, split: bool, max_bridge: float) -> None:
    case = load_case(seg_path)
    summary, fibroids = summarise(case, min_ml, split, max_bridge)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(fibroids, columns=FIBROID_COLUMNS)
    table.round(2).to_csv(out / f"{case.case_id}_fibroids.csv", index=False)
    save_3d(case, out / f"{case.case_id}_3d.html")
    save_overlay(case, out / f"{case.case_id}_overlay.png", number_fibroids(case, split, max_bridge)[0])

    print(f"\n{case.case_id}")
    print(f"Uterus {summary['uterus_ml']:.1f} mL, fibroids {summary['fibroid_ml']:.1f} mL "
          f"({summary['fibroid_percent']:.0f}%)")
    print(table.drop(columns=["case_id", "max_diameter_mm"]).round(2).to_string(index=False))
    if summary["specks_skipped"]:
        print(f"Left out {summary['specks_skipped']} speck(s) under {min_ml} mL")
    if case.position_from_scan:
        print("The outline file has no position, so the scan's was used: check the overlay picture")
    print(f"Saved to {out}/")


def progress_bar(items: list, width: int = 30):
    """Go through items while drawing a live bar with the time left."""
    start, total = time.monotonic(), len(items)
    live = sys.stderr.isatty()  # no bar when the output goes to a file

    def draw(done: int, note: str) -> None:
        if live:
            full = width * done // total
            bar = "█" * full + "░" * (width - full)
            print(f"\r{bar} {done}/{total} ({100 * done // total}%)  {note:<24}",
                  end="", file=sys.stderr, flush=True)

    draw(0, "starting")
    for done, item in enumerate(items, start=1):
        yield item
        spent = time.monotonic() - start
        left = round(spent / done * (total - done))
        draw(done, f"about {left // 60}:{left % 60:02d} left" if done < total
             else f"took {int(spent) // 60}:{int(spent) % 60:02d}")
    if live:
        print(file=sys.stderr)


def run_batch(folder: Path, out: Path, min_ml: float, split: bool, max_bridge: float) -> int:
    paths = find_cases(folder)
    if not paths:
        print(f"No *_seg.nii.gz or *_seq.nii.gz files found under {folder}", file=sys.stderr)
        return 1
    cases, fibroids, failed = [], [], []
    for path in progress_bar(paths):
        try:
            summary, rows = summarise(load_case(path), min_ml, split, max_bridge)
        except Exception as error:  # one bad file should not stop the other 299
            failed.append({"file": str(path), "problem": str(error)})
            continue
        cases.append(summary)
        fibroids += rows
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cases).round(2).to_csv(out / "cases.csv", index=False)
    pd.DataFrame(fibroids, columns=FIBROID_COLUMNS).round(2).to_csv(
        out / "fibroids.csv", index=False)
    pd.DataFrame(failed, columns=["file", "problem"]).to_csv(out / "failed.csv", index=False)
    print(f"Measured {len(cases)} cases and {len(fibroids)} fibroids, "
          f"{len(failed)} failed. Saved to {out}/")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="fibroidvol", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run on a made-up uterus, no download needed")
    case = commands.add_parser("case", help="measure and draw one case")
    case.add_argument("labels", type=Path, help="path to a *_seg.nii.gz file")
    batch = commands.add_parser("batch", help="measure every case in a folder")
    batch.add_argument("folder", type=Path)
    for command in (demo, case, batch):
        command.add_argument("--out", type=Path, default=Path("output"))
        command.add_argument("--min-ml", type=float, default=0.1,
                             help="ignore fibroid specks smaller than this (default 0.1)")
        command.add_argument("--split", action="store_true",
                             help="separate touching fibroids joined by a narrow bridge")
        command.add_argument("--max-bridge", type=float, default=MAX_BRIDGE,
                             help="with --split: split where the bridge is thinner than this "
                                  "share of the smaller fibroid (default 0.6, higher splits more)")
    args = parser.parse_args()

    if args.command == "batch":
        return run_batch(args.folder, args.out, args.min_ml, args.split, args.max_bridge)
    path = phantom.write_demo(args.out / "demo_data") if args.command == "demo" else args.labels
    run_case(path, args.out, args.min_ml, args.split, args.max_bridge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
