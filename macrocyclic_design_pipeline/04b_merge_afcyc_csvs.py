#!/usr/bin/env python3
"""
04b_merge_afcyc_csvs.py

Merges the per-array-task CSVs written by 04_afcycdesign_filter.py
(<out-dir>/logs/afcyc_r<round>_task<n>.csv) into one summary table,
de-duplicated by design name, with a 'round' column added.

By default every round found under <out-dir>/logs/ is merged into a single file:

    python 04b_merge_afcyc_csvs.py <out-dir>
      -> <out-dir>/afcyc_filter_summary.csv

Pass --round to restrict to one round (the old per-round behaviour):

    python 04b_merge_afcyc_csvs.py <out-dir> --round 4
      -> <out-dir>/afcyc_filter_summary_r4.csv

Design names already carry the round (..._r<N>), so names stay unique across
rounds and the merged table has one row per design.

Duplicates: files are read oldest-first by modification time (rows within a
file in order), so the most recently written row wins.

Output format follows the extension of --out-csv: .tsv/.tab is written
tab-separated, anything else comma-separated. 04c_derive_target_cutoff.py and
06b_merge_chai_csvs.py read either.

Feed the resulting file to 04c_derive_target_cutoff.py, and to
06b_merge_chai_csvs.py --afcyc-csv to carry the AfCycDesign metrics into the
final hit table.
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

PAT = re.compile(r"afcyc_r(\d+)_task(\d+)\.csv$")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="The --out-dir used with 04_generate_afcyc_pipeline.py")
    ap.add_argument("--round", type=int, default=None,
                    help="Merge only this round. Default: every round found.")
    ap.add_argument("--out-csv", default=None,
                    help="Default: <out_dir>/afcyc_filter_summary.csv, or "
                         "afcyc_filter_summary_r<round>.csv with --round. "
                         "A .tsv/.tab extension writes a tab-separated file.")
    ap.add_argument("--expected-tasks", type=int, default=None,
                    help="Warn about task CSVs that are missing from logs/ (per round)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    parts = []
    for p in (out_dir / "logs").glob("afcyc_r*_task*.csv"):
        m = PAT.search(p.name)
        if m and (args.round is None or int(m.group(1)) == args.round):
            parts.append((int(m.group(1)), int(m.group(2)), p))
    if not parts:
        where = f"round {args.round}" if args.round is not None else "any round"
        sys.exit(f"No logs/afcyc_r*_task*.csv files for {where} under {out_dir}")
    parts.sort(key=lambda t: t[2].stat().st_mtime)
    rounds = sorted({r for r, _, _ in parts})

    rows_by_design = {}
    fieldnames = None
    seen_tasks = {}            # round -> {task ids}
    n_rows = n_bad = n_empty = 0

    for rnd, task, part in parts:
        if part.stat().st_size == 0:
            print(f"[WARN] skipping empty file {part.name}", file=sys.stderr)
            n_empty += 1
            continue
        with open(part, newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                print(f"[WARN] skipping {part.name}: no header", file=sys.stderr)
                n_empty += 1
                continue
            if "design" not in reader.fieldnames:
                sys.exit(f"{part.name}: no 'design' column ({reader.fieldnames})")
            if fieldnames is None:
                fieldnames = list(reader.fieldnames)
            elif set(reader.fieldnames) != set(fieldnames):
                sys.exit(f"{part.name}: column mismatch ({reader.fieldnames} vs {fieldnames})")
            seen_tasks.setdefault(rnd, set()).add(task)
            for row in reader:
                # Truncated/half-written rows: extra fields land under key None,
                # missing fields come back as None.
                if None in row or any(v is None for v in row.values()) or not row["design"]:
                    n_bad += 1
                    continue
                n_rows += 1
                row["round"] = str(rnd)
                rows_by_design[row["design"]] = row

    if fieldnames is None:
        sys.exit("No usable task CSVs found.")
    # 'round' sits next to 'design' rather than at the end
    fieldnames = ["design", "round"] + [c for c in fieldnames if c != "design"]

    if args.out_csv:
        out_csv = Path(args.out_csv)
    elif args.round is not None:
        out_csv = out_dir / f"afcyc_filter_summary_r{args.round}.csv"
    else:
        out_csv = out_dir / "afcyc_filter_summary.csv"
    delim = "\t" if out_csv.suffix.lower() in (".tsv", ".tab") else ","

    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter=delim)
        writer.writeheader()
        for design in sorted(rows_by_design, key=lambda d: (int(rows_by_design[d]["round"]), d)):
            writer.writerow({k: rows_by_design[design].get(k, "") for k in fieldnames})
    os.replace(tmp, out_csv)

    n_tasks = sum(len(v) for v in seen_tasks.values())
    print(f"Rounds merged: {', '.join(map(str, rounds))}")
    print(f"Merged {n_tasks} task CSVs ({n_empty} empty skipped) -> {len(rows_by_design)} designs "
          f"-> {out_csv}")
    for rnd in rounds:
        sub = [r for r in rows_by_design.values() if r["round"] == str(rnd)]
        vals = [r.get("passed", "").lower() for r in sub]
        print(f"  round {rnd}: {len(sub):7d} designs | {vals.count('true'):7d} passed "
              f"| {vals.count('error'):5d} errors | {len(seen_tasks[rnd])} task CSV(s)")
    allv = [r.get("passed", "").lower() for r in rows_by_design.values()]
    print(f"  total  : {len(rows_by_design):7d} designs | {allv.count('true'):7d} passed "
          f"| {allv.count('error'):5d} errors")
    print(f"Rows read: {n_rows}; duplicates overwritten: {n_rows - len(rows_by_design)}; "
          f"malformed rows skipped: {n_bad}")

    if args.expected_tasks:
        for rnd in rounds:
            missing = sorted(set(range(1, args.expected_tasks + 1)) - seen_tasks[rnd])
            if missing:
                shown = ", ".join(map(str, missing[:30])) + (" ..." if len(missing) > 30 else "")
                print(f"[WARN] round {rnd}: {len(missing)}/{args.expected_tasks} task files missing "
                      f"(not run, failed, or fully skipped): {shown}", file=sys.stderr)
            else:
                print(f"Round {rnd}: all {args.expected_tasks} expected task files present.")


if __name__ == "__main__":
    main()
