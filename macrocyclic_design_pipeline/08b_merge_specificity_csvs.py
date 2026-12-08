#!/usr/bin/env python3
"""
08b_merge_specificity_csvs.py

Stitches the per-shard CSVs from a sharded step-08 run into one table. Only
needed when 08_generate_specificity_pipeline.py was given --n-shards > 1; a
single job writes specificity.csv directly and this script has nothing to do.

    python 08b_merge_specificity_csvs.py <08 out-dir>
"""
import argparse
import csv
import glob
import json
import math
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--expected-shards", type=int, default=None,
                    help="default: n_shards from the run's params.json")
    a = ap.parse_args()
    out = Path(a.out_dir)

    params = {}
    pj = out / "params.json"
    if pj.is_file():
        try:
            params = json.loads(pj.read_text())
        except ValueError:
            pass
    expected = a.expected_shards or params.get("n_shards")

    rows, seen = [], set()
    for f in sorted(glob.glob(str(out / "specificity.shard*.csv"))):
        m = re.search(r"\.shard(\d+)\.csv$", f)
        if m:
            seen.add(int(m.group(1)))
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"no specificity.shard*.csv under {out} "
                         f"(an unsharded run writes specificity.csv directly)")
    if expected:
        missing = sorted(set(range(1, expected + 1)) - seen)
        if missing:
            print(f"[WARN] {len(missing)} shard(s) MISSING: {missing}")
            print("       This run is INCOMPLETE; designs from those shards are absent.")

    # A design should appear in exactly one shard; duplicates mean shards overlapped.
    by_design = {}
    dupes = 0
    for r in rows:
        if r["design"] in by_design:
            dupes += 1
        by_design[r["design"]] = r
    if dupes:
        print(f"[WARN] {dupes} design(s) appeared in more than one shard; last wins")

    merged = sorted(by_design.values(), key=lambda r: r["design"])
    fields = list(merged[0])
    for name, subset in (("specificity.csv", merged),
                         ("specificity_passed.csv",
                          [r for r in merged if r.get("passed") == "True"])):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore",
                               lineterminator="\n")
            w.writeheader()
            w.writerows(subset)

    scored = [r for r in merged if r.get("passed")]
    passed = [r for r in scored if r["passed"] == "True"]
    errs = [r for r in merged if r.get("error")]
    print(f"merged {len(seen)} shard(s) -> {len(merged)} design(s)")
    print(f"passed {len(passed)}/{len(scored)}"
          + (f" | {len(errs)} error(s)" if errs else ""))
    tms = sorted(float(r["best_tm"]) for r in scored if r.get("best_tm"))
    if tms:
        print(f"best off-target TM: min {tms[0]:.3f}  median {tms[len(tms)//2]:.3f}  "
              f"max {tms[-1]:.3f}")
    print(f"-> {out / 'specificity.csv'}")


if __name__ == "__main__":
    main()
