#!/usr/bin/env python3
"""
04e_regate_afcyc.py

Recompute the `passed` column in step 4's per-task CSVs using a new iPAE /
RMSD / pLDDT cutoff, WITHOUT re-running any AfCycDesign prediction.

Why this exists: 04_afcycdesign_filter.py bakes `passed` into
logs/afcyc_r*_task*.csv at prediction time, and 05_generate_cyclicboltz_pipeline.py
reads only rows with passed == "True". Changing a cutoff therefore looks like it
needs a full re-predict -- but `ipae`, `rmsd` and `plddt` are already recorded
for every design, so the gate can simply be re-evaluated in place.

Rows with passed == "ERROR" are left untouched.

Usage:
    # look first, change nothing
    python 04e_regate_afcyc.py <04 out-dir> --ipae-cutoff 0.40 --dry-run

    # apply (originals are copied to logs/pre_regate_<stamp>/)
    python 04e_regate_afcyc.py <04 out-dir> --ipae-cutoff 0.40

    # then rebuild the summary
    python 04b_merge_afcyc_csvs.py <04 out-dir> \
        --afcyc-csv ...   # (04b takes no --afcyc-csv; see README)
"""
import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

HEADERS = ["design", "rmsd", "ipae", "ipae_m0", "ipae_max", "plddt", "passed", "error"]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="step 4 output dir (the one holding logs/)")
    ap.add_argument("--ipae-cutoff", type=float, required=True)
    ap.add_argument("--rmsd-cutoff", type=float, default=1.5)
    ap.add_argument("--plddt-cutoff", type=float, default=0.0,
                    help="0 disables the pLDDT gate, as in step 4")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would change and write nothing")
    a = ap.parse_args()

    logs = Path(a.out_dir) / "logs"
    files = sorted(logs.glob("afcyc_r*_task*.csv"))
    if not files:
        sys.exit(f"no afcyc_r*_task*.csv under {logs}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = logs / f"pre_regate_{stamp}"

    tot = was = now = err = skipped = 0
    for p in files:
        with open(p, newline="") as fh:
            rows = list(csv.DictReader(fh))
        changed = False
        for r in rows:
            if str(r.get("passed")).upper() == "ERROR":
                err += 1
                continue
            ipae, rmsd, plddt = fnum(r.get("ipae")), fnum(r.get("rmsd")), fnum(r.get("plddt"))
            if ipae is None or rmsd is None:
                skipped += 1
                continue
            tot += 1
            if str(r.get("passed")) == "True":
                was += 1
            ok = (ipae < a.ipae_cutoff) and (rmsd < a.rmsd_cutoff)
            if a.plddt_cutoff > 0:
                ok = ok and (plddt is not None and plddt > a.plddt_cutoff)
            if ok:
                now += 1
            if str(r.get("passed")) != str(ok):
                r["passed"] = str(ok)
                changed = True
        if changed and not a.dry_run:
            backup.mkdir(parents=True, exist_ok=True)
            if not (backup / p.name).exists():
                shutil.copy2(p, backup / p.name)
            with open(p, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=HEADERS)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in HEADERS})

    print(f"files            : {len(files)}")
    print(f"scored designs   : {tot}  (errors left alone: {err}"
          + (f", unparsable: {skipped}" if skipped else "") + ")")
    print(f"passed before    : {was}  ({100 * was / tot:.3f}%)" if tot else "")
    print(f"passed after     : {now}  ({100 * now / tot:.3f}%)" if tot else "")
    print(f"cutoffs          : iPAE < {a.ipae_cutoff}, RMSD < {a.rmsd_cutoff} A"
          + (f", pLDDT > {a.plddt_cutoff}" if a.plddt_cutoff > 0 else ", pLDDT gate off"))
    if a.dry_run:
        print("\n[dry run] nothing written.")
    else:
        print(f"\noriginals copied to {backup}")
        print("now re-run:  python 04b_merge_afcyc_csvs.py " + str(Path(a.out_dir)))


if __name__ == "__main__":
    main()
