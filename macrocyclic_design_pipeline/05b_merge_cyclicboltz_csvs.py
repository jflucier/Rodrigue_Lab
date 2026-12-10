#!/usr/bin/env python3
"""
05b_merge_cyclicboltz_csvs.py <out-dir> [--expected-tasks T]

Writes in <out-dir>:
  cboltz_summary.csv         all rows
  consensus_hits.csv         agree==True (AfCycDesign + CyclicBoltz1 agree on pose)
  tiebreak_candidates.csv    agree==False, no error (candidates for Chai-1/AF3 tiebreak)
  cboltz_errors.csv          rows with an error
  consensus_hits.fasta       binder sequences of consensus hits

With --afcyc-csv, the step-4 metrics are joined onto every row by design id.
Without it the consensus file carries only CyclicBoltz1's own numbers, and
every downstream consumer has to re-join step 4 itself -- which is easy to
forget, and fails silently as a quietly smaller metric set.
Column names match 06b/07b: rmsd -> rmsd_afcyc_vs_input, ipae -> ipae_afcyc,
plddt -> plddt_afcyc. They are NOT called rmsd/ipae here, because rmsd would
be ambiguous beside rmsd_binder and rmsd_target.
"""
import argparse
import csv
import glob
import re
from pathlib import Path


COLS = ["design", "round", "sequence", "rmsd_binder", "rmsd_target", "agree", "iptm", "ptm",
        "confidence_score", "complex_plddt", "complex_iplddt", "ref_source", "error"]

# (column in 04b afcyc_filter_summary.csv, column written here). Same mapping
# 06b and 07b use, so one name means one thing across the pipeline.
AF_CARRY = [("rmsd", "rmsd_afcyc_vs_input"), ("ipae", "ipae_afcyc"),
            ("ipae_m0", "ipae_m0_afcyc"), ("ipae_max", "ipae_max_afcyc"),
            ("plddt", "plddt_afcyc")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--expected-tasks", type=int, default=None)
    ap.add_argument("--afcyc-csv", default=None,
                    help="04b afcyc_filter_summary.csv. Joins ipae/rmsd/plddt "
                         "onto every row by design id, so the consensus file "
                         "is self-contained for steps 7 and 9.")
    a = ap.parse_args()
    out = Path(a.out_dir)

    rows, fields, seen = [], None, set()
    for f in sorted(glob.glob(str(out / "logs" / "cboltz_task*.csv"))):
        m = re.search(r"cboltz_task(\d+)\.csv$", f)
        if not m or int(m.group(1)) >= 100000:
            continue
        seen.add(int(m.group(1)))
        with open(f, newline="") as fh:
            allrows = [r for r in csv.reader(fh) if r]
        if not allrows:
            print(f"[WARN] {f}: empty, skipped")
            continue
        has_hdr = allrows[0][0] == "design"
        hdr = allrows[0] if has_hdr else COLS
        if not has_hdr:
            print(f"[WARN] {f}: no header line, assuming standard columns")
        if "error" not in hdr:
            print(f"[WARN] {f}: unexpected header {hdr}, skipped")
            continue
        fields = fields or hdr
        for r in (allrows[1:] if has_hdr else allrows):
            if r[0] == "design":
                continue
            r = (r + [""] * len(hdr))[:len(hdr)]
            rows.append(dict(zip(hdr, r)))
    shards = [f for f in glob.glob(str(out / "logs" / "cboltz_task*.csv"))
              if (re.search(r"cboltz_task(\d+)\.csv$", f) and int(re.search(r"cboltz_task(\d+)\.csv$", f).group(1)) >= 100000)]
    if shards:
        print(f"[WARN] {len(shards)} unmerged shard CSV(s) in logs/ (tasks still running or a worker failed); "
              f"they are ignored here")
    if a.expected_tasks:
        miss = sorted(set(range(1, a.expected_tasks + 1)) - seen)
        if miss:
            print(f"[WARN] {len(miss)} task CSV(s) missing: {miss[:20]}{' ...' if len(miss) > 20 else ''}")
    if not rows:
        raise SystemExit("no rows found")

    # --- join step 4 -----------------------------------------------------
    if a.afcyc_csv:
        af = {}
        with open(a.afcyc_csv, newline="") as fh:
            rdr = csv.DictReader(fh)
            have = [(src, dst) for src, dst in AF_CARRY
                    if src in (rdr.fieldnames or [])]
            if "design" not in (rdr.fieldnames or []):
                raise SystemExit(f"[FATAL] {a.afcyc_csv} has no 'design' column")
            for r in rdr:
                if r.get("design"):
                    af[r["design"]] = {dst: r.get(src, "") for src, dst in have}
        miss = [src for src, _ in AF_CARRY if src not in [s_ for s_, _ in have]]
        if miss:
            print(f"[WARN] {a.afcyc_csv} has no {miss}; those columns will be "
                  f"absent downstream")
        added = [dst for _, dst in have]
        fields = (fields or COLS) + [c for c in added if c not in (fields or COLS)]
        hit = 0
        for r in rows:
            got = af.get(r.get("design"))
            if got:
                hit += 1
                r.update(got)
            else:
                r.update({c: "" for c in added})
        print(f"[*] step 4 join: {hit}/{len(rows)} row(s) matched in "
              f"{a.afcyc_csv}; added {added}")
        if hit == 0:
            print("[WARN] nothing matched -- design ids differ between the two "
                  "files. Check you pointed at the same target's step 4 output.")
        elif hit < len(rows):
            # An afcyc ERROR row has no metrics but still exists, so a real
            # miss means the design was never predicted at step 4 at all.
            print(f"[WARN] {len(rows) - hit} row(s) had no step-4 entry; their "
                  f"{added} are empty.")
    else:
        print("[*] no --afcyc-csv: consensus_hits.csv will carry CyclicBoltz1 "
              "metrics only. Steps 7/9 will then need the step-4 file passed "
              "separately.")

    def write(name, subset):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(subset)

    ok = [r for r in rows if not r.get("error")]
    cons = sorted((r for r in ok if r["agree"] == "True"), key=lambda r: float(r["rmsd_binder"]))
    dis = [r for r in ok if r["agree"] != "True"]
    write("cboltz_summary.csv", rows)
    write("consensus_hits.csv", cons)
    write("tiebreak_candidates.csv", dis)
    write("cboltz_errors.csv", [r for r in rows if r.get("error")])
    with open(out / "consensus_hits.fasta", "w") as fh:
        for r in cons:
            fh.write(f">{r['design']} rmsd={r['rmsd_binder']} iptm={r['iptm']}\n{r['sequence']}\n")

    print(f"rows {len(rows)} | consensus {len(cons)} | disagree {len(dis)} | errors {len(rows) - len(ok)}")
    if ok:
        print(f"agreement rate (of successful predictions): {100 * len(cons) / len(ok):.1f}%")


if __name__ == "__main__":
    main()
