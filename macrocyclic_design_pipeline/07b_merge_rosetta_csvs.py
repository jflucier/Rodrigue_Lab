#!/usr/bin/env python3
"""
07b_merge_rosetta_csvs.py

Merges the per-task CSVs from step 07 into one table, and -- only if you ask
for it -- applies cutoffs to produce a selection.

    python 07b_merge_rosetta_csvs.py <07 out-dir> --expected-tasks T \
        [--hits-csv <06 out>/final_consensus_hits.csv] [--select]

Outputs:
  rosetta_metrics.csv    every design with ddG / SAP / CMS, joined to the
                         step-04/05/06 metrics when --hits-csv is given
  rosetta_errors.csv     designs Rosetta could not score, with the reason
  rosetta_selection.csv  only with --select (see below)

ON FILTERING. Methods 2.4 is a measurement step: Rosetta "calculate[s] the
binding affinity (ddG), spatial aggregation propensity (SAP), and the contact
molecular surface area (CMS)". The cutoffs quoted for MCL1 (ddG < -40, SAP <
35, CMS > 300) are not a universal filter -- the paper chose them per target
off the score distributions (Supplementary Fig. 4), and used them to build ONE
of two candidate lists:

    "We generated two lists of candidates, one using Rosetta metrics ddG <
    -40 kcal/mol, SAP < 35, CMS > 300 A^2, and the other of designs with iPAE
    < 0.28. The two lists were merged leaving 26 designs spanning those with
    the best Rosetta metrics, those with the best AfCycDesign metrics, and
    those with both."

--select reproduces that union: a design is selected if it passes the Rosetta
cutoffs OR the iPAE cutoff, and the `selection` column records which. Look at
the printed distribution first and set the cutoffs from it rather than
inheriting MCL1's.
"""
import argparse
import csv
import glob
import json
import math
import re
import statistics
from pathlib import Path

# Columns carried over when --hits-csv is a table 06b already joined.
CARRY = ["round", "sequence", "validation", "n_designs", "ipae_afcyc",
         "rmsd_afcyc_vs_input", "plddt_afcyc", "rmsd_boltz_vs_afcyc", "iptm_boltz"]

# With step 06 retired there is no 06b output to join against, so step 07 does
# the join itself from the step-04 and step-05 tables. Source column -> output
# column, matching the names 06b used so downstream code sees one schema either
# way.
AF_DIRECT = [("rmsd", "rmsd_afcyc_vs_input"), ("ipae", "ipae_afcyc"),
             ("ipae_m0", "ipae_m0_afcyc"), ("ipae_max", "ipae_max_afcyc"),
             ("plddt", "plddt_afcyc")]
CB_DIRECT = [("sequence", "sequence"), ("round", "round"),
             ("rmsd_binder", "rmsd_boltz_vs_afcyc"),
             ("rmsd_target", "rmsd_target_boltz_vs_afcyc"),
             ("iptm", "iptm_boltz"), ("ptm", "ptm_boltz"),
             ("confidence_score", "confidence_score_boltz"),
             ("complex_plddt", "complex_plddt_boltz"),
             ("complex_iplddt", "complex_iplddt_boltz")]


def read(path):
    delim = "\t" if Path(path).suffix.lower() in (".tsv", ".tab") else ","
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def fnum(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def q(vals, p):
    s = sorted(vals)
    i = p * (len(s) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def describe(name, vals, unit=""):
    if not vals:
        print(f"  {name:6s} no values")
        return
    print(f"  {name:6s} n={len(vals):5d}  min {min(vals):9.2f}  p25 {q(vals, .25):9.2f}  "
          f"median {statistics.median(vals):9.2f}  p75 {q(vals, .75):9.2f}  "
          f"max {max(vals):9.2f}  {unit}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--expected-tasks", type=int, default=None,
                    help="default: derived from the run's params.json "
                         "(ceil(n_designs / chunk_size)), so an unfinished run is "
                         "reported rather than silently merged")
    ap.add_argument("--hits-csv", default=None,
                    help="a table 06b already joined (final_consensus_hits.csv). With "
                         "step 06 retired, use --afcyc-csv and --cboltz-csv instead.")
    ap.add_argument("--afcyc-csv", default=None, metavar="CSV",
                    help="step-04 afcyc_filter_summary.csv; its iPAE / RMSD / pLDDT "
                         "columns are joined on 'design'")
    ap.add_argument("--cboltz-csv", default=None, metavar="CSV",
                    help="step-05 consensus_hits.csv; its sequence, round and "
                         "CyclicBoltz1 metrics are joined on 'design'")
    ap.add_argument("--select", action="store_true",
                    help="also write rosetta_selection.csv using the cutoffs below")
    ap.add_argument("--ddg-cutoff", type=float, default=-40.0, help="pass if ddG < this")
    ap.add_argument("--sap-cutoff", type=float, default=35.0, help="pass if SAP < this")
    ap.add_argument("--cms-cutoff", type=float, default=300.0, help="pass if CMS > this")
    ap.add_argument("--ipae-cutoff", type=float, default=0.28,
                    help="second list: pass if normalized iPAE < this (needs --hits-csv "
                         "with an ipae_afcyc column)")
    a = ap.parse_args()
    out = Path(a.out_dir)

    rows, seen = [], set()
    for f in sorted(glob.glob(str(out / "logs" / "rosetta_task*.csv"))):
        m = re.search(r"rosetta_task(\d+)\.csv$", f)
        if not m:
            continue
        seen.add(int(m.group(1)))
        rows += read(f)
    if not rows:
        raise SystemExit(f"no logs/rosetta_task*.csv under {out}")
    # Derive the expected task count from the run itself. Trusting a
    # hand-passed --expected-tasks means a wrong number silently merges a
    # partial run, and cutoffs then get chosen from whatever finished first.
    params, n_designs = {}, None
    pj = out / "params.json"
    if pj.is_file():
        try:
            params = json.loads(pj.read_text())
            n_designs = params.get("n_designs")
            chunk = params.get("chunk_size")
            if n_designs and chunk:
                derived = math.ceil(n_designs / chunk)
                if a.expected_tasks is None:
                    a.expected_tasks = derived
                    print(f"[*] expecting {derived} task(s) "
                          f"({n_designs} designs / chunk {chunk}, from params.json)")
                elif a.expected_tasks != derived:
                    print(f"[WARN] --expected-tasks {a.expected_tasks} but params.json "
                          f"implies {derived} ({n_designs} designs / chunk {chunk}). "
                          f"Using {derived}.")
                    a.expected_tasks = derived
        except (ValueError, OSError) as e:
            print(f"[WARN] could not read {pj}: {e}")

    if a.expected_tasks:
        miss = sorted(set(range(1, a.expected_tasks + 1)) - seen)
        if miss:
            print(f"[WARN] {len(miss)} task CSV(s) MISSING: {miss[:20]}"
                  f"{' ...' if len(miss) > 20 else ''}")
            print("       This run is INCOMPLETE. Wait for the array to finish before "
                  "choosing cutoffs from these distributions.")
    if n_designs and len(rows) < n_designs:
        print(f"[WARN] {len(rows)}/{n_designs} design(s) present "
              f"({n_designs - len(rows)} not yet scored)")

    hits = {}
    if a.hits_csv:
        for r in read(a.hits_csv):
            if r.get("design"):
                hits[r["design"]] = r
        print(f"[*] joined against {len(hits)} row(s) from {Path(a.hits_csv).name}")
    carry = [c for c in CARRY if any(c in r for r in hits.values())] if hits else []
    for r in rows:
        h = hits.get(r["design"], {})
        for c in carry:
            r[c] = h.get(c, "")

    for path, table, label in ((a.cboltz_csv, CB_DIRECT, "step-05"),
                               (a.afcyc_csv, AF_DIRECT, "step-04")):
        if not path:
            continue
        if not Path(path).is_file():
            raise SystemExit(f"[FATAL] --{'cboltz' if label == 'step-05' else 'afcyc'}-csv: "
                             f"no such file: {path}")
        src = {r["design"]: r for r in read(path) if r.get("design")}
        for r in rows:
            s = src.get(r["design"], {})
            for col, dst in table:
                if not r.get(dst):
                    r[dst] = s.get(col, "")
        hit = sum(1 for r in rows if r.get(table[0][1]))
        print(f"[*] {label} join: {hit}/{len(rows)} design(s) matched "
              f"({len(src)} row(s) in {Path(path).name})")
        if hit < len(rows):
            miss = [r["design"] for r in rows if not r.get(table[0][1])]
            print(f"[WARN] {len(miss)} design(s) absent from {Path(path).name}, "
                  f"e.g. {miss[:3]}")

    fields = list(rows[0].keys())
    ok = [r for r in rows if not r["error"]]
    bad = [r for r in rows if r["error"]]

    def write(name, subset, cols=None):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols or fields, extrasaction="ignore",
                               lineterminator="\n")
            w.writeheader()
            w.writerows(subset)

    ok.sort(key=lambda r: (fnum(r["ddg"]) if fnum(r["ddg"]) is not None else 1e9))
    write("rosetta_metrics.csv", ok)
    if bad:
        write("rosetta_errors.csv", bad)

    print(f"scored {len(ok)} | errors {len(bad)}")
    if bad:
        kinds = {}
        for r in bad:
            kinds[r["error"][:60]] = kinds.get(r["error"][:60], 0) + 1
        for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  [err] {n:5d}  {k}")
    print("\nScore distributions (set your cutoffs from these, not from MCL1's):")
    describe("ddG", [v for v in (fnum(r["ddg"]) for r in ok) if v is not None], "kcal/mol")
    describe("SAP", [v for v in (fnum(r["sap"]) for r in ok) if v is not None], "(macrocycle)")
    describe("CMS", [v for v in (fnum(r["cms"]) for r in ok) if v is not None], "A^2")
    gaps = [v for v in (fnum(r.get("terminus_gap")) for r in ok) if v is not None]
    if gaps:
        describe("gap", gaps, "A (macrocycle N-to-C; a peptide bond is ~1.33)")
    secs = [v for v in (fnum(r.get("seconds")) for r in ok) if v]
    if secs:
        print(f"  time   median {statistics.median(secs):.0f}s/design, "
              f"total {sum(secs) / 3600:.1f} core-hours")

    if not a.select:
        print(f"\n-> {out / 'rosetta_metrics.csv'}  (no cutoffs applied; --select to "
              f"build a candidate list)")
        return

    has_ipae = any(r.get("ipae_afcyc") for r in ok)
    if not has_ipae:
        print("[WARN] no ipae_afcyc column; the iPAE list will be empty and the "
              "selection reduces to the Rosetta cutoffs alone. Pass --hits-csv "
              "pointing at a file carrying ipae_afcyc, or --afcyc-csv at the "
              "step-04 summary.")
    for r in ok:
        ddg, sap, cms = fnum(r["ddg"]), fnum(r["sap"]), fnum(r["cms"])
        ipae = fnum(r.get("ipae_afcyc"))
        rp = (ddg is not None and ddg < a.ddg_cutoff
              and sap is not None and sap < a.sap_cutoff
              and cms is not None and cms > a.cms_cutoff)
        ip = ipae is not None and ipae < a.ipae_cutoff
        r["rosetta_pass"] = rp
        r["ipae_pass"] = ip
        r["selection"] = "both" if rp and ip else "rosetta" if rp else "ipae" if ip else ""
    sel = [r for r in ok if r["selection"]]
    sel.sort(key=lambda r: ({"both": 0, "rosetta": 1, "ipae": 2}[r["selection"]],
                            fnum(r["ddg"]) if fnum(r["ddg"]) is not None else 1e9))
    write("rosetta_selection.csv", sel, fields + ["rosetta_pass", "ipae_pass", "selection"])

    c = {k: sum(1 for r in sel if r["selection"] == k) for k in ("both", "rosetta", "ipae")}
    print(f"\nSelection (ddG < {a.ddg_cutoff}, SAP < {a.sap_cutoff}, CMS > {a.cms_cutoff}"
          f" | iPAE < {a.ipae_cutoff})")
    print(f"  rosetta only   {c['rosetta']:5d}")
    print(f"  iPAE only      {c['ipae']:5d}")
    print(f"  both           {c['both']:5d}")
    print(f"  union          {len(sel):5d} / {len(ok)} scored  -> "
          f"{out / 'rosetta_selection.csv'}")
    if len(sel) > 200:
        print("[*] That is a large candidate list. The paper tightened the cutoffs until "
              "it had tens of designs, then clustered them (Methods 2.5) before picking "
              "what to synthesize.")


if __name__ == "__main__":
    main()
