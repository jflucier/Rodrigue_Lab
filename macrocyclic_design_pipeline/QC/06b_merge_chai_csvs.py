#!/usr/bin/env python3
"""
06b_merge_chai_csvs.py <out-dir> --cboltz-out <05 out dir> [--expected-tasks T]

Writes in <out-dir>:
  chai_summary.csv          all Chai-scored candidates (+ Boltz-vs-AfCycDesign RMSD / ipTM from step 05)
  rescued_hits.csv          Chai agrees with AfCycDesign and/or CyclicBoltz1 (two of three models on one pose)
  chai_errors.csv           candidates with an error (missing Chai output, parsing)
  final_consensus_hits.csv  step-05 consensus hits + rescued hits, with a 'validation' column
  final_consensus_hits.fasta
  final_unique_sequences.csv   one row per distinct sequence (best-ranked design kept,
                               multiplicity and the other design names recorded)
  final_unique_sequences.fasta

RETIRED (2026-12-03): a paired positive control on 100 step-05 consensus designs showed
Chai-1 (chai-lab 27e6055) recovers a known-good pose in only 4/100 cases (median 9.2 A),
and head-to-tail cyclization did not help (McNemar p = 1, Wilcoxon p = 0.60). ipTM tracks
gross placement but not binding mode: the most confident quartile (ipTM 0.83-0.90) still
recovered only 2/25 at median 5.2 A, so no confidence threshold salvages it. Rescued hits
are therefore NO LONGER merged into final_consensus_hits.csv. They are still written to
rescued_hits.csv for the record; --include-rescues puts them back in the final file.

The same sequence can be reached from several backbones or MPNN rounds. That is signal
worth keeping -- an independently rediscovered macrocycle is a better bet than a
singleton -- but you only want to order it once, so the unique-sequence file keeps the
best instance and records how many designs produced it (n_designs) and which.

Pass --afcyc-csv to join the step-04 AfCycDesign metrics (iPAE, Ca RMSD, pLDDT) onto
every row, so the final file carries one line per design across all three stages:
    --afcyc-csv <04 out>/afcyc_filter_summary.csv
"""
import argparse
import csv
import glob
import json
import re
from pathlib import Path

VALIDATION = {"chai_agrees_afcyc": "afcyc+chai (boltz disagrees)",
              "chai_agrees_boltz": "boltz+chai (afcyc disagrees)",
              "chai_agrees_both": "afcyc+boltz+chai (all within cutoff of chai)"}

# step-05 (CyclicBoltz1) metrics carried onto every row, source column -> output column.
# Every design in the final file therefore has its CyclicBoltz1 numbers, whether it got
# there as a step-05 consensus hit or as a Chai rescue.
CB_CARRY = [("rmsd_binder", "rmsd_boltz_vs_afcyc"), ("rmsd_target", "rmsd_target_boltz_vs_afcyc"),
            ("iptm", "iptm_boltz"), ("ptm", "ptm_boltz"),
            ("confidence_score", "confidence_score_boltz"),
            ("complex_plddt", "complex_plddt_boltz"), ("complex_iplddt", "complex_iplddt_boltz")]

# step-04 (AfCycDesign) metrics, source column -> output column. The step-04 summaries are
# keyed on the relaxed-PDB stem, the same design key steps 05 and 06 use.
AF_CARRY = [("rmsd", "rmsd_afcyc_vs_input"), ("ipae", "ipae_afcyc"), ("ipae_m0", "ipae_m0_afcyc"),
            ("ipae_max", "ipae_max_afcyc"), ("plddt", "plddt_afcyc")]

# Chai-1 metrics, source column in the task CSVs -> output column. Blank for consensus
# hits, which were never submitted to Chai.
CHAI_CARRY = [("agg_score", "agg_score_chai"), ("iptm", "iptm_chai"), ("ptm", "ptm_chai"),
              ("rmsd_chai_vs_afcyc", "rmsd_chai_vs_afcyc"), ("rmsd_chai_vs_boltz", "rmsd_chai_vs_boltz"),
              ("n_samples", "n_samples_chai"), ("n_samples_agree_afcyc", "n_samples_agree_afcyc"),
              ("n_samples_agree_boltz", "n_samples_agree_boltz"), ("rmsd_cutoff", "rmsd_cutoff")]


def tier(validation):
    """Lower is stronger evidence for the pose."""
    if validation.startswith("afcyc+boltz+chai"):
        return 0                       # all three models agree
    if validation == "afcyc+boltz":
        return 1                       # step-05 consensus
    return 2                           # two-of-three rescue


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("inf")


def read(path):
    """CSV, or TSV when the file is named .tsv/.tab (04b can write either)."""
    delim = "\t" if Path(path).suffix.lower() in (".tsv", ".tab") else ","
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--cboltz-out", required=True)
    ap.add_argument("--expected-tasks", type=int, default=None)
    ap.add_argument("--include-rescues", action="store_true",
                    help="merge Chai-rescued designs into final_consensus_hits.csv. OFF by "
                         "default: the Chai tiebreak failed its positive control (4/100 pose "
                         "recovery), so its verdicts are not trustworthy. See the module "
                         "docstring and 06c_compare_chai_arms.py.")
    ap.add_argument("--no-dedup", action="store_true",
                    help="skip final_unique_sequences.csv/.fasta")
    ap.add_argument("--dedup-rank", choices=("ipae", "rmsd"), default="ipae",
                    help="within an evidence tier, pick the kept design by lowest step-04 iPAE "
                         "(default) or lowest CyclicBoltz1-vs-AfCycDesign binder RMSD. iPAE "
                         "needs --afcyc-csv; without it the ranking falls back to rmsd.")
    ap.add_argument("--afcyc-csv", nargs="+", default=None, metavar="CSV",
                    help="step-04 summary from 04b_merge_afcyc_csvs.py: normally the single "
                         "all-rounds afcyc_filter_summary.csv, but several per-round files or "
                         "a glob also work. .tsv is read as tab-separated. The iPAE / RMSD / "
                         "pLDDT columns are joined onto every row by design name.")
    a = ap.parse_args()
    out, cb = Path(a.out_dir), Path(a.cboltz_out)

    rows, seen = [], set()
    for f in sorted(glob.glob(str(out / "logs" / "chai_task*.csv"))):
        m = re.search(r"chai_task(\d+)\.csv$", f)
        if not m:
            continue
        seen.add(int(m.group(1)))
        rows += read(f)
    if a.expected_tasks:
        miss = sorted(set(range(1, a.expected_tasks + 1)) - seen)
        if miss:
            print(f"[WARN] {len(miss)} task CSV(s) missing: {miss[:20]}{' ...' if len(miss) > 20 else ''}")
    if not rows:
        raise SystemExit("no Chai result rows found")

    # backfill rmsd_cutoff for runs made before it became a column
    cutoff = ""
    pj = out / "params.json"
    if pj.is_file():
        try:
            cutoff = str(json.loads(pj.read_text()).get("rmsd_cutoff", ""))
        except (ValueError, OSError) as e:
            print(f"[WARN] could not read {pj}: {e}")
    if cutoff and not rows[0].get("rmsd_cutoff"):
        print(f"[*] rmsd_cutoff missing from the task CSVs; using {cutoff} from params.json")
        for r in rows:
            r["rmsd_cutoff"] = cutoff
    elif not cutoff and not rows[0].get("rmsd_cutoff"):
        print("[WARN] no rmsd_cutoff in the task CSVs and no params.json; "
              "the agreement cutoff used for this run is not recorded anywhere")

    # step-04 join (optional)
    afcyc, af_dupes = {}, 0
    for pat in (a.afcyc_csv or []):
        hits = sorted(glob.glob(pat)) or ([pat] if Path(pat).is_file() else [])
        if not hits:
            print(f"[WARN] --afcyc-csv {pat}: no such file")
            continue
        for f in hits:
            n0 = len(afcyc)
            for r in read(f):
                if r.get("design"):
                    af_dupes += r["design"] in afcyc
                    afcyc[r["design"]] = r
            print(f"[*] step-04: {len(afcyc) - n0} new design(s) from {Path(f).name}")
    if af_dupes:
        print(f"[WARN] {af_dupes} design name(s) appeared in more than one step-04 CSV; last wins")
    if a.afcyc_csv and not afcyc:
        raise SystemExit("--afcyc-csv given but no step-04 rows were read")

    boltz = {r["design"]: r for r in read(cb / "tiebreak_candidates.csv")}
    for r in rows:
        b = boltz.get(r["design"], {})
        for src, dst in CB_CARRY:
            r[dst] = b.get(src, "")
        af = afcyc.get(r["design"], {})
        for src, dst in AF_CARRY:
            r[dst] = af.get(src, "")
    fields = list(rows[0].keys())

    def write(name, subset, cols=None):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols or fields, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(subset)

    ok = [r for r in rows if not r["error"]]
    rescued = sorted((r for r in ok if r["verdict"] in VALIDATION),
                     key=lambda r: -float(r["agg_score"] or 0))
    for r in rescued:
        r["validation"] = VALIDATION[r["verdict"]]
    write("chai_summary.csv", rows)
    write("rescued_hits.csv", rescued, fields + ["validation"])
    write("chai_errors.csv", [r for r in rows if r["error"]])

    final_cols = (["design", "round", "sequence", "validation", "n_designs"]
                  + [dst for _, dst in AF_CARRY] + [dst for _, dst in CB_CARRY]
                  + [dst for _, dst in CHAI_CARRY])
    final = []
    for r in read(cb / "consensus_hits.csv"):
        row = {c: "" for c in final_cols}
        row.update(design=r["design"], round=r["round"], sequence=r["sequence"],
                   validation="afcyc+boltz")
        for src, dst in CB_CARRY:
            row[dst] = r.get(src, "")
        af = afcyc.get(r["design"], {})
        for src, dst in AF_CARRY:
            row[dst] = af.get(src, "")
        final.append(row)
    n_cons = len(final)
    for r in (rescued if a.include_rescues else []):
        row = {c: "" for c in final_cols}
        row.update(design=r["design"], round=r["round"], sequence=r["sequence"],
                   validation=r["validation"])
        for src, dst in CB_CARRY + AF_CARRY:
            row[dst] = r.get(dst, "")
        for src, dst in CHAI_CARRY:
            row[dst] = r.get(src, "")
        final.append(row)
    by_seq = {}
    for r in final:
        by_seq.setdefault(r["sequence"], []).append(r)
    for r in final:
        r["n_designs"] = len(by_seq[r["sequence"]])

    write("final_consensus_hits.csv", final, final_cols)
    with open(out / "final_consensus_hits.fasta", "w") as fh:
        for r in final:
            fh.write(f">{r['design']} {r['validation'].split(' ')[0]}\n{r['sequence']}\n")

    # one row per distinct sequence: keep the strongest-evidence, best-scoring design
    uniq_cols = final_cols + ["n_rounds", "rounds", "designs"]
    uniq = []
    rank_by = a.dedup_rank
    if rank_by == "ipae" and not afcyc:
        rank_by = "rmsd"
    def rank(r):
        primary = fnum(r["ipae_afcyc"]) if rank_by == "ipae" else fnum(r["rmsd_boltz_vs_afcyc"])
        secondary = fnum(r["rmsd_boltz_vs_afcyc"]) if rank_by == "ipae" else fnum(r["ipae_afcyc"])
        return (tier(r["validation"]), primary, secondary, r["design"])
    for seq, group in by_seq.items():
        group = sorted(group, key=rank)
        best = dict(group[0])
        rounds = sorted({g["round"] for g in group if g["round"]}, key=lambda x: (len(x), x))
        best["n_rounds"] = len(rounds)
        best["rounds"] = ";".join(rounds)
        best["designs"] = ";".join(g["design"] for g in group)
        uniq.append(best)
    uniq.sort(key=rank)
    if not a.no_dedup:
        write("final_unique_sequences.csv", uniq, uniq_cols)
        with open(out / "final_unique_sequences.fasta", "w") as fh:
            for r in uniq:
                fh.write(f">{r['design']} {r['validation'].split(' ')[0]} "
                         f"n_designs={r['n_designs']} rounds={r['rounds']}\n{r['sequence']}\n")

    from collections import Counter
    c = Counter(r["verdict"] for r in ok)
    print(f"candidates scored {len(rows)} | errors {len(rows) - len(ok)}")
    for k in ("chai_agrees_afcyc", "chai_agrees_boltz", "chai_agrees_both", "no_consensus"):
        print(f"  {k:20s} {c.get(k, 0)}")
    if a.include_rescues:
        print(f"step-05 consensus {n_cons} + rescued {len(rescued)} = {len(final)} final hits")
        print("[WARN] --include-rescues: the Chai tiebreak failed its positive control "
              "(4/100 pose recovery); these rescues are not validated evidence.")
    else:
        print(f"step-05 consensus {n_cons} = {len(final)} final hits "
              f"({len(rescued)} Chai rescue(s) EXCLUDED -> rescued_hits.csv)")
        print("      Chai-1 failed its positive control, so rescues stay out of the final "
              "list; pass --include-rescues to override.")
    if a.afcyc_csv:
        matched = sum(1 for r in final if r["ipae_afcyc"] != "")
        print(f"  step-04 join     {matched}/{len(final)} design(s) matched "
              f"({len(afcyc)} row(s) available)")
        if matched < len(final):
            miss = [r["design"] for r in final if r["ipae_afcyc"] == ""]
            print(f"[WARN] {len(miss)} design(s) with no step-04 row, e.g. {miss[:3]}. "
                  f"Check that 04b was run over every round (it merges them all by default) "
                  f"and that the design names match the relaxed-PDB stems.")
    print(f"  unique sequences  {len(uniq)} ({len(final) - len(uniq)} duplicate design(s) collapsed)")
    if not a.no_dedup:
        rep = sum(1 for r in uniq if r["n_designs"] > 1)
        multi = sum(1 for r in uniq if r["n_rounds"] > 1)
        top = max((r["n_designs"] for r in uniq), default=0)
        print(f"  rediscovered      {rep} sequence(s) from >1 design ({multi} across >1 round), "
              f"max {top} design(s) for one sequence")
        print(f"  kept design       strongest validation tier, then lowest "
              f"{'step-04 iPAE' if rank_by == 'ipae' else 'boltz-vs-afcyc RMSD'}"
              + ("" if rank_by == a.dedup_rank else "  [iPAE unavailable without --afcyc-csv]"))
    if cutoff:
        print(f"  agreement cutoff  {cutoff} A")
    failed = out / "logs"
    nf = sum(sum(1 for l in open(f) if l.strip()) for f in glob.glob(str(failed / "chai_task*.failed")))
    n_err = len(rows) - len(ok)
    if nf or n_err:
        print(f"[WARN] {n_err} candidate(s) with no usable Chai output (see chai_errors.csv); "
              f"{nf} design(s) listed in logs/chai_task*.failed. These are dropped from the "
              f"final file -- they are neither hits nor non-hits, just unscored.")


if __name__ == "__main__":
    main()
