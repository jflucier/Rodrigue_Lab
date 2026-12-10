#!/usr/bin/env python3
"""
03d_check_cyclization.py

Measures, for every design model, the distance between the macrocycle's
N-terminal N and C-terminal C -- the gap the head-to-tail peptide bond has to
close. A real peptide bond is ~1.33 A.

WHY THIS EXISTS. 03b_fastrelax_worker.py declares the head-to-tail bond and
FastRelaxes with it, but it writes the output PDB whether or not the ring
actually closed (its terminus_gap() is only printed as a diagnostic when a
mover throws). Nothing downstream re-checks: AfCycDesign (step 4) and
CyclicBoltz1 (step 5) both IMPOSE cyclic position encoding, so they happily
predict a closed macrocycle from an open backbone and their confidence metrics
say nothing about whether the design model was cyclic. Step 7 is the first
stage that looks at real geometry -- which is far too late to find out.

Pure stdlib, no Rosetta: it reads coordinates straight out of the PDB, so
scanning the whole hit list takes seconds rather than a cluster job.

    # straight after step 3, before anything has been folded (no hits.tsv yet)
    python 03d_check_cyclization.py --designs-dir <03 out>/<target> \
                                   --out cyclization.csv

    # or later, on a design list
    python 03d_check_cyclization.py <05 out>/hits.tsv --out cyclization.csv
    python 03d_check_cyclization.py <05 out>/hits.tsv --designs-csv final_consensus_hits.csv
"""
import argparse
import csv
import math
import statistics
from pathlib import Path

BANDS = [(0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0),
         (4.0, 6.0), (6.0, 10.0), (10.0, float("inf"))]


def chains_with_atoms(pdb: Path):
    """chain -> {resnum: {atom: (x,y,z)}}, in file order."""
    out, order = {}, []
    for line in pdb.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        ch, res, atom = line[21], line[22:27], line[12:16].strip()
        if ch not in out:
            out[ch] = {}
            order.append(ch)
        res_d = out[ch].setdefault(res, {})
        if atom in ("N", "C"):
            res_d[atom] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return [(c, out[c]) for c in order]


def gap_for(pdb: Path, forced=None):
    chains = chains_with_atoms(pdb)
    if len(chains) < 2 and not forced:
        raise RuntimeError(f"expected >=2 chains, found {[c for c, _ in chains]}")
    if forced:
        pick = next((d for c, d in chains if c == forced), None)
        if pick is None:
            raise RuntimeError(f"chain {forced} not in {[c for c, _ in chains]}")
        ch = forced
    else:
        ch, pick = min(chains, key=lambda cd: len(cd[1]))     # macrocycle = shorter chain
    keys = list(pick)
    if len(keys) < 2:
        raise RuntimeError(f"chain {ch} has {len(keys)} residue(s)")
    n = pick[keys[0]].get("N")
    c = pick[keys[-1]].get("C")
    if n is None or c is None:
        raise RuntimeError(f"chain {ch} missing backbone N of first or C of last residue")
    return ch, len(keys), math.dist(n, c)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hits_tsv", nargs="?", default=None,
                    help="design<TAB>pdb_path, e.g. <05 out>/hits.tsv. Step 3 "
                         "writes no such file -- use --designs-dir there.")
    ap.add_argument("--designs-dir", default=None,
                    help="step-3 output root; every <stem>/round*/<stem>_r*.pdb "
                         "under it is a design. Use this to QC straight after "
                         "step 3, before anything has been folded.")
    ap.add_argument("--designs-csv", default=None,
                    help="restrict to the designs listed in this CSV's 'design' column")
    ap.add_argument("--out", default="cyclization.csv")
    ap.add_argument("--cutoff", type=float, default=2.5,
                    help="gap above which a design is reported as not closed")
    ap.add_argument("--macrocycle-chain", default=None, help="default: the shorter chain")
    a = ap.parse_args()

    paths = {}
    if not a.hits_tsv and not a.designs_dir:
        ap.error("give a hits.tsv, or --designs-dir for step-3 output")
    if a.hits_tsv and a.designs_dir:
        ap.error("give one of hits.tsv / --designs-dir, not both")
    if a.designs_dir:
        root = Path(a.designs_dir).resolve()
        found = sorted(root.glob("*/round*/*_r*.pdb"))
        if not found:
            raise SystemExit(
                f"[FATAL] no <stem>/round*/<stem>_r*.pdb under {root}. That is "
                f"the layout 03_generate_sequence_design_cycle_pipeline.py "
                f"writes; is this the right directory?")
        pairs = [(p.stem, str(p)) for p in found]
        print(f"[*] {len(pairs)} design(s) under {root}")
    else:
        pairs = None
    for line in (Path(a.hits_tsv).read_text().splitlines() if pairs is None
                 else [f"{d}\t{p}" for d, p in pairs]):
        if line.strip():
            d, p = line.split("\t")[:2]
            paths[d] = p
    if a.designs_csv:
        with open(a.designs_csv, newline="") as fh:
            keep = {r["design"] for r in csv.DictReader(fh) if r.get("design")}
        missing = len(keep - set(paths))
        paths = {d: p for d, p in paths.items() if d in keep}
        if missing:
            print(f"[WARN] {missing} design(s) in {Path(a.designs_csv).name} absent from hits.tsv")
    if not paths:
        raise SystemExit("no designs to check")

    rows, gaps, n_err = [], [], 0
    for design, pdb in sorted(paths.items()):
        row = {"design": design, "chain": "", "n_res": "", "terminus_gap": "",
               "closed": "", "pdb": pdb, "error": ""}
        try:
            ch, n_res, g = gap_for(Path(pdb), a.macrocycle_chain)
            row.update(chain=ch, n_res=str(n_res), terminus_gap=f"{g:.3f}",
                       closed=str(g <= a.cutoff))
            gaps.append(g)
        except Exception as e:                       # noqa: BLE001
            row["error"] = str(e)[:200]
            n_err += 1
        rows.append(row)

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    closed = sum(1 for g in gaps if g <= a.cutoff)
    print(f"checked {len(rows)} design(s); {n_err} unreadable")
    if not gaps:
        raise SystemExit("no usable gaps measured")
    print(f"closed (<= {a.cutoff} A): {closed}/{len(gaps)} ({100 * closed / len(gaps):.1f}%)")
    print(f"open   (>  {a.cutoff} A): {len(gaps) - closed}/{len(gaps)} "
          f"({100 * (len(gaps) - closed) / len(gaps):.1f}%)")
    print(f"median {statistics.median(gaps):.2f} A   min {min(gaps):.2f}   max {max(gaps):.2f}")
    print("\ndistribution (A):")
    width = max(1, max(sum(1 for g in gaps if lo <= g < hi) for lo, hi in BANDS))
    for lo, hi in BANDS:
        n = sum(1 for g in gaps if lo <= g < hi)
        label = f"{lo:>4.1f}-{hi:<4.1f}" if hi != float("inf") else f"{lo:>4.1f}+    "
        print(f"  {label} {n:6d} {'#' * int(40 * n / width)}")
    print(f"\n-> {a.out}")
    if closed < len(gaps):
        print("\nA bimodal split with an empty band between the two groups means these are")
        print("two populations, not a continuum: closed rings near a real peptide bond, and")
        print("backbones FastRelax never closed. The latter are not macrocycles, and the")
        print("DL filters in steps 4-5 cannot tell you so -- they assume cyclicity.")


if __name__ == "__main__":
    main()
