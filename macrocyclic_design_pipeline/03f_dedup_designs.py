#!/usr/bin/env python3
"""
03f_dedup_designs.py

Collapses designs that are the same macrocycle, before step 4 spends GPU hours
folding them twice.

A macrocycle has no start point, so two designs whose sequences are rotations
of one another are the same molecule. Rotating each to its nucleophile (Ser+1
for CfaGEP/Gp41-1) and comparing is enough to find them.

Measured on the Mcl1 campaign: 5,606 consensus designs collapse to 4,431
distinct rings. The 1,175 redundant ones were folded by AfCycDesign, folded
again by CyclicBoltz, scored by Rosetta and grafted onto 12 paralogs -- about
21% of every GPU and CPU hour in steps 4 to 8, spent on molecules that can only
be ordered once. Of those duplicates, 186 arose within one backbone (the
MPNN-relax cycle converging, usually at round 3 -> 4) and 378 across different
backbones (MPNN giving the same answer for similar backbones).

Run it on step 3's output, before step 4:

    python 03f_dedup_designs.py \\
      --designs-dir ${OUT}/03_mpnn_outputs/Mcl1 \\
      --out-dir     ${OUT}/03_mpnn_outputs/Mcl1

Writes designs_unique.tsv (design<TAB>pdb, feed this to step 4) and
dedup_report.csv (every design, its ring, and which representative absorbed
it). Nothing is deleted.

The representative of a duplicate group is the best-cyclised one -- smallest
N-to-C distance -- because that is the copy the rest of the pipeline should
measure. Ties go to the earliest round, which reached the sequence first.
"""
import argparse
import csv
import gzip
import math
import re
from collections import defaultdict
from pathlib import Path

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}
ROUND_RE = re.compile(r"_r(\d+)$")


def read_chain(pdb: Path, chain=None):
    """(sequence, N of first residue, C of last residue) for the shorter chain."""
    op = gzip.open if pdb.suffix == ".gz" else open
    res, order, atoms = {}, [], {}
    with op(pdb, "rt") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            c, key = line[21], (line[21], line[22:27])
            if key not in res:
                res[key] = line[17:20].strip()
                order.append(key)
            if line[12:16].strip() in ("N", "C"):
                atoms[(key, line[12:16].strip())] = (
                    float(line[30:38]), float(line[38:46]), float(line[46:54]))
    if not order:
        return None, None
    chains = defaultdict(list)
    for k in order:
        chains[k[0]].append(k)
    pick = chain or min(chains, key=lambda c: len(chains[c]))
    keys = chains.get(pick, [])
    seq = "".join(THREE_TO_ONE.get(res[k], "X") for k in keys)
    gap = None
    n, c = atoms.get((keys[0], "N")), atoms.get((keys[-1], "C")) if keys else None
    if n and c:
        gap = math.dist(n, c)
    return seq, gap


def canonicalise(seq, nucleophile="S"):
    """(rotated sequence or None, number of nucleophile sites)."""
    n = seq.count(nucleophile)
    i = seq.find(nucleophile)
    return ((seq[i:] + seq[:i]) if i >= 0 else None), n


def round_of(design):
    m = ROUND_RE.search(design)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-dir", default=None,
                    help="step-3 output root; every <stem>/round*/<stem>_r*.pdb "
                         "under it is a design")
    ap.add_argument("--hits-tsv", default=None,
                    help="alternative input: design<TAB>pdb")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nucleophile", default="S")
    ap.add_argument("--chain", default=None,
                    help="macrocycle chain; default = the shorter one")
    ap.add_argument("--keep", choices=("best-cyclised", "earliest-round"),
                    default="best-cyclised")
    a = ap.parse_args()

    if not a.designs_dir and not a.hits_tsv:
        raise SystemExit("[FATAL] give --designs-dir or --hits-tsv")
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    items = []
    if a.hits_tsv:
        for line in Path(a.hits_tsv).read_text().splitlines():
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0] != "design":
                items.append((p[0], Path(p[1])))
    else:
        root = Path(a.designs_dir).resolve()
        for pdb in sorted(root.glob("*/round*/*_r*.pdb")):
            items.append((pdb.stem, pdb))
    if not items:
        raise SystemExit("[FATAL] no designs found")
    print(f"[*] {len(items)} design(s)")

    rows, groups = [], defaultdict(list)
    no_site, multi_site, no_seq = [], [], []
    for design, pdb in items:
        seq, gap = read_chain(pdb, a.chain)
        ring, n_site = canonicalise(seq, a.nucleophile) if seq else (None, 0)
        if n_site > 1:
            multi_site.append(design)
        if not ring:
            (no_seq if not seq else no_site).append(design)
            rows.append({"design": design, "sequence": seq or "", "ring": "",
                         "terminus_gap": "" if gap is None else f"{gap:.2f}",
                         "round": round_of(design), "representative": "",
                         "kept": "False", "pdb": str(pdb),
                         "note": "no sequence read from the PDB" if not seq
                                 else f"no {a.nucleophile} in the ring "
                                      f"(step 3 should have made this "
                                      f"impossible)"})
            continue
        groups[ring].append((design, pdb, gap))
    bad = len(no_site) + len(no_seq)

    kept = 0
    for ring, members in groups.items():
        def key(m):
            g = m[2] if m[2] is not None else 1e9
            return (g, round_of(m[0])) if a.keep == "best-cyclised" \
                else (round_of(m[0]), g)
        members.sort(key=key)
        rep = members[0][0]
        for design, pdb, gap in members:
            rows.append({
                "design": design, "sequence": ring, "ring": ring,
                "terminus_gap": "" if gap is None else f"{gap:.2f}",
                "round": round_of(design), "representative": rep,
                "kept": str(design == rep), "pdb": str(pdb),
                "note": "" if len(members) == 1 else
                        f"1 of {len(members)} design(s) with this ring",
            })
        kept += 1

    rows.sort(key=lambda r: (r["ring"], -(r["kept"] == "True")))
    with open(out / "dedup_report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, lineterminator="\n",
                           fieldnames=["design", "sequence", "ring",
                                       "terminus_gap", "round",
                                       "representative", "kept", "pdb", "note"])
        w.writeheader()
        w.writerows(rows)
    uniq = [r for r in rows if r["kept"] == "True"]
    (out / "designs_unique.tsv").write_text(
        "".join(f"{r['design']}\t{r['pdb']}\n" for r in uniq))

    dropped = len(items) - len(uniq) - bad
    same_bb = sum(1 for ring, m in groups.items() if len(m) > 1
                  and len({d.rsplit("_r", 1)[0] for d, _p, _g in m}) == 1)
    multi = sum(1 for m in groups.values() if len(m) > 1)
    print(f"[*] {len(groups)} distinct ring(s); {dropped} redundant design(s) "
          f"in {multi} duplicated ring(s)")
    if multi:
        print(f"      within one backbone (the design cycle converged): {same_bb}")
        print(f"      across different backbones                      : "
              f"{multi - same_bb}")
    # Step 3 accepts a sequence only if it contains exactly one nucleophile,
    # so neither of these can happen in a healthy run. If one does, the
    # constraint upstream has failed and that is worth stopping for, not
    # quietly filtering.
    if no_site:
        print(f"[ERROR] {len(no_site)} design(s) contain no {a.nucleophile} and "
              f"cannot be spliced, e.g. {no_site[:3]}. Step 3 enforces exactly "
              f"one, so this means its constraint did not hold -- check the "
              f"MPNN selection in 03_generate_sequence_design_cycle_pipeline.py "
              f"before trusting this campaign. They are in the report and "
              f"excluded from designs_unique.tsv.")
    if multi_site:
        print(f"[ERROR] {len(multi_site)} design(s) contain more than one "
              f"{a.nucleophile}, e.g. {multi_site[:3]}. Step 3 enforces exactly "
              f"one. The ring was rotated to the FIRST one, which may not be "
              f"the junction you want.")
    if no_seq:
        print(f"[WARN] {len(no_seq)} design(s) yielded no sequence from their "
              f"PDB, e.g. {no_seq[:3]}; is --chain right?")
    if items:
        gone = len(items) - len(uniq)
        print(f"[*] steps 4-8 now see {len(uniq)}/{len(items)} design(s): "
              f"{dropped} duplicate(s)" + (f" + {bad} unsplicable" if bad else "")
              + f" removed, {100.0 * gone / len(items):.0f}% less work")
    print(f"\n-> {out}/designs_unique.tsv   (feed this to step 4)")
    print(f"-> {out}/dedup_report.csv")


if __name__ == "__main__":
    main()
