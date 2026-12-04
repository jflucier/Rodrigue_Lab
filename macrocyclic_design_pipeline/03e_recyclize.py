#!/usr/bin/env python3
"""
03e_recyclize.py

Re-closes existing design models with the chainbreak-weighted
fast_relax_cyclize.xml, and reports the N-to-C terminus gap before and after.

WHY THIS AND NOT A STEP-3 RERUN. The design models already carry their designed
sequences, so re-closing them needs no ProteinMPNN: only the FastRelax half of
step 3 has to run again. Rerunning 03_generate_sequence_design_cycle_pipeline.py
would redo MPNN for every backbone over every round (~82k designs for Mcl1) and
produce different sequences, discarding everything steps 4-7 computed. This
script touches only the designs you name and leaves their sequences alone.

FIRST USE IT AS A TEST. With --limit it re-closes a small sample and prints the
before/after gap distribution, which answers "does the chainbreak weight
actually close these rings?" in minutes:

    apptainer exec -B /net/nfs-bio <rosetta_or_proteinmpnn>.sif \\
      python3 03e_recyclize.py --hits-tsv <05 out>/hits.tsv \\
        --xml fast_relax_cyclize.xml --out-dir /tmp/recyc_test \\
        --limit 20 --worst-first --report recyc_test.csv

--worst-first picks the most open backbones, which is where the fix has to
prove itself. If their gaps collapse toward 1.33 A, the weight works; if they
barely move, raise it (closure protocols often use 5-10) before committing to
a full pass.

CAVEAT BEFORE A FULL PASS. Re-relaxing moves coordinates, so the AfCycDesign
Ca RMSD (step 4) and the pose-agreement verdicts (step 5) were computed against
structures that no longer exist. Sequences are unchanged, so steps 4 and 5 would
need rerunning over the re-closed set only -- far cheaper than the original
campaign, but not free. Decide that after seeing the test numbers.
"""
import argparse
import csv
import math
import statistics
import sys
import time
from pathlib import Path


def gap_of(pose, chain_id):
    begin = pose.conformation().chain_begin(chain_id)
    end = pose.conformation().chain_end(chain_id)
    return begin, end, (pose.residue(begin).xyz("N") - pose.residue(end).xyz("C")).norm()


def declare_cycle(pose, begin, end):
    """The same five calls 03b_fastrelax_worker.py makes: declare the head-to-tail
    bond, add the CUTPOINT variants that create the OVL1/OVL2/OVU1 virtual atoms,
    and sync them. The chainbreak score term is what then charges for the gap."""
    from pyrosetta.rosetta.core import conformation as cc                 # noqa: PLC0415
    from pyrosetta.rosetta.core import chemical as ch                     # noqa: PLC0415
    pose.conformation().declare_chemical_bond(begin, "N", end, "C")
    cc.add_variant_type_to_conformation_residue(pose.conformation(), ch.VariantType.CUTPOINT_UPPER, begin)
    cc.add_variant_type_to_conformation_residue(pose.conformation(), ch.VariantType.CUTPOINT_LOWER, end)
    cc.update_cutpoint_virtual_atoms_if_connected(pose.conformation(), begin, True)
    cc.update_cutpoint_virtual_atoms_if_connected(pose.conformation(), end, True)


def select_designs(paths, a):
    """Which designs to re-close, in which order. Split out so it is testable
    without PyRosetta installed."""
    order = sorted(paths)
    if a.cyclization_csv:
        gaps = {}
        with open(a.cyclization_csv, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("terminus_gap"):
                    gaps[r["design"]] = float(r["terminus_gap"])
        if a.min_gap is not None:
            order = [d for d in order if gaps.get(d, 0.0) >= a.min_gap]
        if a.worst_first:
            order.sort(key=lambda d: -gaps.get(d, 0.0))
    elif a.worst_first or a.min_gap is not None:
        sys.exit("--worst-first/--min-gap need --cyclization-csv")
    if a.limit:
        order = order[:a.limit]
    if not order:
        sys.exit("nothing to do")
    return order


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits-tsv", required=True, help="design<TAB>pdb_path")
    ap.add_argument("--xml", required=True, help="the chainbreak-weighted fast_relax_cyclize.xml")
    ap.add_argument("--out-dir", required=True, help="where re-closed PDBs are written")
    ap.add_argument("--report", default=None, help="CSV of before/after gaps")
    ap.add_argument("--cyclization-csv", default=None,
                    help="03d_check_cyclization.py output, used to order/filter by gap")
    ap.add_argument("--limit", type=int, default=None, help="only this many designs")
    ap.add_argument("--worst-first", action="store_true",
                    help="with --cyclization-csv, take the most open backbones first")
    ap.add_argument("--min-gap", type=float, default=None,
                    help="with --cyclization-csv, skip designs already closed below this")
    ap.add_argument("--macrocycle-chain", default="A")
    ap.add_argument("--mover", default="full_relax_complex", help="mover name in the XML")
    ap.add_argument("--flags", default="-beta_nov16 -mute all")
    a = ap.parse_args()

    paths = {}
    for line in Path(a.hits_tsv).read_text().splitlines():
        if line.strip():
            d, p = line.split("\t")[:2]
            paths[d] = p

    order = select_designs(paths, a)

    import pyrosetta                                                      # noqa: PLC0415
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects    # noqa: PLC0415
    pyrosetta.init(a.flags)
    fr = XmlObjects.create_from_file(a.xml).get_mover(a.mover)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, before, after = [], [], []
    for i, design in enumerate(order, 1):
        row = {"design": design, "gap_before": "", "gap_after": "", "delta": "",
               "seconds": "", "out_pdb": "", "error": ""}
        try:
            pose = pyrosetta.pose_from_pdb(paths[design])
            cid = pyrosetta.rosetta.core.pose.get_chain_id_from_chain(a.macrocycle_chain, pose)
            begin, end, g0 = gap_of(pose, cid)
            declare_cycle(pose, begin, end)
            t0 = time.time()
            fr.apply(pose)
            dt = time.time() - t0
            _, _, g1 = gap_of(pose, cid)
            out_pdb = out_dir / f"{design}.pdb"
            pose.dump_pdb(str(out_pdb))
            row.update(gap_before=f"{g0:.3f}", gap_after=f"{g1:.3f}", delta=f"{g1 - g0:+.3f}",
                       seconds=f"{dt:.1f}", out_pdb=str(out_pdb))
            before.append(g0)
            after.append(g1)
        except Exception as e:                                            # noqa: BLE001
            row["error"] = str(e)[:250]
            print(f"[WARN] {design}: {row['error']}", flush=True)
        rows.append(row)
        if i % 5 == 0 or i == len(order):
            print(f"[*] {i}/{len(order)}", flush=True)

    if a.report:
        with open(a.report, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"[*] report -> {a.report}")

    if not after:
        sys.exit("[FATAL] nothing relaxed successfully")
    print(f"\nre-closed {len(after)}/{len(rows)}")
    print(f"  gap before: median {statistics.median(before):5.2f}  "
          f"min {min(before):5.2f}  max {max(before):5.2f}")
    print(f"  gap after : median {statistics.median(after):5.2f}  "
          f"min {min(after):5.2f}  max {max(after):5.2f}")
    for c in (1.4, 1.5, 2.0, 2.5):
        b = sum(1 for g in before if g <= c)
        f = sum(1 for g in after if g <= c)
        print(f"  <= {c:4.2f} A : {b:4d} -> {f:4d}  ({100*b/len(before):5.1f}% -> {100*f/len(after):5.1f}%)")
    med = statistics.median(after)
    print()
    if med <= 1.5:
        print("The chainbreak weight is doing its job: rings are closing to near a real")
        print("peptide bond. A full pass over the hit list is worth costing out.")
    elif med < statistics.median(before):
        print("Gaps improved but did not close. Try a larger chainbreak weight (closure")
        print("protocols often use 5-10) before committing to a full pass.")
    else:
        print("No improvement. The chainbreak term is not reaching these cutpoints --")
        print("check that the CUTPOINT variants survive into the relax, and consider")
        print("re-enabling PeptideCyclizeMover in the XML so it generates constraints.")


if __name__ == "__main__":
    main()
