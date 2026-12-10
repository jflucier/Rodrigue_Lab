#!/usr/bin/env python3
"""
03h_compare_temp_arms.py

Compares the arms of a 03g temperature sweep on the two things that matter:
how many DISTINCT macrocycles each produced, and what fraction of them
survived the downstream filter.

The question is not "which arm makes more unique sequences" -- a hot enough
arm always does, by making worse ones. It is whether uniqueness is free. Read
the two columns together:

    unique rings up, recovery flat   -> free diversity, adopt the hotter arm
    unique rings up, recovery down   -> you are buying uniqueness with quality
    unique rings flat                -> temperature is not the lever; the
                                        duplicates come from the backbones
                                        being similar, not from cold sampling

BUT READ THE SEQUENCE-SPACE TABLE, NOT JUST uniq/des. At a few hundred
backbones collisions are rare in every arm, so the per-design uniqueness ratio
sits near 1.0 regardless and looks flat. Collisions grow as N^2/(2S), so the
duplicate COUNT still distinguishes the arms, and S is what sets the duplicate
rate at campaign scale. On the Mcl1 sweep uniq/des differed by 1.3% while S
differed by 2.6x.

    python 03h_compare_temp_arms.py \\
      --arm baseline=${OUT}/03g_temp_sweep/Mcl1/baseline \\
      --arm warm=${OUT}/03g_temp_sweep/Mcl1/warm \\
      --arm hot=${OUT}/03g_temp_sweep/Mcl1/hot \\
      --metrics baseline=<04 out>/baseline/afcyc_filter_summary.csv \\
      --metrics warm=<04 out>/warm/afcyc_filter_summary.csv \\
      --metrics hot=<04 out>/hot/afcyc_filter_summary.csv \\
      --pass-col passed

'passed' is step 4's own verdict over iPAE, RMSD and pLDDT, so every arm is
judged by the production cutoffs. --metric-col/--metric-max re-thresholds a
single column instead, if you want to see recovery at a cutoff you did not
run with.

Without --metrics it reports diversity only, which is still enough to see
whether temperature moves the needle at all.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}


def sequence_of(pdb: Path, chain=None):
    res, order = {}, []
    try:
        for line in pdb.read_text().splitlines():
            if line.startswith("ATOM"):
                k = (line[21], line[22:27])
                if k not in res:
                    res[k] = line[17:20].strip()
                    order.append(k)
    except OSError:
        return None
    if not order:
        return None
    chains = defaultdict(list)
    for k in order:
        chains[k[0]].append(k)
    pick = chain or min(chains, key=lambda c: len(chains[c]))
    return "".join(THREE_TO_ONE.get(res[k], "X") for k in chains[pick])


def canon(seq, nuc="S"):
    i = seq.find(nuc)
    return (seq[i:] + seq[:i]) if i >= 0 else None


def dup_rate(rings):
    n = len(rings)
    return (1 - len(set(rings)) / n) if n else 0.0


def scan(root: Path, chain, nuc):
    designs, rings, bb_rings, converged = [], set(), defaultdict(set), 0
    for pdb in sorted(root.glob("*/round*/*_r*.pdb")):
        seq = sequence_of(pdb, chain)
        ring = canon(seq, nuc) if seq else None
        designs.append((pdb.stem, ring))
        if ring:
            rings.add(ring)
            bb_rings[pdb.stem.rsplit("_r", 1)[0]].add(ring)
    converged = len(list(root.glob("*/converged")))
    return designs, rings, bb_rings, converged


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--metrics", action="append", default=[], metavar="NAME=CSV",
                    help="step-4 output for an arm, to measure recovery")
    ap.add_argument("--pass-col", default=None, metavar="COL",
                    help="count recovery from a boolean column instead of a "
                         "threshold. Step 4 writes 'passed', its own verdict "
                         "over iPAE, RMSD and pLDDT -- using it means every arm "
                         "is judged by the same cutoffs you run in production, "
                         "rather than by one metric re-thresholded here.")
    ap.add_argument("--metric-col", default="ipae")
    ap.add_argument("--metric-max", type=float, default=None,
                    help="a design passes when metric-col is at or below this")
    ap.add_argument("--metric-min", type=float, default=None,
                    help="...or at or above this, for a higher-is-better metric")
    ap.add_argument("--chain", default=None)
    ap.add_argument("--nucleophile", default="S")
    a = ap.parse_args()

    arms = {}
    for spec in a.arm:
        name, _, d = spec.partition("=")
        if not d:
            raise SystemExit(f"[FATAL] --arm wants NAME=DIR, got {spec!r}")
        p = Path(d).resolve()
        if not p.is_dir():
            raise SystemExit(f"[FATAL] arm {name}: no such directory {p}")
        arms[name.strip()] = p
    mets = {}
    for spec in a.metrics:
        name, _, f = spec.partition("=")
        mets[name.strip()] = Path(f)
    unknown = set(mets) - set(arms)
    if unknown:
        raise SystemExit(f"[FATAL] --metrics for unknown arm(s): {unknown}")
    if mets and not a.pass_col and a.metric_max is None and a.metric_min is None:
        raise SystemExit("[FATAL] --metrics needs --pass-col (e.g. "
                         "--pass-col passed) or --metric-max/--metric-min")

    rows = []
    for name, root in arms.items():
        designs, rings, bb_rings, conv = scan(root, a.chain, a.nucleophile)
        nd = len(designs)
        nb = len(bb_rings)
        row = {"arm": name, "designs": nd, "backbones": nb,
               "unique_rings": len(rings),
               "rings_per_backbone": len(rings) / nb if nb else 0.0,
               "dup_rate": 1 - len(rings) / nd if nd else 0.0,
               "uniq_per_design": len(rings) / nd if nd else 0.0,
               "converged": conv, "passed": "", "recovery": "",
               "dup_passed": "", "n_matched": 0}
        if name in mets:
            f = mets[name]
            if not f.is_file():
                print(f"[WARN] arm {name}: no such metrics file {f}")
            else:
                col = a.pass_col or a.metric_col
                with open(f, newline="") as fh:
                    rdr = csv.DictReader(fh)
                    if col not in (rdr.fieldnames or []):
                        raise SystemExit(
                            f"[FATAL] {f} has no column {col!r} "
                            f"(columns: {rdr.fieldnames})")
                    tot = ok = 0
                    for r in rdr:
                        v = r[col]
                        if a.pass_col:
                            if v is None or str(v).strip() == "":
                                continue
                            tot += 1
                            if str(v).strip().lower() in ("true", "1", "yes", "y",
                                                          "pass", "passed"):
                                ok += 1
                            continue
                        try:
                            v = float(v)
                        except (TypeError, ValueError):
                            continue
                        if math.isnan(v):
                            continue
                        tot += 1
                        if (a.metric_max is not None and v <= a.metric_max) or \
                           (a.metric_min is not None and v >= a.metric_min):
                            ok += 1
                row["passed"] = ok
                row["recovery"] = ok / tot if tot else 0.0
                # Duplicate rate among the designs that SURVIVED the filter.
                # If it is far above the rate over all designs, duplicates are
                # being concentrated by selection rather than produced by
                # sampling -- convergent sequences are the ones that pass, and
                # no sampling change will prevent them.
                ring_of = dict(designs)
                with open(f, newline="") as fh:
                    kept = [ring_of.get(r["design"]) for r in csv.DictReader(fh)
                            if ring_of.get(r["design"])
                            and str(r.get(col, "")).strip().lower()
                            in ("true", "1", "yes", "y", "pass", "passed")] \
                        if a.pass_col else []
                if kept:
                    row["dup_passed"] = dup_rate(kept)
                    row["n_matched"] = len(kept)
        rows.append(row)

    w = max(len(r["arm"]) for r in rows) + 2
    print(f"\n{'arm':<{w}}{'designs':>9}{'backbones':>11}{'des/bb':>8}"
          f"{'unique':>9}{'uniq/des':>10}{'dup rate':>10}{'converged':>11}"
          f"{'passed':>9}{'recovery':>10}")
    print("-" * (w + 97))
    for r in rows:
        rec = f"{r['recovery']:.3f}" if r["recovery"] != "" else "-"
        dpb = r["designs"] / r["backbones"] if r["backbones"] else 0.0
        print(f"{r['arm']:<{w}}{r['designs']:>9}{r['backbones']:>11}{dpb:>8.2f}"
              f"{r['unique_rings']:>9}{r['uniq_per_design']:>10.3f}"
              f"{r['dup_rate']:>10.3f}{r['converged']:>11}"
              f"{str(r['passed'] or '-'):>9}{rec:>10}")

    if any(r["dup_passed"] != "" for r in rows):
        print(f"\nduplicate rate, all designs vs the ones that passed:")
        for r in rows:
            if r["dup_passed"] == "":
                continue
            fold = (r["dup_passed"] / r["dup_rate"]) if r["dup_rate"] else 0.0
            print(f"  {r['arm']:<{w}} all {r['dup_rate']:.3f}   "
                  f"passed {r['dup_passed']:.3f}  (n={r['n_matched']})"
                  + (f"   {fold:.1f}x concentrated by the filter"
                     if fold > 1.2 else
                     "   the filter does not concentrate duplicates"))
        print("  A filter that concentrates duplicates means the convergent")
        print("  sequences are the ones that work, so sampling changes cannot")
        print("  prevent them -- deduplicate downstream (03f) instead.")

    # Effective sequence space, from the collision rate. The per-design
    # uniqueness ratio cannot see this: at N ~ 1000 duplicates are rare in
    # every arm, so uniq/des sits near 1.0 whatever the underlying space is.
    # Collisions grow as N^2/(2S), so the duplicate COUNT does distinguish
    # them -- and S is what decides the duplicate rate at campaign scale.
    base = rows[0]
    dups = {r["arm"]: r["designs"] - r["unique_rings"] for r in rows}
    if all(d > 0 for d in dups.values()):
        print("\neffective sequence space (collisions ~ N^2 / 2S):")
        S = {r["arm"]: r["designs"] ** 2 / (2 * dups[r["arm"]]) for r in rows}
        for r in rows:
            n = r["arm"]
            line = (f"  {n:<{w}} N {r['designs']:>5}  duplicates "
                    f"{dups[n]:>4}   S ~ {S[n]:>10,.0f}")
            if len(rows) > 1:
                line += f"   {S[n] / S[base['arm']]:>4.1f}x"
            if n != base["arm"]:
                exp = dups[base["arm"]] * (r["designs"] / base["designs"]) ** 2
                obs = dups[n]
                pv = sum(math.exp(-exp) * exp ** k / math.factorial(k)
                         for k in range(obs + 1))
                line += f"   (expected {exp:.0f} if S matched baseline, P<=obs {pv:.4f})"
            print(line)
        print("  projected duplicate rate, N / 2S:")
        hdr = "    designs" + "".join(f"{r['arm']:>12}" for r in rows)
        print(hdr)
        for N in (base["designs"], 5000, 20000, 50000):
            print(f"    {N:>7}" + "".join(
                f"{min(1.0, N / (2 * S[r['arm']])):>11.1%}" for r in rows))
        print("  Small counts: these S estimates rest on a handful of collision")
        print("  events, so treat the ratios as approximate and the P-values as")
        print("  the evidence that they differ at all.")

    if len(rows) < 2:
        # Single arm: nothing to compare against. The sequence-space block
        # above is still the useful output -- it is an absolute measurement,
        # not a comparison, so it works on one campaign with no sweep.
        return
    print(f"\nrelative to {base['arm']!r}:")
    for r in rows[1:]:
        du = (r["unique_rings"] / base["unique_rings"] - 1) * 100 \
            if base["unique_rings"] else 0.0
        dd = (r["designs"] / base["designs"] - 1) * 100 if base["designs"] else 0.0
        dpd = (r["uniq_per_design"] / base["uniq_per_design"] - 1) * 100 \
            if base["uniq_per_design"] else 0.0
        db = (r["backbones"] / base["backbones"] - 1) * 100 \
            if base["backbones"] else 0.0
        line = (f"  {r['arm']:<{w}} unique rings {du:+.1f}%  "
                f"(designs {dd:+.1f}%, backbones producing output {db:+.1f}%, "
                f"diversity PER DESIGN {dpd:+.1f}%)")
        if r["recovery"] != "" and base["recovery"] != "":
            dr = (r["recovery"] - base["recovery"]) * 100
            line += f"\n  {'':<{w}} recovery {dr:+.1f} pp"
            if abs(dpd) <= 3 and du > 5:
                line += ("   <- the extra unique rings are mostly extra "
                         "DESIGNS. Read the sequence-space table above before "
                         "concluding the sequences are no more varied: at this "
                         "N, uniq/des is near 1.0 either way and cannot tell.")
            elif dpd > 3 and dr > -1:
                line += "   <- genuinely more varied sequences at no measurable cost"
            elif dpd > 3:
                line += "   <- more varied sequences, bought with quality"
            else:
                line += "   <- temperature is not the lever here"
        print(line)
    if not mets:
        print("\n(no --metrics given: diversity only. Fold each arm with step 4 "
              "and pass its summary to see whether the extra sequences survive.)")


if __name__ == "__main__":
    main()
