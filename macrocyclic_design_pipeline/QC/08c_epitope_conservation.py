#!/usr/bin/env python3
"""
08c_epitope_conservation.py

Step 8 says whether the TARGET has structural relatives in the host proteome.
This script says whether those relatives are likely to bind the same designs,
by asking the only question that decides it: are the residues each design
actually touches conserved in the hit?

No structure prediction. The Foldseek target-mode search already produced a
residue-level alignment between the target chain and every hit; this walks
that alignment, maps each design's contact residues through it, and counts how
many land on an identical residue in the hit.

    target epitope :  L213 V216 F228 R263 ...
    hit alignment  :  L     V    F    K    ...
                      ^     ^    ^    x      -> 3/4 conserved

A paralog that shares the fold but differs across the binding groove is a much
smaller liability than one identical in it, and TM-score alone cannot tell
them apart: in the Mcl1 control every Bcl-2 family member scores TM 0.66-0.86,
but they do not all present the same groove.

Run after 08_generate_specificity_pipeline.py --query target:

    python 08c_epitope_conservation.py \\
      --hits-tsv      ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \\
      --foldseek-hits ${OUT}/08_specificity/Mcl1/target/foldseek_hits.tsv \\
      --out-dir       ${OUT}/08_specificity/Mcl1/target \\
      --designs-csv   ${OUT}/07_rosetta_outputs/Mcl1/rosetta_selection.csv \\
      --exclude Q07820

Requires a foldseek_hits.tsv written with the alignment columns (qstart..taln).
Searches made before 2026-12-08 lack them; re-run step 8, it takes seconds.

Output
    epitope_conservation.csv            one row per (design, hit)
    epitope_conservation_by_design.csv  one row per design: its worst hit
"""
import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# The contact/chain logic lives in the step-8 worker; import it rather than
# keeping a second copy that can drift. The module name starts with a digit,
# so a plain import statement will not do.
# This script lives in QC/ (optional annotation pass); 08_specificity_filter.py
# does not, because the step-8 array needs it. Look beside us first, then up.
_dep_dir = SCRIPT_DIR
if not (_dep_dir / "08_specificity_filter.py").is_file():
    _dep_dir = SCRIPT_DIR.parent
_spec = importlib.util.spec_from_file_location(
    "_spec_filter", _dep_dir / "08_specificity_filter.py")
_sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sf)

COLS = ["design", "hit", "hit_tm", "n_epitope", "n_aligned", "n_identical",
        "pct_identical", "wpct_identical", "pct_aligned", "n_contacts",
        "conserved_res", "substituted_res", "flagged", "error"]
BY_DESIGN = ["design", "n_epitope", "n_contacts", "n_hits_checked", "worst_hit",
             "worst_tm", "worst_pct_identical", "worst_wpct_identical",
             "flagged", "error"]


def parse_alignment(qaln, taln, qstart, tstart):
    """{query position -> (query aa, hit aa)} for aligned columns only.

    Positions are 1-based indices into the query structure's residue order,
    which is the order Foldseek read them from the query PDB.
    """
    pairs = {}
    q, t = int(qstart), int(tstart)
    for cq, ct in zip(qaln, taln):
        if cq != "-" and ct != "-":
            pairs[q] = (cq.upper(), ct.upper())
        if cq != "-":
            q += 1
        if ct != "-":
            t += 1
    return pairs


def load_hits(path: Path, tm_metric, tm_cutoff, exclude, max_hits):
    """Best row per hit, above cutoff, sorted by TM descending."""
    col = {"query": 3, "target": 4, "aln": 2}[tm_metric]
    best = {}
    n_rows = n_short = 0
    for line in path.read_text().splitlines():
        p = line.split("\t")
        n_rows += 1
        if len(p) < 13:
            n_short += 1
            continue
        name = p[1]
        if any(x and x in name for x in exclude):
            continue
        tm = float(p[col])
        if tm < tm_cutoff:
            continue
        if name not in best or tm > best[name][0]:
            best[name] = (tm, p)
    if n_rows and n_short == n_rows:
        raise SystemExit(
            f"[FATAL] {path} has no alignment columns ({n_short}/{n_rows} rows "
            f"are short). It was written before the alignment fields were added "
            f"to step 8. Re-run the target search and try again.")
    ordered = sorted(best.items(), key=lambda kv: -kv[1][0])
    return ordered[:max_hits] if max_hits else ordered


def epitope_positions(pdb: Path, cutoff, macro=None, targ=None):
    """([(query position, PDB residue number)], target chain length).

    The step-8 target query is the whole target chain written in file order,
    so the Nth residue of that chain is query position N -- that is what the
    Foldseek alignment is indexed by. The PDB number is carried alongside
    because it is the one that means something to a reader: the target is
    usually trimmed (00_preprocess_pdb.py --target_pos), so the two differ.
    """
    atoms = _sf.read_pdb_atoms(pdb)
    mc, tc = _sf.pick_chains(atoms, macro, targ)
    order, seen = [], set()
    for chain, res, *_ in atoms:
        if chain == tc and res not in seen:
            seen.add(res)
            order.append(res)
    index = {res: i + 1 for i, res in enumerate(order)}

    binder = [a[3] for a in atoms if a[0] == mc]
    c2 = cutoff * cutoff

    # Pass 1: which target residues touch the macrocycle at all. Early-exit on
    # the first close atom pair, so this stays O(atoms) in practice.
    contacts = set()
    for chain, res, _name, (x, y, z), _raw in atoms:
        if chain != tc or res in contacts:
            continue
        for (bx, by, bz) in binder:
            if (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2 <= c2:
                contacts.add(res)
                break

    # Pass 2: how hard each of them touches, as a count of close heavy-atom
    # pairs. Counting residues alone gives a marginal glancing contact the same
    # say as a deeply buried one, which makes the conservation fraction track
    # epitope SIZE rather than where the design actually sits. Restricted to the
    # contact residues found above, so the extra work is small.
    weight = {}
    for chain, res, _name, (x, y, z), _raw in atoms:
        if chain != tc or res not in contacts:
            continue
        n = 0
        for (bx, by, bz) in binder:
            if (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2 <= c2:
                n += 1
        if n:
            weight[res] = weight.get(res, 0) + n
    return (sorted(((index[r], r.strip(), weight.get(r, 1)) for r in contacts)),
            len(order))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits-tsv", required=True,
                    help="design list, as given to step 8 (design<TAB>pdb)")
    ap.add_argument("--foldseek-hits", required=True,
                    help="foldseek_hits.tsv from --query target")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--designs-csv", default=None,
                    help="restrict to designs named in this CSV's first column, "
                         "e.g. rosetta_selection.csv")
    ap.add_argument("--contact-cutoff", type=float, default=5.0,
                    help="heavy-atom distance defining a contact residue (A)")
    ap.add_argument("--tm-cutoff", type=float, default=0.5,
                    help="only consider proteome hits at or above this TM")
    ap.add_argument("--tm-metric", choices=("query", "target", "aln"),
                    default="query")
    ap.add_argument("--identity-cutoff", type=float, default=0.5,
                    help="flag a (design, hit) pair when this fraction or more "
                         "of the design's epitope is identical in the hit")
    ap.add_argument("--max-hits", type=int, default=25,
                    help="cap on how many proteome hits to check (0 = all)")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="STR",
                    help="drop hits whose name contains any of these. Give the "
                         "target's own accession; never its paralogs -- those "
                         "are the point.")
    ap.add_argument("--macrocycle-chain", default=None)
    ap.add_argument("--target-chain", default=None)
    a = ap.parse_args()
    # --exclude may arrive comma-separated, as 08_resolve_accession.py prints it
    # for a gene name covering several accessions.
    a.exclude = [x for e in a.exclude for x in str(e).split(",") if x]

    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.exclude:
        print("[WARN] no --exclude: if the target is in this proteome, its own "
              "entry is a hit and every epitope residue will look 'conserved' "
              "in it.")

    hits = load_hits(Path(a.foldseek_hits), a.tm_metric, a.tm_cutoff,
                     a.exclude, a.max_hits)
    if not hits:
        print(f"[*] no proteome hit at {a.tm_metric}-TM >= {a.tm_cutoff}. "
              f"Nothing to check: this target has no structural relatives to "
              f"cross-react with.")
        return

    print(f"[*] {len(hits)} hit(s) above TM {a.tm_cutoff}:")
    for name, (tm, _p) in hits:
        print(f"      {name:<34} TM {tm:.3f}")
    sys.stdout.flush()

    paths = {}
    for line in Path(a.hits_tsv).read_text().splitlines():
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and p[0] != "design":
            paths[p[0]] = p[1]
    if a.designs_csv:
        with open(a.designs_csv, newline="") as fh:
            keep = {r[0] for r in csv.reader(fh)}
        paths = {d: p for d, p in paths.items() if d in keep}
    if not paths:
        raise SystemExit("[FATAL] no designs selected")
    print(f"[*] {len(paths)} design(s)", flush=True)

    alns = {name: parse_alignment(p[11], p[12], p[7], p[9])
            for name, (_tm, p) in hits}

    rows, by_design = [], []
    items = sorted(paths.items())
    every = max(1, min(500, len(items) // 20 or 1))
    t0 = time.time()
    for n, (design, pdb) in enumerate(items, 1):
        if n % every == 0 or n == len(items):
            el = time.time() - t0
            rate = n / el if el else 0.0
            eta = (len(items) - n) / rate if rate else 0.0
            print(f"[*] {n}/{len(items)} designs  ({rate:.0f}/s, ~{eta/60:.1f} min "
                  f"left)", flush=True)
        try:
            pos, n_target = epitope_positions(
                Path(pdb), a.contact_cutoff, a.macrocycle_chain, a.target_chain)
        except Exception as e:                                    # noqa: BLE001
            by_design.append({"design": design, "error": str(e)[:200],
                              **{c: "" for c in BY_DESIGN
                                 if c not in ("design", "error")}})
            continue
        pdbnum = {q: r for q, r, _w in pos}
        wt = {q: w for q, _r, w in pos}
        qpos = [q for q, _r, _w in pos]
        wtot = sum(wt.values())
        worst = None
        for name, (tm, _p) in hits:
            pairs = alns[name]
            aligned = [q for q in qpos if q in pairs]
            ident = [q for q in aligned if pairs[q][0] == pairs[q][1]]
            pct = len(ident) / len(qpos) if qpos else 0.0
            wpct = (sum(wt[q] for q in ident) / wtot) if wtot else 0.0
            flagged = wpct >= a.identity_cutoff
            rows.append({
                "design": design, "hit": name, "hit_tm": f"{tm:.3f}",
                "n_epitope": len(qpos), "n_aligned": len(aligned),
                "n_identical": len(ident),
                "pct_identical": f"{pct:.3f}",
                "wpct_identical": f"{wpct:.3f}",
                "pct_aligned": f"{len(aligned) / len(qpos):.3f}" if qpos else "",
                "n_contacts": wtot,
                "conserved_res": ";".join(
                    f"{pairs[q][0]}{pdbnum[q]}" for q in ident),
                "substituted_res": ";".join(
                    f"{pairs[q][0]}{pdbnum[q]}>{pairs[q][1]}" for q in aligned
                    if pairs[q][0] != pairs[q][1]),
                "flagged": str(flagged), "error": "",
            })
            if worst is None or wpct > worst[3]:
                worst = (name, tm, pct, wpct)
        by_design.append({
            "design": design, "n_epitope": len(qpos), "n_contacts": wtot,
            "n_hits_checked": len(hits),
            "worst_hit": worst[0], "worst_tm": f"{worst[1]:.3f}",
            "worst_pct_identical": f"{worst[2]:.3f}",
            "worst_wpct_identical": f"{worst[3]:.3f}",
            "flagged": str(worst[3] >= a.identity_cutoff), "error": "",
        })

    with open(out / "epitope_conservation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(out / "epitope_conservation_by_design.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BY_DESIGN, lineterminator="\n")
        w.writeheader()
        w.writerows(by_design)

    ok = [r for r in by_design if not r["error"]]
    flagged = [r for r in ok if r["flagged"] == "True"]
    print(f"\n{len(flagged)}/{len(ok)} design(s) flagged: burial-weighted epitope "
          f">= {a.identity_cutoff:.0%} identical in at least one proteome hit")
    if ok:
        for key, label in (("worst_wpct_identical", "weighted (rank on this)"),
                           ("worst_pct_identical", "unweighted")):
            v = sorted(float(r[key]) for r in ok)
            print(f"worst-hit identity, {label:<24}: min {v[0]:.3f}  "
                  f"median {v[len(v)//2]:.3f}  max {v[-1]:.3f}")
        cpr = [int(r["n_contacts"]) / int(r["n_epitope"]) for r in ok
               if int(r["n_epitope"])]
        mean_cpr = sum(cpr) / len(cpr) if cpr else 0.0
        if mean_cpr < 1.5:
            print(f"[WARN] only {mean_cpr:.1f} atom-pair contacts per epitope "
                  f"residue. These models look backbone-only, so the weighting "
                  f"has nothing to weigh and wpct_identical ~ pct_identical.")
    per_hit = {}
    for r in rows:
        if r["flagged"] == "True":
            per_hit[r["hit"]] = per_hit.get(r["hit"], 0) + 1
    for name, n in sorted(per_hit.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<34} flags {n} design(s)")
    print(f"\n-> {out}/epitope_conservation.csv")
    print(f"-> {out}/epitope_conservation_by_design.csv")
    if flagged:
        print("\nConservation is a prioritisation signal, not a verdict: it says "
              "the groove is shared, not that binding transfers. Confirm a "
              "flagged pair by co-folding the design against that hit "
              "(steps 4/5) and scoring it (step 7), then rank on the gap "
              "ddG(target) - ddG(hit).")


if __name__ == "__main__":
    main()
