#!/usr/bin/env python3
"""
08d_build_counter_complexes.py

Tier 2 of the specificity funnel: put each design's macrocycle into the frame
of a paralog found by step 8, so step 7 can score it there.

No structure prediction. Step 8's target-mode search already aligned the target
chain to each hit residue by residue; that alignment gives matched CA pairs, a
Kabsch fit gives the rigid transform, and applying it to the macrocycle lands
the design on the paralog in its bound orientation. Writing the paralog plus
the transformed macrocycle as one PDB produces a complex of exactly the shape
step 7 already knows how to score.

    08d  -> grafted complexes + hits.tsv + designs.csv
    07   -> ddG / SAP / CMS on them, unmodified
    08e  -> ddG(paralog) - ddG(target) per design

THIS STAGE ANNOTATES, IT DOES NOT FILTER. Run it over every design that step 7
scored, so the final ranking stage has a specificity number for all of them and
can be re-ranked without recomputing. Cost is linear in designs x hits: ~5 s per
complex, so 5,606 designs x 3 paralogs is about 23 core-hours, well under an
hour of wall time at --workers 55.

WHAT THIS IS AND IS NOT. The macrocycle keeps the pose it adopted on the
target; only step 7's FastRelax lets anything move. That is the standard
cross-docking approximation and it is a ranking, not a verdict: it will not
find a paralog that would bind the same macrocycle in a DIFFERENT mode, and a
design it scores badly on a paralog may still bind it some other way. Designs
at the ambiguous end belong in tier 3 (full co-folding), not in a decision.

Requires a foldseek_hits.tsv carrying the alignment columns (qstart..taln),
and numpy (for the Kabsch fit; the Rosetta image has it).
"""
import argparse
import csv
import gzip
import importlib.util
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location(
    "_spec_filter", SCRIPT_DIR / "08_specificity_filter.py")
_sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sf)


# --- copied from 08c_epitope_conservation.py -------------------------------
# 08c is an optional annotation pass and lives in QC/; the counter screen is
# not optional, so it carries its own copy rather than importing across that
# boundary. These two are duplicated verbatim -- if you change either here,
# change it there too (and vice versa). They depend only on _sf above.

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

# --- end copy --------------------------------------------------------------


try:
    import numpy as np
except ImportError:                                           # pragma: no cover
    sys.exit("[FATAL] 08d needs numpy for the Kabsch fit. Run it inside the "
             "Rosetta image (--sif), which has it, or pip install numpy.")

REPORT = ["design", "hit", "hit_tm", "fit_on", "n_pairs", "fit_rmsd",
          "hit_res_kept", "hit_res_total", "complex", "error"]


def alignment_pairs(qaln, taln, qstart, tstart):
    """[(query position, hit position)] for aligned columns, both 1-based."""
    out = []
    q, t = int(qstart), int(tstart)
    for cq, ct in zip(qaln, taln):
        if cq != "-" and ct != "-":
            out.append((q, t))
        if cq != "-":
            q += 1
        if ct != "-":
            t += 1
    return out


def residue_ca(atoms, chain):
    """{1-based position in chain order: (resseq, (x,y,z))}, CA only."""
    order, ca = [], {}
    for c, res, name, xyz, _raw in atoms:
        if c != chain:
            continue
        if res not in ca:
            order.append(res)
            ca[res] = None
        if name == "CA" and ca[res] is None:
            ca[res] = xyz
    return {i + 1: (r, ca[r]) for i, r in enumerate(order) if ca[r] is not None}


def kabsch(P, Q):
    """Rigid transform taking P onto Q. Returns (R, t, rmsd)."""
    Pc, Qc = P.mean(0), Q.mean(0)
    H = (P - Pc).T @ (Q - Qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = Qc - R @ Pc
    rms = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
    return R, t, rms


def find_structure(proteome: Path, name: str):
    for ext in (".pdb", ".pdb.gz", ".ent", ".ent.gz"):
        p = proteome / (name + ext)
        if p.is_file():
            return p
    hit = sorted(proteome.glob(f"{name}*.pdb*"))
    return hit[0] if hit else None


def write_complex(out: Path, hit_atoms, hit_chain, macro_atoms, R, t,
                  keep_res=None, target_letter="A", macro_letter="B"):
    """Paralog (optionally trimmed) + macrocycle moved into its frame."""
    n = 0
    with open(out, "w") as fh:
        for c, res, _name, _xyz, raw in hit_atoms:
            if c != hit_chain:
                continue
            if keep_res is not None and res not in keep_res:
                continue
            fh.write(raw[:21] + target_letter + raw[22:] + "\n")
            n += 1
        fh.write("TER\n")
        for _c, _res, _name, xyz, raw in macro_atoms:
            x, y, z = (np.asarray(xyz) @ R.T) + t
            fh.write(f"{raw[:21]}{macro_letter}{raw[22:30]}"
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{raw[54:]}\n")
            n += 1
        fh.write("TER\nEND\n")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits-tsv", required=True, help="design<TAB>pdb, from step 5")
    ap.add_argument("--foldseek-hits", required=True)
    ap.add_argument("--proteome-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--designs-csv", default=None,
                    help="which designs to graft, from this file's 'design' "
                         "column. Point it at the step-7 rosetta_metrics.csv to "
                         "annotate exactly the designs that have a target ddG to "
                         "compare against. Omit it to take every design in "
                         "--hits-tsv. A selection file works too, but this stage "
                         "annotates -- it does not filter.")
    ap.add_argument("--top-hits", type=int, default=0,
                    help="how many proteome hits to graft onto, best TM first. "
                         "0 (the default) = every hit above --tm-cutoff, which is "
                         "what an annotation stage should do: TM ranks fold "
                         "similarity, not groove similarity, so the paralog a "
                         "given design cross-reacts with is not necessarily the "
                         "top-TM one. Set a number only to cap the cost, which is "
                         "linear in n_designs x n_hits at ~5 s per complex.")
    ap.add_argument("--tm-cutoff", type=float, default=0.5)
    ap.add_argument("--tm-metric", choices=("query", "target", "aln"), default="query")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="STR",
                    help="the target's own accession")
    ap.add_argument("--trim-hit", choices=("aligned", "span", "none"),
                    default="aligned",
                    help="which of the paralog to keep. 'aligned' (default) keeps "
                         "only residues aligned to the target, plus --trim-pad "
                         "neighbours. The proteome holds proteins far larger than "
                         "the target -- one hit here is 1,220 residues with 96 "
                         "aligned -- and the unaligned remainder wraps around the "
                         "grafted macrocycle, which your trimmed target has no "
                         "counterpart for. Leaving it in sends ddG to +14,000 "
                         "kcal/mol of pure clash. 'span' keeps the contiguous "
                         "first..last aligned range (keeps insertions); 'none' "
                         "keeps the whole chain.")
    ap.add_argument("--trim-pad", type=int, default=0,
                    help="residues kept either side of each aligned residue. 0 by "
                         "default: padding reaches into exactly the unaligned "
                         "flanks that trimming exists to remove.")
    ap.add_argument("--fit-on", choices=("epitope", "all"), default="epitope",
                    help="which aligned positions the Kabsch fit uses. 'epitope' "
                         "(default) uses only the design's own contact residues "
                         "plus --fit-pad neighbours, so the BINDING SITE is "
                         "superposed. 'all' uses every aligned position, which "
                         "minimises whole-chain RMSD and leaves the groove off by "
                         "a couple of Angstrom -- enough to bury the macrocycle in "
                         "the paralog's backbone and make ddG meaningless "
                         "(measured: median +13,877 kcal/mol).")
    ap.add_argument("--fit-pad", type=int, default=2,
                    help="residues on each side of a contact residue to include "
                         "in the epitope fit")
    ap.add_argument("--min-fit-pairs", type=int, default=8,
                    help="fall back to the whole-chain fit below this many "
                         "epitope pairs")
    ap.add_argument("--contact-cutoff", type=float, default=5.0,
                    help="heavy-atom distance defining a contact residue (A), "
                         "for --fit-on epitope")
    ap.add_argument("--max-fit-rmsd", type=float, default=5.0,
                    help="refuse a graft whose CA superposition is worse than "
                         "this; the pose would be meaningless")
    ap.add_argument("--shard", type=int, default=None, metavar="I",
                    help="process only shard I of --n-shards (1-based). Outputs "
                         "are tagged .shardI and concatenated by the generator.")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--macrocycle-chain", default=None)
    ap.add_argument("--target-chain", default=None)
    a = ap.parse_args()
    # --exclude may arrive comma-separated, as 08_resolve_accession.py prints it
    # for a gene name covering several accessions.
    a.exclude = [x for e in a.exclude for x in str(e).split(",") if x]

    # Check every input before doing any work: loading the proteome structures
    # takes a while, and failing after it with a traceback is unhelpful.
    for flag, val, kind in (("--hits-tsv", a.hits_tsv, "file"),
                            ("--foldseek-hits", a.foldseek_hits, "file"),
                            ("--designs-csv", a.designs_csv, "file"),
                            ("--proteome-dir", a.proteome_dir, "dir")):
        if val is None:
            continue
        pth = Path(val)
        if (kind == "file" and not pth.is_file()) or \
           (kind == "dir" and not pth.is_dir()):
            extra = ""
            if flag == "--designs-csv":
                extra = ("\n        Any CSV with a 'design' column will do. To "
                         "annotate every design that\n        step 7 scored, point "
                         "this at its output:\n"
                         "          --designs-csv <07 out-dir>/rosetta_metrics.csv\n"
                         "        Or omit --designs-csv to graft every design in "
                         "--hits-tsv.")
            sys.exit(f"[FATAL] {flag}: no such {kind}: {pth}{extra}")

    out = Path(a.out_dir).resolve()
    (out / "complexes").mkdir(parents=True, exist_ok=True)
    prot = Path(a.proteome_dir).resolve()

    hits = load_hits(Path(a.foldseek_hits), a.tm_metric, a.tm_cutoff,
                           a.exclude, a.top_hits or 0)
    if not hits:
        sys.exit(f"[FATAL] no proteome hit at {a.tm_metric}-TM >= {a.tm_cutoff}. "
                 f"Nothing to counter-screen -- which is the good outcome.")
    print(f"[*] grafting onto {len(hits)} hit(s):")
    loaded = {}
    for name, (tm, p) in hits:
        src = find_structure(prot, name)
        if src is None:
            sys.exit(f"[FATAL] no structure for {name} under {prot}")
        atoms = _sf.read_pdb_atoms(src)
        chain = max({c for c, *_ in atoms},
                    key=lambda c: len({r for cc, r, *_ in atoms if cc == c}))
        loaded[name] = (atoms, chain, residue_ca(atoms, chain),
                        alignment_pairs(p[11], p[12], p[7], p[9]), tm)
        print(f"      {name:<34} TM {tm:.3f}  {len(loaded[name][3])} aligned "
              f"position(s)  <- {src.name}")

    paths = {}
    for line in Path(a.hits_tsv).read_text().splitlines():
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and p[0] != "design":
            paths[p[0]] = p[1]
    if a.designs_csv:
        with open(a.designs_csv, newline="") as fh:
            rdr = csv.DictReader(fh)
            keep = {r["design"] for r in rdr if r.get("design")} \
                if rdr.fieldnames and "design" in rdr.fieldnames else set()
        if not keep:                      # headerless or no 'design' column
            with open(a.designs_csv, newline="") as fh:
                keep = {r[0] for r in csv.reader(fh) if r}
        paths = {d: p for d, p in paths.items() if d in keep}
    if not paths:
        sys.exit("[FATAL] no designs selected")
    tag = ""
    if a.shard:
        if not 1 <= a.shard <= a.n_shards:
            sys.exit(f"[FATAL] --shard {a.shard} outside 1..{a.n_shards}")
        tag = f".shard{a.shard}"
        ordered = sorted(paths.items())[a.shard - 1::a.n_shards]
        print(f"[*] shard {a.shard}/{a.n_shards}: {len(ordered)} of {len(paths)} "
              f"design(s)")
        paths = dict(ordered)
    n_cplx = len(paths) * len(hits)
    core_h = n_cplx * 5.0 / 3600.0
    print(f"[*] {len(paths)} design(s) x {len(hits)} hit(s) = {n_cplx} complex(es)"
          f"  (~{core_h:.0f} core-h in step 7 at ~5 s each)")
    if n_cplx > 50_000:
        print(f"[WARN] {n_cplx} complexes is a lot. --top-hits N caps the paralog "
              f"count (best TM first) if that is more than you want to score.")

    rows, listing = [], []
    for design, pdb in sorted(paths.items()):
        try:
            atoms = _sf.read_pdb_atoms(Path(pdb))
            mc, tc = _sf.pick_chains(atoms, a.macrocycle_chain, a.target_chain)
            tca = residue_ca(atoms, tc)
            macro = [x for x in atoms if x[0] == mc]
            epi = ([q for q, _r, _w in epitope_positions(
                        Path(pdb), a.contact_cutoff, a.macrocycle_chain,
                        a.target_chain)[0]]
                   if a.fit_on == "epitope" else [])
        except Exception as e:                                    # noqa: BLE001
            rows.append({"design": design, "hit": "", "hit_tm": "", "n_pairs": "",
                         "fit_rmsd": "", "complex": "", "error": str(e)[:200]})
            continue
        for name, (hatoms, hchain, hca, pairs, tm) in loaded.items():
            # NOT `tag`: that is the shard suffix, and shadowing it here made
            # every shard write its outputs under the last complex's name.
            cname = f"{design}__{name}"
            row = {"design": design, "hit": name, "hit_tm": f"{tm:.3f}",
                   "fit_on": a.fit_on, "n_pairs": "", "fit_rmsd": "",
                   "hit_res_kept": "", "hit_res_total": "",
                   "complex": "", "error": ""}
            use = pairs
            if a.fit_on == "epitope" and not epi:
                row["fit_on"] = "all (no contact residues)"
            elif a.fit_on == "epitope":
                keep = set()
                for q in epi:
                    keep.update(range(q - a.fit_pad, q + a.fit_pad + 1))
                sub = [(q, t) for q, t in pairs if q in keep]
                if len(sub) >= a.min_fit_pairs:
                    use = sub
                else:
                    row["fit_on"] = "all (too few epitope pairs)"
            P = [tca[q][1] for q, t in use if q in tca and t in hca]
            Q = [hca[t][1] for q, t in use if q in tca and t in hca]
            row["n_pairs"] = len(P)
            if len(P) < 3:
                row["error"] = f"only {len(P)} usable CA pair(s)"
                rows.append(row)
                continue
            R, tvec, rms = kabsch(np.asarray(P), np.asarray(Q))
            row["fit_rmsd"] = f"{rms:.2f}"

            # Keep only the part of the paralog that corresponds to the target.
            aligned_t = [t for _q, t in pairs if t in hca]
            if a.trim_hit == "none" or not aligned_t:
                keep_res = None
            elif a.trim_hit == "span":
                lo, hi = min(aligned_t), max(aligned_t)
                keep_res = {hca[i][0] for i in range(lo, hi + 1) if i in hca}
            else:
                want = set()
                for i in aligned_t:
                    want.update(range(i - a.trim_pad, i + a.trim_pad + 1))
                keep_res = {hca[i][0] for i in want if i in hca}
            row["hit_res_total"] = len(hca)
            row["hit_res_kept"] = len(hca) if keep_res is None else len(keep_res)
            if rms > a.max_fit_rmsd:
                row["error"] = f"CA fit {rms:.2f} A > --max-fit-rmsd"
                rows.append(row)
                continue
            dest = out / "complexes" / f"{cname}.pdb"
            write_complex(dest, hatoms, hchain, macro, R, tvec, keep_res)
            row["complex"] = str(dest)
            listing.append((cname, str(dest)))
            rows.append(row)

    with open(out / f"graft_report{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REPORT, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / f"hits{tag}.tsv").write_text("".join(f"{t}\t{p}\n" for t, p in listing))
    with open(out / f"designs{tag}.csv", "w", newline="") as fh:
        fh.write("design\n")
        fh.writelines(f"{t}\n" for t, _p in listing)

    ok = [r for r in rows if r["complex"]]
    bad = [r for r in rows if r["error"]]
    print(f"\nbuilt {len(ok)} complex(es), {len(bad)} refused")
    for r in bad[:5]:
        print(f"  [WARN] {r['design']} / {r['hit'] or '-'}: {r['error']}")
    if ok:
        rms = sorted(float(r["fit_rmsd"]) for r in ok)
        print(f"CA superposition RMSD: min {rms[0]:.2f}  "
              f"median {rms[len(rms)//2]:.2f}  max {rms[-1]:.2f} A")
        if a.trim_hit != "none":
            tot = sum(int(r["hit_res_total"]) for r in ok)
            kept = sum(int(r["hit_res_kept"]) for r in ok)
            print(f"paralog trimmed to the aligned region: {kept}/{tot} residues "
                  f"kept ({100.0 * kept / tot:.0f}%)")
    print(f"\n-> {out}/hits{tag}.tsv, {out}/designs{tag}.csv, "
          f"{out}/graft_report{tag}.csv")
    if tag:
        return
    print("\nNext, score them with step 7 exactly as you scored the target:\n")
    print(f"  python {SCRIPT_DIR}/07_generate_rosetta_pipeline.py \\\n"
          f"    --cboltz-out {out} \\\n"
          f"    --designs-csv {out}/designs.csv \\\n"
          f"    --out-dir {out}/rosetta \\\n"
          f"    --rosetta-sif <rosetta.sif> --engine pyrosetta\n")


if __name__ == "__main__":
    main()
