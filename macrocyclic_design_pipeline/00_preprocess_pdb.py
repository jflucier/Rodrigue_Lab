#!/usr/bin/env python
"""
00_preprocess_pdb.py

Step 0 of the macrocycle-binder pipeline, for ONE target.

Per the paper's Supplementary Methods (2.2.1): "the PDB files corresponding to
the selected target were downloaded from the Protein Data Bank and stripped of
all water and ligands, leaving just the target protein atoms."

This script takes the target's parameters directly on the command line (it used
to read a TSV of many targets; the pipeline is run one target at a time, so the
TSV was indirection for nothing). It:

  1. converts artefact residues to their parent amino acid (MSE -> MET),
  2. strips waters, ions, ligands and crystallisation additives,
  3. keeps only the target chain, with the PDB's own numbering untouched,
  4. checks the contig range has no holes RFdiffusion would choke on,
  5. checks the hotspots are physically reachable by a peptide backbone
     (the same test as 00b_check_hotspot_reachability.py, which it imports),
  6. writes the cleaned PDB and a config file to --out-dir.

01_build_rfpeptides_runs.py reads that config file. Nothing else needs to be
passed between the two steps.

Usage:
    python 00_preprocess_pdb.py \
        --design-name neo_157_190_226_230 \
        --pdb-path pdb/1ND4.pdb \
        --target-chain A \
        --hotspots A157,A190,A226,A230 \
        --length 7-15 \
        --out-dir 00_pdb_processed \
        --ligand KAN

    python 01_build_rfpeptides_runs.py \
        00_pdb_processed/neo_157_190_226_230.config.json --out-dir 01_rfpeptides_runs ...

Arguments mirror the old TSV columns:
    --design-name   names the output PDB, the config, and every downstream dir
    --pdb-path      the ORIGINAL PDB (not a previously processed one)
    --target-chain  chain to design against; optional if --hotspots carries it
                    or the structure has one chain
    --hotspots      comma-separated, chain-prefixed (A157,A190), all on one
                    chain. Omit to diffuse without hotspot guidance.
    --length        macrocycle length range, e.g. 7-15; passed through to 01
    --target-pos    one contiguous range in the input PDB's own numbering
                    ("1-66", or "A1-66"). Empty = the whole target chain. The
                    cleaned PDB is NOT cropped: cropping is applied by 01 through
                    the RFdiffusion contig, so hotspot numbering is unchanged.

Notes:
- "Ligands" means anything that is not a standard amino acid polymer residue.
  Use --keep-hetero RES_NAME to whitelist a cofactor you need; nothing is kept
  by accident.
- MSE -> MET is always applied: selenium is there for phasing and means nothing
  biologically, and leaving MSE as HETATM breaks both RFdiffusion and the
  reachability check. Real modifications (SEP, TPO, KCX, ...) are kept and
  reported, never silently converted -- use --canonicalize RES=PARENT if you
  have decided to discard one.
- Only the first model of multi-model files (e.g. NMR ensembles) is kept.
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb_io
    import biotite.structure.io.pdbx as pdbx_io
except ImportError:
    sys.exit("This script needs biotite: pip install biotite")

STANDARD_AA = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
               "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}

# Modified residues that are experimental artefacts, not biology: safe to convert
# back to the parent amino acid without losing anything real.
#   MSE  selenomethionine -- selenium is there for phasing, nothing else.
# Atom renames restore the parent's nomenclature so downstream tools see a normal
# residue; the geometry is untouched.
ARTEFACT_RESIDUES = {
    "MSE": ("MET", {"SE": ("SD", "S")}),
}

# Real post-translational modifications. These are NOT converted: the modification
# is usually the point (a phospho-site is an epitope, a carboxylated lysine is often
# catalytic). They are reported instead, because keeping them means the cleaned PDB
# carries non-standard HETATM residues that RFdiffusion may not parse.
KNOWN_PTM = {
    "SEP": "phosphoserine", "TPO": "phosphothreonine", "PTR": "phosphotyrosine",
    "MLY": "N-methyl-lysine", "MLZ": "N-methyl-lysine", "ALY": "N-acetyl-lysine",
    "KCX": "carboxylated lysine (often catalytic)", "HYP": "hydroxyproline",
    "SEC": "selenocysteine (the 21st amino acid -- a real residue)",
    "CSO": "S-hydroxycysteine (oxidation, often radiation damage)",
    "CSD": "S-cysteinesulfinic acid (oxidation)",
    "CME": "S,S-(2-hydroxyethyl)thiocysteine (beta-mercaptoethanol adduct)",
}


# --------------------------------------------------------------------- loading
def load_structure(pdb_path: Path):
    if pdb_path.suffix.lower() in (".cif", ".mmcif"):
        cif = pdbx_io.CIFFile.read(str(pdb_path))
        return pdbx_io.get_structure(cif, model=1)
    f = pdb_io.PDBFile.read(str(pdb_path))
    return pdb_io.get_structure(f, model=1)


def canonicalize_artefacts(structure, extra: dict, name: str):
    """MSE -> MET and friends, in place. Returns {modified: parent} actually applied."""
    table = dict(ARTEFACT_RESIDUES)
    for mod, parent in (extra or {}).items():
        table.setdefault(mod.upper(), (parent.upper(), {}))
    applied = {}
    for mod, (parent, renames) in table.items():
        mask = structure.res_name == mod
        if not mask.any():
            continue
        n = len({(str(c), int(r)) for c, r in
                 zip(structure.chain_id[mask], structure.res_id[mask])})
        for old_atom, (new_atom, new_el) in renames.items():
            sel = mask & (structure.atom_name == old_atom)
            if sel.any():
                structure.atom_name[sel] = new_atom
                structure.element[sel] = new_el
        structure.res_name[mask] = parent
        if hasattr(structure, "hetero"):
            structure.hetero[mask] = False       # so it is written as ATOM, not HETATM
        print(f"[{name}] converted {n} {mod} -> {parent}")
        applied[mod] = parent
    return applied


def find_nonstandard(structure):
    """-> {res_name: [chain+resid, ...]} for non-standard amino acids still present."""
    seen = {}
    for rn, rid, ch in zip(structure.res_name, structure.res_id, structure.chain_id):
        rn = str(rn)
        if rn not in STANDARD_AA:
            seen.setdefault(rn, set()).add(f"{ch}{int(rid)}")
    return {k: sorted(v, key=lambda t: (t[0], int(t[1:]))) for k, v in seen.items()}


def report_nonstandard(seen, name: str):
    """Warn about non-standard amino acids that survive the amino-acid filter.

    These are kept (they are real residues) but are written as HETATM with
    non-standard atom names, which RFdiffusion may fail to parse -- and a residue
    number it cannot read becomes a hole in the contig range."""
    if not seen:
        return
    print(f"[{name}] WARNING: {len(seen)} non-standard amino acid type(s) kept in the "
          f"cleaned structure:")
    for rn, where in sorted(seen.items()):
        what = KNOWN_PTM.get(rn, "unknown modified residue")
        shown = ", ".join(where[:6]) + (f", +{len(where) - 6} more" if len(where) > 6 else "")
        print(f"[{name}]   {rn} ({what}): {shown}")
    print(f"[{name}]   They are written as HETATM. RFdiffusion may not parse them, and a")
    print(f"[{name}]   residue it cannot read becomes a hole in the contig range. If this")
    print(f"[{name}]   target fails at step 1, convert them to the parent residue with")
    print(f"[{name}]   --canonicalize RES=PARENT (e.g. --canonicalize SEP=SER) -- but note")
    print(f"[{name}]   that discards the modification, which may be the epitope you want.")


def strip_water_and_ligands(structure, keep_hetero=None):
    keep_hetero = set(keep_hetero or [])
    is_protein = struc.filter_amino_acids(structure)
    if keep_hetero:
        is_whitelisted = (
            struc.filter_hetero(structure) & (
                structure.res_name[..., None] == list(keep_hetero)
            ).any(axis=-1)
        )
        mask = is_protein | is_whitelisted
    else:
        mask = is_protein
    return structure[mask], int((~mask).sum())


# ------------------------------------------------------------------ validation
def parse_hotspots(hotspot_str: str):
    return [t.strip() for t in (hotspot_str or "").split(",") if t.strip()]


def resolve_chain(structure, hotspot_tokens, target_chain: str):
    hs_chains = {t[0] for t in hotspot_tokens}
    if len(hs_chains) > 1:
        raise ValueError(
            f"All hotspots must be on one chain, got: {','.join(hotspot_tokens)}")
    target_chain = (target_chain or "").strip()
    if hs_chains:
        chain = next(iter(hs_chains))
        if target_chain and target_chain != chain:
            raise ValueError(
                f"--target-chain {target_chain!r} differs from hotspot chain {chain!r}")
        return chain
    if target_chain:
        return target_chain
    chains = sorted(set(structure.chain_id.tolist()))
    if len(chains) == 1:
        return chains[0]
    raise ValueError(
        "no --hotspots and no --target-chain, and the structure has several chains "
        f"({', '.join(chains)}); pass --target-chain")


def _ranges(nums):
    out = []
    for n in sorted(nums):
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def _fmt(ranges):
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in ranges)


def describe_gaps(structure, chain: str, lo: int, hi: int, original=None) -> str:
    """RFdiffusion needs EVERY residue number in the contig range to exist."""
    present = {int(r) for r in structure.res_id[structure.chain_id == chain]}
    missing = [i for i in range(lo, hi + 1) if i not in present]
    if not missing:
        return ""
    segs = _ranges([i for i in range(lo, hi + 1) if i in present])
    msg = (f"target chain {chain} residues {lo}-{hi}: {len(missing)} residue number(s) "
           f"are not in the PDB ({_fmt(_ranges(missing))}), but RFdiffusion needs the "
           f"whole contig range to exist. Contiguous stretches present: "
           + ", ".join(f"{a}-{b} ({b - a + 1} res)" for a, b in segs)
           + ". Set --target-pos to one contiguous stretch (it must contain all hotspots).")
    if original is not None:
        om = original.chain_id == chain
        names = {}
        for rid, rn in zip(original.res_id[om], original.res_name[om]):
            names.setdefault(int(rid), str(rn))
        stripped = {i: names[i] for i in missing if i in names}
        if stripped:
            kinds = sorted(set(stripped.values()))
            msg += (f" NOTE: {len(stripped)} of the missing numbers ({_fmt(_ranges(stripped))}) "
                    f"exist in the input PDB but were removed as non-protein "
                    f"({', '.join(kinds)}); if these are modified residues you want, "
                    f"re-run with --keep-hetero <RES_NAME>.")
    return msg


def crop_exposure_detail(structure, chain, lo, hi):
    """Residues buried in the whole chain that a crop to lo-hi would expose.

    -> [(label, before, after)] sorted worst-first, [] if none, None if unavailable."""
    mod, _ = load_reach_module()
    if mod is None:
        return None
    import tempfile
    mask = structure.chain_id == chain
    with tempfile.TemporaryDirectory() as td:
        whole = Path(td) / "whole.pdb"
        write_pdb(structure[mask], whole)
        sub = mask & (structure.res_id >= lo) & (structure.res_id <= hi)
        part = Path(td) / "part.pdb"
        write_pdb(structure[sub], part)
        try:
            cf = mod.build_context(str(whole), chain, (), 1, log=lambda *a, **k: None)
            cp = mod.build_context(str(part), chain, (), 1, log=lambda *a, **k: None)
        except ValueError:
            return None
        out = []
        for r in cp["ca"]:
            if r not in cf["ca"]:
                continue
            before = mod.sc_rel_sasa(cf["sel"], r, n=80)
            after = mod.sc_rel_sasa(cp["sel"], r, n=80)
            if before < 0.10 and after > 0.30:
                out.append((f"{cp['nm'][r]}{r}", before, after))
    out.sort(key=lambda t: -t[2])
    return out


def crop_exposure_report(structure, chain, segs, name):
    """For each candidate contiguous stretch, how much buried core would cropping expose?

    Cutting a contig through a packed helix deletes the residues that cover the
    core, so RFdiffusion is handed a hydrophobic face that does not exist in the
    intact protein. Diffusion then binds it, AfCycDesign confidently predicts it
    (it sees the same cropped target), and every later filter passes. Nothing
    downstream can detect this, so it has to be said here."""
    mod, err = load_reach_module()
    if mod is None:
        return f"  (cannot assess what each stretch would expose: {err})"
    import tempfile
    mask = structure.chain_id == chain
    out = ["", "  What each stretch would cost, if you crop to it:"]
    with tempfile.TemporaryDirectory() as td:
        whole = Path(td) / "whole.pdb"
        write_pdb(structure[mask], whole)
        try:
            ctx_full = mod.build_context(str(whole), chain, (), 1, log=lambda *a, **k: None)
        except ValueError as e:
            return f"  (cannot assess what each stretch would expose: {e})"
        for lo, hi in segs:
            sub = mask & (structure.res_id >= lo) & (structure.res_id <= hi)
            f = Path(td) / f"s_{lo}_{hi}.pdb"
            write_pdb(structure[sub], f)
            try:
                ctx = mod.build_context(str(f), chain, (), 1, log=lambda *a, **k: None)
            except ValueError:
                continue
            newly = []
            for r in ctx["ca"]:
                if r not in ctx_full["ca"]:
                    continue
                before = mod.sc_rel_sasa(ctx_full["sel"], r, n=80)
                after = mod.sc_rel_sasa(ctx["sel"], r, n=80)
                if before < 0.10 and after > 0.30:
                    newly.append((r, before, after))
            n = hi - lo + 1
            if not newly:
                out.append(f"    {chain}{lo}-{hi} ({n} res): nothing buried becomes exposed. "
                           f"Safe to crop here.")
            else:
                newly.sort(key=lambda t: -t[2])
                shown = ", ".join(f"{ctx['nm'][r]}{r} {b:.2f}->{a:.2f}" for r, b, a in newly[:6])
                out.append(f"    {chain}{lo}-{hi} ({n} res): WOULD EXPOSE {len(newly)} buried "
                           f"residue(s) -- {shown}"
                           + (f", +{len(newly) - 6} more" if len(newly) > 6 else ""))
    out.append("    A stretch that exposes buried residues cuts through packed structure.")
    out.append("    Diffusion will bind that new face, and nothing downstream will flag it.")
    out.append("    Prefer a stretch that exposes nothing, or model the missing loop instead")
    out.append("    of cropping at all.")
    return "\n".join(out)


def check_target_pos(structure, tokens, chain: str, target_pos: str):
    m = re.fullmatch(r"([A-Za-z]?)(\d+)\s*-\s*(\d+)", target_pos.strip())
    if not m:
        raise ValueError(f"--target-pos {target_pos!r} must be one range like '1-66' or 'A1-66'")
    tp_chain, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
    if tp_chain and tp_chain != chain:
        raise ValueError(f"--target-pos chain {tp_chain} differs from hotspot chain {chain}")
    if lo > hi:
        raise ValueError(f"--target-pos {lo}-{hi} is reversed")
    mask = structure.chain_id == chain
    if not mask.any():
        raise ValueError(f"chain {chain} not found in cleaned structure")
    full_lo, full_hi = int(structure.res_id[mask].min()), int(structure.res_id[mask].max())
    if lo < full_lo or hi > full_hi:
        raise ValueError(f"--target-pos {lo}-{hi} is outside chain {chain} "
                         f"residues {full_lo}-{full_hi}")
    try:
        positions = [int(t[1:]) for t in tokens]
    except ValueError:
        raise ValueError(f"cannot parse hotspot residue numbers in {tokens}")
    outside = [t for t, n in zip(tokens, positions) if not lo <= n <= hi]
    if outside:
        raise ValueError(f"hotspots outside --target-pos {lo}-{hi}: {', '.join(outside)}")
    return chain, lo, hi, full_lo, full_hi


def write_pdb(structure, out_path: Path):
    out_file = pdb_io.PDBFile()
    pdb_io.set_structure(out_file, structure)
    out_file.write(str(out_path))


# ---------------------------------------------------------------- reachability
def span_limit_from_length(length_str):
    """Span a macrocycle of the SHORTEST length in the range can bridge, in A.

    Measured on RFpeptides backbones: a ring's own max CA-CA span is about n A
    for n residues, and the target residues it contacts sit 2-4 A wider than
    that, because contacts radiate outward from the ring. So shortest + 3 A.

    Keyed on the shortest length, not the longest, so a set is only called
    compact when EVERY macrocycle in the range can bridge it. With 7-15, a
    third of the backbones are 7-9mers that cannot reach across 12 A whatever
    the hotspots say.

    -> float, or None if length_str is empty or unparsable.
    """
    s = (length_str or "").strip()
    if not s:
        return None
    m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", s) or re.fullmatch(r"(\d+)", s)
    if not m:
        return None
    lo = int(m.group(1))
    if lo <= 0:
        return None
    return float(lo) + 3.0


def load_reach_module():
    """Import 00b_check_hotspot_reachability.py (digit-led name, so by path)."""
    import importlib.util
    p = Path(__file__).resolve().with_name("00b_check_hotspot_reachability.py")
    if not p.is_file():
        return None, f"{p.name} not found next to this script"
    try:
        spec = importlib.util.spec_from_file_location("hotspot_reach", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as e:                                    # noqa: BLE001
        return None, f"could not import {p.name}: {e}"


def run_reachability(args, name, chain, hotspot_tokens, auto_keep):
    """Run the 00b check on the ORIGINAL pdb (so --ligand still has its ligand)."""
    mod, err = load_reach_module()
    if mod is None:
        print(f"[{name}] reachability check skipped: {err}")
        return None
    keep = sorted(set(auto_keep) | {k.upper() for k in args.keep_hetero})
    print(f"\n[{name}] --- hotspot reachability "
          f"(00b_check_hotspot_reachability.py, on the original PDB) ---")
    try:
        ctx = mod.build_context(str(args.pdb_path), chain, keep, args.samples)
    except ValueError as e:
        print(f"[{name}] reachability check skipped: {e}")
        return None
    print(f"[{name}] baseline: mean room over chain {chain} = {ctx['baseline']:.2f}")
    site = None
    try:
        site_atoms, label = mod.resolve_site(ctx, args.ligand, args.site_chain,
                                             args.ligand_cutoff)
        if site_atoms:
            site = mod.site_contacts(ctx, site_atoms, args.ligand_cutoff)
    except ValueError as e:
        print(f"[{name}] site not resolved: {e}")
        label = None
    if not hotspot_tokens and not site:
        print(f"[{name}] no hotspots and no --ligand/--site-chain, so there is no site to")
        print(f"[{name}] check. Diffusion will be unguided and will bind wherever there is")
        print(f"[{name}] room. To check a site, pass --ligand <HET> or --site-chain <ID>.")
        return None
    rep = None
    if hotspot_tokens:
        rep = mod.score_hotspots(ctx, [t[1:] for t in hotspot_tokens], site,
                                 args.min_room, args.span_limit)
        mod.print_hotspot_report(rep, ctx["nm"])
    if site:
        scored = mod.print_site_report(ctx, site, label, args.ligand_cutoff,
                                       args.min_room, args.span_limit)
        reach = sum(1 for s in scored if s[1] >= args.min_room)
        # Record the site measurement even with no hotspots: diffusing without
        # hotspot guidance is a normal way to run this pipeline, and then the
        # reachability of the site itself is the only signal there is.
        if rep is None:
            rep = {"chain": ctx["chain"], "baseline": ctx["baseline"], "rows": [],
                   "missing": [], "min_room": args.min_room,
                   "verdict": "NO_HOTSPOTS",
                   "detail": "no hotspots given; site reachability only"}
        rep["site_reachable"] = reach
        rep["site_total"] = len(scored)
        rep["site_label"] = label
        if not hotspot_tokens:
            frac = reach / len(scored) if scored else 0.0
            print(f"\n[{name}] no hotspots given, so diffusion is unguided. The site is "
                  f"{reach}/{len(scored)} reachable ({frac:.0%}).")
            print(f"[{name}] For reference, measured with this script: the Mcl1 BH3 groove "
                  f"is 15/29 (52%),\n[{name}] the APH(3')-IIa kanamycin pocket 3/13 (23%). "
                  f"Unguided diffusion binds where\n[{name}] there is room, so a low "
                  f"fraction here means it will bind somewhere else.")
    return rep


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design-name", required=True,
                    help="names the cleaned PDB, the config, and every downstream dir")
    ap.add_argument("--pdb-path", required=True, type=Path,
                    help="the ORIGINAL PDB (ligands still present)")
    ap.add_argument("--target-chain", default="",
                    help="chain to design against; optional if --hotspots carries it")
    ap.add_argument("--hotspots", default="",
                    help="comma-separated, chain-prefixed: A157,A190. Empty = no "
                         "hotspot guidance.")
    ap.add_argument("--length", default="",
                    help="macrocycle length range for step 1, e.g. 7-15")
    ap.add_argument("--target-pos", default="",
                    help="one contiguous range in the input PDB's numbering, e.g. 1-66")
    ap.add_argument("--out-dir", default="00_pdb_processed", type=Path)
    ap.add_argument("--keep-hetero", action="append", default=[], metavar="RES_NAME",
                    help="HET residue to keep instead of stripping (e.g. a cofactor). "
                         "Repeatable.")
    ap.add_argument("--canonicalize", action="append", default=[], metavar="RES=PARENT",
                    help="Convert a modified residue to its parent, e.g. SEP=SER. "
                         "Repeatable. MSE->MET is always applied.")
    ap.add_argument("--keep-all-chains", action="store_true",
                    help="keep every protein chain instead of only the target chain")
    # --- reachability options, passed through to 00b ---
    ap.add_argument("--ligand", default=None,
                    help="HET residue name whose contacts define the site (e.g. KAN)")
    ap.add_argument("--site-chain", default=None,
                    help="chain of a bound peptide/protein partner defining the site")
    ap.add_argument("--ligand-cutoff", type=float, default=4.5)
    ap.add_argument("--min-room", type=float, default=0.20)
    ap.add_argument("--span-limit", type=float, default=None,
                    help="max CA-CA spread a macrocycle is assumed to reach. Default: "
                         "derived from --length (shortest ring + 3 A), else 12.0")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--skip-reachability", action="store_true",
                    help="do not run the 00b check")
    ap.add_argument("--strict-reachability", action="store_true",
                    help="exit non-zero if the hotspot set is rejected as unreachable")
    args = ap.parse_args()

    name = args.design_name.strip()
    if not name:
        sys.exit("--design-name must not be empty")
    if args.ligand and args.site_chain:
        sys.exit("use --ligand or --site-chain, not both")
    if not args.pdb_path.exists():
        sys.exit(f"[{name}] --pdb-path does not exist: {args.pdb_path}")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_map = {}
    for spec in args.canonicalize:
        if "=" not in spec:
            sys.exit(f"--canonicalize expects RES=PARENT, got {spec!r}")
        k, v = spec.split("=", 1)
        extra_map[k.strip()] = v.strip()

    if args.span_limit is None:
        _d = span_limit_from_length(args.length)
        args.span_limit = _d if _d else 12.0
        if _d:
            print(f"[{name}] span limit {args.span_limit:g} A, derived from --length "
                  f"{args.length.strip()} (shortest ring "
                  f"{args.length.strip().split('-')[0]} + 3 A): a set wider than this "
                  f"cannot be bridged by every macrocycle in the range")

    structure = load_structure(args.pdb_path)
    n_atoms_before = structure.array_length()
    applied = canonicalize_artefacts(structure, extra_map, name)
    cleaned, n_removed = strip_water_and_ligands(structure, args.keep_hetero)
    print(f"[{name}] {args.pdb_path.name}: removed {n_removed}/{n_atoms_before} "
          f"non-protein atoms")

    hotspot_tokens = parse_hotspots(args.hotspots)
    try:
        chain = resolve_chain(cleaned, hotspot_tokens, args.target_chain)
    except ValueError as e:
        sys.exit(f"[{name}] {e}")
    if not (cleaned.chain_id == chain).any():
        sys.exit(f"[{name}] chain {chain} not found in cleaned structure")

    if not args.keep_all_chains:
        other = sorted(set(cleaned.chain_id.tolist()) - {chain})
        cleaned = cleaned[cleaned.chain_id == chain]
        if other:
            print(f"[{name}] kept target chain {chain} only; dropped chain(s): "
                  f"{', '.join(other)}")

    target_pos = args.target_pos.strip()
    if target_pos:
        try:
            chain, lo, hi, full_lo, full_hi = check_target_pos(
                cleaned, hotspot_tokens, chain, target_pos)
        except ValueError as e:
            sys.exit(f"[{name}] {e}")
        print(f"[{name}] target_pos {target_pos}: chain {chain} residues {lo}-{hi} "
              f"({hi - lo + 1} of {full_hi - full_lo + 1}); "
              + ("hotspots inside range" if hotspot_tokens else "no hotspots"))
        if (lo, hi) != (full_lo, full_hi) and not args.skip_reachability:
            crop_newly = crop_exposure_detail(cleaned, chain, lo, hi)
            if crop_newly is None:
                pass
            elif crop_newly:
                print(f"[{name}] WARNING: this crop removes {chain}{full_lo}-{lo - 1}"
                      + (f" and {chain}{hi + 1}-{full_hi}" if hi < full_hi else "")
                      + f", which EXPOSES {len(crop_newly)} buried residue(s):")
                for r, b, a in crop_newly[:8]:
                    print(f"[{name}]   {r} {b:.2f} -> {a:.2f}")
                if len(crop_newly) > 8:
                    print(f"[{name}]   (+{len(crop_newly) - 8} more)")
                print(f"[{name}]   That face does not exist in the intact protein. Diffusion")
                print(f"[{name}]   will bind it, AfCycDesign will confirm it (same cropped")
                print(f"[{name}]   target), and no later filter can tell. Fine for a pipeline")
                print(f"[{name}]   control; not fine for binders you intend to use.")
            else:
                print(f"[{name}] crop check: nothing buried becomes exposed. Safe crop.")
    else:
        mask = cleaned.chain_id == chain
        lo = full_lo = int(cleaned.res_id[mask].min())
        hi = full_hi = int(cleaned.res_id[mask].max())
        print(f"[{name}] no --target-pos: whole target chain {chain} ({lo}-{hi})")

    gap_msg = describe_gaps(cleaned, chain, lo, hi, original=structure)
    if gap_msg:
        present = {int(r) for r in cleaned.res_id[cleaned.chain_id == chain]}
        segs = _ranges([i for i in range(lo, hi + 1) if i in present])
        extra = crop_exposure_report(cleaned, chain, segs, name) if not args.skip_reachability else ""
        sys.exit(f"[{name}] {gap_msg}\n{extra}")

    nonstd = find_nonstandard(cleaned)
    report_nonstandard(nonstd, name)

    out_pdb = out_dir / f"{name}.pdb"
    write_pdb(cleaned, out_pdb)
    print(f"[{name}] wrote {out_pdb}")

    crop_exposes = None
    if target_pos and (lo, hi) != (full_lo, full_hi) and not args.skip_reachability:
        _d = crop_exposure_detail(cleaned, chain, lo, hi)
        crop_exposes = [r for r, _b, _a in (_d or [])] if _d is not None else None
    reach = None
    if not args.skip_reachability:
        reach = run_reachability(args, name, chain, hotspot_tokens, set(applied))

    config = {
        "schema": 1,
        "design_name": name,
        "pdb_path": str(out_pdb),
        "source_pdb": str(args.pdb_path.resolve()),
        "target_chain": chain,
        "hotspots": ",".join(hotspot_tokens),
        "length": args.length.strip(),
        "target_pos": target_pos,
        "contig": f"{chain}{lo}-{hi}",
        "contig_lo": lo,
        "contig_hi": hi,
        "chain_lo": full_lo,
        "chain_hi": full_hi,
        "canonicalized": applied,
        "kept_hetero": sorted({k.upper() for k in args.keep_hetero}),
        "span_limit": args.span_limit,
        "nonstandard_kept": nonstd,
        "reachability": reach,
        "crop_exposes": crop_exposes,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_cfg = out_dir / f"{name}.config.json"
    out_cfg.write_text(json.dumps(config, indent=2) + "\n")
    print(f"[{name}] wrote {out_cfg}")
    print(f"\n[{name}] next: python 01_build_rfpeptides_runs.py {out_cfg} "
          f"--out-dir 01_rfpeptides_runs ...")

    if reach and reach.get("verdict") == "REJECT":
        msg = (f"[{name}] hotspot set was judged unreachable "
               f"({reach['detail']}).")
        if args.strict_reachability:
            sys.exit(msg + " Refusing to continue (--strict-reachability).")
        print(f"\n{msg}\n[{name}] Continuing anyway; re-run with --strict-reachability "
              f"to make this fatal.")


if __name__ == "__main__":
    main()
