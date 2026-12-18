#!/usr/bin/env python3
"""
00b_check_hotspot_reachability.py

Score a candidate hotspot set for whether a macrocyclic peptide can physically
reach it -- before step 1 generates a single backbone.

The failure this catches: a hotspot can be the best residue in a ligand pocket
by buried surface and still be unreachable by a peptide, because a small
molecule threads into clefts that a peptide backbone cannot enter. RFdiffusion
treats hotspots as a soft bias, so it quietly ignores the unreachable ones,
anchors on whichever hotspot is easiest, and builds against whatever
neighbouring surface has room. Nothing downstream detects this: MPNN designs
sequence for the wrong interface, AfCycDesign confidently predicts it, and the
first symptom is a near-zero pass rate at step 4.

The metric, `room`: for each residue, the fraction of a 5-8 A shell around its
CA that could host another CA (>= 3.4 A clear of every target heavy atom). It
asks "could a peptide backbone sit next to this residue", not "is this residue
important". The two often disagree.

`room` is a geometric screen, not a prediction of affinity, and this script
does NOT choose hotspots for you. Which residues matter is a question about
the target's biology -- a bound ligand, a catalytic site, a known epitope,
mutagenesis, conservation -- and nothing here knows any of that. You supply
the site; this tells you only whether a peptide backbone can physically reach
it. High room means reachable, not useful. Low room across most of a set is a
reliable warning that diffusion will ignore it.

Calibrate against the baseline the run prints: the mean room over the whole
chain. A set well below its own protein's baseline will not be honoured.

Reference points measured with this script:
    Mcl1 BH3 groove (2PQK, a campaign that worked)  15/29 site residues reachable
    APH(3')-IIa kanamycin site (1ND4, one that did not)  3/13 reachable

This module is also imported by 00_preprocess_pdb.py, which runs the same
check as part of preprocessing. Keep the public helpers below importable.

Usage:
    # score a candidate set
    python 00b_check_hotspot_reachability.py target.pdb --hotspots A157,A190,A226,A230

    # define the site from a bound ligand
    python 00b_check_hotspot_reachability.py 1ND4.pdb --ligand KAN \
        --hotspots A157,A190,A226,A230

    # site defined by a bound PEPTIDE partner instead of a small molecule
    python 00b_check_hotspot_reachability.py 2PQK.pdb --site-chain B \
        --hotspots A224,A227,A252,A263,A266

Which PDB to use:
    --hotspots only          processed or raw, identical numbers
    --ligand / --site-chain  RAW only; step 00 strips ligands and other chains
"""
import argparse
import math
import re
import sys
from collections import defaultdict

CELL = 4.0
BB = {"N", "CA", "C", "O", "OXT"}
# Tien et al. 2013, theoretical max side-chain ASA
MAXSC = {"ALA": 67, "ARG": 196, "ASN": 113, "ASP": 106, "CYS": 104, "GLN": 144,
         "GLU": 138, "GLY": 1, "HIS": 151, "ILE": 140, "LEU": 137, "LYS": 167,
         "MET": 160, "PHE": 175, "PRO": 105, "SER": 80, "THR": 102, "TRP": 217,
         "TYR": 187, "VAL": 117}
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}

# Crystallisation additives, cryoprotectants and buffer components. Finding one
# in a structure says nothing about biology -- it is where the drop happened to
# leave something. Targeting its "site" is meaningless.
JUNK = {"SO4", "PO4", "GOL", "EDO", "PEG", "PG4", "PGE", "P6G", "1PE", "2PE", "15P",
        "MPD", "TRS", "IMD", "ACT", "ACY", "FMT", "CIT", "FLC", "DMS", "MES", "EPE",
        "BME", "DTT", "IOD", "NO3", "CO3", "AZI", "SCN", "TLA", "MLI", "OXL", "BCT",
        "ACE", "NH4", "BOG", "LDA", "C8E", "OCT", "SIN", "MRD", "MLA"}
# Monatomic ions. Some are catalytic and real, but a metal site is a coordination
# shell, not a surface a peptide can sit on.
IONS = {"NA", "K", "MG", "CA", "ZN", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO",
        "CD", "HG", "CS", "RB", "SR", "BA", "LI", "AL", "PB", "PT", "AU", "AG",
        "CL", "BR", "F", "I"}

DEFAULT_MIN_ROOM = 0.20
DEFAULT_SPAN_LIMIT = 12.0
DEFAULT_SAMPLES = 2000


# --------------------------------------------------------------------- parsing
def parse(path):
    """-> (protein ATOM records, {het_resname: [atoms]})"""
    prot, het = [], defaultdict(list)
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("ENDMDL"):
                break
            rec, rn = ln[:6], ln[17:20].strip()
            if rec == "ATOM  " and ln[16] in (" ", "A", "1"):
                prot.append(dict(name=ln[12:16].strip(), res=rn, ch=ln[21],
                                 ri=int(ln[22:26]),
                                 el=(ln[76:78].strip() or ln[12:16].strip()[:1]),
                                 x=float(ln[30:38]), y=float(ln[38:46]), z=float(ln[46:54])))
            elif rec == "HETATM" and rn not in ("HOH", "DOD"):
                het[rn].append(dict(name=ln[12:16].strip(), res=rn, ch=ln[21],
                                    ri=int(ln[22:26]),
                                    el=(ln[76:78].strip() or ln[12:16].strip()[:1]),
                                    x=float(ln[30:38]), y=float(ln[38:46]),
                                    z=float(ln[46:54])))
    return prot, het


def sphere(n):
    inc = math.pi * (3 - math.sqrt(5))
    for i in range(n):
        y = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1 - y * y))
        yield math.cos(i * inc) * r, y, math.sin(i * inc) * r


class Grid:
    """Spatial hash over heavy atoms, for the clearance test."""

    def __init__(self, atoms):
        self.g = defaultdict(list)
        for a in atoms:
            self.g[(int(a["x"] // CELL), int(a["y"] // CELL), int(a["z"] // CELL))].append(a)

    def clear(self, x, y, z, minrad):
        cx, cy, cz = int(x // CELL), int(y // CELL), int(z // CELL)
        m2 = minrad * minrad
        for i in (cx - 1, cx, cx + 1):
            for j in (cy - 1, cy, cy + 1):
                for k in (cz - 1, cz, cz + 1):
                    for b in self.g.get((i, j, k), ()):
                        if (x - b["x"]) ** 2 + (y - b["y"]) ** 2 + (z - b["z"]) ** 2 < m2:
                            return False
        return True


def room(grid, ca, lo=5.0, hi=8.0, minrad=3.4, n=DEFAULT_SAMPLES):
    """Fraction of the lo-hi A shell around this CA that could host another CA."""
    ok = tot = 0
    for dx, dy, dz in sphere(n):
        for rad in (lo, (lo + hi) / 2, hi):
            tot += 1
            if grid.clear(ca["x"] + rad * dx, ca["y"] + rad * dy, ca["z"] + rad * dz, minrad):
                ok += 1
    return ok / tot


def sc_rel_sasa(atoms, ri, probe=1.4, n=200):
    sel = [a for a in atoms if a["ri"] == ri]
    if not sel:
        return float("nan")
    tot = 0.0
    for a in sel:
        if a["name"] in BB:
            continue
        ra = VDW.get(a["el"].upper(), 1.7) + probe
        nb = [b for b in atoms if b is not a
              and (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2
              < (ra + 1.8 + probe) ** 2]
        acc = 0
        for dx, dy, dz in sphere(n):
            X, Y, Z = a["x"] + ra * dx, a["y"] + ra * dy, a["z"] + ra * dz
            if all((X - b["x"]) ** 2 + (Y - b["y"]) ** 2 + (Z - b["z"]) ** 2
                   >= (VDW.get(b["el"].upper(), 1.7) + probe) ** 2 for b in nb):
                acc += 1
        tot += 4 * math.pi * ra * ra * acc / n
    return tot / MAXSC.get(sel[0]["res"], 150)


# ------------------------------------------------------------------ public API
def build_context(pdb, chain=None, keep_hetero=(), samples=DEFAULT_SAMPLES, log=print):
    """Target chain, its CA index, occlusion grid and baseline room.

    keep_hetero promotes named HET residues (MSE, SEP, ...) to protein so they are
    scored and occlude -- pass the same names you pass to 00_preprocess_pdb.py.
    """
    prot, het = parse(pdb)
    if not prot:
        raise ValueError(f"no ATOM records in {pdb}")
    for rn in {k.upper() for k in keep_hetero}:
        if rn not in het:
            log(f"  [WARN] --keep-hetero {rn}: not in this file "
                f"(HET present: {', '.join(sorted(het)) or 'none'})")
            continue
        promoted = het.pop(rn)
        if not any(x["name"] == "CA" for x in promoted):
            log(f"  [WARN] --keep-hetero {rn}: no CA atoms, so it cannot be scored "
                f"as a residue; it will still occlude.")
        prot.extend(promoted)
        log(f"  [*] --keep-hetero {rn}: {len({x['ri'] for x in promoted})} residue(s) "
            f"treated as protein")
    if not chain:
        cnt = defaultdict(set)
        for p in prot:
            cnt[p["ch"]].add(p["ri"])
        chain = max(cnt, key=lambda c: len(cnt[c]))
    sel = [p for p in prot if p["ch"] == chain]
    if not sel:
        raise ValueError(f"chain {chain} not found in {pdb}")
    ca = {p["ri"]: p for p in sel if p["name"] == "CA"}
    grid = Grid(sel)
    base_ids = sorted(ca)[::3]
    baseline = sum(room(grid, ca[r], n=400) for r in base_ids) / len(base_ids)
    return dict(pdb=pdb, chain=chain, prot=prot, het=het, sel=sel, ca=ca,
                nm={p["ri"]: p["res"] for p in sel}, grid=grid,
                baseline=baseline, samples=samples)


def resolve_site(ctx, ligand=None, site_chain=None, cutoff=4.5, log=print):
    """Atoms of the ligand or partner chain that define the site. -> (atoms, label)."""
    if ligand and site_chain:
        raise ValueError("use ligand or site_chain, not both")
    if site_chain:
        if site_chain == ctx["chain"]:
            raise ValueError(f"site_chain {site_chain} is the target chain")
        atoms = [p for p in ctx["prot"] if p["ch"] == site_chain]
        if not atoms:
            chains = sorted({p["ch"] for p in ctx["prot"]})
            raise ValueError(f"chain {site_chain} has no ATOM records (chains: {', '.join(chains)})")
        log(f"[*] site partner: chain {site_chain}, "
            f"{len({p['ri'] for p in atoms})} residues, {len(atoms)} atoms")
        return atoms, f"chain {site_chain}"
    if not ligand:
        return None, None
    LN = ligand.upper()
    atoms = ctx["het"].get(LN)
    if not atoms:
        extra = ""
        if not ctx["het"]:
            extra = ("\n  This file has no HET records at all. If it came from "
                     "00_preprocess_pdb.py,\n  that is expected: step 00 strips every "
                     "ligand. Use the ORIGINAL PDB for\n  --ligand / --site-chain, and the "
                     "processed one only for --hotspots scoring\n  (room is identical "
                     "either way).")
        raise ValueError(f"ligand {ligand} not found "
                         f"(present: {', '.join(sorted(ctx['het'])) or 'none'}){extra}")
    atoms = [q for q in atoms if q["ch"] == ctx["chain"]] or atoms
    log(f"[*] ligand {LN}: {len(atoms)} atoms")
    if LN in JUNK:
        log(f"  [WARN] {LN} is a common crystallisation additive, cryoprotectant or\n"
            f"         buffer component. Its position reflects the crystallisation drop,\n"
            f"         not biology, and the 'site' below is very likely meaningless.\n"
            f"         Only continue if you have a specific reason to think it marks a\n"
            f"         real pocket on THIS protein.")
    elif LN in IONS:
        log(f"  [WARN] {LN} is a monatomic ion. Even when it is catalytic, a metal site\n"
            f"         is a tight coordination shell, not a surface a peptide can sit on,\n"
            f"         so expect few residues and near-zero reachability. Consider the\n"
            f"         substrate or a pocket around it instead.")
    n_at = len({(round(q["x"], 3), round(q["y"], 3), round(q["z"], 3)) for q in atoms})
    if n_at <= 3 and LN not in IONS:
        log(f"  [WARN] {LN} has only {n_at} atom(s); the site it defines is too small\n"
            f"         to be informative.")
    return atoms, LN


def site_contacts(ctx, site_atoms, cutoff=4.5):
    """-> {res_id: n_atom_contacts} for target residues near the site."""
    out = {}
    if not site_atoms:
        return out
    for p in ctx["sel"]:
        d = min(math.dist((p["x"], p["y"], p["z"]), (q["x"], q["y"], q["z"]))
                for q in site_atoms)
        if d < cutoff:
            out[p["ri"]] = out.get(p["ri"], 0) + 1
    return out


def score_hotspots(ctx, hotspots, site=None, min_room=DEFAULT_MIN_ROOM,
                   span_limit=DEFAULT_SPAN_LIMIT):
    """-> report dict for a hotspot set. hotspots: residue numbers (ints or strs)."""
    ca, nm = ctx["ca"], ctx["nm"]
    want = [int(h) for h in hotspots]
    missing = [h for h in want if h not in ca]
    hs = [h for h in want if h in ca]
    rows = []
    for r in hs:
        rows.append(dict(resid=r, resname=nm[r],
                         room=room(ctx["grid"], ca[r], n=ctx["samples"]),
                         sc_exposed=sc_rel_sasa(ctx["sel"], r),
                         site_contacts=(site or {}).get(r)))
    span = max((math.dist((ca[i]["x"], ca[i]["y"], ca[i]["z"]),
                          (ca[j]["x"], ca[j]["y"], ca[j]["z"]))
                for i in hs for j in hs), default=0.0)
    mean = sum(x["room"] for x in rows) / len(rows) if rows else 0.0
    bad = [x["resid"] for x in rows if x["room"] < min_room]
    frac_ok = 1 - len(bad) / len(rows) if rows else 0.0
    if not rows:
        verdict, detail = "NO_HOTSPOTS", "no hotspot residues found in this chain"
    elif frac_ok <= 0.5:
        verdict = "REJECT"
        detail = "half or more of the set cannot be reached by a peptide backbone"
    elif bad:
        # Fewer than half are unreachable, so the set as a whole is still usable --
        # but saying "reachable" here would contradict the unreachable line above.
        names = ", ".join(f"{nm[b_]}{b_}" for b_ in bad)
        verdict = "PARTIAL"
        detail = (f"{len(rows) - len(bad)} of {len(rows)} hotspots are reachable; "
                  f"{names} will most likely be ignored by diffusion")
    elif mean < ctx["baseline"]:
        verdict = "RISKY"
        detail = "reachable individually, but at or below this protein's own baseline"
    else:
        verdict, detail = "OK", "the set is reachable"
    return dict(chain=ctx["chain"], baseline=ctx["baseline"], rows=rows, missing=missing,
                span=span, span_limit=span_limit, min_room=min_room, mean_room=mean,
                unreachable=bad, verdict=verdict, detail=detail)


def print_hotspot_report(rep, nm, log=print):
    if rep["missing"]:
        log(f"  [WARN] not in chain {rep['chain']}: "
            f"{','.join(str(m) for m in rep['missing'])}")
    log(f"\nhotspot set: {','.join(str(x['resid']) for x in rep['rows'])}")
    log(f"{'res':>9} {'room':>6} {'sc.exposed':>11} {'site.contacts':>14}")
    for x in rep["rows"]:
        sc = str(x["site_contacts"]) if x["site_contacts"] is not None else "-"
        log(f"{x['resname']}{x['resid']:<5} {x['room']:6.2f} {x['sc_exposed']:11.2f} {sc:>14}")
    log(f"\n  mean room   {rep['mean_room']:.2f}   (chain baseline {rep['baseline']:.2f})")
    log(f"  max spread  {rep['span']:.1f} A  (limit {rep['span_limit']:.0f} A)")
    if rep["unreachable"]:
        log(f"  unreachable (room < {rep['min_room']}): "
            + ", ".join(f"{nm[b]}{b}" for b in rep["unreachable"]))
    log(f"\n  verdict: {rep['verdict']} - {rep['detail']}.")
    if rep["span"] > rep["span_limit"]:
        log(f"  note: max spread {rep['span']:.0f} A exceeds {rep['span_limit']:.0f} A, so one"
            " macrocycle is unlikely to touch\n        every hotspot. This alone is NOT a"
            " reason to reject: a wide but reachable set\n        still works, diffusion just"
            " satisfies a subset of it.")


def print_site_report(ctx, site, label, cutoff, min_room, span_limit, log=print):
    ca, nm = ctx["ca"], ctx["nm"]
    log(f"\nsite residues (within {cutoff:g} A of {label})")
    log(f"{'res':>9} {'room':>6} {'contacts':>9}")
    scored = []
    for r in sorted(site, key=lambda x: -site[x]):
        rm = room(ctx["grid"], ca[r], n=ctx["samples"])
        scored.append((r, rm, site[r]))
        log(f"{nm[r]}{r:<5} {rm:6.2f} {site[r]:9d}"
            + ("   <- unreachable" if rm < min_room else ""))
    reach = [s for s in scored if s[1] >= min_room]
    log(f"\n  {len(reach)}/{len(scored)} site residues are reachable (room >= {min_room})")
    if not reach:
        log("  No part of this site is reachable by a peptide backbone. It is a "
            "small-molecule\n  pocket; a macrocycle cannot occupy it. Targeting it will "
            "not work however the\n  hotspots are chosen.")
        return scored
    ids = [r[0] for r in reach]
    rm = {r[0]: r[1] for r in reach}
    ct = {r[0]: r[2] for r in reach}

    def d(i, j):
        return math.dist((ca[i]["x"], ca[i]["y"], ca[i]["z"]),
                         (ca[j]["x"], ca[j]["y"], ca[j]["z"]))

    clusters = []
    for seed in sorted(ids, key=lambda r: -ct[r]):
        grp = [seed]
        for cand in sorted(ids, key=lambda r: -ct[r]):
            if cand in grp:
                continue
            if all(d(cand, g) <= span_limit for g in grp):
                grp.append(cand)
        grp = sorted(grp)
        if grp not in clusters and not any(set(grp) <= set(g) for g in clusters):
            clusters = [g for g in clusters if not set(g) <= set(grp)]
            clusters.append(grp)
    clusters.sort(key=lambda g: -sum(ct[r] for r in g))
    clusters = clusters[:6]
    log(f"\n  reachable residues that ALL fit within {span_limit:g} A of each other"
        f" (top {len(clusters)} group(s) by site contacts):")
    ch = ctx["chain"]
    for g in clusters:
        span = max((d(i, j) for i in g for j in g), default=0.0)
        tokens = ",".join(f"{ch}{r}" for r in g)
        log(f"    {tokens}   span {span:4.1f} A   site contacts {sum(ct[r] for r in g)}")
        log("      " + ", ".join(f"{nm[r]}{r} room={rm[r]:.2f}" for r in g))
    log("\n  These are the geometrically possible groups, not a recommendation.")
    log("  Which one to use depends on what the site does -- catalytic residues,")
    log("  a known epitope, mutagenesis, conservation. This script knows none of")
    log("  that. It only tells you which choices are physically available.")
    return scored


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


def parse_hotspot_tokens(spec):
    """'A157,A190' or '157,190' -> ['157','190']"""
    out = []
    for t in str(spec or "").split(","):
        t = t.strip()
        if not t:
            continue
        n = t[1:] if t[:1].isalpha() else t
        if not n.lstrip("-").isdigit():
            raise ValueError(f"cannot parse hotspot token {t!r}")
        out.append(n)
    return out


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdb")
    ap.add_argument("--hotspots", default=None, help="A157,A190,... (chain prefix optional)")
    ap.add_argument("--chain", default=None,
                    help="target chain (default: hotspot chain, else the largest)")
    ap.add_argument("--ligand", default=None,
                    help="HET residue name (e.g. KAN) whose contacts define the site")
    ap.add_argument("--site-chain", default=None,
                    help="chain ID of a bound PEPTIDE/PROTEIN partner defining the site")
    ap.add_argument("--keep-hetero", action="append", default=[], metavar="RES_NAME",
                    help="Treat this HET residue as part of the protein (e.g. MSE, SEP). "
                         "Repeatable. Pass the same names you pass to 00_preprocess_pdb.py.")
    ap.add_argument("--ligand-cutoff", type=float, default=4.5)
    ap.add_argument("--length", default="",
                    help="macrocycle length range (e.g. 7-15). Used only to derive "
                         "--span-limit when that is not given explicitly.")
    ap.add_argument("--span-limit", type=float, default=None,
                    help=f"max CA-CA spread a macrocycle is assumed to reach. Default: "
                         f"derived from --length (shortest + 3 A), else {DEFAULT_SPAN_LIMIT:g}")
    ap.add_argument("--min-room", type=float, default=DEFAULT_MIN_ROOM,
                    help="room below this counts as unreachable")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    a = ap.parse_args()
    if a.span_limit is None:
        derived = span_limit_from_length(a.length)
        a.span_limit = derived if derived else DEFAULT_SPAN_LIMIT
        if derived:
            print(f"[*] span limit {a.span_limit:g} A, derived from --length {a.length} "
                  f"(shortest ring {a.length.split('-')[0].strip()} + 3 A)")

    chain = a.chain
    if not chain and a.hotspots:
        pre = {t.strip()[0] for t in a.hotspots.split(",")
               if t.strip()[:1].isalpha()}
        chain = next(iter(pre)) if len(pre) == 1 else None
    try:
        ctx = build_context(a.pdb, chain, a.keep_hetero, a.samples)
    except ValueError as e:
        sys.exit(str(e))
    print(f"[*] {a.pdb}: chain {ctx['chain']}, {len(ctx['ca'])} residues "
          f"({min(ctx['ca'])}-{max(ctx['ca'])})")
    print(f"[*] baseline: mean room over chain {ctx['chain']} = {ctx['baseline']:.2f}")

    try:
        site_atoms, label = resolve_site(ctx, a.ligand, a.site_chain, a.ligand_cutoff)
    except ValueError as e:
        sys.exit(str(e))
    site = site_contacts(ctx, site_atoms, a.ligand_cutoff) if site_atoms else None

    if a.hotspots:
        rep = score_hotspots(ctx, parse_hotspot_tokens(a.hotspots), site,
                             a.min_room, a.span_limit)
        print_hotspot_report(rep, ctx["nm"])
    if site:
        print_site_report(ctx, site, label, a.ligand_cutoff, a.min_room, a.span_limit)


if __name__ == "__main__":
    main()
