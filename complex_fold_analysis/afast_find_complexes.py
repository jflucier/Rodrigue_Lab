#!/usr/bin/env python3
"""
find_complexes.py

Per-chain-pair interface analysis of AlphaFold 3 / AlphaFast multimer folds, and
assembly calling: which chains in each fold actually form a complex.

Why per pair?  In a 3-4 chain fold the global ipTM is an average over all chain
pairs, so one non-binding chain drags it down and hides a real sub-complex, and a
single strong pair can make a whole fold look good. This script scores every
chain pair separately, decides which pairs are real interfaces, then joins chains
into complexes (connected components of the interface graph).

Per chain pair it reports
  - pair_iptm       AF3 chain_pair_iptm (from *_summary_confidences.json)
  - pair_pae_min    AF3 chain_pair_pae_min
  - ipSAE           Dunbrack 2025 interface score from the full PAE matrix
                    (*_confidences.json). Unlike ipTM it ignores residues with
                    PAE > cutoff, so long disordered tails (e.g. AGO1/AGO2
                    GR-rich N-termini) do not penalise a real interface.
  - max_contact_prob  max AF3 contact probability between the two chains
  - atom / residue contacts at --dist_cutoff, interface pLDDT, interface PAE

Outputs (prefix set with -o):
  <prefix>_pairs.tsv            one row per chain pair per fold
  <prefix>_complexes.tsv        one row per fold: which complexes formed
  <prefix>_pair_consensus.tsv   one row per protein pair across all folds
                                (e.g. AGO1-F2 tested in 3 folds, interface in 2)

With --all_samples, every seed/sample model is analysed too and each pair /
assembly gets a "sample_support" fraction (how many of the 5+ models agree).

Example
  python find_complexes.py -i outputs/completed -s tofold.wave2.tsv -o wave2 --all_samples
"""
import os
import csv
import json
import glob
import argparse
import difflib
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from Bio.PDB import MMCIFParser

try:
    from scipy.spatial import cKDTree
except ImportError:  # numpy fallback is used instead
    cKDTree = None

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O", "UNK": "X",
}


# --------------------------------------------------------------------------
# Fold sheet
# --------------------------------------------------------------------------
def normalize_header(header):
    """Name the columns of a fold sheet, including unlabelled trailing ones.

    Some sheets stop the header at protein2 while individual rows carry a third
    protein in four extra, unnamed columns (name, nbr, PDB, seq). csv.DictReader
    drops those silently, so blank header cells are given the next protein's
    column names here instead.
    """
    header = [(h or "").strip().strip('"') for h in header]
    k = 1
    while f"protein{k}_name" in header:
        k += 1
    suffixes, si = ["_name", "_nbr", "_PDB", "_seq"], 0
    out = []
    for h in header:
        if h:
            out.append(h)
            continue
        out.append(f"protein{k}{suffixes[si]}")
        si += 1
        if si == 4:
            si, k = 0, k + 1
    return out


def read_foldsheet(path):
    """Return {job_name_lower: [(protein_name, copies, seq), ...]} and duplicate names."""
    jobs, dupes = {}, []
    with open(path, newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        try:
            fields = normalize_header(next(reader))
        except StopIteration:
            return jobs, dupes
        for raw in reader:
            if not any(c.strip() for c in raw):
                continue
            # a row longer than the header keeps its extra protein groups too
            cols = list(fields)
            if len(raw) > len(cols):
                cols = normalize_header(cols + [""] * (len(raw) - len(cols)))
            row = dict(zip(cols, raw))
            name = (row.get("multimer_name") or "").strip()
            if not name:
                continue
            entities, k = [], 1
            while f"protein{k}_name" in cols:
                pname = (row.get(f"protein{k}_name") or "").strip()
                seq = re.sub(r"[^A-Z]", "", (row.get(f"protein{k}_seq") or "").upper())
                if pname and seq:
                    nbr = (row.get(f"protein{k}_nbr") or "1").strip() or "1"
                    try:
                        copies = int(nbr)
                    except ValueError:
                        copies = 1
                    entities.append((pname, copies, seq))
                k += 1
            # afast_generate_input_json names outputs "<multimer_name>__<last protein>",
            # with commas replaced by "_"
            key = name.lower().replace(",", "_")
            if key in jobs:
                dupes.append(name)
            jobs[key] = entities
    return jobs, dupes


def lookup_entities(folder, jobs, all_entities):
    """Find fold-sheet entities for an output folder.

    Tries the exact name, then the name with the '__<last protein>' suffix removed. Returns (entities, exact_only); when nothing
    matches, returns every sequence in the sheet with exact_only=True so chains are
    still named when their sequence is in the sheet.
    """
    key = folder.lower()
    if key in jobs:
        return jobs[key], False
    base = key.split("__")[0]
    if base in jobs:
        return jobs[base], False
    return all_entities, True


def names_from_folder(folder, n_chains):
    """Derive protein names from an afast output folder name.

    afast_generate_input_json names folders "<multimer_name>__<last protein>", and
    multimer_name normally ends with that same last protein, e.g.
    "A0A178WL72_O04379-2_bait__bait" -> ["A0A178WL72_O04379-2", "bait"].
    Only unambiguous for a 2-chain fold; returns None otherwise.
    """
    if "__" not in folder:
        return None
    stem, last = folder.rsplit("__", 1)
    if n_chains == 2 and last and stem.endswith("_" + last):
        first = stem[: -(len(last) + 1)]
        if first:
            return [first, last]
    return None


def name_chains(chain_seqs, entities, exact_only=False, global_entities=None, folder=""):
    """Map chain id -> protein name. Returns (names, warnings).

    1. Order: afast_generate_input_json assigns chain ids A, B, C... in fold-sheet order,
       protein1 x nbr, then protein2 x nbr, ... When the number of chains equals the
       sheet's total copy number, chains are named by that order (sequence used only
       as a check, mismatches reported).
    2. Otherwise: exact sequence match, then near-identical (>= 90%) match; anything
       else keeps its chain id rather than getting a wrong protein name.
    """
    warnings = []
    if not entities:
        return {cid: cid for cid in chain_seqs}, warnings
    cids = list(chain_seqs)
    expected = [(pname, seq) for pname, nbr, seq in entities for _ in range(nbr)]
    if not exact_only and len(expected) == len(cids):
        names = {}
        for cid, (pname, seq) in zip(cids, expected):
            names[cid] = pname
            if chain_seqs[cid] != seq:
                warnings.append(f"chain {cid} named {pname} by order, but its sequence differs from the "
                                f"sheet ({len(chain_seqs[cid])} aa in model vs {len(seq)} aa in sheet)")
        return names, warnings
    if not exact_only:
        warnings.append(f"{len(cids)} chains in model but sheet row has {len(expected)} copies; "
                        f"naming by sequence")
    exact = {}
    for pname, _, seq in entities:
        exact.setdefault(seq, pname)
    names = {}
    for cid, s in chain_seqs.items():
        if s in exact:
            names[cid] = exact[s]
            continue
        if not exact_only:
            score, best = max((difflib.SequenceMatcher(None, s, e[2], autojunk=False).ratio(), e[0])
                              for e in entities)
            if score >= 0.9:
                names[cid] = best
                continue
        names[cid] = cid
    # Chains still unnamed. Only an EXACT sequence match elsewhere in the sheet may
    # supply a name -- a near-identical sequence is a different protein (a paralogue,
    # isoform or ortholog) and must keep its own identity, or separate proteins get
    # merged into one row of the consensus table. Otherwise fall back to the folder
    # name, which carries the accession the fold was submitted under.
    unnamed = [cid for cid in chain_seqs if names[cid] == cid]
    if unnamed:
        gexact = {}
        for pname, _, seq in (global_entities or []):
            gexact.setdefault(seq, pname)
        from_folder = names_from_folder(folder, len(chain_seqs))
        cids_ordered = list(chain_seqs)
        for cid in unnamed:
            s_seq = chain_seqs[cid]
            if s_seq in gexact:
                names[cid] = gexact[s_seq]
                warnings.append(f"chain {cid} ({len(s_seq)} aa) not in this fold's sheet row; "
                                f"named {gexact[s_seq]} by exact match elsewhere in the sheet")
                continue
            if from_folder:
                names[cid] = from_folder[cids_ordered.index(cid)]
            else:
                names[cid] = f"{folder}:{cid}" if folder else cid
            near = ""
            same_len = [e for e in (global_entities or [])
                        if abs(len(e[2]) - len(s_seq)) <= 0.1 * len(s_seq)]
            if same_len:
                score, best = max((difflib.SequenceMatcher(None, s_seq, e[2], autojunk=False).ratio(),
                                   e[0]) for e in same_len)
                if score >= 0.9:
                    near = f"; {score:.0%} identical to {best} but NOT the same sequence"
            warnings.append(f"chain {cid} ({len(s_seq)} aa) matches no sheet sequence; "
                            f"named {names[cid]} from the folder name{near}")
    return names, warnings


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------
def why_no_model(d):
    """Explain why a folder yielded no analysable model."""
    top_cif = glob.glob(os.path.join(d, "*.cif"))
    deep_cif = glob.glob(os.path.join(d, "*", "*.cif"))
    summ = glob.glob(os.path.join(d, "*summary_confidences.json"))
    if not top_cif and not deep_cif:
        if glob.glob(os.path.join(d, "*_data.json")):
            return ("only MSA output (*_data.json), no structure -- folding never ran or did not "
                    "finish for this fold")
        return "no .cif anywhere in this folder"
    if not top_cif and deep_cif:
        return (f"no .cif at the top level, but {len(deep_cif)} in subfolders -- the ranked model "
                f"was never written (run interrupted?)")
    if not summ:
        return "has a .cif but no *summary_confidences.json"
    if len(top_cif) > 1 or len(summ) > 1:
        return f"ambiguous: {len(top_cif)} .cif and {len(summ)} summary files at the top level"
    return "no *model.cif matching the expected AlphaFold 3 naming"


def find_model_files(d):
    """Find model.cif, summary_confidences.json and confidences.json in a folder."""
    cif = glob.glob(os.path.join(d, "*model.cif"))
    summ = glob.glob(os.path.join(d, "*summary_confidences.json"))
    conf = [p for p in glob.glob(os.path.join(d, "*confidences.json"))
            if not p.endswith("summary_confidences.json")]
    if len(cif) != 1 or len(summ) != 1:
        return None
    return {"cif": cif[0], "summary": summ[0], "conf": conf[0] if len(conf) == 1 else None}


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------
def ipsae_one_way(pae_ab, cutoff):
    """ipSAE A->B (Dunbrack 2025, d0 from residues of B with PAE < cutoff for each residue of A)."""
    valid = pae_ab < cutoff
    n0 = valid.sum(axis=1)
    if not n0.any():
        return 0.0
    L = np.maximum(27.0, n0.astype(float))
    d0 = np.maximum(1.0, 1.24 * np.cbrt(L - 15.0) - 1.8)
    tm = 1.0 / (1.0 + (pae_ab / d0[:, None]) ** 2)
    per_res = np.where(n0 > 0, (tm * valid).sum(axis=1) / np.maximum(n0, 1), 0.0)
    return float(per_res.max())


def cross_contacts(xyz_a, xyz_b, cutoff):
    """Return array of (i_atom_a, j_atom_b) pairs within cutoff."""
    if len(xyz_a) == 0 or len(xyz_b) == 0:
        return np.empty((0, 2), dtype=int)
    if cKDTree is not None:
        pairs = cKDTree(xyz_a).query_ball_tree(cKDTree(xyz_b), cutoff)
        out = [(i, j) for i, js in enumerate(pairs) for j in js]
        return np.array(out, dtype=int) if out else np.empty((0, 2), dtype=int)
    # numpy fallback with bounding-box prefilter
    lo, hi = xyz_b.min(0) - cutoff, xyz_b.max(0) + cutoff
    cand = np.where(np.all((xyz_a >= lo) & (xyz_a <= hi), axis=1))[0]
    out = []
    for s in range(0, len(cand), 500):
        idx = cand[s:s + 500]
        d = np.linalg.norm(xyz_a[idx, None, :] - xyz_b[None, :, :], axis=-1)
        ii, jj = np.where(d <= cutoff)
        out.append(np.stack([idx[ii], jj], axis=1))
    return np.concatenate(out) if out else np.empty((0, 2), dtype=int)


def analyze_model(files, entities, args, exact_only=False, global_entities=None, folder="",
                  canon=None):
    """Score every chain pair of one model."""
    structure = MMCIFParser(QUIET=True).get_structure("m", files["cif"])
    model = structure[0]

    chains = []  # ordered list of dicts
    for ch in model:
        residues = list(ch)
        seq = "".join(THREE2ONE.get(r.get_resname(), "X") for r in residues)
        xyz, atom_res = [], []
        for ri, r in enumerate(residues):
            for a in r:
                if a.element != "H":
                    xyz.append(a.get_coord())
                    atom_res.append(ri)
        chains.append({
            "id": ch.id, "seq": seq, "residues": residues,
            "xyz": np.array(xyz, dtype=float).reshape(-1, 3),
            "atom_res": np.array(atom_res, dtype=int),
            "plddt": np.array([np.mean([a.get_bfactor() for a in r]) for r in residues]),
        })

    names, name_warnings = name_chains({c["id"]: c["seq"] for c in chains}, entities, exact_only,
                                       global_entities, folder)
    if canon:
        names = {cid: canon.get(chains[i]["seq"], n) for i, (cid, n) in enumerate(names.items())}
    total = defaultdict(int)
    for c in chains:
        total[names[c["id"]]] += 1
    seen = defaultdict(int)
    for c in chains:
        p = names[c["id"]]
        seen[p] += 1
        c["protein"] = p
        c["label"] = p if total[p] == 1 else f"{p}#{seen[p]}"

    with open(files["summary"]) as f:
        summ = json.load(f)
    cp_iptm = summ.get("chain_pair_iptm")
    cp_pae = summ.get("chain_pair_pae_min")

    pae = cprob = None
    tok_index = {}
    if files.get("conf"):
        with open(files["conf"]) as f:
            conf = json.load(f)
        pae = np.array(conf["pae"], dtype=float)
        if conf.get("contact_probs") is not None:
            cprob = np.array(conf["contact_probs"], dtype=float)
        tok_chain = np.array(conf["token_chain_ids"])
        for c in chains:
            idx = np.where(tok_chain == c["id"])[0]
            if len(idx) == len(c["residues"]):  # 1 token per residue for proteins
                tok_index[c["id"]] = idx

    pairs = []
    for a in range(len(chains)):
        for b in range(a + 1, len(chains)):
            A, B = chains[a], chains[b]
            row = {
                "chain_A": A["id"], "protein_A": A["label"], "len_A": len(A["residues"]),
                "chain_B": B["id"], "protein_B": B["label"], "len_B": len(B["residues"]),
                "_pA": A["protein"], "_pB": B["protein"],
            }
            row["pair_iptm"] = _get(cp_iptm, a, b)
            row["pair_pae_min"] = _nanmin(_get(cp_pae, a, b), _get(cp_pae, b, a))

            # geometry
            cc = cross_contacts(A["xyz"], B["xyz"], args.dist_cutoff)
            ra = np.unique(A["atom_res"][cc[:, 0]]) if len(cc) else np.array([], int)
            rb = np.unique(B["atom_res"][cc[:, 1]]) if len(cc) else np.array([], int)
            res_pairs = {(A["atom_res"][i], B["atom_res"][j]) for i, j in cc}
            row["_resA"] = [A["residues"][i].get_id()[1] for i in ra]
            row["_resB"] = [B["residues"][j].get_id()[1] for j in rb]
            row["atom_contacts"] = int(len(cc))
            row["res_pairs"] = len(res_pairs)
            row["iface_res_A"] = len(ra)
            row["iface_res_B"] = len(rb)
            row["iface_plddt"] = (round(float(np.mean(np.concatenate([A["plddt"][ra], B["plddt"][rb]]))), 1)
                                  if len(ra) else np.nan)

            # PAE-based scores
            ia, ib = tok_index.get(A["id"]), tok_index.get(B["id"])
            if pae is not None and ia is not None and ib is not None:
                s_ab = ipsae_one_way(pae[np.ix_(ia, ib)], args.pae_cutoff)
                s_ba = ipsae_one_way(pae[np.ix_(ib, ia)], args.pae_cutoff)
                row["ipsae"] = round(max(s_ab, s_ba), 4)
                row["ipsae_AtoB"] = round(s_ab, 4)
                row["ipsae_BtoA"] = round(s_ba, 4)
                if res_pairs:
                    rp = np.array(sorted(res_pairs))
                    vals = np.concatenate([pae[ia[rp[:, 0]], ib[rp[:, 1]]], pae[ib[rp[:, 1]], ia[rp[:, 0]]]])
                    row["iface_pae"] = round(float(vals.mean()), 2)
                else:
                    row["iface_pae"] = np.nan
                row["max_contact_prob"] = (round(float(cprob[np.ix_(ia, ib)].max()), 3)
                                           if cprob is not None else np.nan)
            else:
                row.update(ipsae=np.nan, ipsae_AtoB=np.nan, ipsae_BtoA=np.nan,
                           iface_pae=np.nan, max_contact_prob=np.nan)
            for label, rname, rstart, rend in getattr(args, "_regions", []):
                vals = {f"{label}_len": 0, f"{label}_iface_res": 0,
                        f"{label}_frac": np.nan, f"{label}_ipsae": np.nan}
                for C, other_idx, own_idx, own_iface in ((A, ib, ia, ra), (B, ia, ib, rb)):
                    if C["protein"].upper() != rname and C["label"].split("#")[0].upper() != rname:
                        continue
                    sel = [i for i, r in enumerate(C["residues"])
                           if rstart <= r.get_id()[1] <= rend]
                    if not sel:
                        continue
                    hit = len(set(own_iface) & set(sel))
                    vals[f"{label}_len"] = len(sel)
                    vals[f"{label}_iface_res"] = hit
                    vals[f"{label}_frac"] = round(hit / len(sel), 3)
                    if pae is not None and own_idx is not None and other_idx is not None:
                        vals[f"{label}_ipsae"] = round(
                            ipsae_one_way(pae[np.ix_(own_idx[sel], other_idx)], args.pae_cutoff), 4)
                    break
                row.update(vals)
            call_edge(row, args)
            pairs.append(row)

    glob_scores = {k: summ.get(k) for k in ("iptm", "ptm", "ranking_score", "has_clash", "fraction_disordered")}
    glob_scores["_name_warnings"] = name_warnings
    return chains, pairs, glob_scores


def _get(m, i, j):
    try:
        v = m[i][j]
        return round(float(v), 4) if v is not None else np.nan
    except (TypeError, IndexError):
        return np.nan


def _nanmin(*v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    return min(v) if v else np.nan


def call_edge(row, args):
    """Tier each pair: strong / moderate / none. strong+moderate count as an interface."""
    enough = row["res_pairs"] >= args.min_res_contacts
    ips, ipt = row["ipsae"], row["pair_iptm"]
    have_ips = not np.isnan(ips)
    if enough and have_ips and ips >= args.strong_ipsae and (np.isnan(ipt) or ipt >= args.min_pair_iptm):
        tier = "strong"
    elif enough and ((have_ips and ips >= args.min_ipsae) or
                     (not have_ips and not np.isnan(ipt) and ipt >= args.min_pair_iptm)):
        tier = "moderate"
    else:
        tier = "none"
    row["tier"] = tier
    row["interface"] = tier != "none"


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
def components(chains, pairs):
    parent = {c["id"]: c["id"] for c in chains}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if p["interface"]:
            parent[find(p["chain_A"])] = find(p["chain_B"])
    groups = defaultdict(list)
    for c in chains:
        groups[find(c["id"])].append(c["id"])
    return sorted(groups.values(), key=lambda g: (-len(g), g))


def describe_assembly(chains, pairs):
    label = {c["id"]: c["label"] for c in chains}
    comps = components(chains, pairs)
    multi = [g for g in comps if len(g) > 1]
    single = [g[0] for g in comps if len(g) == 1]
    edges = [p for p in pairs if p["interface"]]

    out = {
        "n_interfaces": len(edges),
        "complexes": " | ".join(" + ".join(label[c] for c in g) for g in multi) or "none",
        "unbound": ", ".join(label[c] for c in single) or "-",
        "all_assembled": len(comps) == 1 and len(chains) > 1,
        "largest_complex_size": len(comps[0]) if multi else 1,
        "topology": "-", "weakest_link_ipsae": np.nan, "weakest_link": "-",
    }
    if multi:
        big = set(multi[0])
        e_big = [p for p in edges if p["chain_A"] in big and p["chain_B"] in big]
        n = len(big)
        if n == 2:
            out["topology"] = "dimer"
        else:
            deg = defaultdict(int)
            for p in e_big:
                deg[p["chain_A"]] += 1
                deg[p["chain_B"]] += 1
            if len(e_big) == n * (n - 1) // 2:
                out["topology"] = "all-to-all"
            else:
                hubs = [label[c] for c in big if deg[c] == n - 1]
                out["topology"] = ("bridged via " + "/".join(hubs)) if hubs else "chain-like"
        # The assembly is only as good as the weakest edge needed to hold it together:
        # use the max spanning tree's minimum edge.
        ok = [p for p in e_big if not np.isnan(p["ipsae"])]
        if ok:
            ok.sort(key=lambda p: -p["ipsae"])
            par = {c: c for c in big}

            def f(x):
                while par[x] != x:
                    x = par[x]
                return x
            tree = []
            for p in ok:
                ra, rb = f(p["chain_A"]), f(p["chain_B"])
                if ra != rb:
                    par[ra] = rb
                    tree.append(p)
            w = min(tree, key=lambda p: p["ipsae"])
            out["weakest_link_ipsae"] = w["ipsae"]
            out["weakest_link"] = f"{w['protein_A']}-{w['protein_B']}"
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
PAIR_COLS = ["job", "chain_A", "protein_A", "chain_B", "protein_B", "tier", "interface",
             "ipsae", "pair_iptm", "pair_pae_min", "max_contact_prob", "iface_pae", "iface_plddt",
             "res_pairs", "iface_res_A", "iface_res_B", "atom_contacts",
             "ipsae_AtoB", "ipsae_BtoA", "len_A", "len_B", "sample_support"]
CPLX_COLS = ["job", "n_chains", "chains", "complexes", "unbound", "all_assembled", "topology",
             "largest_complex_size", "weakest_link", "weakest_link_ipsae", "n_interfaces",
             "assembly_sample_support", "n_samples", "iptm", "ptm", "ranking_score",
             "has_clash", "fraction_disordered"]
CONS_COLS = ["protein_A", "protein_B", "n_folds", "n_folds_interface", "best_ipsae",
             "best_pair_iptm", "folds_with_interface", "folds_without_interface"]


def fmt(v):
    if isinstance(v, float):
        return "" if np.isnan(v) else (f"{v:.4g}")
    return v


def write_tsv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c, "")) for c in cols])



# --- parallel helper -------------------------------------------------------
_W = {}


def _init_worker(args, jobs, all_entities, canon):
    _W["args"] = args
    _W["jobs"] = jobs
    _W["all_entities"] = all_entities
    _W["canon"] = canon


def process_folder(folder):
    """Score one fold folder. Returns a dict; never raises."""
    args, jobs = _W["args"], _W["jobs"]
    all_entities, canon = _W["all_entities"], _W["canon"]
    path = os.path.join(args.input_dir, folder)
    out = {"folder": folder, "skip": None, "warnings": [], "pairs": [], "cplx": None}
    files = find_model_files(path)
    if not files:
        out["skip"] = why_no_model(path)
        return out
    entities, exact_only = lookup_entities(folder, jobs, all_entities)
    try:
        chains, pairs, g = analyze_model(files, entities, args, exact_only, all_entities,
                                         folder, canon)
    except Exception as e:
        out["skip"] = f"error: {e}"
        return out
    if len(chains) < 2:
        out["skip"] = "only 1 chain in the model; nothing to pair"
        return out
    out["warnings"] = g.pop("_name_warnings", [])
    asm = describe_assembly(chains, pairs)

    n_samp, asm_hits = 0, 0
    support = defaultdict(int)
    if args.all_samples:
        for sd in sorted(glob.glob(os.path.join(path, "seed-*_sample-*"))):
            sf = find_model_files(sd)
            if not sf:
                continue
            try:
                sch, sp, _ = analyze_model(sf, entities, args, exact_only, all_entities,
                                           folder, canon)
            except Exception as e:
                out["warnings"].append(f"ERROR {sd}: {e}")
                continue
            n_samp += 1
            for q in sp:
                if q["interface"]:
                    support[(q["chain_A"], q["chain_B"])] += 1
            if describe_assembly(sch, sp)["complexes"] == asm["complexes"]:
                asm_hits += 1

    for q in pairs:
        q["job"] = folder
        if n_samp:
            q["sample_support"] = f"{support[(q['chain_A'], q['chain_B'])]}/{n_samp}"
    out["pairs"] = pairs
    out["cplx"] = {
        "job": folder, "n_chains": len(chains),
        "chains": ", ".join(f"{c['id']}:{c['label']}" for c in chains),
        **asm,
        "assembly_sample_support": f"{asm_hits}/{n_samp}" if n_samp else "",
        "n_samples": n_samp or "",
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()},
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input_dir", required=True, help="AF3 outputs folder (e.g. outputs/completed)")
    ap.add_argument("-s", "--foldsheet", nargs="+", metavar="TSV",
                    help="Fold sheet TSV(s) used to submit these folds. Give every sheet the output "
                         "folders came from, e.g. -s all_folds.tsv bait_folds.tsv; chains are named "
                         "from them.")
    ap.add_argument("-o", "--out_prefix", default="complexes")
    ap.add_argument("-d", "--dist_cutoff", type=float, default=5.0, help="Heavy-atom contact cutoff, Å (5.0)")
    ap.add_argument("--pae_cutoff", type=float, default=10.0, help="PAE cutoff for ipSAE, Å (10)")
    ap.add_argument("--min_ipsae", type=float, default=0.3, help="ipSAE for a moderate interface (0.3)")
    ap.add_argument("--strong_ipsae", type=float, default=0.5, help="ipSAE for a strong interface (0.5)")
    ap.add_argument("--min_pair_iptm", type=float, default=0.5, help="chain-pair ipTM threshold (0.5)")
    ap.add_argument("--min_res_contacts", type=int, default=5, help="min residue-residue contacts (5)")
    ap.add_argument("--merge_identical", action="store_true",
                    help="Treat sheet entries that share an identical sequence as one protein "
                         "(first name wins), so they are not split across the consensus table.")
    ap.add_argument("--region", metavar="[LABEL=]NAME:START-END", action="append",
                    help="Also score the interface restricted to one protein's residue range, "
                         "e.g. bait:151-210 or core=bait:151-210. Repeat for several regions. "
                         "Each adds <label>_len, <label>_iface_res, <label>_frac and "
                         "<label>_ipsae to the pairs table, the ipSAE being computed from that "
                         "region's PAE rows only. The label defaults to 'region' for a single "
                         "unlabelled region, otherwise to NAME_START_END")
    ap.add_argument("--dump_iface", action="store_true",
                    help="Also write <prefix>_interface_residues.tsv: the residue numbers of "
                         "each chain that are in contact, one row per chain pair")
    ap.add_argument("-w", "--workers", type=int, default=1,
                    help="Parallel worker processes over fold folders (1)")
    ap.add_argument("--all_samples", action="store_true",
                    help="Also score every seed-*_sample-* model and report agreement")
    args = ap.parse_args()
    args._regions = []
    for spec in (args.region or []):
        spec = spec.strip()
        label = None
        if "=" in spec.split(":", 1)[0]:
            label, spec = spec.split("=", 1)
        m = re.match(r"^(.+):(\d+)-(\d+)$", spec)
        if not m:
            ap.error("--region must look like [LABEL=]NAME:START-END, e.g. core=bait:151-210")
        name, a, b = m.group(1).upper(), int(m.group(2)), int(m.group(3))
        if a > b:
            ap.error(f"--region {spec}: START must not be greater than END")
        if label is None:
            label = "region" if len(args.region) == 1 else f"{m.group(1)}_{a}_{b}"
        label = re.sub(r"[^0-9A-Za-z_]", "_", label)
        if label in [r[0] for r in args._regions]:
            ap.error(f"--region: duplicate label '{label}'; give distinct LABEL= prefixes")
        args._regions.append((label, name, a, b))

    jobs, dupes, all_entities = ({}, [], [])
    if args.foldsheet:
        for sheet in args.foldsheet:
            sheet_jobs, sheet_dupes = read_foldsheet(sheet)
            dupes.extend(sheet_dupes)
            for k, v in sheet_jobs.items():
                if k in jobs and jobs[k] != v:
                    dupes.append(f"{k} (differs between sheets)")
                jobs[k] = v
        seen_seq = set()
        for ents in jobs.values():
            for pname, _, seq in ents:
                if seq not in seen_seq:
                    seen_seq.add(seq)
                    all_entities.append((pname, 1, seq))
        for d in dupes:
            print(f"WARNING: multimer_name '{d}' appears more than once in the fold sheet; "
                  f"only one output folder can exist for it.")
        by_seq = {}
        for ents in jobs.values():
            for pname, _, seq in ents:
                by_seq.setdefault(seq, [])
                if pname not in by_seq[seq]:
                    by_seq[seq].append(pname)
        shared = {seq: names for seq, names in by_seq.items() if len(names) > 1}
        for seq, names in shared.items():
            print(f"NOTE: one {len(seq)} aa sequence is in the sheet under {len(names)} names: "
                  f"{', '.join(names)}"
                  + ("" if args.merge_identical else "; they stay separate in the consensus table "
                     "(use --merge_identical to pool them)"))
        if args.merge_identical:
            canon = {seq: names[0] for seq, names in shared.items()}

    if not args.merge_identical or args.foldsheet is None:
        canon = {}
    all_pairs, all_cplx, skipped = [], [], []
    folders = sorted(f for f in os.listdir(args.input_dir) if os.path.isdir(os.path.join(args.input_dir, f)))
    nw = max(1, args.workers)
    print(f"Scanning {len(folders)} folders in {args.input_dir}"
          + (f" with {nw} workers" if nw > 1 else ""))

    def collect(n, out):
        folder = out["folder"]
        if out["skip"]:
            skipped.append((folder, out["skip"]))
        else:
            for w in out["warnings"]:
                print(f"  WARNING {folder}: {w}")
            all_pairs.extend(out["pairs"])
            all_cplx.append(out["cplx"])
        if n % 50 == 0:
            print(f"  {n}/{len(folders)}", flush=True)

    if nw > 1:
        with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker,
                                 initargs=(args, jobs, all_entities, canon)) as ex:
            for n, out in enumerate(ex.map(process_folder, folders, chunksize=1), 1):
                collect(n, out)
    else:
        _init_worker(args, jobs, all_entities, canon)
        for n, folder in enumerate(folders, 1):
            collect(n, process_folder(folder))

    # Rank folds: fully assembled first, then bigger complexes, then by weakest link
    all_cplx.sort(key=lambda r: (not r["all_assembled"], -r["largest_complex_size"],
                                 -(r["weakest_link_ipsae"] if not np.isnan(r["weakest_link_ipsae"]) else -1)))
    all_pairs.sort(key=lambda r: (r["job"], -(r["ipsae"] if not np.isnan(r["ipsae"]) else -1)))

    # Consensus by protein pair across folds (best copy-pair per fold)
    best = {}
    for p in all_pairs:
        key = tuple(sorted((p["_pA"], p["_pB"])))
        k2 = (key, p["job"])
        sc = p["ipsae"] if not np.isnan(p["ipsae"]) else -1
        if k2 not in best or sc > best[k2][0]:
            best[k2] = (sc, p)
    cons = defaultdict(lambda: {"n_folds": 0, "n_folds_interface": 0, "best_ipsae": np.nan,
                                "best_pair_iptm": np.nan, "yes": [], "no": []})
    for (key, job), (sc, p) in best.items():
        c = cons[key]
        c["n_folds"] += 1
        if p["interface"]:
            c["n_folds_interface"] += 1
            c["yes"].append(job)
        else:
            c["no"].append(job)
        if np.isnan(c["best_ipsae"]) or sc > c["best_ipsae"]:
            c["best_ipsae"] = p["ipsae"]
        if np.isnan(c["best_pair_iptm"]) or (p["pair_iptm"] > c["best_pair_iptm"]):
            c["best_pair_iptm"] = p["pair_iptm"]
    cons_rows = [{"protein_A": k[0], "protein_B": k[1], **{x: v[x] for x in
                  ("n_folds", "n_folds_interface", "best_ipsae", "best_pair_iptm")},
                  "folds_with_interface": ",".join(sorted(v["yes"])) or "-",
                  "folds_without_interface": ",".join(sorted(v["no"])) or "-"}
                 for k, v in cons.items()]
    cons_rows.sort(key=lambda r: (-r["n_folds_interface"] / r["n_folds"],
                                  -(r["best_ipsae"] if not np.isnan(r["best_ipsae"]) else -1)))

    pair_cols = list(PAIR_COLS)
    for label, _, _, _ in args._regions:
        pair_cols += [f"{label}_len", f"{label}_iface_res",
                      f"{label}_frac", f"{label}_ipsae"]
    write_tsv(f"{args.out_prefix}_pairs.tsv", all_pairs, pair_cols)
    if args.dump_iface:
        path = f"{args.out_prefix}_interface_residues.tsv"
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["job", "chain_A", "protein_A", "chain_B", "protein_B",
                        "n_res_A", "n_res_B", "iface_res_A", "iface_res_B"])
            for r in all_pairs:
                a, b = r.get("_resA") or [], r.get("_resB") or []
                w.writerow([r["job"], r["chain_A"], r["protein_A"], r["chain_B"], r["protein_B"],
                            len(a), len(b),
                            ",".join(map(str, a)) or "-", ",".join(map(str, b)) or "-"])
        print(f"  {os.path.basename(path)}")
    write_tsv(f"{args.out_prefix}_complexes.tsv", all_cplx, CPLX_COLS)
    write_tsv(f"{args.out_prefix}_pair_consensus.tsv", cons_rows, CONS_COLS)
    if skipped:
        print(f"\nSKIPPED {len(skipped)} folder(s) -- no result row was written for these:")
        for folder, why in skipped:
            print(f"  {folder}: {why}")
    n_full = sum(r["all_assembled"] for r in all_cplx)
    print(f"\nDone. {len(all_cplx)} multimer folds analysed; {n_full} fully assembled.")
    print(f"  {args.out_prefix}_complexes.tsv / _pairs.tsv / _pair_consensus.tsv")


if __name__ == "__main__":
    main()
