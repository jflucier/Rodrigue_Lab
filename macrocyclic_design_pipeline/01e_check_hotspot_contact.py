#!/usr/bin/env python3
"""
01e_check_hotspot_contact.py

Measure, straight off step 1's diffused backbones, how much of the hotspot set
RFdiffusion actually honoured -- and where the binders really landed.

Why: hotspots in RFdiffusion are a soft bias, not a constraint. A set that is
too widely spread for the macrocycle to reach, or that sits next to a more
attractive neighbouring surface, is quietly ignored: diffusion anchors on the
easiest hotspot and builds against whatever surface is closest. Nothing
downstream detects this -- MPNN happily designs sequence for an off-target
interface, AfCycDesign confidently predicts it, and the first hint is a
near-zero pass rate at step 4 after the GPU time is already spent.

This is the same measurement as 04d_check_rmsd.py's `hot_design` column
(CA-CA, 8.0 A), but it needs only the backbones, so it runs after step 1 on a
small pilot -- before MPNN, relax and AfCycDesign cost anything.

Reads raw 01_rfpeptides_runs/<name>/ or normalized 02_..._normalized/<name>/:
the macrocycle chain is detected per file as the one with fewest residues
(same heuristic as 02b_normalize_chains.py), so chain labelling does not
matter. Target residue numbers are read from the file as-is, which is the
PDB's original numbering.

Hotspots are taken from --hotspots, or from run_params.json in the backbones
dir (or its parent) if that flag is omitted. A chain prefix is ignored:
matching is on residue number against the target chain.

Usage:
    # pilot one hotspot set
    python 01e_check_hotspot_contact.py ${OUT}/01_rfpeptides_runs/pilot_a

    # compare sets / override
    python 01e_check_hotspot_contact.py <dir> --hotspots A226,A227,A230 --top 15

Read `mean hotspot fraction` first. Below ~0.5 the set is not being honoured
and the campaign will drift; check `most contacted target residues` to see
where it is drifting to.
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read_ca(path):
    """{chain: [(resid_str, x, y, z), ...]} for CA atoms of the first model."""
    out = defaultdict(list)
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("ENDMDL"):
                break
            if ln[:6] == "ATOM  " and ln[12:16] == " CA " and ln[16] in (" ", "A", "1"):
                try:
                    out[ln[21]].append((ln[22:27].strip(),
                                        float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
                except ValueError:
                    continue
    return out


def split_binder_target(chains, max_mac_len):
    """Shortest chain = macrocycle; everything else concatenated = target."""
    if len(chains) < 2:
        return None, None, f"only {len(chains)} chain(s)"
    sizes = {c: len(v) for c, v in chains.items()}
    mac = min(sizes, key=sizes.get)
    if sizes[mac] > max_mac_len:
        return None, None, f"shortest chain {mac} has {sizes[mac]} res (> --max-macrocycle-len)"
    binder = chains[mac]
    target = [r for c in chains if c != mac for r in chains[c]]
    if not target:
        return None, None, "no target residues"
    return binder, target, None


def contacts(binder, target, cutoff):
    """Indices of target residues with a CA within `cutoff` of any binder CA."""
    c2 = cutoff * cutoff
    hit = []
    for i, (_, tx, ty, tz) in enumerate(target):
        for _, bx, by, bz in binder:
            if (tx - bx) ** 2 + (ty - by) ** 2 + (tz - bz) ** 2 < c2:
                hit.append(i)
                break
    return hit


def label_or(x):
    return x if x else "site"


def load_reach_module():
    """Import 00b_check_hotspot_reachability.py (digit-led name, so by path)."""
    import importlib.util
    q = Path(__file__).resolve().with_name("00b_check_hotspot_reachability.py")
    if not q.is_file():
        return None, f"{q.name} not found next to this script"
    try:
        spec = importlib.util.spec_from_file_location("hotspot_reach", q)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as e:                                        # noqa: BLE001
        return None, f"could not import {q.name}: {e}"


def find_source_pdb(backbones_dir):
    """The ORIGINAL pdb, from the config step 00 wrote beside the processed one.

    run_params.json points at the PROCESSED pdb, which has no ligand -- step 00
    strips them -- so the site has to be read from the original."""
    d = Path(backbones_dir)
    for cand in (d / "run_params.json", d.parent / "run_params.json"):
        if not cand.is_file():
            continue
        try:
            pp = json.loads(cand.read_text()).get("pdb_path", "")
        except Exception:                                         # noqa: BLE001
            return None
        if not pp:
            return None
        cfg = Path(pp).with_suffix("").with_suffix(".config.json")
        if not cfg.is_file():
            cfg = Path(pp).parent / (Path(pp).stem + ".config.json")
        if cfg.is_file():
            try:
                src = json.loads(cfg.read_text()).get("source_pdb")
            except Exception:                                     # noqa: BLE001
                return None
            if src and Path(src).is_file():
                return src
    return None


def resolve_site_resids(pdb, chain, ligand, site_chain, cutoff, log=print):
    """-> ({resid: n_ligand_atom_contacts}, label) for the site in the ORIGINAL pdb."""
    mod, err = load_reach_module()
    if mod is None:
        log(f"  [WARN] site coverage unavailable: {err}")
        return None, None
    try:
        ctx = mod.build_context(pdb, chain, (), 1, log=lambda *a, **k: None)
        atoms, label = mod.resolve_site(ctx, ligand, site_chain, cutoff, log=log)
        if not atoms:
            return None, None
        return mod.site_contacts(ctx, atoms, cutoff), label
    except ValueError as e:
        log(f"  [WARN] site coverage unavailable: {e}")
        return None, None


def load_hotspots(arg, backbones_dir):
    if arg:
        src = "--hotspots"
        raw = arg
    else:
        d = Path(backbones_dir)
        for cand in (d / "run_params.json", d.parent / "run_params.json"):
            if cand.is_file():
                try:
                    raw = json.loads(cand.read_text()).get("hotspots", "")
                except Exception as e:
                    sys.exit(f"could not read {cand}: {e}")
                src = str(cand)
                break
        else:
            sys.exit("no --hotspots given and no run_params.json found; pass --hotspots")
    toks = [t.strip() for t in str(raw).split(",") if t.strip()]
    if not toks:
        sys.exit(f"no hotspots in {src} -- this run was built without hotspot guidance")
    nums = []
    for t in toks:
        n = t[1:] if t[:1].isalpha() else t
        if not n.lstrip("-").isdigit():
            sys.exit(f"cannot parse hotspot token {t!r}")
        nums.append(n)
    return nums, src


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backbones_dir", help="01_rfpeptides_runs/<name> or the normalized dir")
    ap.add_argument("--hotspots", default=None,
                    help="comma-separated, chain prefix optional (A157,A226). "
                         "Default: read from run_params.json")
    ap.add_argument("--contact-cutoff", type=float, default=8.0,
                    help="CA-CA contact distance, A (8.0 matches 04d_check_rmsd.py)")
    ap.add_argument("--max-macrocycle-len", type=int, default=30)
    ap.add_argument("--max", type=int, default=None, help="only the first N backbones")
    ap.add_argument("--top", type=int, default=12, help="how many contacted residues to list")
    ap.add_argument("--ligand", default=None, metavar="RES_NAME",
                    help="HET residue in the ORIGINAL pdb whose contacts define the site "
                         "(e.g. KAN). Reports how much of that site the backbones cover, "
                         "which is the question hotspot fraction alone cannot answer.")
    ap.add_argument("--site-chain", default=None, metavar="CHAIN",
                    help="chain of a bound peptide/protein partner defining the site")
    ap.add_argument("--target-pdb", default=None,
                    help="the ORIGINAL pdb holding the ligand. Default: source_pdb from "
                         "the config step 00 wrote beside the processed pdb.")
    ap.add_argument("--site-cutoff", type=float, default=4.5)
    ap.add_argument("--out", default=None, help="per-design CSV (default: none)")
    a = ap.parse_args()

    d = Path(a.backbones_dir)
    pdbs = sorted(d.glob("*.pdb"))
    if not pdbs:
        sys.exit(f"no .pdb files under {d}")
    if a.max:
        pdbs = pdbs[: a.max]

    hot, hot_src = load_hotspots(a.hotspots, d)
    site, site_label = None, None
    if a.ligand or a.site_chain:
        src = a.target_pdb or find_source_pdb(d)
        if not src:
            sys.exit("--ligand/--site-chain needs the original pdb; none found via the "
                     "step 00 config. Pass --target-pdb explicitly.")
        print(f"[*] site from {src}")
        site, site_label = resolve_site_resids(src, None, a.ligand, a.site_chain,
                                               a.site_cutoff)
    print(f"[*] {len(pdbs)} backbone(s) under {d}")
    print(f"[*] hotspots {','.join(hot)}  (from {hot_src})")

    freq = Counter()
    per_hot = Counter()
    seen_resids = None
    fracs = []
    site_recall, site_prec, site_wt = [], [], []
    rows = []
    n_skip = 0
    hot_missing_warned = False

    for p in pdbs:
        chains = read_ca(p)
        binder, target, err = split_binder_target(chains, a.max_macrocycle_len)
        if err:
            n_skip += 1
            if n_skip <= 5:
                print(f"  [SKIP] {p.name}: {err}")
            continue
        resids = [r[0] for r in target]
        if seen_resids is None:
            seen_resids = resids
            miss = [h for h in hot if h not in set(resids)]
            if miss:
                print(f"  [WARN] hotspot(s) not present in the target numbering: {','.join(miss)} "
                      f"(target spans {resids[0]}-{resids[-1]})")
                hot_missing_warned = True
        idx = contacts(binder, target, a.contact_cutoff)
        touched = {resids[i] for i in idx}
        if site is not None:
            sset = {str(k) for k in site}
            hit = touched & sset
            site_recall.append(len(hit) / len(sset) if sset else 0.0)
            site_prec.append(len(hit) / len(touched) if touched else 0.0)
            wt = sum(site[int(r)] for r in hit)
            site_wt.append(wt / sum(site.values()) if site else 0.0)
        for r in touched:
            freq[r] += 1
        got = [h for h in hot if h in touched]
        for h in got:
            per_hot[h] += 1
        f = len(got) / len(hot)
        fracs.append(f)
        rows.append({"backbone": p.stem, "n_binder_res": len(binder),
                     "n_target_contacts": len(idx),
                     "hot_design": f"{f:.4f}", "hotspots_hit": "|".join(got)})

    n = len(fracs)
    if not n:
        sys.exit("no usable backbones")
    fracs.sort()
    mean = sum(fracs) / n
    med = fracs[n // 2] if n % 2 else (fracs[n // 2 - 1] + fracs[n // 2]) / 2

    print(f"\nanalysed {n} backbone(s)" + (f", {n_skip} skipped" if n_skip else ""))
    print(f"\nhotspot fraction (CA-CA < {a.contact_cutoff:g} A)")
    print(f"  mean   {mean:.2f}      median {med:.2f}")
    print(f"  all {len(hot)} hotspots contacted : {sum(1 for f in fracs if f > 0.999):>6d} "
          f"({100 * sum(1 for f in fracs if f > 0.999) / n:.1f}%)")
    print(f"  >= half contacted         : {sum(1 for f in fracs if f >= 0.5):>6d} "
          f"({100 * sum(1 for f in fracs if f >= 0.5) / n:.1f}%)")
    print(f"  none contacted            : {sum(1 for f in fracs if f < 1e-9):>6d} "
          f"({100 * sum(1 for f in fracs if f < 1e-9) / n:.1f}%)")

    print("\nper hotspot, fraction of backbones contacting it")
    for h in hot:
        c = per_hot[h]
        bar = "#" * int(round(40 * c / n))
        print(f"  {h:>6}  {c / n:5.2f}  {bar}")

    if site is not None and site_recall:
        def _avg(v):
            return sum(v) / len(v) if v else 0.0
        print(f"\nligand-site coverage ({label_or(site_label)}, {len(site)} residues "
              f"within {a.site_cutoff:g} A)")
        print(f"  site residues touched per backbone : {_avg(site_recall):.2f}"
              f"   ({_avg(site_recall) * len(site):.1f} of {len(site)})")
        print(f"  weighted by ligand atom contacts   : {_avg(site_wt):.2f}")
        print(f"  of each backbone's contacts, share on the site : {_avg(site_prec):.2f}")
        print(f"\n  per site residue, fraction of backbones contacting it")
        for r in sorted(site, key=lambda x: -freq.get(str(x), 0)):
            f_ = freq.get(str(r), 0) / n
            bar = "#" * int(round(30 * f_))
            mark = "  <-- hotspot" if str(r) in set(hot) else ""
            print(f"    {r:>5} ({site[r]:2d} lig. contacts)  {f_:5.2f}  {bar}{mark}")

    print(f"\nmost contacted target residues (top {a.top})")
    for r, c in freq.most_common(a.top):
        tag = "  <-- hotspot" if r in set(hot) else ""
        print(f"  {r:>6}  {c / n:5.2f}{tag}")

    if site is not None and site_recall:
        sr = sum(site_recall) / len(site_recall)
        print("\nsite verdict:", end=" ")
        if sr >= 0.25:
            print(f"backbones are ON the site ({sr:.0%} of it per backbone).")
        elif sr >= 0.10:
            print(f"backbones touch the EDGE of the site ({sr:.0%} per backbone).")
        else:
            print(f"backbones are OFF the site ({sr:.0%} per backbone) -- whatever the")
            print("              hotspot fraction says, they are not binding where you want.")

    print("\nhotspot verdict:", end=" ")
    if hot_missing_warned:
        print("hotspot numbering does not match the target -- fix that before reading anything else.")
    elif mean >= 0.6:
        print("the set is being honoured; the binders are landing where you asked.")
    elif mean >= 0.4:
        print("partially honoured -- check the residue list above for a competing surface.")
    else:
        print("NOT honoured. The set is too spread, or a neighbouring surface is winning. "
              "Compare the top residues above against your intended site before scaling up.")

    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
