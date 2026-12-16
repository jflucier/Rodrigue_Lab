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
    ap.add_argument("--out", default=None, help="per-design CSV (default: none)")
    a = ap.parse_args()

    d = Path(a.backbones_dir)
    pdbs = sorted(d.glob("*.pdb"))
    if not pdbs:
        sys.exit(f"no .pdb files under {d}")
    if a.max:
        pdbs = pdbs[: a.max]

    hot, hot_src = load_hotspots(a.hotspots, d)
    print(f"[*] {len(pdbs)} backbone(s) under {d}")
    print(f"[*] hotspots {','.join(hot)}  (from {hot_src})")

    freq = Counter()
    per_hot = Counter()
    seen_resids = None
    fracs = []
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

    print(f"\nmost contacted target residues (top {a.top})")
    for r, c in freq.most_common(a.top):
        tag = "  <-- hotspot" if r in set(hot) else ""
        print(f"  {r:>6}  {c / n:5.2f}{tag}")

    print("\nverdict:", end=" ")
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
