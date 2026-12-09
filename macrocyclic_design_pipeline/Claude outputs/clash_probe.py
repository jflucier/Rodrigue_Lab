#!/usr/bin/env python3
"""Which paralog residues overlap the grafted macrocycle, and are they inside
the region that was aligned to the target?

    python clash_probe.py <complex.pdb> [<foldseek_hits.tsv> <hit name>]
"""
import sys
from pathlib import Path

pdb = Path(sys.argv[1])
atoms = []
for line in open(pdb):
    if line.startswith("ATOM"):
        atoms.append((line[21], int(line[22:26]), line[12:16].strip(),
                      (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                      float(line[60:66] or 0)))
chains = {}
for c, r, *_ in atoms:
    chains.setdefault(c, set()).add(r)
macro = min(chains, key=lambda c: len(chains[c]))
targ = max(chains, key=lambda c: len(chains[c]))
print(f"chains: macrocycle {macro} ({len(chains[macro])} res), "
      f"paralog {targ} ({len(chains[targ])} res)")

mats = [a for a in atoms if a[0] == macro]
bad = {}
for c, r, _n, (x, y, z), pl in atoms:
    if c != targ:
        continue
    for _mc, _mr, _mn, (bx, by, bz), _ in mats:
        d2 = (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2
        if d2 < 9.0:                       # < 3.0 A = overlapping
            d = d2 ** 0.5
            if r not in bad or d < bad[r][0]:
                bad[r] = (d, pl)
            break
print(f"\nparalog residues within 3.0 A of the macrocycle: {len(bad)}")
if bad:
    rs = sorted(bad)
    print(f"  residue range {rs[0]}-{rs[-1]}")
    print("  worst 12 (residue, closest approach, pLDDT):")
    for r, (d, pl) in sorted(bad.items(), key=lambda kv: kv[1][0])[:12]:
        print(f"    {r:5d}  {d:5.2f} A  pLDDT {pl:5.1f}")
    lo = [r for r, (d, pl) in bad.items() if pl < 70]
    print(f"  of those, {len(lo)} have pLDDT < 70 (disordered in the model)")

if len(sys.argv) > 3:
    fs, name = Path(sys.argv[2]), sys.argv[3]
    for line in open(fs):
        p = line.split("\t")
        if len(p) >= 13 and p[1] == name:
            q, t = int(p[7]), int(p[9])
            aligned = set()
            for cq, ct in zip(p[11], p[12]):
                if cq != "-" and ct != "-":
                    aligned.add(t)
                if cq != "-":
                    q += 1
                if ct != "-":
                    t += 1
            print(f"\naligned to the target: {len(aligned)} residues, "
                  f"span {min(aligned)}-{max(aligned)}")
            out = [r for r in bad if r not in aligned]
            print(f"clashing residues NOT aligned to the target: {len(out)}/{len(bad)}")
            if out:
                print(f"  {sorted(out)[:25]}")
            break
