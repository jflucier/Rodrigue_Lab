#!/usr/bin/env python3
"""
08_resolve_accession.py

Prints the UniProt accession for a target, looked up in the proteome itself.

AlphaFold models carry the mapping on their DBREF line:

    DBREF  XXXX A    1   350  UNP    Q07820   MCL1_HUMAN       1    350

so the proteome you are already searching against is its own index. This reads
the DBREF line of every structure once, caches the result beside the proteome,
and answers from the cache thereafter.

Use it to fill in --exclude without hard-coding an accession:

    X=$(python 08_resolve_accession.py --proteome-dir ${OUT}/genome/human_UP000005640 \\
                                       --name Mcl1)
    python 08_generate_specificity_pipeline.py ... --exclude ${X}

Matching is on the gene part of the entry name (MCL1 in MCL1_HUMAN), case
insensitive and exact. An accession passed as --name is returned unchanged if
the proteome contains it. Anything ambiguous or absent is an error listing the
candidates -- it never guesses, because a wrong --exclude silently removes the
wrong protein from the specificity screen.
"""
import argparse
import gzip
import re
import sys
from pathlib import Path

DBREF = re.compile(r"^DBREF\s+\S+\s+\S+.*?\bUNP\s+(\S+)\s+(\S+)")
# The official UniProt accession pattern. Note the two alternatives: O/P/Q
# accessions are 6 characters, everything else is 6 or 10. Collapsing them into
# one character class drops O, P and Q -- which is most of the older entries.
ACCESSION = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]"
                       r"|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
CACHE = "accessions.tsv"


def scan_one(path: Path):
    """(accession, entry_name) from the first DBREF line, or None."""
    op = gzip.open if path.suffix == ".gz" else open
    try:
        with op(path, "rt") as fh:
            for line in fh:
                if line.startswith("DBREF"):
                    m = DBREF.match(line)
                    return (m.group(1), m.group(2)) if m else None
                if line.startswith(("ATOM", "HETATM")):
                    return None          # past the header, no DBREF
    except OSError:
        return None
    return None


def build_cache(prot: Path, cache: Path):
    files = sorted(prot.glob("*.pdb")) + sorted(prot.glob("*.pdb.gz"))
    if not files:
        sys.exit(f"[FATAL] no .pdb/.pdb.gz under {prot}")
    print(f"[*] indexing {len(files)} structure(s) in {prot} ...",
          file=sys.stderr, flush=True)
    rows, misses = [], 0
    for n, f in enumerate(files, 1):
        hit = scan_one(f)
        if hit:
            rows.append((hit[0], hit[1], hit[1].split("_")[0], f.name))
        else:
            misses += 1
        if n % 2000 == 0:
            print(f"    {n}/{len(files)}", file=sys.stderr, flush=True)
    if misses:
        print(f"[WARN] {misses} structure(s) had no DBREF line", file=sys.stderr)
    try:
        with open(cache, "w") as fh:
            fh.write("accession\tentry_name\tgene\tfile\n")
            fh.writelines("\t".join(r) + "\n" for r in rows)
        print(f"[*] cached {len(rows)} entries in {cache}", file=sys.stderr)
    except OSError as e:
        print(f"[WARN] could not write {cache}: {e}; continuing from memory",
              file=sys.stderr)
    return rows


def read_cache(cache: Path):
    rows = []
    with open(cache) as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                rows.append(tuple(p))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proteome-dir", required=True)
    ap.add_argument("--name", required=True,
                    help="gene name (Mcl1), entry name (MCL1_HUMAN) or accession")
    ap.add_argument("--cache", default=None,
                    help=f"default <proteome-dir>/{CACHE}")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--list", action="store_true",
                    help="print every match instead of requiring exactly one")
    a = ap.parse_args()

    prot = Path(a.proteome_dir).resolve()
    cache = Path(a.cache) if a.cache else prot / CACHE
    rows = (read_cache(cache) if cache.is_file() and not a.rebuild
            else build_cache(prot, cache))

    want = a.name.strip().upper()
    if ACCESSION.match(want):
        if any(r[0].upper() == want for r in rows):
            print(want)
            return
        sys.exit(f"[FATAL] {a.name} looks like an accession but is not in {prot}")

    exact = [r for r in rows if r[2].upper() == want or r[1].upper() == want]
    if a.list:
        for r in exact or rows:
            print("\t".join(r[:3]))
        return
    if len(exact) == 1:
        print(exact[0][0])
        return
    if not exact:
        near = sorted({r[2] for r in rows if want in r[2].upper()})[:15]
        sys.exit(f"[FATAL] no entry with gene name {a.name!r} in {prot}."
                 + (f" Did you mean: {', '.join(near)}?" if near else
                    " Check the name, or pass the accession directly."))
    sys.exit(f"[FATAL] {a.name!r} matches {len(exact)} entries: "
             f"{', '.join(r[0] + ' (' + r[1] + ')' for r in exact[:10])}. "
             f"Pass the accession you want.")


if __name__ == "__main__":
    main()
