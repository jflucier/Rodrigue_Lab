#!/usr/bin/env python3
"""
08_specificity_filter.py

Negative design: rejects designs whose binding interface recurs elsewhere in a
proteome, using Foldseek structural search.

Every earlier step asks "does this design bind the target?". This is the only
step that asks "does it bind ANYTHING ELSE?", which no generator in the pipeline
addresses. For an in-cell application the off-target set is the host proteome;
for a chemically synthesized binder it is whatever you would expose it to.

The proteome is just a directory of structures (--proteome-dir), .pdb or
.pdb.gz, so the same step works for an E. coli target, a human one, or any
other off-target set:

    AFDB E. coli  UP000000625_83333_ECOLI
    AFDB human    UP000005640_9606_HUMAN
    (https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/)

QUERY MODES (--query). What actually gets searched per design:

  epitope     (default) the target residues each design contacts, extracted as
              a structural motif. This is what "interface geometry recurs on
              abundant cytoplasmic proteins" means: does any other protein
              present a similar surface to the one this design grips? It is
              per-design, because different designs grip different patches.
              CAVEAT: these motifs are 10-30 residues and often discontinuous,
              and TM-score on something that small is noisy. Treat a hit as a
              flag to inspect, not a verdict. Raising --contact-cutoff gives a
              larger, better-behaved motif at the cost of specificity.
  macrocycle  the designed cyclic peptide itself. Robust to run, but it answers
              "does this peptide resemble something in the proteome", which is
              a different question from off-target binding.
  target      the whole target chain, once, independent of the designs. The
              cheapest sanity check: if the target itself has close structural
              relatives in the proteome, EVERY design against it carries
              off-target risk and no per-design filter will save you. Worth
              running first.

EXCLUDING THE INTENDED TARGET. When the target is itself in the proteome (an
E. coli target searched against E. coli), its own entry is the top hit for
every query and would reject everything. Pass --exclude with its accession or
filename fragment. Known homologs you accept binding to belong there too: a
Mcl1 binder will always hit BCL-xL and the rest of the BCL-2 family, so without
an exclusion list a human-proteome search rejects every Mcl1 design -- which
tells you the family is conserved, not that your designs are bad.
"""
import argparse
import csv
import gzip
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

# The last six are appended, never inserted: 08c_epitope_conservation.py
# reads them, and the parser below indexes the first seven positionally.
FIELDS = ("query,target,alntmscore,qtmscore,ttmscore,evalue,alnlen,"
          "qstart,qend,tstart,tend,qaln,taln")
COLS = ["design", "query_res", "n_hits", "best_hit", "best_tm", "best_qtm", "best_ttm",
        "best_alntm", "best_evalue", "best_alnlen", "passed", "error"]


def read_pdb_atoms(path: Path):
    """[(chain, resseq, atomname, (x,y,z), raw_line)] from ATOM records."""
    op = gzip.open if path.suffix == ".gz" else open
    out = []
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith("ATOM"):
                out.append((line[21], line[22:27], line[12:16].strip(),
                            (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                            line.rstrip("\n")))
    return out


def split_chains(atoms):
    chains, order = {}, []
    for a in atoms:
        if a[0] not in chains:
            chains[a[0]] = []
            order.append(a[0])
        chains[a[0]].append(a)
    return [(c, chains[c]) for c in order]


def pick_chains(atoms, macro=None, targ=None):
    """macrocycle = the shorter chain, as everywhere else in this pipeline."""
    ch = split_chains(atoms)
    sizes = {c: len({a[1] for a in ats}) for c, ats in ch}
    if macro and targ:
        return macro, targ
    if len(ch) < 2:
        raise RuntimeError(f"expected 2 chains, found {list(sizes)}")
    ordered = sorted(sizes, key=lambda c: sizes[c])
    return ordered[0], ordered[-1]


def write_subset(atoms, keep, out: Path):
    """keep = set of (chain, resseq). Renumbers nothing; Foldseek only reads geometry."""
    n = 0
    with open(out, "w") as fh:
        for chain, res, _name, _xyz, raw in atoms:
            if (chain, res) in keep:
                fh.write(raw + "\n")
                n += 1
        fh.write("END\n")
    return n


def build_query(pdb: Path, mode, cutoff, out: Path, macro=None, targ=None):
    """Returns the number of residues in the query structure."""
    atoms = read_pdb_atoms(pdb)
    mc, tc = pick_chains(atoms, macro, targ)
    if mode == "macrocycle":
        keep = {(c, r) for c, r, *_ in atoms if c == mc}
    elif mode == "target":
        keep = {(c, r) for c, r, *_ in atoms if c == tc}
    else:                                              # epitope
        binder = [a[3] for a in atoms if a[0] == mc]
        keep = set()
        c2 = cutoff * cutoff
        for chain, res, _name, (x, y, z), _raw in atoms:
            if chain != tc or (chain, res) in keep:
                continue
            for (bx, by, bz) in binder:
                if (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2 <= c2:
                    keep.add((chain, res))
                    break
    if not keep:
        raise RuntimeError(f"no residues selected for mode {mode}")
    write_subset(atoms, keep, out)
    return len({r for _c, r in keep})


RETIRED_NOTE = """
  --query {mode} IS RETIRED. It does not work, and the evidence is conclusive.

  Validated positive control (Mcl1 designs, human proteome, 23,586 structures):
    --query target  (119-residue chain)
        self-match Q07820            query-TM 0.944
        8 Bcl-2 family paralogs      query-TM 0.66 - 0.86
        unrelated background         query-TM < 0.48
      A clean gap around the 0.5 cutoff. Works.

    --query epitope (27-residue contact patch, same designs, same proteome)
        default prefilter : 31 hits across 7,987 queries, 0 designs flagged
        exhaustive (--prefilter-mode 2), one design, ranked by query-TM:
            top hits    unrelated proteins at 0.53 - 0.60
            Q07817 Bcl-xL           rank   486   TM 0.439
            Q07820 Mcl1 ITSELF      rank   849   TM 0.425
            Q07812 Bax              rank 13686   TM 0.321
      The patch cannot find the protein it was cut out of. A 27-residue
      discontinuous set of fragments superposes onto almost anything, so TM
      carries no signal at this size. Foldseek's k-mer prefilter rejecting
      these queries was a symptom, not the cause -- bypassing it only exposes
      the saturation.

  There is also no per-design signal to look for: every design in a campaign
  binds the same epitope on the same target, so "does this binding surface
  resemble something else in the proteome" has ONE answer for the whole run.
  Use --query target, which answers it in seconds and is validated above.

  Measured 2026-12-08. Do not re-derive this.
"""


PDB_RE = r"\.(pdb|ent)(\.gz)?$"


def db_entry_count(db: Path):
    """Entries in a Foldseek DB, from its .index; None if unreadable."""
    idx = Path(str(db) + ".index")
    try:
        with open(idx) as fh:
            return sum(1 for _ in fh)
    except OSError:
        return None


LOCK_POLL = 10          # seconds between checks while another process builds
LOCK_STALE = 7200       # a lock older than this is assumed to be from a dead job


def db_is_fresh(db_dir: Path, meta: dict, force: bool):
    """True when the cached DB matches the proteome we are about to search."""
    if force or not (db_dir / "db.dbtype").is_file():
        return False, None
    mp = db_dir / "db.meta.json"
    if not mp.is_file():
        return False, None
    try:
        cached = json.loads(mp.read_text())
    except ValueError:
        return False, None
    return cached == meta, cached


def acquire_db_lock(db_dir: Path):
    """Exclusive create, or None if someone else holds it.

    Several processes can reach the DB build at once -- workers forked inside
    one job, and, more easily missed, independent SLURM array tasks that all
    start against a cold cache. Concurrent createdb calls writing the same
    files leave a DB that is corrupt rather than absent, so the failure would
    surface as wrong hits, not as a crash.
    """
    lock = db_dir / "db.lock"
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()} pid {os.getpid()} "
                     f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
        os.close(fd)
        return lock
    except FileExistsError:
        try:
            age = time.time() - lock.stat().st_mtime
        except OSError:
            return None          # vanished between the two calls; retry
        if age > LOCK_STALE:
            print(f"[WARN] {lock} is {age / 3600:.1f} h old; assuming the process "
                  f"that made it died and taking it over.")
            try:
                lock.unlink()
            except OSError:
                pass
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits-tsv", required=True, help="design<TAB>complex_pdb")
    ap.add_argument("--proteome-dir", required=True,
                    help="directory of .pdb/.pdb.gz to search against")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--designs-csv", default=None,
                    help="restrict to this CSV's 'design' column (e.g. rosetta_selection.csv)")
    ap.add_argument("--query", choices=("epitope", "macrocycle", "target"),
                    default="target",
                    help="what to search with. 'target' (default) is the only "
                         "validated mode: the whole target chain, one query for "
                         "the campaign. 'epitope' and 'macrocycle' are RETIRED -- "
                         "queries that short carry no TM signal; see RETIRED_NOTE.")
    ap.add_argument("--contact-cutoff", type=float, default=5.0,
                    help="heavy-atom distance defining the epitope (A)")
    ap.add_argument("--tm-cutoff", type=float, default=0.5,
                    help="reject a design with any off-target hit at or above this TM-score")
    ap.add_argument("--tm-metric", choices=("query", "target", "aln", "max"),
                    default="query",
                    help="which TM-score decides. 'query' (default) normalises by the "
                         "query, so a short proteome entry matching one fragment of it "
                         "cannot score high. 'target' normalises by the hit, 'max' takes "
                         "the largest of the three -- both inflate scores badly when the "
                         "two chains differ in length. All three are recorded regardless.")
    ap.add_argument("--max-evalue", type=float, default=None,
                    help="drop hits above this Foldseek e-value before scoring. "
                         "ONLY meaningful with --alignment-type 2/3. Under "
                         "--alignment-type 1 (TM-align) the e-value column is not "
                         "a homology e-value: a verified self-match (Mcl1 vs its "
                         "own AlphaFold model, query-TM 0.944) came back at 6.3E-01, "
                         "so any sane threshold would discard it. Leave this unset "
                         "for TM-align and decide on TM alone.")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="STR",
                    help="hit names containing any of these are ignored: the intended "
                         "target, and homologs you accept binding to")
    ap.add_argument("--foldseek", default="foldseek")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--alignment-type", type=int, default=1,
                    help="1 = TMalign (default; gives real TM-scores). 2 = 3Di+AA, faster")
    ap.add_argument("--evalue", default="10",
                    help="Foldseek -e. Permissive on purpose: a weak-but-real structural "
                         "match is exactly what this step is looking for")
    ap.add_argument("--shard", type=int, default=None, metavar="I",
                    help="process only shard I of --n-shards (1-based). Rarely needed: "
                         "Foldseek already parallelises over queries inside one job, so "
                         "split only if walltime or preemption forces it.")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--build-db-only", action="store_true",
                    help="build (or refresh) the proteome DB and exit before "
                         "searching. Run this once before launching several shard "
                         "processes in parallel: concurrent builds of the same DB "
                         "would race and corrupt it.")
    ap.add_argument("--gpu", action="store_true",
                    help="run the Foldseek prefilter on the GPU. Needs a CUDA build "
                         "and a padded copy of the proteome DB, which this script "
                         "builds once (db_pad, beside db) and reuses. The TM-align "
                         "step stays on CPU with --alignment-type 1, so the win is "
                         "on the prefilter only.")
    ap.add_argument("--foldseek-args", default="",
                    help="extra flags appended to easy-search verbatim, e.g. '--max-seqs 1000'. "
                         "Check your build with 'foldseek easy-search --help'.")
    ap.add_argument("--macrocycle-chain", default=None)
    ap.add_argument("--target-chain", default=None)
    ap.add_argument("--db-dir", default=None,
                    help="where the Foldseek proteome DB lives. Default: "
                         "<proteome-dir>/foldseek, i.e. with the proteome rather than "
                         "inside this run's output, so every target and every run shares "
                         "one DB instead of rebuilding it. Falls back to the output dir "
                         "if that location is not writable.")
    ap.add_argument("--force-db", action="store_true",
                    help="rebuild the Foldseek DB even if a current one exists")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="keep Foldseek's scratch directory")
    a = ap.parse_args()
    # --exclude may arrive comma-separated, as 08_resolve_accession.py prints it
    # for a gene name covering several accessions.
    a.exclude = [x for e in a.exclude for x in str(e).split(",") if x]

    fs = shutil.which(a.foldseek) or (a.foldseek if Path(a.foldseek).is_file() else None)
    if not fs:
        raise SystemExit(f"[FATAL] foldseek not found: {a.foldseek!r}")
    prot = Path(a.proteome_dir)
    n_prot = len(list(prot.glob("*.pdb"))) + len(list(prot.glob("*.pdb.gz")))
    if not n_prot:
        raise SystemExit(f"[FATAL] no .pdb/.pdb.gz under {prot}")
    out = Path(a.out_dir)
    # Shard-tagged names so array tasks cannot overwrite each other's outputs.
    tag = f".shard{a.shard}" if a.shard else ""
    qdir = out / f"queries{tag}"
    qdir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for line in Path(a.hits_tsv).read_text().splitlines():
        if line.strip():
            d, p = line.split("\t")[:2]
            paths[d] = p
    if a.designs_csv:
        with open(a.designs_csv, newline="") as fh:
            keep = {r["design"] for r in csv.DictReader(fh) if r.get("design")}
        paths = {d: p for d, p in paths.items() if d in keep}
    if not paths:
        raise SystemExit("no designs to check")
    print(f"[*] {len(paths)} design(s) vs {n_prot} proteome structure(s) "
          f"[query={a.query}]")

    items = sorted(paths.items())
    if a.shard:
        if not 1 <= a.shard <= a.n_shards:
            raise SystemExit(f"[FATAL] --shard {a.shard} outside 1..{a.n_shards}")
        items = items[a.shard - 1::a.n_shards]
        print(f"[*] shard {a.shard}/{a.n_shards}: {len(items)} of {len(paths)} design(s)")
    if a.query == "target":
        # The target chain is the same structure whichever design engages it, so
        # one query answers for all of them. Only the epitope and the macrocycle
        # are per-design.
        items = items[:1]
        print(f"[*] query=target: ONE shared query, the target chain taken from "
              f"{items[0][0]}. The single row in specificity.csv describes the TARGET, "
              f"not that design -- every design against this target shares its verdict.")

    rows = []
    for design, pdb in items:
        row = {c: "" for c in COLS}
        row["design"] = design
        try:
            row["query_res"] = str(build_query(
                Path(pdb), a.query, a.contact_cutoff, qdir / f"{design}.pdb",
                a.macrocycle_chain, a.target_chain))
        except Exception as e:                                    # noqa: BLE001
            row["error"] = str(e)[:200]
            print(f"[WARN] {design}: {row['error']}", flush=True)
        rows.append(row)
    n_q = len(list(qdir.glob("*.pdb")))
    if not n_q:
        raise SystemExit("[FATAL] no query structures were built")
    sizes = [int(r["query_res"]) for r in rows if r["query_res"]]
    print(f"[*] built {n_q} quer(y/ies), {min(sizes)}-{max(sizes)} residues "
          f"(median {sorted(sizes)[len(sizes)//2]})")
    if a.query == "epitope" and sorted(sizes)[len(sizes) // 2] < 15:
        print("[WARN] epitope motifs this small give noisy TM-scores. Consider "
              "--contact-cutoff 8 for a larger motif, or --query target for a "
              "coarse but reliable answer.")

    if a.query in ("epitope", "macrocycle"):
        print("=" * 72)
        print(RETIRED_NOTE.format(mode=a.query).rstrip())
        print("=" * 72, flush=True)

    if a.max_evalue is not None and a.alignment_type == 1:
        print("[WARN] --max-evalue is being applied under --alignment-type 1, where "
              "Foldseek's e-value column is not a homology e-value. A verified "
              "self-match scores ~6E-01 in this mode, so this threshold can delete "
              "true hits. Decide on --tm-cutoff instead, or use --alignment-type 2.",
              flush=True)

    # The DB describes the proteome, not this run, so it is cached beside the
    # proteome and shared by every target searched against it.
    if a.db_dir:
        db_dir = Path(a.db_dir)
    else:
        db_dir = prot / "foldseek"
        # The probe filename must be unique per process. A shared name races
        # when several workers start together: one creates it, another deletes
        # it, and the first one's unlink() raises OSError -- so a perfectly
        # writable directory is reported as read-only and every loser of the
        # race rebuilds its own private copy of the DB.
        probe = db_dir / f".w.{os.getpid()}"
        try:
            db_dir.mkdir(parents=True, exist_ok=True)
            probe.touch()
            probe.unlink()
        except OSError:
            try:
                probe.unlink()
            except OSError:
                pass
            db_dir = out / "proteome_db"
            print(f"[WARN] {prot.parent} is not writable; keeping the DB in {db_dir}. "
                  f"It will be rebuilt for every run -- pass --db-dir to put it "
                  f"somewhere shared.")
    db_dir.mkdir(parents=True, exist_ok=True)
    db = db_dir / "db"
    meta_path = db_dir / "db.meta.json"

    # Cheap staleness check: a DB built before structures were added or replaced
    # would silently search an incomplete proteome.
    struct_files = sorted(prot.glob("*.pdb")) + sorted(prot.glob("*.pdb.gz"))
    newest = max((f.stat().st_mtime for f in struct_files), default=0.0)
    meta = {"n_structures": n_prot, "newest_mtime": round(newest, 3), "source": str(prot)}
    pad = db_dir / "db_pad"
    waited = 0
    while True:
        fresh, cached = db_is_fresh(db_dir, meta, a.force_db)
        pad_ok = (not a.gpu) or (db_dir / "db_pad.dbtype").is_file()
        if fresh and pad_ok:
            if waited:
                print(f"[*] another process finished the DB after {waited}s")
            print(f"[*] reusing Foldseek DB at {db_dir} ({n_prot} structures)")
            break

        lock = acquire_db_lock(db_dir)
        if lock is None:
            waited += LOCK_POLL
            if waited % 60 == 0 or waited == LOCK_POLL:
                print(f"[*] another process is building the DB in {db_dir}; "
                      f"waiting ({waited}s)", flush=True)
            time.sleep(LOCK_POLL)
            continue

        try:
            # Re-check under the lock: the holder we queued behind may have
            # just finished the work we were about to redo.
            fresh, cached = db_is_fresh(db_dir, meta, a.force_db)
            if not fresh:
                if cached and cached != meta:
                    print(f"[*] proteome changed since the DB was built "
                          f"({cached.get('n_structures')} -> {n_prot} structures); "
                          f"rebuilding")
                print(f"[*] building Foldseek DB from {prot} -> {db_dir} ...",
                      flush=True)
                # Hand Foldseek the directory with a filename filter rather
                # than an explicit file list. Listing 20k+ paths overflows
                # argv, and the old fallback -- the bare directory -- pulled in
                # the .cif.gz twin of every entry and the DB's own
                # subdirectory. The regex keeps structures only, at any
                # proteome size.
                cmd_db = [fs, "createdb", str(prot), str(db),
                          "--file-include", PDB_RE, "--threads", str(a.threads)]
                subprocess.run(cmd_db, check=True)
                n_in_db = db_entry_count(db)
                if n_in_db is not None:
                    print(f"[*] DB holds {n_in_db} structures (directory has "
                          f"{n_prot})")
                    if n_in_db < n_prot:
                        print(f"[WARN] {n_prot - n_in_db} structure(s) did not make "
                              f"it into the DB. Searching an incomplete proteome "
                              f"understates off-target risk.")
                meta_path.write_text(json.dumps(meta, indent=2) + "\n")

            # Foldseek will not touch the GPU for a plain createdb database; it
            # needs a padded copy. Built once beside the DB, rebuilt whenever the
            # DB itself was.
            if a.gpu and (not (db_dir / "db_pad.dbtype").is_file() or not fresh):
                print(f"[*] building padded (GPU) DB {pad} ...", flush=True)
                subprocess.run([fs, "makepaddedseqdb", str(db), str(pad),
                                "--threads", str(a.threads)], check=True)
        finally:
            try:
                lock.unlink()
            except OSError:
                pass
        break

    target_db = db
    extra = a.foldseek_args.split()
    if a.gpu:
        target_db = pad
        if "--gpu" not in extra:
            extra += ["--gpu", "1"]

    if a.build_db_only:
        print(f"[*] --build-db-only: DB ready at {db_dir}; exiting before the search.")
        return

    res = out / f"foldseek_hits{tag}.tsv"
    cmd = [fs, "easy-search", str(qdir), str(target_db), str(res),
           str(out / f"fs_tmp{tag}"),
           "--format-output", FIELDS, "--alignment-type", str(a.alignment_type),
           "-e", a.evalue, "--threads", str(a.threads)] + extra
    print("[*] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    hits = {}
    with open(res) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            q, t = Path(p[0]).stem, p[1]
            if any(x and x in t for x in a.exclude):
                continue
            aln, qtm, ttm = (float(v) for v in p[2:5])
            ev = float(p[5])
            if a.max_evalue is not None and ev > a.max_evalue:
                continue
            tm = {"query": qtm, "target": ttm, "aln": aln,
                  "max": max(aln, qtm, ttm)}[a.tm_metric]
            hits.setdefault(q, []).append((tm, t, aln, qtm, ttm, p[5], p[6]))

    for r in rows:
        if r["error"]:
            continue
        h = sorted(hits.get(r["design"], []), key=lambda x: -x[0])
        r["n_hits"] = str(len(h))
        if h:
            tm, name, aln, qtm, ttm, ev, alnlen = h[0]
            r.update(best_tm=f"{tm:.3f}", best_hit=name, best_alntm=f"{aln:.3f}",
                     best_qtm=f"{qtm:.3f}", best_ttm=f"{ttm:.3f}",
                     best_evalue=ev, best_alnlen=alnlen)
        r["passed"] = str(not h or h[0][0] < a.tm_cutoff)

    with open(out / f"specificity{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    passed = [r for r in rows if r["passed"] == "True"]
    with open(out / f"specificity_passed{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(passed)
    if not a.keep_tmp:
        shutil.rmtree(out / f"fs_tmp{tag}", ignore_errors=True)

    scored = [r for r in rows if r["passed"]]
    print(f"\npassed {len(passed)}/{len(scored)} "
          f"(no off-target hit at {a.tm_metric}-normalised TM >= {a.tm_cutoff}"
          + (f", e-value <= {a.max_evalue}" if a.max_evalue is not None else "") + ")")
    tms = sorted(float(r["best_tm"]) for r in scored if r["best_tm"])
    if tms:
        print(f"best off-target TM: min {tms[0]:.3f}  median "
              f"{tms[len(tms)//2]:.3f}  max {tms[-1]:.3f}")
    flagged = [r for r in scored if r["passed"] == "False" and r["best_alnlen"]]
    short = [r for r in flagged
             if r["query_res"] and int(r["best_alnlen"]) < 0.6 * int(r["query_res"])]
    if short:
        print(f"[WARN] {len(short)}/{len(flagged)} rejection(s) rest on an alignment "
              f"covering under 60% of the query. A partial alignment can still score "
              f"a high TM; compare best_alnlen with query_res before believing them. "
              f"(Judge these on coverage, not on best_evalue -- under "
              f"--alignment-type 1 that column is not a homology e-value.)")
    if a.exclude:
        print(f"excluded hit names containing: {a.exclude}")
    else:
        print("[WARN] no --exclude given. If the target is in this proteome, its own "
              "entry is the top hit for every design and everything will fail.")
    print(f"-> {out / ('specificity' + tag + '.csv')}")
    print(f"   (Foldseek DB cached at {db_dir}; reused by later runs and other targets)")


if __name__ == "__main__":
    main()
