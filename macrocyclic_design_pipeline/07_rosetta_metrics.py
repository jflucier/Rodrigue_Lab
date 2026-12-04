#!/usr/bin/env python3
"""
07_rosetta_metrics.py

Worker for step 07. Not run by hand -- 07_generate_rosetta_pipeline.py calls it
from inside the Rosetta container on each SLURM array task.

Runs interface_metrics.xml over every design in a jobs TSV and writes one CSV
row per design: ddG, SAP, CMS. This COMPUTES metrics, it does not filter --
cutoffs are applied later, in 07b_merge_rosetta_csvs.py, so the full score
distribution is kept (the paper picks its cutoffs off those distributions,
Supplementary Fig. 4).

Jobs TSV: design<TAB>pdb_path (the columns 07_generate_rosetta_pipeline.py
writes into candidates.tsv).

CHAIN DETECTION. interface_metrics.xml takes its two chains as script_vars
rather than hard-coding them, because the pipeline's two sources of complexes
disagree: step-03 design models are macrocycle=A / target=B, while
AfCycDesign predictions are target=A / macrocycle=B (Methods 2.3 runs with
binder_chain='B'). For each structure the SHORTER protein chain is taken as
the macrocycle -- the same rule 02b_normalize_chains.py uses, and safe here
because a macrocycle is 8-18 residues against a target of 70-300+. The
detected letters go into the CSV so the choice is auditable, and
--macrocycle-chain / --target-chain override the detection.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

COLS = ["design", "ddg", "sap", "cms", "total_score", "macro_chain", "target_chain",
        "macro_len", "target_len", "seconds", "pdb", "error"]

MAX_MACROCYCLE_LEN = 40     # a macrocycle is 8-18 residues; well past this and the
                            # shorter-chain rule is probably picking the wrong chain

# score.sc column -> output column. Rosetta names a filter's column after the
# filter, and a SimpleMetric's after the metric, so these follow the names in
# interface_metrics.xml.
WANT = {"ddg": "ddg", "sap_score": "sap", "contact_molecular_surface": "cms",
        "total_score": "total_score"}


def resolve_binary(name):
    """Find the rosetta_scripts binary, or raise with what IS available.

    A missing binary is a container problem, not a per-design problem: without
    this the same FileNotFoundError is reported once per design and the real
    cause (wrong name, wrong path, not copied into a multistage image) is
    buried in hundreds of identical warnings."""
    if "/" in name:
        p = Path(name)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    else:
        hit = shutil.which(name)
        if hit:
            return hit
    found = []
    for d in ("/opt/rosetta/source/bin", "/opt/rosetta/source/bin/bin", "/opt/rosetta/bin",
              "/usr/local/bin", "/opt/rosetta"):
        dp = Path(d)
        if dp.is_dir():
            found += [str(f) for f in sorted(dp.glob("rosetta_scripts*")) if f.is_file()]
    for d in os.environ.get("PATH", "").split(":"):
        if d and Path(d).is_dir():
            found += [str(f) for f in sorted(Path(d).glob("rosetta_scripts*")) if f.is_file()]
    found = sorted(set(found))
    msg = [f"rosetta_scripts binary not found: {name!r}"]
    if found:
        msg.append("Binaries that ARE present (pass one via --rosetta-bin):")
        msg += [f"    {f}" for f in found[:10]]
    else:
        msg.append("No rosetta_scripts* found in the usual places. Check the container: "
                   "apptainer exec <sif> find /opt -maxdepth 6 -name 'rosetta_scripts*'")
        msg.append("A multistage build can silently omit it, and a scons build with clang "
                   "names it .linuxclangrelease rather than .linuxgccrelease.")
    raise SystemExit("[FATAL] " + "\n          ".join(msg))


def chain_lengths(pdb: Path):
    """Residue count per chain, from ATOM records only (order preserved)."""
    seen, order = {}, []
    for line in pdb.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        ch = line[21]
        res = line[22:27]            # resSeq + iCode
        if ch not in seen:
            seen[ch] = set()
            order.append(ch)
        seen[ch].add(res)
    return [(ch, len(seen[ch])) for ch in order]


def detect_chains(pdb: Path, forced_macro=None, forced_target=None):
    """Return (macro_chain, target_chain, macro_len, target_len)."""
    lens = chain_lengths(pdb)
    if forced_macro and forced_target:
        d = dict(lens)
        if forced_macro not in d or forced_target not in d:
            raise RuntimeError(f"forced chains {forced_macro}/{forced_target} not in "
                               f"{pdb.name} (has {[c for c, _ in lens]})")
        return forced_macro, forced_target, d[forced_macro], d[forced_target]
    if len(lens) != 2:
        raise RuntimeError(f"expected exactly 2 protein chains, found "
                           f"{[(c, n) for c, n in lens]}")
    (c1, n1), (c2, n2) = lens
    (mc, ml), (tc, tl) = ((c1, n1), (c2, n2)) if n1 <= n2 else ((c2, n2), (c1, n1))
    if ml > MAX_MACROCYCLE_LEN:
        raise RuntimeError(f"shorter chain {mc} has {ml} residues, more than "
                           f"{MAX_MACROCYCLE_LEN}: refusing to guess which chain is the "
                           f"macrocycle -- pass --macrocycle-chain/--target-chain")
    if ml == tl:
        raise RuntimeError(f"both chains have {ml} residues: cannot tell them apart, "
                           f"pass --macrocycle-chain/--target-chain")
    return mc, tc, ml, tl


def parse_score_file(path: Path):
    """Pull the metric columns out of a Rosetta score.sc. Returns a dict of
    output column -> float. Raises if the file has no usable SCORE line."""
    lines = [l for l in path.read_text().splitlines() if l.startswith("SCORE:")]
    if not lines:
        raise RuntimeError("no SCORE: lines")
    header = next((l for l in lines if "total_score" in l and "description" in l), None)
    if header is None:
        raise RuntimeError("no SCORE: header line")
    cols = header.split()[1:]
    data = [l for l in lines if l is not header and "total_score" not in l]
    if not data:
        raise RuntimeError("header but no data row")
    vals = data[-1].split()[1:]
    row = dict(zip(cols, vals))
    out, missing = {}, []
    for src, dst in WANT.items():
        hit = row.get(src)
        if hit is None:                       # tolerate case/suffix drift
            k = next((k for k in row if k.lower() == src.lower()), None)
            hit = row.get(k) if k else None
        if hit is None:
            missing.append(src)
            continue
        try:
            out[dst] = float(hit)
        except ValueError:
            missing.append(src)
    if missing:
        raise RuntimeError(f"missing/unparsable column(s) {missing}; "
                           f"score.sc had {sorted(row)}")
    return out


def run_one(a, design, pdb, macro, targ):
    work = Path(a.work_dir) / design
    score = work / "score.sc"
    if score.is_file():                        # resume
        try:
            return parse_score_file(score), 0.0
        except RuntimeError:
            shutil.rmtree(work, ignore_errors=True)
    tmp = Path(a.work_dir) / (design + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = [a.rosetta_bin,
           "-parser:protocol", str(Path(a.xml).resolve()),
           "-in:file:s", str(pdb),
           "-nstruct", "1",
           "-out:path:all", str(tmp),
           "-out:file:scorefile", "score.sc",
           "-parser:script_vars", f"macro_chain={macro}", f"target_chain={targ}",
           "-overwrite"]
    if a.nooutput:
        cmd.append("-out:nooutput")
    cmd += a.extra_flags.split()
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
    dt = time.time() - t0
    sc = tmp / "score.sc"
    if not sc.is_file():
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError(f"rosetta exit {p.returncode}, no score.sc: {' | '.join(tail)}")
    metrics = parse_score_file(sc)
    shutil.rmtree(work, ignore_errors=True)
    os.replace(tmp, work)
    return metrics, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs-tsv", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--xml", required=True, help="interface_metrics.xml")
    ap.add_argument("--rosetta-bin", default="rosetta_scripts.linuxgccrelease")
    ap.add_argument("--extra-flags", default="-beta_nov16",
                    help="extra rosetta_scripts flags. -beta_nov16 is REQUIRED: the XML's "
                         "score functions are beta_nov16 / beta_nov16_cart and Rosetta "
                         "will not apply those corrections without it.")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per design")
    ap.add_argument("--nooutput", action="store_true",
                    help="-out:nooutput: skip writing the minimized PDBs")
    ap.add_argument("--macrocycle-chain", default=None,
                    help="override chain detection (default: the shorter chain)")
    ap.add_argument("--target-chain", default=None)
    a = ap.parse_args()

    a.rosetta_bin = resolve_binary(a.rosetta_bin)      # fail once, before the loop
    print(f"[*] rosetta_scripts: {a.rosetta_bin}", flush=True)
    db = os.environ.get("ROSETTA3_DB")
    if db and not Path(db).is_dir():
        print(f"[WARN] ROSETTA3_DB={db} does not exist in this container; Rosetta will "
              f"fail to find its database.", flush=True)

    jobs = []
    for line in Path(a.jobs_tsv).read_text().splitlines():
        if line.strip():
            parts = line.split("\t")
            jobs.append((parts[0], parts[1]))
    Path(a.work_dir).mkdir(parents=True, exist_ok=True)

    rows, n_ok = [], 0
    for i, (design, pdb) in enumerate(jobs, 1):
        row = {c: "" for c in COLS}
        row["design"], row["pdb"] = design, pdb
        try:
            if not Path(pdb).is_file():
                raise RuntimeError(f"input PDB not found: {pdb}")
            macro, targ, ml, tl = detect_chains(Path(pdb), a.macrocycle_chain, a.target_chain)
            row.update(macro_chain=macro, target_chain=targ,
                       macro_len=str(ml), target_len=str(tl))
            metrics, dt = run_one(a, design, pdb, macro, targ)
            row.update({k: f"{v:.4f}" for k, v in metrics.items()})
            row["seconds"] = f"{dt:.1f}"
            n_ok += 1
        except subprocess.TimeoutExpired:
            row["error"] = f"timeout after {a.timeout}s"
        except Exception as e:                       # noqa: BLE001 - row carries the reason
            row["error"] = str(e)[:300]
        if row["error"]:
            print(f"[WARN] {design}: {row['error']}", flush=True)
        rows.append(row)
        if i % 10 == 0 or i == len(jobs):
            print(f"[*] {i}/{len(jobs)} done ({n_ok} scored)", flush=True)

    with open(a.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    chains = {(r["macro_chain"], r["target_chain"]) for r in rows if r["macro_chain"]}
    if len(chains) > 1:
        print(f"[WARN] mixed chain assignments across this shard: {sorted(chains)}. "
              f"That is fine if the inputs come from different sources, but check it.")
    elif chains:
        mc, tc = chains.pop()
        print(f"[*] macrocycle = chain {mc}, target = chain {tc}")
    print(f"[*] wrote {a.out_csv}: {n_ok}/{len(rows)} scored")
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
