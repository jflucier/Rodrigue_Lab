#!/usr/bin/env python3
"""
08c_generate_conservation_pipeline.py

Writes the SLURM job for 08c_epitope_conservation.py, so the conservation pass
submits like every other stage instead of needing an interactive session.

ONE SMALL CPU JOB. No GPU, no Foldseek, and no container unless you pass one:
the worker and the step-8 module it imports are stdlib-only Python. The cost is
one PDB read and one contact scan per design -- roughly a minute per 1,000
designs on a single core, so the full Mcl1 set (7,987) is about 8 minutes.
Restricted to a selection (--designs-csv) it is seconds.

Run after 08_generate_specificity_pipeline.py --query target has finished; this
reads its foldseek_hits.tsv.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

TEMPLATE = r"""#!/bin/bash
#SBATCH --job-name=mcy_conservation
#SBATCH --partition=__QUEUE__
#SBATCH --output=__OUT__/logs/conservation_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=__CPUS__
#SBATCH --mem=__MEM__
#SBATCH --time=__TIME__
#SBATCH --requeue

set -uo pipefail
OUT="__OUT__"
mkdir -p "${OUT}/logs"
echo "=== epitope conservation on $(hostname) ==="

# -u: without it Python block-buffers stdout when it is a file, so a
# tail -f on this log shows nothing until the job ends.
__RUNNER__ python3 -u "__SCRIPT_DIR__/08c_epitope_conservation.py" \
    --hits-tsv "__HITS_TSV__" \
    --foldseek-hits "__FS_HITS__" \
    --out-dir "${OUT}" \
    --contact-cutoff __CONTACT__ \
    --tm-cutoff __TM__ \
    --tm-metric __TMMETRIC__ \
    --identity-cutoff __IDENT__ \
    --max-hits __MAXHITS__ \
    __DESIGNS_ARG__ __EXCLUDE_ARG__ __CHAIN_ARGS__
rc=$?
echo "=== conservation done, rc=${rc} ==="
exit ${rc}
"""

SUBMIT = """#!/bin/bash
set -uo pipefail
sbatch "__SLURM__"
"""



def apply_layout(out_dir: str, leaf: str, disabled: bool):
    """Put results under <out-dir>/<leaf> unless they already are.

    Step 8 writes everything under one root per target:
        08_specificity/<target>/target    the Foldseek search (+ 8c)
        08_specificity/<target>/counter   the grafts and their scoring
    so --out-dir names the target, not the stage. Passing the full path
    (.../Mcl1/target) works too, and --no-subdir opts out entirely.
    """
    from pathlib import Path as _P
    p = _P(out_dir)
    if disabled or p.name == leaf:
        return str(p)
    return str(p / leaf)

def fill(t, m):
    for k, v in m.items():
        t = t.replace(f"__{k}__", str(v))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits-tsv", required=True)
    ap.add_argument("--foldseek-hits", required=True,
                    help="foldseek_hits.tsv from step 8 --query target")
    ap.add_argument("--out-dir", required=True,
                    help="the target's root, e.g. <out>/08_specificity/Mcl1. "
                         "Results go in its target/ subdirectory; pass the full "
                         "path or --no-subdir to override.")
    ap.add_argument("--no-subdir", action="store_true",
                    help="write straight into --out-dir, without the target/ "
                         "subdirectory")
    ap.add_argument("--designs-csv", default=None)
    ap.add_argument("--exclude", nargs="*", default=[], metavar="STR",
                    help="the target's own accession. Never its paralogs.")
    ap.add_argument("--contact-cutoff", type=float, default=5.0)
    ap.add_argument("--tm-cutoff", type=float, default=0.5)
    ap.add_argument("--tm-metric", choices=("query", "target", "aln"),
                    default="query")
    ap.add_argument("--identity-cutoff", type=float, default=0.5)
    ap.add_argument("--max-hits", type=int, default=25)
    ap.add_argument("--macrocycle-chain", default=None)
    ap.add_argument("--target-chain", default=None)
    ap.add_argument("--sif", default=None,
                    help="optional container. The worker is stdlib-only, so this "
                         "is only for sites that require every step to run in an "
                         "image.")
    ap.add_argument("--queue", default="gh-bio,gh-preempt-low")
    ap.add_argument("--bind-path", default="/net/nfs-bio")
    ap.add_argument("--cpus", type=int, default=1,
                    help="the worker is single-threaded; more cores do nothing")
    ap.add_argument("--mem", default="4G")
    ap.add_argument("--time", default="01:00:00")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    a.out_dir = apply_layout(a.out_dir, "target", a.no_subdir)

    out = Path(a.out_dir).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)

    # This generator and its worker both live in QC/, but the step-8 module
    # they depend on does not -- the step-8 array needs it in the root. So the
    # two are resolved independently: each is looked for beside us, then up.
    def _find(name):
        for d in (SCRIPT_DIR, SCRIPT_DIR.parent):
            if (d / name).is_file():
                return d / name
        sys.exit(f"[FATAL] missing {name}\n"
                 f"        Looked in {SCRIPT_DIR} and {SCRIPT_DIR.parent}.")

    worker = _find("08c_epitope_conservation.py")
    dep = _find("08_specificity_filter.py")
    # Both directories are bound into the container, since the two can differ.
    code_dirs = sorted({str(worker.parent), str(dep.parent)})

    fs_hits = Path(a.foldseek_hits).resolve()
    if not fs_hits.is_file():
        sys.exit(f"[FATAL] no such file: {fs_hits}\n"
                 f"        Run step 8 with --query target first.")
    # Catch the stale-format case here rather than after the job has queued.
    first = ""
    with open(fs_hits) as fh:
        for line in fh:
            first = line
            break
    n_col = len(first.rstrip("\n").split("\t")) if first else 0
    if first and n_col < 13:
        sys.exit(f"[FATAL] {fs_hits} has {n_col} columns, not 13: it was written "
                 f"before the alignment fields were added to step 8, and the "
                 f"conservation pass needs them. Re-run the target search "
                 f"(seconds -- the DB is cached) and try again.")
    if not first:
        print(f"[WARN] {fs_hits} is empty: step 8 found no proteome hit at all. "
              f"The job will run and report nothing to check, which is a valid "
              f"result.")

    runner = (f'apptainer exec -B "{a.bind_path},{",".join(code_dirs)}" '
              f'"{Path(a.sif).resolve()}"') if a.sif else ""

    m = {
        "OUT": out, "QUEUE": a.queue, "CPUS": a.cpus, "MEM": a.mem, "TIME": a.time,
        "SCRIPT_DIR": worker.parent, "RUNNER": runner,
        "HITS_TSV": Path(a.hits_tsv).resolve(), "FS_HITS": fs_hits,
        "CONTACT": a.contact_cutoff, "TM": a.tm_cutoff, "TMMETRIC": a.tm_metric,
        "IDENT": a.identity_cutoff, "MAXHITS": a.max_hits,
        "DESIGNS_ARG": f'--designs-csv "{Path(a.designs_csv).resolve()}"'
                       if a.designs_csv else "",
        "EXCLUDE_ARG": ("--exclude " + " ".join(f'"{x}"' for x in a.exclude))
                       if a.exclude else "",
        "CHAIN_ARGS": " ".join(
            x for x in (f'--macrocycle-chain "{a.macrocycle_chain}"'
                        if a.macrocycle_chain else "",
                        f'--target-chain "{a.target_chain}"'
                        if a.target_chain else "") if x),
    }
    slurm = out / "conservation_step.slurm"
    slurm.write_text(fill(TEMPLATE, m))
    sp = out / "submit_conservation.sh"
    sp.write_text(fill(SUBMIT, {"SLURM": slurm}))
    sp.chmod(0o755)

    (out / "conservation_params.json").write_text(json.dumps(
        {"hits_tsv": str(Path(a.hits_tsv).resolve()), "foldseek_hits": str(fs_hits),
         "designs_csv": a.designs_csv, "exclude": a.exclude,
         "contact_cutoff": a.contact_cutoff, "tm_cutoff": a.tm_cutoff,
         "tm_metric": a.tm_metric, "identity_cutoff": a.identity_cutoff,
         "max_hits": a.max_hits, "cpus": a.cpus, "sif": a.sif}, indent=2) + "\n")

    print("=" * 70)
    print(f"Foldseek hits       : {fs_hits}")
    print(f"Designs             : {a.designs_csv or 'all in ' + str(Path(a.hits_tsv).name)}")
    print(f"Decision            : epitope >= {a.identity_cutoff:.0%} identical in a "
          f"hit at {a.tm_metric}-TM >= {a.tm_cutoff} -> flagged")
    print(f"Job                 : ONE cpu job ({a.cpus} cpu, {a.mem}, {a.time})"
          + ("  [in container]" if a.sif else "  [bare python3]"))
    if not a.exclude:
        print("[WARN] no --exclude: if the target is in this proteome, its own entry")
        print("       is a hit and every epitope residue looks 'conserved' in it.")
    print(f"Launch              : bash {sp}")
    print(f"Result              : {out}/epitope_conservation.csv")
    print(f"                      {out}/epitope_conservation_by_design.csv")
    print("=" * 70)
    if a.submit:
        subprocess.run(["bash", str(sp)], check=True)


if __name__ == "__main__":
    main()
