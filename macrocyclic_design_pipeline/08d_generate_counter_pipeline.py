#!/usr/bin/env python3
"""
08d_generate_counter_pipeline.py

Writes the SLURM job for 08d_build_counter_complexes.py.

ONE CPU JOB WITH FORKED WORKERS, like step 8. The grafting is pure Python --
read a design, fit, write one complex per paralog -- so it is bound by the
per-design work and the file writing, not by any library. --workers N splits
the designs N ways inside the single job and the shard outputs are concatenated
when they finish, so what step 7 sees is one hits.tsv and one designs.csv.

No GPU and no container unless you pass --sif; 08d needs only numpy.

Mind the disk: a complex is the paralog plus the macrocycle, roughly 150 KB, so
5,606 designs x 12 paralogs is about 10 GB under <out-dir>/complexes. They are
regenerable from the alignment in minutes, so delete them once step 7 has
scored them.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

TEMPLATE = r"""#!/bin/bash
#SBATCH --job-name=mcy_graft
#SBATCH --partition=__QUEUE__
#SBATCH --output=__OUT__/logs/graft_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=__CPUS__
#SBATCH --mem=__MEM__
#SBATCH --time=__TIME__
#SBATCH --requeue

set -uo pipefail
OUT="__OUT__"
mkdir -p "${OUT}/logs"
echo "=== graft on $(hostname) ==="

run_one () {
    __RUNNER__ python3 -u "__SCRIPT_DIR__/08d_build_counter_complexes.py" \
        --hits-tsv "__HITS_TSV__" \
        --foldseek-hits "__FS_HITS__" \
        --proteome-dir "__PROTEOME__" \
        --out-dir "${OUT}" \
        --top-hits __TOPHITS__ \
        --tm-cutoff __TM__ \
        --tm-metric __TMMETRIC__ \
        --max-fit-rmsd __MAXRMSD__ \
        __DESIGNS_ARG__ __EXCLUDE_ARG__ __CHAIN_ARGS__ "$@"
}

NWORKERS=__NWORKERS__
if [ "${NWORKERS}" -eq 1 ]; then
    run_one
    rc=$?
else
    pids=""
    for w in $(seq 1 ${NWORKERS}); do
        echo "[*] worker ${w}/${NWORKERS}"
        run_one --shard ${w} --n-shards ${NWORKERS} &
        pids="${pids} $!"
    done
    rc=0
    for p in ${pids}; do wait "${p}" || rc=1; done

    if [ "${rc}" -eq 0 ]; then
        echo "[*] merging shard outputs"
        cat "${OUT}"/hits.shard*.tsv > "${OUT}/hits.tsv"
        { echo "design"; cat "${OUT}"/designs.shard*.csv | grep -v '^design$'; } \
            > "${OUT}/designs.csv"
        { head -1 "${OUT}/graft_report.shard1.csv"
          for f in "${OUT}"/graft_report.shard*.csv; do tail -n +2 "$f"; done
        } > "${OUT}/graft_report.csv"
        echo "[*] $(wc -l < "${OUT}/hits.tsv") complex(es) in ${OUT}/hits.tsv"
        rm -f "${OUT}"/hits.shard*.tsv "${OUT}"/designs.shard*.csv \
              "${OUT}"/graft_report.shard*.csv
    else
        echo "[!] a worker failed; shard files left in place, not merged"
    fi
fi

echo "=== graft done, rc=${rc} ==="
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


# Small enough to duplicate rather than import from the worker: importing that
# module pulls in numpy, which the login node need not have.
def env_short(path, env=("PIPE", "OUT", "SCRATCH", "HOME")):
    """Rewrite an absolute path back through whichever env var covers it.

    The generator resolves everything to absolute paths, which makes the
    commands it prints unreadable and un-pasteable into a runbook. If $PIPE or
    $OUT is set and covers the path, print that instead. Longest prefix wins.
    """
    import os
    p = str(path)
    best = ""
    name = None
    for key in env:
        v = os.environ.get(key, "").rstrip("/")
        if v and (p == v or p.startswith(v + "/")) and len(v) > len(best):
            best, name = v, key
    return f"${{{name}}}{p[len(best):]}" if name else p

def fill(t, m):
    for k, v in m.items():
        t = t.replace(f"__{k}__", str(v))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits-tsv", required=True)
    ap.add_argument("--foldseek-hits", required=True)
    ap.add_argument("--proteome-dir", required=True)
    ap.add_argument("--out-dir", required=True,
                    help="the target's root, e.g. <out>/08_specificity/Mcl1. "
                         "Results go in its counter/ subdirectory; pass the full "
                         "path or --no-subdir to override.")
    ap.add_argument("--no-subdir", action="store_true",
                    help="write straight into --out-dir, without the counter/ "
                         "subdirectory")
    ap.add_argument("--designs-csv", default=None)
    ap.add_argument("--exclude", nargs="*", default=[], metavar="STR")
    ap.add_argument("--top-hits", type=int, default=0)
    ap.add_argument("--tm-cutoff", type=float, default=0.5)
    ap.add_argument("--tm-metric", choices=("query", "target", "aln"), default="query")
    ap.add_argument("--max-fit-rmsd", type=float, default=5.0)
    ap.add_argument("--macrocycle-chain", default=None)
    ap.add_argument("--target-chain", default=None)
    ap.add_argument("--sif", default=None,
                    help="optional container; 08d needs only numpy")
    ap.add_argument("--workers", type=int, default=8,
                    help="forked processes inside the one job")
    ap.add_argument("--queue", default="gh-preempt-low")
    ap.add_argument("--bind-path", default="/net/nfs-bio")
    ap.add_argument("--cpus", type=int, default=None, help="default = --workers")
    ap.add_argument("--mem", default=None, help="default 2G x workers")
    ap.add_argument("--time", default="02:00:00")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    a.out_dir = apply_layout(a.out_dir, "counter", a.no_subdir)

    if a.workers < 1:
        sys.exit("--workers must be >= 1")
    for flag, val, kind in (("--hits-tsv", a.hits_tsv, "file"),
                            ("--foldseek-hits", a.foldseek_hits, "file"),
                            ("--designs-csv", a.designs_csv, "file"),
                            ("--proteome-dir", a.proteome_dir, "dir")):
        if val is None:
            continue
        p = Path(val)
        if (kind == "file" and not p.is_file()) or (kind == "dir" and not p.is_dir()):
            sys.exit(f"[FATAL] {flag}: no such {kind}: {p}")

    out = Path(a.out_dir).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    worker = SCRIPT_DIR / "08d_build_counter_complexes.py"
    if not worker.is_file():
        sys.exit(f"[FATAL] missing {worker}")

    cpus = a.cpus or a.workers
    mem = a.mem or f"{2 * a.workers}G"
    runner = (f'apptainer exec -B "{a.bind_path},{SCRIPT_DIR}" '
              f'"{Path(a.sif).resolve()}"') if a.sif else ""

    m = {
        "OUT": out, "QUEUE": a.queue, "CPUS": cpus, "MEM": mem, "TIME": a.time,
        "SCRIPT_DIR": SCRIPT_DIR, "RUNNER": runner, "NWORKERS": a.workers,
        "HITS_TSV": Path(a.hits_tsv).resolve(),
        "FS_HITS": Path(a.foldseek_hits).resolve(),
        "PROTEOME": Path(a.proteome_dir).resolve(),
        "TOPHITS": a.top_hits, "TM": a.tm_cutoff, "TMMETRIC": a.tm_metric,
        "MAXRMSD": a.max_fit_rmsd,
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
    slurm = out / "graft_step.slurm"
    slurm.write_text(fill(TEMPLATE, m))
    sp = out / "submit_graft.sh"
    sp.write_text(fill(SUBMIT, {"SLURM": slurm}))
    sp.chmod(0o755)
    (out / "graft_params.json").write_text(json.dumps(
        {"hits_tsv": str(Path(a.hits_tsv).resolve()),
         "foldseek_hits": str(Path(a.foldseek_hits).resolve()),
         "proteome_dir": str(Path(a.proteome_dir).resolve()),
         "designs_csv": a.designs_csv, "exclude": a.exclude,
         "top_hits": a.top_hits, "tm_cutoff": a.tm_cutoff,
         "tm_metric": a.tm_metric, "max_fit_rmsd": a.max_fit_rmsd,
         "workers": a.workers, "cpus": cpus, "sif": a.sif}, indent=2) + "\n")

    print("=" * 70)
    print(f"Paralogs            : {'all above TM ' + str(a.tm_cutoff) if not a.top_hits else 'top ' + str(a.top_hits)}")
    print(f"Job                 : ONE job, {a.workers} worker(s) "
          f"({cpus} cpus, {mem}, {a.time})"
          + ("  [in container]" if a.sif else "  [bare python3]"))
    if not a.exclude:
        print("[WARN] no --exclude: the target's own entry will be grafted onto "
              "itself.")
    # Write the rest of the chain out as a runnable script, with the paths
    # folded back through $PIPE / $OUT so it reads like the runbook.
    rosetta_gen = SCRIPT_DIR / "07_generate_rosetta_pipeline.py"
    merge = SCRIPT_DIR / "07b_merge_rosetta_csvs.py"
    gap = SCRIPT_DIR / "08e_counter_screen_gap.py"
    missing = [f.name for f in (rosetta_gen, merge, gap) if not f.is_file()]
    E, O = env_short, out
    # --designs-csv is normally step 7's own output on the target, which is
    # exactly what 08e needs as --target-csv.
    tgt_csv = (E(Path(a.designs_csv).resolve())
               if a.designs_csv and Path(a.designs_csv).name == "rosetta_metrics.csv"
               else "<07 out-dir>/rosetta_metrics.csv")
    sif = E(Path(a.sif).resolve()) if a.sif else \
        E(SCRIPT_DIR / "containers" / "rosetta_pyrosetta.sif")
    print(f"Launch              : bash {E(sp)}")
    if missing:
        print(f"[WARN] not found next to this script: {', '.join(missing)}")
    print("Then                :")
    print(f"  python {E(rosetta_gen)} \\")
    print(f"    --cboltz-out  {E(O)} \\")
    print(f"    --designs-csv {E(O)}/designs.csv \\")
    print(f"    --out-dir     {E(O)}/rosetta \\")
    print(f"    --rosetta-sif {sif} \\")
    print(f"    --engine pyrosetta --chunk-size 2000 --workers 55")
    print(f"  bash {E(O)}/rosetta/submit_rosetta.sh")
    print(f"  python {E(merge)} {E(O)}/rosetta")
    print(f"  python {E(gap)} \\")
    print(f"    --target-csv  {tgt_csv} \\")
    print(f"    --counter-csv {E(O)}/rosetta/rosetta_metrics.csv \\")
    print(f"    --out-dir     {E(O)}")
    print("=" * 70)
    if a.submit:
        subprocess.run(["bash", str(sp)], check=True)


if __name__ == "__main__":
    main()
