#!/usr/bin/env python3
"""
08_generate_specificity_pipeline.py

Writes the SLURM job for 08_specificity_filter.py. Foldseek wants a GPU, so
this must not be run on the login node.

ONE CPU JOB BY DEFAULT, and that is almost always the right shape.

Measured on the Mcl1 control (5,606 designs vs the 4,370-structure E. coli
proteome): an 8-task array on 32 cores each ran 61 s wall at 4.5% CPU
efficiency -- about 1.4 cores busy. Foldseek is not the bottleneck; the serial
Python that extracts each design's epitope from its PDB is. So:

  * Big core counts do nothing. 8 is plenty.
  * The GPU does even less: it accelerates the prefilter, while --alignment-type
    1 keeps TM-align on the CPU, and the whole search is seconds either way.
    --gpus > 0 still works (it builds and reuses a padded DB) and may pay off
    against a much larger proteome.
  * To go faster, parallelise the extraction, not the search: --workers N forks
    N processes inside the ONE job. --workers 8 --cpus 8 turns ~8 minutes of
    serial work into about one, without queueing eight separate jobs.

--n-shards > 1 writes a SLURM array instead, for when walltime or a preemptible
queue forces a split across nodes; 08b_merge_specificity_csvs.py stitches the
per-shard CSVs back together. Total shards = --n-shards x --workers.

THIS IS A CAMPAIGN-LEVEL GATE, NOT A PER-DESIGN FILTER.

    --query target     one query, the whole target chain, searched against the
                       host proteome with the target's own entry excluded. If
                       the target has close structural relatives there, every
                       design against it carries off-target risk and you need
                       counter-screens; if it has none, the campaign is clear.

Validated on Mcl1 vs the human proteome: the self-match scores query-TM 0.944
and the eight Bcl-2 paralogs land at 0.66-0.86, with background below 0.48 --
a clean gap at the 0.5 cutoff, and it correctly identifies the Bcl-xL/Bcl-2
selectivity problem that Mcl1 binders are known for.

--query epitope and --query macrocycle are RETIRED. Measured, not assumed: a
27-residue contact patch ranks the protein it was cut from 849th of 23,586.
The worker prints the full result if you ask for those modes.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

TEMPLATE = r"""#!/bin/bash
#SBATCH --job-name=mcy_specificity
#SBATCH --partition=__QUEUE__
#SBATCH --output=__OUT__/logs/specificity_%A___ARRAY_SUFFIX__.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=__CPUS__
#SBATCH --mem=__MEM__
#SBATCH --time=__TIME__
__GRES_LINE__
#SBATCH --requeue

set -uo pipefail
OUT="__OUT__"
mkdir -p "${OUT}/logs"
echo "=== specificity ${SLURM_ARRAY_TASK_ID:-single} on $(hostname) ==="
__NVIDIA_SMI__

run_one () {            # every extra argument is passed through to the worker
    apptainer exec __NV_FLAG__ -B "__BIND_PATH__,__SCRIPT_DIR__" "__SIF__" \
        python3 "__SCRIPT_DIR__/08_specificity_filter.py" \
        --hits-tsv "__HITS_TSV__" \
        --proteome-dir "__PROTEOME__" \
        --out-dir "${OUT}" \
        --query "__QUERY__" \
        --contact-cutoff __CONTACT__ \
        --tm-cutoff __TM__ \
        --tm-metric __TMMETRIC__ \
        --alignment-type __ALNTYPE__ \
        __GPU_ARG__ __EVALUE_ARG__ __DESIGNS_ARG__ __EXCLUDE_ARG__ __DB_ARG__ __FS_ARGS__ "$@"
}

NWORKERS=__NWORKERS__
TOTAL_SHARDS=__TOTAL_SHARDS__
THREADS_PER_WORKER=__THREADS_PER_WORKER__
TASK=${SLURM_ARRAY_TASK_ID:-1}

if [ "${TOTAL_SHARDS}" -eq 1 ]; then
    run_one --threads __CPUS__
    rc=$?
else
    # No DB pre-step is needed: the worker takes a lock file in the DB
    # directory, so whichever process gets there first builds it and the rest
    # wait. That covers workers forked here AND separate array tasks starting
    # against a cold cache.
    pids=""
    for w in $(seq 1 ${NWORKERS}); do
        SHARD=$(( (TASK - 1) * NWORKERS + w ))
        echo "[*] worker ${w}/${NWORKERS} -> shard ${SHARD}/${TOTAL_SHARDS}, ${THREADS_PER_WORKER} threads"
        run_one --threads ${THREADS_PER_WORKER} \
                --shard ${SHARD} --n-shards ${TOTAL_SHARDS} &
        pids="${pids} $!"
    done
    rc=0
    for p in ${pids}; do wait "${p}" || rc=1; done
fi

echo "=== specificity done, rc=${rc} ==="
exit ${rc}
"""

SUBMIT = r"""#!/bin/bash
# submit_specificity.sh [ARRAY_RANGE]
set -uo pipefail
__SUBMIT_BODY__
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
    ap.add_argument("--proteome-dir", required=True)
    ap.add_argument("--out-dir", required=True,
                    help="the target's root, e.g. <out>/08_specificity/Mcl1. "
                         "Results go in its target/ subdirectory; pass the full "
                         "path or --no-subdir to override.")
    ap.add_argument("--no-subdir", action="store_true",
                    help="write straight into --out-dir, without the target/ "
                         "subdirectory")
    ap.add_argument("--sif", required=True, help="foldseek container")
    ap.add_argument("--designs-csv", default=None)
    ap.add_argument("--query", choices=("epitope", "macrocycle", "target"),
                    default="target",
                    help="'target' (default) is the only validated mode. "
                         "'epitope'/'macrocycle' are RETIRED: a 27-residue patch "
                         "ranks its OWN parent protein 849th of 23,586. The worker "
                         "prints the full evidence if you ask for them anyway.")
    ap.add_argument("--contact-cutoff", type=float, default=5.0)
    ap.add_argument("--tm-cutoff", type=float, default=0.5)
    ap.add_argument("--tm-metric", choices=("query", "target", "aln", "max"),
                    default="query",
                    help="which TM-score the pass/fail decision uses. 'query' "
                         "(default) normalises by the query length, so a short "
                         "proteome entry matching a fragment of the query cannot "
                         "inflate the score. 'max' is the old behaviour.")
    ap.add_argument("--max-evalue", type=float, default=None,
                    help="drop hits above this Foldseek e-value before scoring. "
                         "ONLY meaningful with --alignment-type 2/3; under "
                         "TM-align (the default) the e-value column carries no "
                         "signal -- a verified self-match scored 6.3E-01 -- so "
                         "leave this unset and decide on --tm-cutoff.")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--db-dir", default=None)
    ap.add_argument("--alignment-type", type=int, default=1)
    ap.add_argument("--foldseek-args", default="")
    ap.add_argument("--n-shards", type=int, default=1,
                    help="1 (default) = a single job. >1 writes a SLURM array.")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent foldseek processes inside each job, sharing "
                         "the node's cores and the one GPU (~600 MiB of VRAM each). "
                         "Total shards = --n-shards x --workers. Only worth raising "
                         "if a single process leaves cores idle -- foldseek already "
                         "threads across queries, so N processes on the same cores "
                         "mostly just divides them.")
    ap.add_argument("--queue", default="gh-bio,gh-preempt-low")
    ap.add_argument("--bind-path", default="/net/nfs-bio")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=0,
                    help="0 (the default) writes a plain CPU job: no --gres, no --nv, "
                         "no --gpu. "
                         "Foldseek only uses the GPU for the prefilter; with "
                         "--alignment-type 1 the TM-align step is CPU-bound either "
                         "way, so 0 is a reasonable default on a busy GPU queue.")
    ap.add_argument("--mem", default="16G")
    ap.add_argument("--time", default="01:00:00")
    ap.add_argument("--max-concurrent", type=int, default=8)
    ap.add_argument("--no-sif-check", action="store_true")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    a.out_dir = apply_layout(a.out_dir, "target", a.no_subdir)

    out, prot = Path(a.out_dir).resolve(), Path(a.proteome_dir).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    n_prot = len(list(prot.glob("*.pdb"))) + len(list(prot.glob("*.pdb.gz")))
    if not n_prot:
        sys.exit(f"No .pdb/.pdb.gz under {prot}")
    worker = SCRIPT_DIR / "08_specificity_filter.py"
    if not worker.is_file():
        sys.exit(f"Missing {worker}")

    sif = str(Path(a.sif).resolve())
    if not a.no_sif_check:
        if not Path(sif).is_file():
            sys.exit(f"[FATAL] no such container: {sif}")
        try:
            probe = subprocess.run(["apptainer", "exec", sif, "sh", "-c",
                                    "command -v foldseek"],
                                   capture_output=True, text=True)
        except FileNotFoundError:
            print("[WARN] apptainer not on PATH here, so the container could not be "
                  "checked. Generating anyway; the job runs on a compute node where "
                  "it should be available.")
            probe = None
        if probe is not None:
            if probe.returncode != 0:
                tail = (probe.stderr or "").strip().splitlines()
                print(f"[FATAL] foldseek not on PATH inside {sif}")
                if tail:
                    print(f"        {tail[-1]}")
                print("        (--no-sif-check skips this check.)")
                sys.exit(1)
            print(f"[*] foldseek: {probe.stdout.strip()} (in the image)")

    if a.query == "target":
        if a.n_shards != 1 or a.workers != 1:
            print("[*] --query target is a single shared query; "
                  "forcing --n-shards 1 --workers 1")
        a.n_shards = 1
        a.workers = 1

    if a.workers < 1:
        sys.exit("--workers must be >= 1")
    arrayed = a.n_shards > 1
    total_shards = a.n_shards * a.workers
    threads_per_worker = max(1, a.cpus // a.workers)
    use_gpu = a.gpus > 0
    m = {
        "GRES_LINE": f"#SBATCH --gres=gpu:{a.gpus}" if use_gpu
                     else "# (no GPU requested: --gpus 0)",
        "NV_FLAG": "--nv" if use_gpu else "",
        "NWORKERS": a.workers, "TOTAL_SHARDS": total_shards,
        "THREADS_PER_WORKER": threads_per_worker,
        "GPU_ARG": "--gpu" if use_gpu else "",
        "NVIDIA_SMI": ('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader '
                       '2>/dev/null || echo "[WARN] no GPU visible; Foldseek will fall '
                       'back to CPU"') if use_gpu else 'echo "CPU job (--gpus 0)"',
        "OUT": out, "QUEUE": a.queue, "CPUS": a.cpus, "GPUS": a.gpus, "MEM": a.mem,
        "TIME": a.time, "BIND_PATH": a.bind_path, "SCRIPT_DIR": SCRIPT_DIR, "SIF": sif,
        "HITS_TSV": Path(a.hits_tsv).resolve(), "PROTEOME": prot, "QUERY": a.query,
        "CONTACT": a.contact_cutoff, "TM": a.tm_cutoff, "ALNTYPE": a.alignment_type,
        "TMMETRIC": a.tm_metric,
        "EVALUE_ARG": f"--max-evalue {a.max_evalue}" if a.max_evalue is not None else "",
        "ARRAY_SUFFIX": "%a" if arrayed else "0",
        "DESIGNS_ARG": f'--designs-csv "{Path(a.designs_csv).resolve()}"' if a.designs_csv else "",
        "EXCLUDE_ARG": ("--exclude " + " ".join(f'"{x}"' for x in a.exclude)) if a.exclude else "",
        "DB_ARG": f'--db-dir "{Path(a.db_dir).resolve()}"' if a.db_dir else "",
        "FS_ARGS": f'--foldseek-args "{a.foldseek_args}"' if a.foldseek_args else "",
    }
    body = fill(TEMPLATE, m)
    (out / "specificity_step.slurm").write_text(body)

    sub_body = (f'sbatch --array=${{1:-1-{a.n_shards}}}%{a.max_concurrent} '
                f'"{out}/specificity_step.slurm"') if arrayed else \
               f'sbatch "{out}/specificity_step.slurm"'
    sp = out / "submit_specificity.sh"
    sp.write_text(fill(SUBMIT, {"SUBMIT_BODY": sub_body}))
    sp.chmod(0o755)

    (out / "params.json").write_text(json.dumps(
        {"hits_tsv": str(Path(a.hits_tsv).resolve()), "proteome_dir": str(prot),
         "n_proteome": n_prot, "designs_csv": a.designs_csv, "query": a.query,
         "contact_cutoff": a.contact_cutoff, "tm_cutoff": a.tm_cutoff,
         "tm_metric": a.tm_metric, "max_evalue": a.max_evalue,
         "exclude": a.exclude, "alignment_type": a.alignment_type,
         "foldseek_args": a.foldseek_args, "n_shards": a.n_shards,
         "workers": a.workers, "total_shards": total_shards,
         "threads_per_worker": threads_per_worker,
         "cpus": a.cpus, "gpus": a.gpus, "gpu": use_gpu, "sif": sif}, indent=2) + "\n")

    print("=" * 70)
    print(f"Proteome            : {prot}  ({n_prot} structures)")
    print(f"Query               : {a.query}"
          + ("  (one shared query for the whole set)" if a.query == "target" else ""))
    print(f"Jobs                : {'array of ' + str(a.n_shards) + ' tasks' if arrayed else 'ONE job'}"
          f"  ({a.cpus} cpus, {a.gpus} gpu, {a.mem}, {a.time})")
    print(f"Workers per job     : {a.workers}"
          + (f"  ({threads_per_worker} threads each, {total_shards} shards total)"
             if a.workers > 1 else ""))
    # Each foldseek process holds its own copy of the DB index, so memory
    # scales with --workers, not with --cpus. An under-provisioned job dies by
    # OOM mid-search ("Killed / Kmer matching step died"), which is an
    # expensive way to find out.
    try:
        mem_gb = float(str(a.mem).rstrip("Gg"))
    except ValueError:
        mem_gb = None
    if mem_gb is not None:
        per_worker = mem_gb / a.workers
        need = max(4.0, n_prot / 1500.0)      # ~16G for a 23.6k-structure proteome
        print(f"Memory              : {mem_gb:.0f}G total, {per_worker:.1f}G per "
              f"worker (want >= {need:.0f}G for {n_prot} structures)")
        if per_worker < need:
            print(f"[WARN] {per_worker:.1f}G per worker is likely too little. Each "
                  f"worker builds its own index of all {n_prot} structures; too "
                  f"little memory shows up as 'Killed' / 'Kmer matching step died'. "
                  f"Raise --mem to {need * a.workers:.0f}G or drop --workers.")
    if a.workers > 1 and threads_per_worker * a.workers < a.cpus:
        print(f"[WARN] {a.cpus} cpus / {a.workers} workers leaves "
              f"{a.cpus - threads_per_worker * a.workers} core(s) unused.")
    print(f"Foldseek prefilter  : {'GPU (padded DB built/reused beside the DB)' if use_gpu else 'CPU'}"
          + ("; TM-align stays on CPU" if a.alignment_type == 1 else ""))
    print(f"Decision            : {a.tm_metric}-normalised TM > {a.tm_cutoff} = too similar"
          + (f", hits with e-value > {a.max_evalue} ignored" if a.max_evalue is not None
             else ""))
    if a.max_evalue is not None and a.alignment_type == 1:
        print("[WARN] --max-evalue under --alignment-type 1: Foldseek's e-value "
              "column is not a homology e-value there. A verified Mcl1 self-match "
              "(query-TM 0.944) scored 6.3E-01, so this threshold can delete true "
              "hits. Decide on --tm-cutoff alone.")
    if not a.exclude:
        print("[WARN] no --exclude: if the target is in this proteome, its own entry is")
        print("       the top hit for every design and nothing will pass.")
    print(f"Launch              : bash {sp}")
    print(f"Then                : python {SCRIPT_DIR}/08b_merge_specificity_csvs.py {out}"
          if total_shards > 1 else f"Result              : {out}/specificity.csv")
    print("=" * 70)
    if a.submit:
        subprocess.run(["bash", str(sp)], check=True)


if __name__ == "__main__":
    main()
