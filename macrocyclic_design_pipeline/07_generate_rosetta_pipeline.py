#!/usr/bin/env python3
"""
07_generate_rosetta_pipeline.py

Step 07: Rosetta physics-based interface metrics (Supplementary Methods 2.4 of
Rettie, Juergens, Adebomi et al., Nat Chem Biol 2025) over a hit list from
step 05/06.

This is a MEASUREMENT step, not a filter. It computes ddG, SAP and CMS for
every design and keeps the whole distribution; cutoffs are applied afterwards
by 07b_merge_rosetta_csvs.py, which is also where the paper's two-list
selection (Rosetta metrics OR iPAE) lives. The paper chose its cutoffs by
looking at these distributions per target (Supplementary Fig. 4), so filtering
here would throw away what you need to pick them.

Workflow:
  1. python 07_generate_rosetta_pipeline.py --designs-csv <hit list> \
         --cboltz-out <05 out> --out-dir <07 out> --rosetta-sif ... [--submit]
  2. bash <out-dir>/submit_rosetta.sh [TASK_RANGE]
  3. python 07b_merge_rosetta_csvs.py <out-dir> --expected-tasks T

CPU ONLY -- unlike steps 4-6 this asks for no GPU, so send it to a CPU
partition. Rosetta ddG with repeats=5 takes minutes per design; size
--chunk-size and --time from a --max-designs 20 smoke test before committing
to the full list.

Which structures get scored (--pdb-source):
  design      (default) the relaxed, cyclized design model from step 03, as
              recorded in <05 out>/hits.tsv. These are the "designed target
              macrocycle complexes" of Methods 2.4: already FastRelaxed with
              PeptideCyclizeMover, so Rosetta's minimizer starts from a sane
              structure and ddG is measured on the thing you would synthesize.
  prediction  the AfCycDesign predicted complex instead. Scores the predicted
              binding mode rather than the design model; the predictions are
              not Rosetta-relaxed, so expect different (usually worse) ddG.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

ROSETTA_TEMPLATE = r"""#!/bin/bash
#SBATCH --job-name=mcy_rosetta
#SBATCH --partition=__QUEUE__
#SBATCH --output=__OUT__/logs/rosetta_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=__CPUS__
#SBATCH --mem=__MEM__
#SBATCH --time=__TIME__
#SBATCH --requeue

set -uo pipefail
OUT="__OUT__"
LIST="${OUT}/candidates.tsv"
CHUNK=__CHUNK__
W=__WORKERS__
TID=${SLURM_ARRAY_TASK_ID}
WORK="${OUT}/rosetta_work"
mkdir -p "${WORK}"

TOTAL=$(wc -l < "${LIST}")
START=$(( (TID - 1) * CHUNK + 1 ))
END=$(( TID * CHUNK ))
[ "${END}" -gt "${TOTAL}" ] && END=${TOTAL}
[ "${START}" -gt "${TOTAL}" ] && { echo "nothing to do"; exit 0; }

JOBS="${OUT}/logs/rosetta_task${TID}.tsv"
sed -n "${START},${END}p" "${LIST}" > "${JOBS}"
N_JOBS=$(wc -l < "${JOBS}")
[ "${W}" -gt "${N_JOBS}" ] && W=${N_JOBS}
echo "=== Rosetta task ${TID}: entries ${START}-${END} (${N_JOBS}) on $(hostname), ${W} worker(s) ==="

# Rosetta is single-threaded; parallelism is one process per design.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_shard () {   # $1 shard tsv  $2 shard index
    apptainer exec -B "__BIND_PATH__,__SCRIPT_DIR__" "__ROSETTA_SIF__" \
        __ROSETTA_PYTHON__ "__SCRIPT_DIR__/07_rosetta_metrics.py" \
        --jobs-tsv "$1" --out-csv "${OUT}/logs/rosetta_task${TID}.shard$2.csv" \
        --work-dir "${WORK}" --xml "__XML__" \
        --engine "__ENGINE__" --rosetta-bin "__ROSETTA_BIN__" --extra-flags="__EXTRA_FLAGS__" \
        --timeout __TIMEOUT__ __NOOUTPUT__ < /dev/null
}

if [ "${W}" -le 1 ]; then
    run_shard "${JOBS}" 0 2>&1
else
    PIDS=()
    for (( k=0; k<W; k++ )); do
        awk -v n="${W}" -v k="${k}" '(NR-1)%n==k' "${JOBS}" > "${OUT}/logs/rosetta_task${TID}.shard${k}.tsv"
        run_shard "${OUT}/logs/rosetta_task${TID}.shard${k}.tsv" "${k}" \
            > "${OUT}/logs/rosetta_task${TID}.shard${k}.log" 2>&1 &
        PIDS+=($!)
    done
    for k in "${!PIDS[@]}"; do
        wait "${PIDS[$k]}" || echo "[WARN] worker ${k} exited non-zero"
        echo "----- worker ${k} log (tail) -----"; tail -n 20 "${OUT}/logs/rosetta_task${TID}.shard${k}.log"
    done
fi

# stitch this task's shard CSVs into one task CSV (header once)
TASK_CSV="${OUT}/logs/rosetta_task${TID}.csv"
FIRST=1
: > "${TASK_CSV}"
for f in "${OUT}/logs/rosetta_task${TID}".shard*.csv; do
    [ -s "$f" ] || continue
    if [ "${FIRST}" -eq 1 ]; then cat "$f" >> "${TASK_CSV}"; FIRST=0
    else tail -n +2 "$f" >> "${TASK_CSV}"; fi
done
if [ ! -s "${TASK_CSV}" ]; then
    echo "[ERROR] task ${TID}: no shard CSVs produced"; exit 1
fi
rm -f "${OUT}/logs/rosetta_task${TID}".shard*.tsv "${OUT}/logs/rosetta_task${TID}".shard*.csv
N=$(( $(wc -l < "${TASK_CSV}") - 1 ))
echo "[*] task ${TID}: ${N} row(s) -> ${TASK_CSV}"
rm -f "${JOBS}"
"""

SUBMIT_TEMPLATE = r"""#!/bin/bash
# submit_rosetta.sh [TASK_RANGE]   e.g. bash submit_rosetta.sh 1-1   (default: all)
set -uo pipefail
RANGE="${1:-1-__N_TASKS__}"
sbatch --array=${RANGE}%__MAX_CONC__ "__OUT__/rosetta_step.slurm"
"""


def fill(t, m):
    for k, v in m.items():
        t = t.replace(f"__{k}__", str(v))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", required=True,
                    help="hit list with a 'design' column: <05 out>/consensus_hits.csv, "
                         "or <06 out>/final_consensus_hits.csv, or "
                         "final_unique_sequences.csv to score one design per sequence "
                         "(cheaper, but note ddG depends on the structure, so two designs "
                         "sharing a sequence are not interchangeable here)")
    ap.add_argument("--cboltz-out", required=True, help="05 output dir (for hits.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rosetta-sif", required=True)
    ap.add_argument("--xml", default=None,
                    help="default: interface_metrics.xml beside this script")
    ap.add_argument("--pdb-source", choices=("design", "prediction"), default="design",
                    help="see the module docstring")
    ap.add_argument("--afcyc-pred-dir", default=None,
                    help="required with --pdb-source prediction")
    ap.add_argument("--engine", choices=("binary", "pyrosetta"), default="binary",
                    help="binary: rosetta_scripts (default). pyrosetta: run the XML "
                         "in-process via XmlObjects -- needs no rosetta_scripts binary, "
                         "useful when the container's is unusable.")
    ap.add_argument("--rosetta-bin", default="rosetta_scripts.linuxgccrelease",
                    help="binary name inside the container; the from-source scons build "
                         "in rosetta_pyrosetta_build.def has no '.default' infix")
    ap.add_argument("--rosetta-python", default="python3",
                    help="python inside the Rosetta container")
    ap.add_argument("--extra-flags", default="-beta_nov16")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per design")
    ap.add_argument("--no-pdb-output", action="store_true",
                    help="pass -out:nooutput; keeps only the scores")
    ap.add_argument("--max-designs", type=int, default=None, help="cap, e.g. 20 to smoke test")
    ap.add_argument("--queue", default="gh-bio,gh-preempt-low")
    ap.add_argument("--bind-path", default="/net/nfs-bio")
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--max-concurrent", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16,
                    help="concurrent single-threaded Rosetta processes per task")
    ap.add_argument("--time", default="01:00:00")
    ap.add_argument("--mem", default=None, help="default 2G x workers")
    ap.add_argument("--cpus", type=int, default=None, help="default 1 x workers")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--no-sif-check", action="store_true",
                    help="skip the pre-submit check that --rosetta-bin exists in the image")
    a = ap.parse_args()

    cb, out = Path(a.cboltz_out).resolve(), Path(a.out_dir).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    xml = Path(a.xml).resolve() if a.xml else SCRIPT_DIR / "interface_metrics.xml"
    if not xml.is_file():
        sys.exit(f"No interface_metrics.xml at {xml}")

    paths = {}
    hits = cb / "hits.tsv"
    if not hits.is_file():
        sys.exit(f"No hits.tsv under {cb}")
    for l in hits.read_text().splitlines():
        if l.strip():
            d, p = l.split("\t")[:2]
            paths[d] = p

    pred_dir = Path(a.afcyc_pred_dir).resolve() if a.afcyc_pred_dir else None
    if a.pdb_source == "prediction" and not pred_dir:
        sys.exit("--pdb-source prediction needs --afcyc-pred-dir")

    src = Path(a.designs_csv).resolve()
    if not src.is_file():
        sys.exit(f"No such designs CSV: {src}")
    cands, missing = [], 0
    seen = set()
    with open(src, newline="") as fh:
        rdr = csv.DictReader(fh)
        if "design" not in (rdr.fieldnames or []):
            sys.exit(f"{src} has no 'design' column (columns: {rdr.fieldnames})")
        for r in rdr:
            d = r["design"]
            if not d or d in seen:
                continue
            seen.add(d)
            if a.pdb_source == "design":
                p = paths.get(d)
            else:
                hit = sorted(pred_dir.glob(f"{d}*.pdb"))
                p = str(hit[0]) if hit else None
            if not p:
                missing += 1
                continue
            cands.append((d, p))
    if missing:
        print(f"[WARN] {missing} design(s) with no {a.pdb_source} PDB; skipped")
    if not cands:
        sys.exit(f"No scoreable designs from {src}.")
    if a.max_designs:
        cands = cands[:a.max_designs]
    (out / "candidates.tsv").write_text("".join(f"{d}\t{p}\n" for d, p in cands))

    # Check the binary inside the image before writing a job array that would
    # otherwise fail identically on every task.
    if not a.no_sif_check and a.engine == "binary":
        sif = str(Path(a.rosetta_sif).resolve())
        # Resolve to an ABSOLUTE path inside the image and bake that into the job
        # script. A bare name depends on PATH, and the PATH a login shell sees is
        # not necessarily the one the batch job's container sees -- that mismatch
        # fails at run time, once per design, after the array is already queued.
        probe = subprocess.run(
            ["apptainer", "exec", sif, "sh", "-c",
             f'command -v "{a.rosetta_bin}" 2>/dev/null || '
             f'{{ [ -x "{a.rosetta_bin}" ] && printf "%s\\n" "{a.rosetta_bin}"; }}'],
            capture_output=True, text=True)
        resolved = (probe.stdout or "").strip().splitlines()
        resolved = resolved[-1].strip() if resolved else ""
        if probe.returncode != 0 or not resolved:
            found = subprocess.run(
                ["apptainer", "exec", sif, "sh", "-c",
                 "find /opt /usr/local -maxdepth 6 -name 'rosetta_scripts*' -type f "
                 "-perm -u+x 2>/dev/null "
                 "| grep -vE '/(demos|documentation|tests|unit)/' | head -10"],
                capture_output=True, text=True).stdout.strip()
            print(f"[FATAL] {a.rosetta_bin!r} is not executable inside {sif}")
            if found:
                print("        rosetta_scripts binaries present in that image:")
                for l in found.splitlines():
                    print(f"          {l}")
                print("        Re-run with --rosetta-bin pointing at one of those.")
            else:
                print("        No rosetta_scripts* found in that image at all. A multistage")
                print("        build can omit it silently: the strip step in")
                print("        rosetta_pyrosetta_build.multistage.def is guarded by")
                print("        'if [ -f ... ]', so a differently-named binary (clang builds")
                print("        produce .linuxclangrelease) leaves the build green. Check")
                print("        the %test output, or use the single-stage image.")
            print("        (--no-sif-check skips this check.)")
            sys.exit(1)
        # Executable is necessary but not sufficient. rosetta_scripts is a small
        # launcher linked against Rosetta's own .so files; if a recipe deleted
        # source/build those are gone and the binary dies at exec time with
        # "error while loading shared libraries". command -v cannot see that, so
        # ask the loader before committing a whole job array to it.
        missing = subprocess.run(
            ["apptainer", "exec", sif, "sh", "-c",
             f"ldd '{resolved}' 2>&1 | grep -i 'not found' || true"],
            capture_output=True, text=True).stdout.strip()
        if missing:
            print(f"[FATAL] {resolved} is missing shared libraries inside {sif}:")
            for line in missing.splitlines()[:8]:
                print(f"          {line.strip()}")
            print("        That is the small launcher without Rosetta's libcore/")
            print("        libprotocols/libdevel, which a recipe that deletes")
            print("        source/build leaves stranded. Either rebuild with the fixed")
            print("        recipe (it preserves the .so files), or sidestep the binary")
            print("        entirely with --engine pyrosetta, which needs none of them.")
            sys.exit(1)
        if resolved != a.rosetta_bin:
            print(f"[*] {a.rosetta_bin} -> {resolved} inside the image; links cleanly")
        else:
            print(f"[*] {a.rosetta_bin} found in the image and links cleanly")
        a.rosetta_bin = resolved          # absolute path goes into the job script
    elif not a.no_sif_check:
        sif = str(Path(a.rosetta_sif).resolve())
        probe = subprocess.run(
            ["apptainer", "exec", sif, "python3", "-c", "import pyrosetta"],
            capture_output=True, text=True)
        if probe.returncode != 0:
            tail = (probe.stderr or "").strip().splitlines()
            print(f"[FATAL] --engine pyrosetta but PyRosetta will not import in {sif}")
            if tail:
                print(f"        {tail[-1]}")
            sys.exit(1)
        print("[*] PyRosetta imports in the image")

    n_tasks = math.ceil(len(cands) / a.chunk_size)
    cpus = a.cpus or 1 * a.workers
    mem = a.mem or f"{2 * a.workers}G"
    m = {
        "OUT": out, "QUEUE": a.queue, "CPUS": cpus, "MEM": mem, "TIME": a.time,
        "CHUNK": a.chunk_size, "WORKERS": a.workers, "BIND_PATH": a.bind_path,
        "SCRIPT_DIR": SCRIPT_DIR, "ROSETTA_SIF": Path(a.rosetta_sif).resolve(),
        "ROSETTA_BIN": a.rosetta_bin, "ROSETTA_PYTHON": a.rosetta_python, "ENGINE": a.engine,
        "XML": xml, "EXTRA_FLAGS": a.extra_flags, "TIMEOUT": a.timeout,
        "NOOUTPUT": "--nooutput" if a.no_pdb_output else "",
        "N_TASKS": n_tasks, "MAX_CONC": a.max_concurrent,
    }
    (out / "params.json").write_text(json.dumps(
        {"designs_csv": str(src), "pdb_source": a.pdb_source, "engine": a.engine,
         "afcyc_pred_dir": str(pred_dir) if pred_dir else None,
         "cboltz_out": str(cb), "xml": str(xml), "rosetta_bin": a.rosetta_bin,
         "extra_flags": a.extra_flags, "timeout": a.timeout,
         "n_designs": len(cands), "chunk_size": a.chunk_size, "workers": a.workers,
         "cpus": cpus, "mem": mem,
         "rosetta_sif": str(Path(a.rosetta_sif).resolve())}, indent=2) + "\n")
    (out / "rosetta_step.slurm").write_text(fill(ROSETTA_TEMPLATE, m))
    sub = out / "submit_rosetta.sh"
    sub.write_text(fill(SUBMIT_TEMPLATE, m))
    sub.chmod(0o755)

    print("=" * 70)
    print(f"Designs to score    : {len(cands)}  ->  {n_tasks} array tasks (chunk {a.chunk_size})")
    print(f"Structures          : {a.pdb_source} "
          f"({'relaxed design models from hits.tsv' if a.pdb_source == 'design' else pred_dir})")
    print(f"Workers/task        : {a.workers} (cpus {cpus}, mem {mem}, time {a.time}) -- CPU only, no GPU")
    print(f"Protocol            : {xml}  [flags: {a.extra_flags}]")
    print(f"Engine              : {a.engine}"
          + ("  (in-process PyRosetta; no rosetta_scripts binary needed)"
             if a.engine == "pyrosetta" else f"  ({a.rosetta_bin})"))
    print(f"Metrics             : ddG, SAP (macrocycle), CMS -- NO cutoffs applied here")
    print(f"Launch              : bash {sub}      (smoke test: --max-designs 20, then bash {sub} 1-1)")
    print(f"Then                : python {SCRIPT_DIR}/07b_merge_rosetta_csvs.py {out} --expected-tasks {n_tasks}")
    print("=" * 70)
    if a.submit:
        subprocess.run(["bash", str(sub)], check=True)


if __name__ == "__main__":
    main()
