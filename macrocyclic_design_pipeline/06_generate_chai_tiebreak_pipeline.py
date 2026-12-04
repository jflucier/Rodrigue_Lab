#!/usr/bin/env python3
"""
06_generate_chai_tiebreak_pipeline.py

Chai-1 tiebreaker for designs where AfCycDesign and CyclicBoltz1 disagree on the
binding pose (tiebreak_candidates.csv from 05b).

*** RETIRED AS A TIEBREAKER (2026-12-03) -- VALIDATED NEGATIVE RESULT ***
A paired positive control over 100 step-05 consensus designs (Mcl1, chai-lab 27e6055):
    pose recovery < 2 A    linear 4/100   cyclic 3/100   (McNemar p = 1)
    median RMSD            linear 9.20 A  cyclic 8.97 A  (Wilcoxon p = 0.60)
    best ipTM quartile     2/25 recovered, median 5.23 A  (ipTM 0.83-0.90)
    target RMSD            median 1.44 A  -> the measurement itself is sound
Chai-1 distinguishes bound from unbound but not one binding mode from another, which is
exactly the capability a tiebreaker needs. 06b no longer merges rescues into the final
hit list. Keep this script for control runs and for re-testing future chai-lab releases;
do not use its verdicts to add designs. Reproduce with 06c_compare_chai_arms.py.

Workflow:
  1. python 06_generate_chai_tiebreak_pipeline.py --cboltz-out <05 out> --out-dir <06 out> \
         --chai-sif ... [--max-candidates 10 for a smoke test] [--submit]
  2. bash <out-dir>/submit_chai.sh [TASK_RANGE]
  3. python 06b_merge_chai_csvs.py <out-dir> --cboltz-out <05 out> --expected-tasks T

Per candidate, Chai-1 folds target + binder (5 -> --num-samples samples, ranked by Chai's
aggregate score). The top-ranked sample's binder CA RMSD (target-fitted) is compared with
 (a) the AfCycDesign pose and (b) the CyclicBoltz1 pose. Verdicts:
   chai_agrees_afcyc / chai_agrees_boltz / chai_agrees_both / no_consensus
Two of three models on one pose = rescued (majority vote).

CYCLIZATION (--cyclic): Chai-1 has no cyclic-offset support, so by default the binder is
folded as a LINEAR peptide and its vote on the pose is weak. --cyclic writes a per-design
restraints file declaring a head-to-tail covalent bond (binder C-term C -> N-term N) and
passes it via --constraint-path. This changes the bond graph rather than adding a soft
restraint. Caveat, from chai-lab's own examples/covalent_bonds/README.md: "Chai-1 was not
trained on intra-chain bonds (e.g., disulfides), and we have not evaluated whether
specifying such bond information yields expected behaviors." Treat --cyclic as an
experiment to be validated, not a known-good setting -- see --control-from.

VALIDATION (--control-from): the tiebreak set has no ground truth, so it cannot tell you
whether --cyclic helps. Point --control-from at step-05's consensus_hits.csv to run the
same machinery over designs where AfCycDesign and CyclicBoltz1 ALREADY agree on the pose.
There, agreement is pose recovery against a defensible reference, so running the control
with and without --cyclic measures whether cyclization actually improves Chai's poses:

    # baseline and cyclic, same 100 designs, same seed
    ... --out-dir <06 out>/control_linear --control-from <05 out>/consensus_hits.csv --control-n 100
    ... --out-dir <06 out>/control_cyclic --control-from <05 out>/consensus_hits.csv --control-n 100 --cyclic

The target MSA is built once with the ColabFold server (prep job); binders run with a
query-only MSA.
"""
import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}

CHAI_TEMPLATE = r"""#!/bin/bash
#SBATCH --job-name=mcy_chai
#SBATCH --partition=__QUEUE__
#SBATCH --output=__OUT__/logs/chai_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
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
NS=__NUM_SAMPLES__
TARGET="__TARGET_SEQ__"
MSA="${OUT}/msa/dir"
PRED="${OUT}/chai_predictions"
FASTA_DIR="${OUT}/fasta"
USE_MPS=__USE_MPS__
CYCLIC=__CYCLIC__
MPS_BIND=""
mkdir -p "${PRED}" "${FASTA_DIR}"

TOTAL=$(wc -l < "${LIST}")
START=$(( (TID - 1) * CHUNK + 1 ))
END=$(( TID * CHUNK ))
[ "${END}" -gt "${TOTAL}" ] && END=${TOTAL}
[ "${START}" -gt "${TOTAL}" ] && { echo "nothing to do"; exit 0; }

JOBS="${OUT}/logs/chai_task${TID}.tsv"
sed -n "${START},${END}p" "${LIST}" > "${JOBS}"
N_JOBS=$(wc -l < "${JOBS}")
[ "${W}" -gt "${N_JOBS}" ] && W=${N_JOBS}
echo "=== Chai-1 task ${TID}: entries ${START}-${END} (${N_JOBS}) on $(hostname), ${W} worker(s) ==="
: > "${OUT}/logs/chai_task${TID}.failed"

run_design () {   # $1 design  $2 binder sequence
    local D="$1" SEQ="$2" CONSTRAINT_ARG="" RES=""
    [ -s "${PRED}/${D}/scores.model_idx_$((NS-1)).npz" ] && return 0   # resume
    printf '>protein|name=binder\n%s\n>protein|name=target\n%s\n' "${SEQ}" "${TARGET}" > "${FASTA_DIR}/${D}.fasta"
    if [ "${CYCLIC}" -eq 1 ]; then
        # head-to-tail macrocycle: C-terminal C bonded to N-terminal N, both in the binder
        # (chain A = first fasta entry). res_idx = <1-letter residue><1-based position>.
        RES="${FASTA_DIR}/${D}.restraints"
        printf 'chainA,res_idxA,chainB,res_idxB,connection_type,confidence,min_distance_angstrom,max_distance_angstrom,comment,restraint_id\n' > "${RES}"
        printf 'A,%s%d@C,A,%s1@N,covalent,1.0,0.0,0.0,head-to-tail,bond1\n' \
            "${SEQ: -1}" "${#SEQ}" "${SEQ:0:1}" >> "${RES}"
        CONSTRAINT_ARG="--constraint-path ${RES}"
    fi
    rm -rf "${PRED}/${D}.tmp" "${PRED}/${D}"
    if apptainer run --nv -B "__CHAI_MODELS__" -B "__BIND_PATH__" ${TMPDIR:+-B "${TMPDIR}"} ${MPS_BIND} \
            "__CHAI_SIF__" fold "${FASTA_DIR}/${D}.fasta" "${PRED}/${D}.tmp" \
            --msa-directory "${MSA}" ${CONSTRAINT_ARG} \
            --num-diffn-samples ${NS} --num-trunk-recycles __RECYCLES__ \
            --num-diffn-timesteps __STEPS__ --seed __SEED__ __ESM_FLAG__ __EXTRA_ARGS__ < /dev/null \
        && [ -s "${PRED}/${D}.tmp/scores.model_idx_$((NS-1)).npz" ]; then
        mv "${PRED}/${D}.tmp" "${PRED}/${D}"
        rm -f "${FASTA_DIR}/${D}.fasta" ${RES:+"${RES}"}
    else
        echo "[WARN] chai failed for ${D}"
        echo "${D}" >> "${OUT}/logs/chai_task${TID}.failed"
        rm -rf "${PRED}/${D}.tmp"
    fi
}

worker () {
    while IFS=$'\t' read -r D SEQ PDB; do
        run_design "${D}" "${SEQ}"
    done < "$1"
}

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

if [ "${W}" -le 1 ]; then
    worker "${JOBS}"
else
    if [ "${USE_MPS}" -eq 1 ]; then
        export CUDA_MPS_PIPE_DIRECTORY="/tmp/nvidia-mps-${SLURM_JOB_ID}"
        export CUDA_MPS_LOG_DIRECTORY="/tmp/nvidia-log-${SLURM_JOB_ID}"
        mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
        if nvidia-cuda-mps-control -d; then
            MPS_BIND="-B ${CUDA_MPS_PIPE_DIRECTORY}"
        else
            echo "[WARN] could not start the MPS daemon; continuing without MPS"
            unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
            USE_MPS=0
        fi
    fi
    PIDS=()
    for (( k=0; k<W; k++ )); do
        awk -v n="${W}" -v k="${k}" '(NR-1)%n==k' "${JOBS}" > "${OUT}/logs/chai_task${TID}.shard${k}.tsv"
        worker "${OUT}/logs/chai_task${TID}.shard${k}.tsv" > "${OUT}/logs/chai_task${TID}.shard${k}.log" 2>&1 &
        PIDS+=($!)
        sleep 5
    done
    for k in "${!PIDS[@]}"; do
        wait "${PIDS[$k]}" || echo "[WARN] worker ${k} exited non-zero"
        echo "----- worker ${k} log (tail) -----"; tail -n 40 "${OUT}/logs/chai_task${TID}.shard${k}.log"
    done
    [ "${USE_MPS}" -eq 1 ] && { echo quit | nvidia-cuda-mps-control || true; }
    rm -f "${OUT}/logs/chai_task${TID}.shard"*.tsv
fi

# Score (CPU, runs in the Chai container, which has numpy): Chai pose vs AfCycDesign and Boltz poses
apptainer exec -B "__BIND_PATH__,__SCRIPT_DIR__" "__CHAI_SIF__" __CHAI_PYTHON__ \
    "__SCRIPT_DIR__/06_chai_score.py" \
    --jobs-tsv "${JOBS}" --chai-dir "${PRED}" --num-samples ${NS} \
    --boltz-pred-dir "__BOLTZ_PRED_DIR__" __AFCYC_ARG__ \
    --rmsd-cutoff __RMSD_CUTOFF__ --out-csv "${OUT}/logs/chai_task${TID}.csv"
RC=$?
NFAIL=$(wc -l < "${OUT}/logs/chai_task${TID}.failed")
echo "[*] task ${TID}: scoring exit ${RC}; ${NFAIL} Chai failure(s) listed in logs/chai_task${TID}.failed"
[ "${RC}" -eq 0 ] && rm -f "${JOBS}"
exit "${RC}"
"""

PREP_TEMPLATE = r"""#!/bin/bash
#SBATCH --job-name=mcy_chai_msa
#SBATCH --partition=__QUEUE__
#SBATCH --output=__OUT__/logs/chai_msa_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=__PREP_TIME__

# One-off: fold the first candidate with --use-msa-server so Chai writes the target MSA, then
# build the msa directory (target MSA + query-only MSA for every candidate binder).
set -uo pipefail
OUT="__OUT__"
PREP="${OUT}/msa/prep_out"
rm -rf "${PREP}" "${OUT}/msa/dir"
apptainer run --nv -B "__CHAI_MODELS__" -B "__BIND_PATH__" ${TMPDIR:+-B "${TMPDIR}"} \
    "__CHAI_SIF__" fold "${OUT}/msa/prep.fasta" "${PREP}" \
    --use-msa-server --num-diffn-samples 1 --num-trunk-recycles 1 --num-diffn-timesteps 50 \
    __ESM_FLAG__ < /dev/null || { echo "[ERROR] prep fold failed"; exit 1; }
apptainer exec -B "__BIND_PATH__,__SCRIPT_DIR__" "__CHAI_SIF__" __CHAI_PYTHON__ \
    "__SCRIPT_DIR__/06_prep_chai_msas.py" --prep-dir "${PREP}" --candidates "${OUT}/candidates.tsv" \
    --target-seq "__TARGET_SEQ__" --binder-seq "__PREP_BINDER__" --out-dir "${OUT}/msa/dir" \
    || { echo "[ERROR] building the msa directory failed"; exit 1; }
[ -f "${OUT}/msa/dir/READY" ] && echo "[*] chai MSA directory ready"
"""

SUBMIT_TEMPLATE = r"""#!/bin/bash
# submit_chai.sh [TASK_RANGE]   e.g. bash submit_chai.sh 1-1   (default: all tasks)
set -uo pipefail
RANGE="${1:-1-__N_TASKS__}"
DEP=""
if [ ! -f "__OUT__/msa/dir/READY" ]; then
    PREP=$(sbatch --parsable "__OUT__/prep_chai_msa.slurm") || exit 1
    PREP="${PREP%%;*}"
    echo "Submitted Chai MSA prep job ${PREP}"
    DEP="--dependency=afterok:${PREP}"
else
    echo "Using existing Chai MSA directory: __OUT__/msa/dir"
fi
sbatch ${DEP} --array=${RANGE}%__MAX_CONC__ "__OUT__/chai_step.slurm"
"""


def chain_seq(pdb, chain):
    seq = []
    for l in open(pdb):
        if l.startswith(("ATOM", "HETATM")) and l[12:16].strip() == "CA" and l[21] == chain \
                and l[16] in (" ", "A"):
            seq.append(AA3.get(l[17:20].strip(), "X"))
    return "".join(seq)


def fill(t, m):
    for k, v in m.items():
        t = t.replace(f"__{k}__", str(v))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cboltz-out", required=True,
                    help="05 output dir (tiebreak_candidates.csv, hits.tsv, boltz_predictions/)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chai-sif", required=True)
    ap.add_argument("--chai-models", default="/home/jflucier/programs/Rodrigue_Lab/chai-1_models")
    ap.add_argument("--chai-python", default="python",
                    help="python inside the Chai container (MSA prep and scoring; needs numpy, pandas, pyarrow)")
    ap.add_argument("--afcyc-pred-dir", default=None, help="AfCycDesign predicted complexes "
                    "(default: relaxed input complex as AfCycDesign reference)")
    ap.add_argument("--binder-chain", default="A", help="binder chain in the relaxed input PDBs")
    ap.add_argument("--target-chain", default="B", help="target chain in the relaxed input PDBs")
    ap.add_argument("--max-candidates", type=int, default=None, help="cap, e.g. 10 for a smoke test")
    ap.add_argument("--cyclic", action="store_true",
                    help="declare a head-to-tail covalent bond on the binder via "
                         "--constraint-path. Chai-1 is NOT trained on intra-chain bonds; "
                         "validate with --control-from before trusting it.")
    ap.add_argument("--control-from", default=None, metavar="CSV",
                    help="positive control: build the candidate list from this CSV "
                         "(normally <05 out>/consensus_hits.csv) instead of "
                         "tiebreak_candidates.csv, so Chai is scored against poses "
                         "AfCycDesign and CyclicBoltz1 already agree on.")
    ap.add_argument("--control-n", type=int, default=100,
                    help="designs to sample for --control-from (seeded by --seed, so the "
                         "linear and cyclic arms get the same designs). 0 = all.")
    ap.add_argument("--queue", default="gh-bio")
    ap.add_argument("--bind-path", default="/net/nfs-bio")
    ap.add_argument("--chunk-size", type=int, default=60)
    ap.add_argument("--max-concurrent", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2, help="concurrent Chai processes per GPU task")
    ap.add_argument("--time", default="03:00:00")
    ap.add_argument("--prep-time", default="00:45:00")
    ap.add_argument("--mem", default=None, help="default 30G x workers")
    ap.add_argument("--cpus", type=int, default=None, help="default 2 x workers")
    ap.add_argument("--num-samples", type=int, default=3, help="Chai diffusion samples per design")
    ap.add_argument("--trunk-recycles", type=int, default=3)
    ap.add_argument("--diffn-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-esm", action="store_true", help="--no-use-esm-embeddings")
    ap.add_argument("--no-mps", action="store_true")
    ap.add_argument("--rmsd-cutoff", type=float, default=2.0)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()

    cb, out = Path(a.cboltz_out).resolve(), Path(a.out_dir).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "msa").mkdir(exist_ok=True)

    paths = {}
    for l in (cb / "hits.tsv").read_text().splitlines():
        if l.strip():
            d, p = l.split("\t")[:2]
            paths[d] = p
    src = Path(a.control_from).resolve() if a.control_from else cb / "tiebreak_candidates.csv"
    if not src.is_file():
        sys.exit(f"No such candidate CSV: {src}")
    cands, no_path = [], 0
    with open(src, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("error"):
                continue
            d = r["design"]
            if d not in paths:
                no_path += 1
                continue
            cands.append((d, r["sequence"], paths[d]))
    if no_path:
        print(f"[WARN] {no_path} candidates without a relaxed PDB in hits.tsv; skipped")
    if not cands:
        sys.exit(f"No candidates in {src}.")
    # Sample the control set reproducibly: both arms of the experiment must see the
    # same designs, so the sample is seeded and taken before --max-candidates.
    if a.control_from and a.control_n and a.control_n < len(cands):
        cands = sorted(random.Random(a.seed).sample(cands, a.control_n))
    if a.max_candidates:
        cands = cands[:a.max_candidates]
    (out / "candidates.tsv").write_text("".join(f"{d}\t{s}\t{p}\n" for d, s, p in cands))

    tseq = chain_seq(cands[0][2], a.target_chain)
    if not tseq or "X" in tseq:
        sys.exit(f"Could not read target chain {a.target_chain} from {cands[0][2]}")
    prep_binder = cands[0][1]
    (out / "msa" / "prep.fasta").write_text(
        f">protein|name=binder\n{prep_binder}\n>protein|name=target\n{tseq}\n")

    n_tasks = math.ceil(len(cands) / a.chunk_size)
    use_mps = 1 if (a.workers > 1 and not a.no_mps) else 0
    mem = a.mem or f"{30 * a.workers}G"
    cpus = a.cpus or 2 * a.workers   # OMP_NUM_THREADS=2 per worker in CHAI_TEMPLATE
    esm_flag = "--no-use-esm-embeddings" if a.no_esm else ""
    afcyc_pred = Path(a.afcyc_pred_dir).resolve() if a.afcyc_pred_dir else None
    m = {
        "OUT": out, "QUEUE": a.queue, "CPUS": cpus, "MEM": mem, "TIME": a.time, "PREP_TIME": a.prep_time,
        "CHUNK": a.chunk_size, "WORKERS": a.workers, "NUM_SAMPLES": a.num_samples,
        "TARGET_SEQ": tseq, "PREP_BINDER": prep_binder, "USE_MPS": use_mps,
        "CHAI_SIF": Path(a.chai_sif).resolve(),
        "CHAI_MODELS": a.chai_models, "CHAI_PYTHON": a.chai_python, "BIND_PATH": a.bind_path,
        "SCRIPT_DIR": SCRIPT_DIR, "RECYCLES": a.trunk_recycles, "STEPS": a.diffn_steps, "SEED": a.seed,
        "ESM_FLAG": esm_flag, "EXTRA_ARGS": a.extra_args, "CYCLIC": 1 if a.cyclic else 0,
        "BOLTZ_PRED_DIR": cb / "boltz_predictions",
        "AFCYC_ARG": f'--afcyc-pred-dir "{afcyc_pred}"' if afcyc_pred else "",
        "RMSD_CUTOFF": a.rmsd_cutoff, "N_TASKS": n_tasks, "MAX_CONC": a.max_concurrent,
    }
    (out / "params.json").write_text(json.dumps(
        {"mode": "control" if a.control_from else "tiebreak",
         "cyclic": a.cyclic, "candidate_source": str(src),
         "control_n": a.control_n if a.control_from else None,
         "rmsd_cutoff": a.rmsd_cutoff, "num_samples": a.num_samples,
         "trunk_recycles": a.trunk_recycles, "diffn_steps": a.diffn_steps, "seed": a.seed,
         "esm_embeddings": not a.no_esm, "extra_args": a.extra_args,
         "binder_chain": a.binder_chain, "target_chain": a.target_chain,
         "afcyc_pred_dir": str(afcyc_pred) if afcyc_pred else None,
         "cboltz_out": str(cb), "n_candidates": len(cands), "chunk_size": a.chunk_size,
         "workers": a.workers, "cpus": cpus, "mem": mem,
         "chai_sif": str(Path(a.chai_sif).resolve())}, indent=2) + "\n")
    (out / "chai_step.slurm").write_text(fill(CHAI_TEMPLATE, m))
    (out / "prep_chai_msa.slurm").write_text(fill(PREP_TEMPLATE, m))
    sub = out / "submit_chai.sh"
    sub.write_text(fill(SUBMIT_TEMPLATE, m))
    sub.chmod(0o755)

    print("=" * 70)
    if not a.control_from:
        print("*** Chai-1 FAILED its positive control as a tiebreaker (4/100 pose recovery; "
              "see the module docstring). ***")
        print("    06b excludes these rescues from the final hit list unless given "
              "--include-rescues. Re-validate with --control-from before trusting a run.")
        print("-" * 70)
    if a.control_from:
        print(f"MODE                : POSITIVE CONTROL from {src.name} "
              f"(seed {a.seed}; the same seed and --control-n give the same designs)")
    print(f"{'Control' if a.control_from else 'Tiebreak'} candidates : {len(cands)}"
          f"  ->  {n_tasks} array tasks (chunk {a.chunk_size})")
    print(f"Binder topology     : {'CYCLIC (head-to-tail covalent bond)' if a.cyclic else 'LINEAR (no cyclization)'}")
    if a.cyclic:
        print("                      Chai-1 is not trained on intra-chain bonds -- validate "
              "against a --control-from run before trusting these verdicts.")
    print(f"Workers/task        : {a.workers} (cpus {cpus}, mem {mem}, MPS {'on' if use_mps else 'off'}, time {a.time})")
    print(f"Chai settings       : {a.num_samples} samples, {a.trunk_recycles} recycles, "
          f"{a.diffn_steps} steps, ESM {'off' if a.no_esm else 'on'}")
    print(f"Agreement cutoff    : {a.rmsd_cutoff} A binder CA RMSD (recorded in params.json "
          f"and in the rmsd_cutoff column of every result CSV)")
    print(f"AfCycDesign ref     : {afcyc_pred if afcyc_pred else 'relaxed input complex'}")
    print(f"Boltz poses         : {cb / 'boltz_predictions'}")
    print(f"Target length       : {len(tseq)}")
    print(f"Launch              : bash {sub}      (smoke test: bash {sub} 1-1 with --max-candidates 10)")
    if a.control_from:
        print(f"Then                : the per-task CSVs under {out}/logs/ hold the recovery "
              f"numbers; compare arms rather than running 06b (which expects a tiebreak run).")
    else:
        print(f"Then                : python {SCRIPT_DIR}/06b_merge_chai_csvs.py {out} --cboltz-out {cb} --expected-tasks {n_tasks}")
    print("=" * 70)
    if a.submit:
        subprocess.run(["bash", str(sub)], check=True)


if __name__ == "__main__":
    main()
