# Macrocyclic peptide binder design pipeline (RFpeptides-based)

Reimplements the pipeline from Rettie, Juergens, Adebomi et al., *"Accurate
de novo design of high-affinity protein-binding macrocycles using deep
learning"* (Nat Chem Biol 2025), driven off a TSV of targets, using
**RFdiffusion(v1) + the RFpeptides cyclic-offset flags** for backbone
generation.

Runs on a Grace Hopper (aarch64) SLURM cluster. Every stage generates SLURM
scripts rather than computing anything itself; you submit them, then run the
stage's merge script to collect the per-array-task CSVs.

Per-campaign inputs/outputs live under an analysis directory
(e.g. `/net/nfs-bio/fast2/def-rodrigu1/20260916_peptide_macrocyclic/`) — no
script assumes config or output paths inside the code directory; everything
is passed via CLI args.

## Why not RFD3?

We initially tried porting backbone generation to RFdiffusion3 (RFD3). As of
the current foundry docs (`https://rosettacommons.github.io/foundry/models/rfd3/input.html`),
RFD3's `InputSpecification` has no documented equivalent of RFdiffusion(v1)'s
`inference.cyclic` / `inference.cyc_chains` — the flags that implement the
cyclic relative-position encoding needed to close a macrocycle's N and C
termini. RFD3's downstream structure-prediction model (RF3) *does* expose
`cyclic_chains`, but the generative backbone model does not, as far as the
docs show. So this pipeline stays on RFdiffusion(v1)/RFpeptides for the
one step that actually needs cyclization support. Worth re-checking RFD3's
docs/changelog periodically — this is a fast-moving codebase.

## Pipeline stages

Scripts you invoke yourself, in campaign order. Anything not listed here is
either invoked by a generated SLURM job (next table) or retired to `QC/`.

| Step | Script | What it does |
|---|---|---|
| 0 | `00_preprocess_pdb.py` | Strips waters/ligands from target PDBs (Methods 2.2.1); writes `targets_processed.tsv` |
| 1 | `01_build_rfpeptides_runs.py` | TSV → per-target RFdiffusion SLURM scripts (RFpeptides cyclic flags) |
| 2b | `02b_normalize_chains.py` | **Required.** Relabels chains so macrocycle=A, target=B (see caveat below) |
| 3 | `03_generate_sequence_design_cycle_pipeline.py` | N× [ProteinMPNN → PyRosetta FastRelax + `PeptideCyclizeMover`] |
| 3c | `03c_bin_by_length_round.py` | Design counts per length per round (reporting only) |
| 3d | `03d_check_cyclization.py` | **QC: measures the macrocycle N-to-C gap.** Run after every step-3 round |
| 3f | `03f_dedup_designs.py` | Collapses designs that are the same ring before step 4 folds them twice |
| 4 | `04_generate_afcyc_pipeline.py` | AfCycDesign re-prediction; filters on normalized iPAE / Cα RMSD |
| 4b | `04b_merge_afcyc_csvs.py` | Merges every round's task CSVs → one `afcyc_filter_summary.csv` |
| 4d | `04d_check_rmsd.py` | Cross-checks predicted vs relaxed-input RMSD |
| 5 | `05_generate_cyclicboltz_pipeline.py` | CyclicBoltz1 re-prediction; pose agreement with AfCycDesign |
| 5b | `05b_merge_cyclicboltz_csvs.py` | → `consensus_hits.csv` (both agree) + `tiebreak_candidates.csv` (they don't). **Pass `--afcyc-csv`** so the hit list carries the step-4 metrics |
| 7 | `07_generate_rosetta_pipeline.py` | Rosetta ddG / SAP / CMS on the hit list (Methods 2.4) |
| 7b | `07b_merge_rosetta_csvs.py` | Merges task CSVs; optional cutoff-based selection |
| 8 | `08_resolve_accession.py` | Gene name → UniProt accession, read from the proteome's own DBREF lines |
| 8 | `08_generate_specificity_pipeline.py` | Foldseek specificity gate: does the **target** have structural relatives in the host proteome (Methods 2.4, Stage 4) |
| 8d | `08d_generate_counter_pipeline.py` | Writes the SLURM job for the grafting (one job, forked workers) |
| 8e | `08e_counter_screen_gap.py` | `ddG(paralog) − ddG(target)` per design, with the distribution |
| 9 | `09_select_candidates.py` | Ser+1 canonicalisation, clustering, composite ranking, diversity-aware selection of N candidates |

### Scripts you don't call directly

Invoked by the generated SLURM scripts on the compute nodes, inside the
relevant container, or imported as a library. **Do not move these** — they are
resolved by path relative to the pipeline root, so a job fails at runtime if
one is missing. Note in particular that `04_generate_afcyc_pipeline.py` (you
run it) and `04_afcycdesign_filter.py` (the job runs it) are different scripts.

| Script | Called by |
|---|---|
| `03b_fastrelax_worker.py` | step 3's FastRelax array |
| `04_afcycdesign_filter.py` | step 4's array — does the prediction and scoring |
| `04c_derive_target_cutoff.py` | step 4's generator, to pick a cutoff from the distribution |
| `05_cyclicboltz_validate.py` | step 5's array — pose comparison and RMSD |
| `07_rosetta_metrics.py` | step 7's array — runs `interface_metrics.xml`, parses `score.sc` |
| `08_specificity_filter.py` | step 8's array; also imported by 08c and 08d |
| `08b_merge_specificity_csvs.py` | step 8, to stitch per-shard CSVs when `--workers`/`--n-shards` > 1 |
| `08d_build_counter_complexes.py` | step 8d's array — grafts each design onto the paralogs. Carries verbatim copies of `load_hits()` and `epitope_positions()` from `QC/08c_epitope_conservation.py`: **change one, change the other** |

`07_rosetta_metrics.py` is the one most easily mistaken for dead code: the
generator invokes it through a `__ROSETTA_PYTHON__` placeholder, so it never
appears next to a literal `python` and a naive grep will not find the call.

### Retired — `QC/`

Not part of a campaign run. They still work; they just live in `QC/` to keep
the top level readable. Call them as `${PIPE}/QC/<script>`.

| Script | Why it is there |
|---|---|
| `03e_recyclize.py` | Re-closes existing design models with the relax half of step 3. Only needed when 3d reports bad gaps |
| `03g_generate_temp_sweep.py` | Set up the MPNN temperature sweep. The question is settled — the answer is now `--mpnn-temps`' default |
| `03h_compare_temp_arms.py` | Compares sweep arms. **Still useful on one arm**: run it on a new campaign to get that target's effective sequence space |
| `06_prep_chai_msas.py`, `06_chai_score.py`, `06_generate_chai_tiebreak_pipeline.py`, `06b_merge_chai_csvs.py`, `06c_compare_chai_arms.py` | Step 6 retired as a tiebreaker — see "Step 6" below. Kept for control runs |
| `07_rosetta_filter.py` | Superseded single-process stub: hard-codes a `rosetta/` subdirectory that does not exist and runs serially |
| `08c_generate_conservation_pipeline.py`, `08c_epitope_conservation.py` | Epitope conservation is annotation only — no longer a step-9 ranking input (see step 9). Both resolve `08_specificity_filter.py` beside themselves first, then in the parent, so they run from `QC/` |
| `compare_pdb_input_vs_prediction.py` | Standalone debugging utility |

## Full worked run (Mcl1)

What was actually run for the Mcl1 control campaign. Paths are absolute here
because the jobs run on compute nodes.

```bash
cd /net/nfs-bio/fast2/def-rodrigu1/20260916_peptide_macrocyclic

ROD_CODE=/home/jflucier/programs/Rodrigue_Lab
PIPE=${ROD_CODE}/macrocyclic_design_pipeline
BASE=/net/nfs-bio/fast2/def-rodrigu1/20260916_peptide_macrocyclic
source ${ROD_CODE}/.venv/bin/activate
```

### 0. Preprocess target PDBs

```bash
python ${PIPE}/00_preprocess_pdb.py targets.tsv \
  --out-dir 00_pdb_processed \
  --out-tsv targets_processed.tsv
```

### 1. Backbone generation (RFdiffusion + RFpeptides)

```bash
python ${PIPE}/01_build_rfpeptides_runs.py targets_processed.tsv \
  --out-dir ${BASE}/01_rfpeptides_runs \
  --num-designs 30000 \
  --account def-rodrigu1 --cluster gh --workers 36 \
  --queue gh-preempt-low --time 02:00:00

sbatch ${BASE}/01_rfpeptides_runs/run_Mcl1.slurm
```

### 2b. Normalize chain letters (required)

```bash
python ${PIPE}/02b_normalize_chains.py \
  ${BASE}/01_rfpeptides_runs/Mcl1 \
  --out-dir 02_rfpeptides_runs_normalized/Mcl1
```

### 3. Sequence design + cyclization

**Re-running into an existing `--out-dir` resumes rather than re-runs.** The
guard checks for output files, not for changed parameters, so a different
`--mpnn-temps` is silently ignored. Use a fresh `--out-dir`; deleting the old
one orphans steps 4-7, which reference those PDBs by path.

```bash
python ${PIPE}/03_generate_sequence_design_cycle_pipeline.py \
  --backbones-dir ${BASE}/02_rfpeptides_runs_normalized/Mcl1 \
  --out-dir ${BASE}/03_mpnn_outputs/Mcl1 \
  --sif ${PIPE}/containers/proteinmpnn.sif \
  --n-rounds 4 --mpnn-workers 48 --chunk-size 1000 --relax-cpus 60 \
  --num-seq-per-temp 10 --mpnn-batch-size 10 --queue gh-preempt-low

bash ${BASE}/03_mpnn_outputs/Mcl1/submit_all.sh

# design counts per length per round
python ${PIPE}/03c_bin_by_length_round.py \
  --input ${BASE}/03_mpnn_outputs/Mcl1 \
  --n-rounds 4 --csv_prefix ${BASE}/03_mpnn_outputs/Mcl1
```

**Measure the macrocycle N-to-C gap once step 3 finishes.**

```bash
python ${PIPE}/03d_check_cyclization.py \
  --designs-dir ${OUT}/03_mpnn_outputs/Mcl1 \
  --out ${OUT}/03_mpnn_outputs/Mcl1/cyclization_Mcl1.csv

# or on any design list with design<TAB>pdb columns, e.g. after step 5:
python ${PIPE}/03d_check_cyclization.py ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --out /tmp/hits_cyc.csv
```

Expect a median near 1.3-1.5 A with most designs under 2.0. A median around
2.0 A with only ~30% closed means the rings are not actually closing: do not
fold them, and check that `<out-dir>/fast_relax_cyclize.xml` carries a
`chainbreak` reweight (FastRelax only closes what the score function charges
it for). Nothing downstream detects this on its own -- AfCycDesign and
CyclicBoltz1 both impose cyclic position encoding and will predict a closed
macrocycle from an open backbone.

`QC/03e_recyclize.py` re-closes existing design models using only the relax half
of this step (no ProteinMPNN, sequences unchanged). It is the cheap way to
test a change to the closure protocol, and `--worst-first` puts the most open
backbones first, where a fix has to prove itself.

<a name="tempsweep"></a>

### 3g/3h. MPNN temperature sweep (is diversity free?) — `QC/`

> **Settled; retired to `QC/`.** The answer is baked into `--mpnn-temps`'
> default. Re-run only to re-test temperature on a new target. `03h` alone is
> still worth one run per campaign — see the single-arm note at the end.

03f removes duplicates after the fact — see
[3f. Deduplicate before folding](#3f-deduplicate-before-folding) below for what
they cost and where they come from. This section asks the other question:
whether fewer need to be made in the first place.

**The lever is the temperature LIST, not "the temperature".** Step 3 asks
ProteinMPNN for `--num-seq-per-temp` samples at each of `--mpnn-temps`, and its
selection loop takes the **first** sample satisfying the one-serine constraint,
then breaks. ProteinMPNN emits samples in the order the temperatures are given,
so with the pre-2026-12 list — `0.0001 0.02 0.04 ...` — the accepted sequence
was almost always a near-argmax one. The effective sampling temperature is the
**first entry**; raising the others changes nothing. That is the mechanism
behind the 378 cross-backbone duplicates: near-deterministic decoding gives
similar backbones the same answer.

**The sweep settled this, and the default changed (2026-12).** `--mpnn-temps`
now defaults to `0.05 0.08 0.10 0.15 0.20` (the sweep's `warm` arm). On 300
Mcl1 backbones, against the old ladder:

| | old ladder | `warm` (now default) |
|---|---|---|
| backbones producing output | 87.0% | 92.3% |
| recovery (step-4 passed) | 0.116 | 0.114 (p = 0.886, n.s.) |
| effective sequence space S | ~16,900 | ~33,800 (P = 0.004) |
| projected duplicates at 20k designs | 59% | 30% |

**Do not judge the arms by `uniq/des`.** 03h prints that column — the fraction
of a run's designs that are distinct rings — and on the sweep it read 0.975,
0.986 and 0.988. A 1.3% spread looks like "no difference", and that reading is
wrong.

The ratio cannot tell the arms apart at this size. Duplicates arise from
collisions, and collisions scale as N²: with only ~900 designs per arm there
are few of them whatever the sampling temperature, so the fraction sits near
1.0 for every arm. It would spread out at campaign scale — which is exactly
when it is too late to act on.

The duplicate *count* does separate them, once read through
collisions ≈ N²/(2S). Baseline produced 21 duplicates in 843 designs; `warm`
produced 13 in 938. More designs and fewer collisions means a larger space to
draw from: about twice as large, which is the `S` row in the table above. 03h
reports this under **effective sequence space**, with a P-value for whether
the arms differ at all. That block is the one to read.

Pass `--mpnn-temps '0.0001 0.02 0.04 0.06 0.08 0.10 0.12 0.14'` to reproduce a
pre-2026-12 run. 03g's `baseline` arm stays pinned to that ladder for exactly
this reason, so it no longer tracks step 3's default.

```bash
# 1. set up the arms (one shared backbone subsample, temperature is the only
#    difference). Pass production's own step-3 options so the baseline arm IS
#    the production configuration.
python ${PIPE}/QC/03g_generate_temp_sweep.py \
  --backbones-dir ${OUT}/02_rfpeptides_runs_normalized/Mcl1 \
  --out-dir       ${OUT}/03g_temp_sweep/Mcl1 \
  --sif           ${PIPE}/containers/proteinmpnn.sif \
  --n-backbones 300 --n-rounds 4 \
  --num-seq-per-temp 30 --mpnn-batch-size 10 \
  --pass-through "--mpnn-workers 48 --chunk-size 1000 --relax-cpus 60 --queue 'gh-bio,gh-preempt-low'"
bash ${OUT}/03g_temp_sweep/Mcl1/submit_all_arms.sh

# 2. fold each arm with step 4, with IDENTICAL cutoffs for all three
S=${OUT}/03g_temp_sweep/Mcl1
for ARM in baseline warm hot; do
  python ${PIPE}/04_generate_afcyc_pipeline.py \
    --mpnn-relax-out ${S}/${ARM} \
    --out-dir        ${S}/${ARM}_afcyc \
    --sif            ${PIPE}/containers/afcycdesign_gh200.sif \
    --n-rounds 4 --queue 'gh-bio,gh-preempt-low'
  bash ${S}/${ARM}_afcyc/submit_afcyc.sh
done
# when the arrays finish:
for ARM in baseline warm hot; do
  python ${PIPE}/04b_merge_afcyc_csvs.py ${S}/${ARM}_afcyc
done

# 3. compare
python ${PIPE}/QC/03h_compare_temp_arms.py \
  --arm baseline=${S}/baseline --arm warm=${S}/warm --arm hot=${S}/hot \
  --metrics baseline=${S}/baseline_afcyc/afcyc_filter_summary.csv \
  --metrics warm=${S}/warm_afcyc/afcyc_filter_summary.csv \
  --metrics hot=${S}/hot_afcyc/afcyc_filter_summary.csv \
  --pass-col passed
```

`passed` is step 4's own verdict over iPAE, RMSD and pLDDT, so every arm is
judged by the production cutoffs rather than by one metric re-thresholded in
03h. Leave `--ipae-cutoff`/`--rmsd-cutoff` at their defaults for all three arms
— a difference in cutoffs would make the recovery column meaningless.
`--metric-col ipae --metric-max 0.23` is the alternative if you want recovery
at a cutoff you did not run with.

**The sampling budget is equalised across arms.** Arms have different numbers
of temperatures, so a fixed `--num-seq-per-temp` would give them different
total sample counts — at 30 per temperature the 8-temperature baseline draws
240 and a 4-temperature arm 120. The arm drawing fewer satisfies the
one-serine constraint less often for a reason that has nothing to do with
temperature. 03g therefore scales each arm to the first arm's total, rounded to
the nearest multiple of `--mpnn-batch-size` (which step 3 requires to divide the
per-temperature count), prints the arithmetic, and warns when the batch size
makes the budget unreachable by more than 15%:

```
[*] equal sampling budget, from arm 'baseline': 8 temps x 30 = 240 samples
      baseline   8 temp(s) x  30 =  240
      warm       5 temp(s) x  50 =  250   [+10 vs budget]
      hot        4 temp(s) x  60 =  240
```

`--no-equal-budget` gives every arm the same per-temperature count instead.
300 backbones makes a generous budget cheap, so 20–30 per temperature is
reasonable here even though production uses 10.

Default arms: `baseline` is step 3's own list, `warm` is `0.05 0.08 0.10 0.15
0.20`, `hot` is `0.15 0.20 0.25 0.30`. Override with `--arm NAME=TEMPS`; an arm
whose minimum is not first gets a warning, since that list does not sample
where it appears to.

**Reading the result.** Two columns, together:

| unique rings | recovery | conclusion |
|---|---|---|
| up | flat | free diversity — adopt the hotter arm |
| up | down | uniqueness bought with quality — is the trade worth it? |
| flat | — | temperature is not the lever; duplicates come from similar backbones |

03h prints both plus the deltas against the first arm, and labels which case it
is. Without `--metrics` it reports diversity alone, which still answers whether
temperature moves anything.

Cost: `n_backbones x n_arms x n_rounds` designs through steps 3 and 4. 300 x 3
x 4 is ~3,600 — a fraction of a campaign, and the only way to find out whether
the 30,000 backbones of the real run could yield more distinct peptides.

### 3f. Deduplicate before folding

A macrocycle has no start point, so two designs whose sequences are rotations
of one another are the same molecule. Step 3 keeps every round's design as a
separate entry, and ProteinMPNN can give the same answer for similar
backbones, so duplicates arrive at step 4 and get folded, scored and grafted
twice.

**Folding the same sequence twice buys nothing.** AfCycDesign is deterministic
for a given sequence and cyclic encoding, so the second copy returns the same
iPAE, the same RMSD and the same pose — it is pure spend, repeated again by
CyclicBoltz1 in step 5, Rosetta in step 7 and once per paralog in step 8d.
That is why this runs before step 4 rather than at the end.

**It rotates to compare, not to rewrite.** `designs_unique.tsv` carries
`design<TAB>pdb` and no sequence at all, so nothing downstream ever sees a
rotated sequence: step 4 reads the PDB, whose residue order is untouched. The
rotated form appears only as the `ring` column of `dedup_report.csv`, where it
serves as the equivalence key. Rotating a sequence here would desynchronise it
from its own structure. Canonicalisation to Ser+1 as an *output* happens in
step 9, where the ordered construct is defined and there is no structure left
to contradict.

```bash
python ${PIPE}/03f_dedup_designs.py \
  --designs-dir ${OUT}/03_mpnn_outputs/Mcl1 \
  --out-dir     ${OUT}/03_mpnn_outputs/Mcl1
# then feed designs_unique.tsv to step 4
```

**Where the numbers below come from.** 03f was written after the Mcl1
campaign had already run, so it could not be used in its proper place. The
measurement was made retrospectively on that campaign's *final* list — the
5,606 consensus hits that survived steps 4 and 5 — not on the raw step-3
output it would normally see. On that list, **5,606 designs collapse to 4,431
distinct rings**: 1,175 were redundant, and they had already been folded,
scored and grafted, costing about **21% of every GPU and CPU hour in steps 4
to 8** — on the counter-screen alone, ~20 of 97.6 core-hours.

Run in its intended place the saving is larger, because the duplicates are
removed before any of that spend rather than counted after it. The 21% is
therefore a floor, and it is specific to a 5,606-design list: duplicates grow
as N², so the fraction rises with campaign size (see the projection table in
[3g/3h](#tempsweep)).

Where they came from:

| | count | cause |
|---|---|---|
| within one backbone | 186 | the MPNN/relax cycle converged — 130 of them between rounds 3 and 4 |
| across backbones | 378 | MPNN giving the same sequence for similar backbones |

The second kind is mostly legitimate: two structurally similar backbones
*should* get the same sequence, and forcing a different one means taking a
worse one. The first kind is pure waste, and step 3 now stops a backbone when
its sequence is unchanged from the previous round (a `converged` marker in the
backbone's directory; both the MPNN and FastRelax loops skip it, and each MPNN
task logs the running count).

The representative of a duplicate group is the **best-cyclised** copy —
smallest N-to-C distance — with ties going to the earliest round.
`--keep earliest-round` reverses that. Nothing is deleted: `dedup_report.csv`
lists every design, its ring, and which representative absorbed it.

**A missing or repeated nucleophile is an upstream failure, not a filter.**
Step 3 accepts a sequence only if it contains exactly one Ser, so in a healthy
run 03f should never meet a design with none or with several. If it reports
either, it does so as an `[ERROR]` naming step 3: the constraint there did not
hold, and the MPNN selection in
`03_generate_sequence_design_cycle_pipeline.py` needs checking before the
campaign is trusted. Zero-Ser designs are also excluded from
`designs_unique.tsv` since they cannot be spliced, and multi-Ser designs are
rotated to the *first* Ser, which may not be the junction you want — but in
both cases the exclusion is the smaller problem. Treat a non-zero count here
as a reason to stop, not as routine attrition.

**This is not a diversity problem.** It is tempting to read the 30,000
backbones requested at step 1 against the 4,431 distinct rings at the end and
conclude that sequence duplication destroyed the library. It did not. Those
4,431 rings came from 3,298 distinct backbones — 1.34 unique rings per
backbone, so each backbone contributed close to one distinct molecule. The
30,000 → 3,298 collapse is attrition through the step-3, 4 and 5 filters:
backbones that produced nothing, or whose designs failed cyclisation, iPAE,
RMSD or the AfCycDesign/CyclicBoltz1 pose agreement. Deduplication is about
not paying twice for the same molecule, not about recovering lost diversity.

### 4. AfCycDesign filter

```bash
python ${PIPE}/04_generate_afcyc_pipeline.py \
  --backbones-dir ${BASE}/02_rfpeptides_runs_normalized/Mcl1 \
  --mpnn-relax-out ${BASE}/03_mpnn_outputs/Mcl1 \
  --out-dir ${BASE}/04_afcycdesign_outputs/Mcl1 \
  --sif ${PIPE}/containers/afcycdesign_gh200.sif \
  --n-rounds 4 --chunk-size 500 --afcyc-workers 32 --queue 'gh-preempt-low'

bash ${BASE}/04_afcycdesign_outputs/Mcl1/submit_afcyc.sh

# merges EVERY round into one table; writes the file itself -- do NOT redirect
python ${PIPE}/04b_merge_afcyc_csvs.py ${BASE}/04_afcycdesign_outputs/Mcl1

python ${PIPE}/04d_check_rmsd.py \
  --csv '04_afcycdesign_outputs/Mcl1/logs/afcyc_r*_task*.csv' \
  --predictions-dir 04_afcycdesign_outputs/Mcl1/predictions \
  --relax-out 03_mpnn_outputs/Mcl1 \
  --out rmsd_check.Mcl1.csv
```

`04b` writes `<out-dir>/afcyc_filter_summary.csv` itself and prints its
report to stdout. **Do not redirect stdout into that path** — `> .../afcyc_filter_summary.csv`
truncates the file the script is about to write, and only survives because
the script writes through a temp file and renames over it. Use `--out-csv`
to write elsewhere, or `--out-csv x.tsv` for tab-separated. `--round N`
restricts to one round; the default merges all of them and adds a `round`
column.

### 5. CyclicBoltz1 cross-check

```bash
python ${PIPE}/05_generate_cyclicboltz_pipeline.py \
  --afcyc-out ${BASE}/04_afcycdesign_outputs/Mcl1 \
  --mpnn-relax-out ${BASE}/03_mpnn_outputs/Mcl1 \
  --out-dir ${BASE}/05_cyclicboltz_outputs/Mcl1 \
  --sif ${PIPE}/containers/CyclicBoltz1_gh200.sif \
  --chunk-size 800 --workers 12 --queue 'gh-bio,gh-preempt-low'

bash ${BASE}/05_cyclicboltz_outputs/Mcl1/submit_cboltz.sh

python ${PIPE}/05b_merge_cyclicboltz_csvs.py \
  ${BASE}/05_cyclicboltz_outputs/Mcl1 --expected-tasks 9 \
  --afcyc-csv ${BASE}/04_afcycdesign_outputs/Mcl1/afcyc_filter_summary.csv
```

Produces `consensus_hits.csv` (AfCycDesign and CyclicBoltz1 agree on the
binder pose within 2 Å) and `tiebreak_candidates.csv` (they don't).
**`consensus_hits.csv` is the hit list.** For Mcl1: 5,606 hits.

Three different counts get attached to this file, so they are worth keeping
apart: **5,606** rows (the hits), **4,850** distinct exact sequences, and
**4,431** distinct *rings* once each sequence is rotated to its Ser. The last
is the number of distinct molecules, and the 419-sequence gap between it and
the second is the rotation-equivalence that [3f](#3f-deduplicate-before-folding)
exists to collapse — those pairs look different as strings and are the same
macrocycle.

**Pass `--afcyc-csv`.** CyclicBoltz1's task CSVs carry only its own numbers
(`rmsd_binder`, `iptm`, `confidence_score`), so without this flag the consensus
file has no `ipae` or `rmsd` and every later stage has to re-join step 4
itself. That is easy to forget and fails quietly: steps 7 and 9 just rank on a
smaller metric set and say nothing unless you read their column lines. With the
flag, `consensus_hits.csv` is self-contained.

The joined columns use the suffixed names 06b and 07b already use —
`rmsd → rmsd_afcyc_vs_input`, `ipae → ipae_afcyc`, `plddt → plddt_afcyc` —
because a bare `rmsd` would be ambiguous beside `rmsd_binder` and
`rmsd_target`. Step 9 accepts either spelling and reports which it used.

The join is left-outer on design id: a design with no step-4 row (or a step-4
`ERROR` row) keeps empty values and is counted in the printed match rate.

### 6. Final hit list — DEPRECATED, skip it

> **Do not run this in a campaign.** It merges step-6 output, and step 6 is
> retired: Chai-1 cannot resolve the AfCycDesign/CyclicBoltz1 disagreements it
> was built to arbitrate. On a positive control of 100 designs where both
> existing predictors already agree, Chai-1 recovered the pose in 4/100
> (median RMSD 9.20 Å), and declaring the macrocycle as a covalent bond did
> not help (3/100) — it has no cyclic position encoding. The full control,
> statistics and reasoning are in
> [Step 6 (Chai-1 tiebreak): retired](#step-6-chai-1-tiebreak-retired).
>
> **Go straight from `05b` to step 7**, with `consensus_hits.csv` as the hit
> list. Step 7 reads it directly; nothing downstream needs a step-6 merge, and
> `07b` no longer expects one.
>
> The scripts stay in `QC/` because the control is worth repeating on a new
> target — Chai-1 may do better on a different fold — and `06c_compare_chai_arms.py`
> is what measures that. Treat a run of them as an experiment, not a stage.

If you are repeating that control, this is the merge step:

```bash
python ${PIPE}/QC/06b_merge_chai_csvs.py \
  ${BASE}/06_chai_outputs/Mcl1 \
  --cboltz-out ${BASE}/05_cyclicboltz_outputs/Mcl1 \
  --afcyc-csv ${BASE}/04_afcycdesign_outputs/Mcl1/afcyc_filter_summary.csv
```

It writes `final_consensus_hits.csv` (one row per design, step-04, step-05 and
step-06 metrics side by side) and `final_unique_sequences.csv` (one row per
distinct sequence, best design kept, with `n_designs` / `n_rounds` / `designs`
recording multiplicity). The figures once quoted here — 4,885 designs → 4,296
unique sequences — predate the campaign's final re-run and do not match the
current `consensus_hits.csv` (5,606 hits); they are left out rather than
restated, since nothing uses this path.

### 7. Rosetta interface metrics

```bash
python ${PIPE}/07_generate_rosetta_pipeline.py \
  --designs-csv ${BASE}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
  --cboltz-out ${BASE}/05_cyclicboltz_outputs/Mcl1 \
  --out-dir ${BASE}/07_rosetta_outputs/Mcl1 \
  --rosetta-sif ${PIPE}/containers/rosetta_pyrosetta.sif \
  --engine pyrosetta \
  --chunk-size 2000 --workers 55 --queue 'gh-bio,gh-preempt-low'

bash ${BASE}/07_rosetta_outputs/Mcl1/submit_rosetta.sh

python ${PIPE}/07b_merge_rosetta_csvs.py ${BASE}/07_rosetta_outputs/Mcl1 \
  --cboltz-csv ${BASE}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
  --afcyc-csv ${BASE}/04_afcycdesign_outputs/Mcl1/afcyc_filter_summary.csv
```

The generator takes the hit list (`--designs-csv`) and the step-5 output
directory (`--cboltz-out`, where the structures live), splits the designs into
chunks of `--chunk-size` and writes one SLURM array task per chunk, each
forking `--workers` single-threaded Rosetta processes.

The array tasks write `logs/rosetta_task*.csv`; `07b` merges them into
`rosetta_metrics.csv` and joins the per-design context onto each row:
`--cboltz-csv` brings the sequence, round and CyclicBoltz1 metrics,
`--afcyc-csv` the iPAE / RMSD / pLDDT. Both are optional — without them you
get the Rosetta columns alone — but `--select` needs `ipae_afcyc`, so it needs
`--afcyc-csv`.

**This is a measurement step, not a filter.** It computes ddG, SAP and CMS for
every design. Nothing is dropped for scoring badly:

- `rosetta_metrics.csv` — **always written, every design that scored**, sorted
  by ddG, with no cutoff applied. This is the file step 9 reads.
- `rosetta_errors.csv` — only if some design failed outright, with the error
  text. `07b` also prints the error kinds by frequency.
- `rosetta_selection.csv` — **only with `--select`**. An additional, filtered
  file; it does not change `rosetta_metrics.csv`.

So without `--select` you get every design with its measurements and no
candidate list, which is the normal campaign path — step 9 does the ranking
and selection, using the full distribution rather than a pre-cut subset.
`07b` prints the ddG / SAP / CMS quartiles either way, so you can choose
cutoffs for *your* target as the paper did per target (Supplementary Fig. 4).

`--select` reproduces the paper's union of two candidate lists — one passing
the Rosetta cutoffs, one passing an iPAE cutoff — keeping designs that pass
either, with a `selection` column recording which (`rosetta` / `ipae` /
`both`). It needs `ipae_afcyc`, so pass `--afcyc-csv` with it; without that
column the union collapses to the Rosetta cutoffs alone.

**CPU only** — no `--gres=gpu`, unlike steps 1 and 3–6. Rosetta is
single-threaded, so `--workers` is one process per core and `--cpus` defaults
to `1 × workers`. ddG uses `repeats=5` with a relax mover, so budget minutes
per design. On an unfamiliar target, size the job first: add
`--max-designs 20 --chunk-size 20` to the generator, submit, read the median
from `07b`'s `time` line, then regenerate at full size. On Mcl1's 5,606 hits
the settings above were enough and no sizing run was needed.

`--pdb-source design` (default) scores the relaxed, cyclized design models
from step 03 via `hits.tsv` — the "designed target macrocycle complexes" of
Methods 2.4, already FastRelaxed so Rosetta's minimizer starts somewhere sane.
`--pdb-source prediction --afcyc-pred-dir ...` scores the AfCycDesign
predicted complexes instead; those are not Rosetta-relaxed, so their ddG is
not comparable to the paper's numbers.

**The two sources use opposite chain conventions**, so `interface_metrics.xml`
takes its chains as `script_vars` rather than hard-coding them:

| Source | macrocycle | target |
|---|---|---|
| step-03 design models (`02b_normalize_chains.py`) | A | B |
| AfCycDesign predictions (Methods 2.3, `binder_chain='B'`) | B | A |

`07_rosetta_metrics.py` takes the **shorter** chain as the macrocycle per
structure — the same rule `02b_normalize_chains.py` uses — and passes
`-parser:script_vars macro_chain=… target_chain=…`. The detected letters and
chain lengths are written into `rosetta_metrics.csv` so the choice is
auditable, and `--macrocycle-chain` / `--target-chain` override it. A
structure without exactly two chains, or whose shorter chain is over 40
residues, is refused rather than guessed. This matters because getting it
backwards fails silently: SAP would be measured over the target and return
values in the hundreds against a `< 35` cutoff.

### 8. Specificity gate (Foldseek vs the host proteome)

Everything step 8 produces lives under one root, one subdirectory per target.
**Pass `--out-dir <out>/08_specificity/<target>` and the generators add the
`target/` or `counter/` leaf themselves** — passing the full path works too, and
**Which design list, and why both arguments.** `--hits-tsv` points at
`05_cyclicboltz_outputs/<target>/hits.tsv`, which step 5's *generator* writes
before CyclicBoltz runs: it is every design that passed step 4, 7,987 on Mcl1.
It supplies the design→PDB paths. `--designs-csv` then restricts that set to
the designs listed in `consensus_hits.csv` — the 5,606 that survived the
pose-agreement check — so step 8 reports on the same designs 8d later grafts.
Both are needed: the TSV has the paths, the CSV has the membership.

Without `--designs-csv` you get 7,987 rows instead of 5,606, which is where
the older figures in this section come from. It costs almost nothing either
way: in `--query target` mode Foldseek runs **one shared query** — the target
chain — for the entire campaign, so the design count sets the number of rows
in `specificity.csv`, not the amount of searching. Restricting the list keeps
every stage of step 8 on one denominator rather than saving time.

`--no-subdir` opts out:

```
08_specificity/<target>/
    target/     the Foldseek search: specificity.csv, foldseek_hits.tsv,
                queries/, logs/, params.json
                (QC/8c, if you run it, adds epitope_conservation*.csv here)
    counter/    8d's complexes/, hits.tsv, designs.csv, graft_report.csv
                counter/rosetta/   step 7 on those complexes
                counter_screen_gap.csv   from 8e
```

The Foldseek DB itself is NOT here: it is cached beside the proteome
(`<proteome-dir>/foldseek`) and shared by every target searched against it.

**This is a campaign-level gate, not a per-design filter.** It asks one
question — *does the target have close structural relatives in the organism
the designs will be used in?* — and the answer applies to every design in the
campaign, because every design binds the same epitope on the same target.

```bash
# proteome: AlphaFold DB bulk download, e.g.
#   https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/UP000000625_83333_ECOLI_v6.tar
# the target's own accession, read from the proteome's DBREF lines
G=${OUT}/genome/human_UP000005640     # proteome of the organism designs act in

# the target's own accession, read from the proteome's DBREF lines.
# Guard it: an empty ${X} leaves a bare --exclude, which argparse accepts as an
# empty list -- the run then proceeds WITHOUT excluding the target, which makes
# it its own top hit at TM 1.0 and corrupts every number after it.
X=$(python ${PIPE}/08_resolve_accession.py --proteome-dir ${G} --name Mcl1) || exit 1
[ -n "${X}" ] || { echo "FATAL: no accession resolved"; exit 1; }
echo "excluding: ${X}"

python ${PIPE}/08_generate_specificity_pipeline.py \
  --hits-tsv ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --designs-csv ${OUT}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
  --proteome-dir ${G} \
  --out-dir ${OUT}/08_specificity/Mcl1 \
  --sif ${PIPE}/containers/foldseek_gh200.sif \
  --exclude ${X}
bash ${OUT}/08_specificity/Mcl1/target/submit_specificity.sh
cat ${OUT}/08_specificity/Mcl1/target/specificity.csv
```

`--exclude` takes the target's own accession and nothing else. **Do not exclude
paralogs** — they are the result. For Mcl1 the Bcl-2 family *is* the known
selectivity liability.

The Foldseek DB is built once and cached at `<proteome-dir>/foldseek`, shared
by every target searched against that proteome. It rebuilds automatically if
structures are added or replaced.

#### Validation (Mcl1, human proteome, 23,586 structures)

The control that justifies the method. The Mcl1 target chain searched against
the human proteome *must* return the Bcl-2 family, and does:

| accession | protein | query-TM | target-TM |
|---|---|---|---|
| Q07820 | MCL1 (self) | 0.944 | 0.331 |
| Q07817 | BCL2L1 / Bcl-xL | 0.856 | 0.461 |
| Q16548 | BCL2A1 | 0.847 | 0.597 |
| P10415 | BCL2 | 0.847 | 0.446 |
| Q07812 | BAX | 0.832 | 0.539 |
| Q92843 | BCL2L2 / Bcl-w | 0.829 | 0.535 |
| Q9HD36 | BCL2L10 | 0.801 | 0.488 |
| Q9BXK5 | BCL2L13 | 0.752 | 0.212 |
| Q5TBC7 | BCL2L15 | 0.664 | 0.510 |
| — | unrelated background | < 0.48 | — |

Nine family members, then a clean gap from 0.66 to 0.48. The default
`--tm-cutoff 0.5` sits inside it. The same search against the **E. coli**
proteome returns nothing above cutoff — Mcl1 has no bacterial counterpart, so
the control campaign is clear.

#### Three things that are easy to get wrong

**TM must be query-normalized** (`--tm-metric query`, the default). Bcl-xL's
target-normalized TM is 0.461 and Bcl-2's is 0.446 — both *below* cutoff, both
genuine paralogs. The target chain is a 119-residue slice of full-length
(350-residue) Mcl1, so normalizing by target length buries every real hit.
`--tm-metric max` additionally lets a short proteome entry matching a fragment
of the query score 0.755 on alignments covering a third of it.

**The e-value column is meaningless under `--alignment-type 1`.** TM-align mode
does not produce homology e-values. Measured: Mcl1 vs its own AlphaFold model,
query-TM 0.944, **e-value 6.3E-01** — while an unrelated protein at TM 0.24
scored 2.4E-01, i.e. "better". Any threshold deletes true hits; an earlier run
with `--max-evalue 1e-3` reported 0 hits for all 7,987 designs for exactly this
reason. Decide on `--tm-cutoff` alone. The script warns if you combine them.

**Memory scales with `--workers`, not `--cpus`.** Each Foldseek process builds
its own index of the whole proteome. 8 workers × 23,586 structures against
`--mem 16G` is killed mid-search (`Kmer matching step died`). Budget roughly
`n_structures / 1500` GB per worker; the generator prints the figure and warns.

#### `--query epitope` / `--query macrocycle`: retired

The paper's Stage 4 reads as a per-design epitope screen. It does not work, and
the failure is fundamental rather than a tuning problem.

Same designs, same human proteome:

* default prefilter: **31 hits across 7,987 queries**, 0 designs flagged
  (7,987 is `hits.tsv` — everything that passed step 4 — not the 5,606
  consensus hits; see the note under "Which design list" below)
* exhaustive (`--prefilter-mode 2`), one design, ranked by query-TM:

| rank of 23,586 | hit | query-TM |
|---|---|---|
| 1–15 | unrelated proteins | 0.53–0.60 |
| 486 | Q07817 Bcl-xL | 0.439 |
| **849** | **Q07820 Mcl1 — the protein the patch was cut from** | 0.425 |
| 13,686 | Q07812 Bax | 0.321 |

Read the bolded row first: the query is a patch cut out of Mcl1, and Mcl1
itself came 849th. Nearly a thousand unrelated proteins matched the patch
better than the protein it came from.

The reason is size. At 27 residues, and discontinuous at that, the patch is
little more than a few fragments of helix. The problem is **not** that it
fails to align — it aligns to almost everything. It is that aligning stops
meaning anything: a fragment that short superposes about as well onto an
unrelated protein as onto its own parent, so the scores all land in the same
narrow band (top fifteen 0.53–0.60, Mcl1 0.425) and a high TM no longer
indicates relatedness. TM-score needs enough structure to tell one fold from
another, and this query does not carry it.

That also explains the first bullet. Foldseek normally screens candidates with
a fast k-mer match and only structurally aligns the survivors; here the screen
discarded nearly everything and the search returned 31 hits, which looks like
a prefilter tuned too aggressively. `--prefilter-mode 2` turns the screen off
and aligns every query against every structure in the database. The search
then returns 11.7 million alignments — and sorting those by query-TM gives
exactly the table above. The prefilter was not withholding a better answer;
it was hiding the fact that there was no answer to find.

There is also no per-design signal to look for in the first place: all designs
in a campaign share one epitope on one target, so the question has one answer
per campaign. Both modes still run, and print this evidence when they do.

#### 8c. Epitope conservation (optional annotation — retired to `QC/`)

> **Not part of a campaign run.** This was a *sequence* proxy for
> cross-reactivity: how conserved the target epitope is in each Foldseek hit.
> Step 8d/8e now graft every design onto those same hits and measure the
> Rosetta ddG directly (`per_paralog` in `counter_screen_gap.csv`), which
> answers the same question by measurement rather than by proxy. 08c is no
> longer a step-9 ranking input. Run it if you want a per-design epitope table
> to read by hand; skip it otherwise and save ~8 min.
>
> Both the generator and its worker live in `QC/`. They still need
> `08_specificity_filter.py`, which stays in the root because the step-8 array
> needs it there, so each looks beside itself first and then in the parent.
> `08d_build_counter_complexes.py` used to import `load_hits()` and
> `epitope_positions()` from the worker; it now carries its own copies, so the
> counter screen has no dependency on anything in `QC/`.

Step 8 finds relatives of the target; it cannot say whether they would bind the
same designs. Two paralogs at the same TM can differ completely in the groove.
`08c_epitope_conservation.py` answers that per design, with no new structure
prediction: the target-mode search already produced a residue-level alignment,
so each design's contact residues are mapped through it and checked for
identity in the hit.

```bash
python ${PIPE}/QC/08c_generate_conservation_pipeline.py \
  --hits-tsv      ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --foldseek-hits ${OUT}/08_specificity/Mcl1/target/foldseek_hits.tsv \
  --out-dir       ${OUT}/08_specificity/Mcl1 \
  --exclude ${X}
bash ${OUT}/08_specificity/Mcl1/target/submit_conservation.sh
```

One CPU core, no GPU, no container needed (the worker and the step-8 module it
imports are stdlib-only; `--sif` is there if your site requires an image). The
cost is one PDB read and one contact scan per design: ~1 min per 1,000 designs,
so ~8 min for the full 7,987 and seconds for a `--designs-csv` selection. The
generator refuses a stale `foldseek_hits.tsv` up front rather than letting the
job queue and fail.

| output | contents |
|---|---|
| `epitope_conservation.csv` | one row per (design, hit): `n_epitope`, `n_identical`, `pct_identical`, `wpct_identical`, `n_contacts`, and the actual substitutions, e.g. `L213>M;R263>K` |
| `epitope_conservation_by_design.csv` | one row per design: its worst hit, `worst_pct_identical` and `worst_wpct_identical`. Annotation only — **not** a step-9 ranking input (see below) |

**Rank on `wpct_identical`, not `pct_identical`.** Residue counting gives a
glancing contact the same weight as a deeply buried one, so the unweighted
fraction tracks epitope *size*: in the Mcl1 run every design engaged exactly
7 conserved positions, making `pct_identical` almost exactly `7 / n_epitope`.
The weighted version divides each residue's contribution by how many close
heavy-atom pairs it actually makes, so it measures where the design sits rather
than how wide it spreads. Residue numbers in `conserved_res` / `substituted_res`
are PDB numbering, not positions in the chain — the target is usually trimmed,
so the two differ.

`--identity-cutoff` (default 0.5) sets what counts as flagged. Hits below
`--tm-cutoff` are ignored, and `--exclude` takes the target's own accession —
without it the target matches itself and every epitope residue looks conserved.

Conservation is a prioritisation signal, not a verdict — a shared groove makes
binding plausible, not certain. The counter-screen below measures it directly,
which is why this step is annotation rather than a campaign stage.

#### 8d/8e. Counter-screen: ddG on the paralogs

**This is the campaign's specificity measurement.** 8d grafts every design onto
every paralog step 8 found, step 7 scores those complexes, and 8e turns the
result into a per-design selectivity gap. It runs on every design × every
paralog, so the complex count is the product of the two: on Mcl1, **5,606
consensus hits × 12 paralogs above the TM cutoff = 67,272 complexes**, each
one grafted and then scored by step 7. That took 97.6 core-hours, about **8
core-hours per paralog** — so the cost scales linearly with how many relatives
step 8 finds, and a target with 30 paralogs instead of 12 costs two and a half
times as much for the same design count.

Two things sit either side of it and are *not* campaign stages. `QC/8c`
conservation is cheaper but only proxies the same question from sequence
identity, so the counter-screen supersedes it. Re-folding the finalists with
AfCycDesign or CyclicBoltz1 against each paralog would be the stronger
measurement, but costs GPU hours and **is not implemented** — there is no
script for it. If you want it, it is a manual step 4/5 run on hand-built
design-plus-paralog inputs.

**Steps 7 and 8 annotate; they do not filter.** Every design that reaches them
gets a ddG, a SAP, a CMS and a selectivity gap. The
ranking and cutoffs belong to the final clustering stage, which can then be
re-run with different weights without recomputing any of this. `07b --select`
exists for exploring the distributions, not as a gate in the pipeline.

The counter-screen needs **no structure prediction**. Step 8 already aligned the target to
each paralog residue by residue; those matched CA pairs give a Kabsch transform,
and applying it to the macrocycle lands the design on the paralog in its bound
orientation. The result is an ordinary two-chain complex, which step 7 scores
with the code you already validated on the target.

```bash
# 1. graft  (one job, 8 forked workers; drop the generator and call
#            08d_build_counter_complexes.py directly for a small set)
python ${PIPE}/08d_generate_counter_pipeline.py \
  --hits-tsv      ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --foldseek-hits ${OUT}/08_specificity/Mcl1/target/foldseek_hits.tsv \
  --proteome-dir  ${G} \
  --designs-csv   ${OUT}/07_rosetta_outputs/Mcl1/rosetta_metrics.csv \
  --out-dir       ${OUT}/08_specificity/Mcl1 \
  --exclude ${X} --workers 24
bash ${OUT}/08_specificity/Mcl1/counter/submit_graft.sh

# 2. score the grafts with step 7, unmodified (08d prints this command,
#    with $PIPE/$OUT folded back in, when it runs)
python ${PIPE}/07_generate_rosetta_pipeline.py \
  --cboltz-out  ${OUT}/08_specificity/Mcl1/counter \
  --designs-csv ${OUT}/08_specificity/Mcl1/counter/designs.csv \
  --out-dir     ${OUT}/08_specificity/Mcl1/counter/rosetta \
  --rosetta-sif ${PIPE}/containers/rosetta_pyrosetta.sif \
  --engine pyrosetta --chunk-size 2000 --workers 55 --queue 'gh-bio,gh-preempt-low'
bash ${OUT}/08_specificity/Mcl1/counter/rosetta/submit_rosetta.sh

# 3. merge: the array writes logs/rosetta_task*.csv, 07b makes rosetta_metrics.csv
python ${PIPE}/07b_merge_rosetta_csvs.py ${OUT}/08_specificity/Mcl1/counter/rosetta

# 4. the gap, and its distribution
python ${PIPE}/08e_counter_screen_gap.py \
  --target-csv  ${OUT}/07_rosetta_outputs/Mcl1/rosetta_metrics.csv \
  --counter-csv ${OUT}/08_specificity/Mcl1/counter/rosetta/rosetta_metrics.csv \
  --out-dir     ${OUT}/08_specificity/Mcl1/counter
```

`gap = ddG(paralog) − ddG(target)`. ddG is negative for favourable binding, so a
large positive gap is good: the design prefers the target. Near zero means it
cannot tell them apart; negative means it prefers the paralog. 8e prints an
ASCII histogram — **read it before choosing a cutoff.** A bimodal split invites
a threshold; a smooth continuum means rank and take a top fraction instead of
inventing one.

**The gap is clamped** (`--clamp-at 0`). The graft is rigid, so a paralog whose
groove cannot accommodate the macrocycle at all scores +2,480 rather than +12 —
the sign is informative, the magnitude is not, and ranking on the raw number
would put the worst clashes at the top of the list. The clamped gap is bounded
by |ddG(target)| and reads as "no measurable binding to any paralog".
`gap_raw` keeps the unclamped value and `n_bound` counts how many paralogs the
design actually binds (ddG < `--bind-threshold`, default −20).

Residual positive ddG is expected and is not a bug: `interface_metrics.xml`
repacks and minimises side chains but never moves backbone — deliberately, since
that is the protocol the target run used and changing it would make the two
incomparable. A paralog whose groove differs at the backbone level simply cannot
host the macrocycle in this pose, which is exactly what the screen asks.

**The fit is local, not global** (`--fit-on epitope`, the default). Superposing
on all aligned positions minimises whole-chain RMSD, which at TM 0.85 still
leaves the groove a couple of ångström off — enough to put the macrocycle inside
the paralog's backbone. Measured on 20 Mcl1 designs with a whole-chain fit: ddG
median **+13,877 kcal/mol**, i.e. pure clash. Fitting on the design's own contact
residues (plus `--fit-pad` neighbours) places the binding site instead. On a
fixture whose groove is identical but whose far end is bent, the whole-chain fit
displaces the macrocycle 1.5 Å and the epitope fit 0.00 Å. `--fit-on all`
reproduces the old behaviour.

**The paralog is trimmed to its aligned region** (`--trim-hit aligned`, the
default). A proteome contains proteins much larger than the target: one Mcl1 hit
is 1,220 residues of which 96 align. Superposing that shared domain drapes the
other 1,100 residues around the grafted macrocycle, and your trimmed target has
no counterpart for any of it — measured ddG +14,699 kcal/mol, with 16 of 26
clashing residues outside the alignment and at good pLDDT. Keeping only aligned
residues removes them. `--trim-hit span` keeps the contiguous first..last aligned
range instead (so internal insertions stay), `none` keeps the whole chain.
`--trim-pad` defaults to 0: padding reaches into exactly the unaligned flanks
that trimming exists to remove.

8d writes `graft_report.csv` with the fit mode, CA pairs used, superposition
RMSD and `hit_res_kept`/`hit_res_total` per (design, paralog), and refuses any
graft worse than `--max-fit-rmsd` (default 5 Å). The RMSD is over the fitted
subset, so epitope-mode values are small by construction — judge the result by
the ddG distribution, not by this number.

#### Result on the Mcl1 control (human proteome, 5,606 designs × 12 hits)

67,272 complexes, 0 errors, 97.6 core-hours (~5 s each).

| | ddG median | q1 | min |
|---|---|---|---|
| on the target (step 7) | **−47.15** | −50.69 | −71.01 |
| on the worst paralog (8e) | **−26.07** | −29.10 | −43.28 |

| gap (paralog − target) | value |
|---|---|
| min / median / max | 4.15 / **20.90** / 47.50 |
| designs with gap ≤ 0 | **0 / 5,606** |
| designs binding ≥ 1 paralog at ddG < −20 | **5,210 / 5,606 (93%)** |
| (design, paralog) pairs below −20 | 13,770 / 67,272 (20%) |

Four things this establishes:

1. **No cutoff is defensible.** The gap distribution is a smooth, slightly
   right-skewed unimodal curve with no valley — 15 designs below 7, a peak of
   1,228 at 19.6–22.7, a tail of 6 above 44. Any threshold would be arbitrary.
   Use the gap as a **ranking** column in the final stage, not as a gate.
2. **Selectivity is relative, not absolute.** No design prefers a paralog, but
   93% bind at least one at ddG < −20 against −47 on target. "0 designs flagged"
   would overstate this considerably.
3. **The method sorts real paralogs from architectural coincidences on its
   own.** Of the 12 Foldseek hits, the large non-Bcl-2 proteins are the worst
   case for almost nobody — SEC31A (O94979) and O95104 for 4 designs each, and
   BCL2A1, Bcl-w and Q8NEK8 for none. Nothing told the pipeline which hits were
   genuine; ddG did it. (Gene names for O95104 and Q8NEK8 are in
   `<proteome-dir>/accessions.tsv`, which 08_resolve_accession.py caches.)
4. **The liability is BCL2, not Bcl-xL.** BCL2 is the worst case for 2,119
   designs against Bcl-xL's 481, with BCL2L13 (1,191) and BCL2L10 (1,168) next.
   So the gap is a genuine multi-paralog score rather than a disguised Bcl-xL
   metric — which is not what the Mcl1 selectivity literature would predict.

**The approximation:** the macrocycle keeps the pose it adopted on the target,
and only step 7's FastRelax moves anything. That is standard cross-docking
practice and it is a *ranking*, not a verdict — it cannot find a paralog that
binds the same macrocycle in a different mode. Designs in the middle of the
distribution are the ones where re-folding the complex would actually change
the answer; designs at the extremes rarely move.

**`--designs-csv` is `rosetta_metrics.csv`, not the consensus list.** 8e
computes the gap as `ddG(paralog) - ddG(target)`, so a design with no target
ddG yields nothing whatever you do with it. Filtering on the file that *has*
the target ddGs means a design whose step-7 job errored is never grafted,
instead of being grafted against every paralog and then dropped at 8e. With
`07b` reporting `errors 0` the two lists are identical; they diverge only when
step 7 fails on something.

Needs numpy (for the Kabsch fit), so pass `--sif` if your compute nodes lack it.

**Disk.** Each complex is a paralog plus a macrocycle, ~150 KB. 5,606 designs ×
12 paralogs is about 10 GB under `complexes/`. They regenerate from the
alignment in minutes, so delete them once step 7 has scored them. Raise step 7's
`--chunk-size` (2000 rather than the default 200) so 67,272 complexes become 34
array tasks instead of 337 — per-task PyRosetta startup is the only fixed cost.

**What step 9 takes from step 8.** The specificity axes in the composite are
`gap` and `n_bound`, both from `counter_screen_gap.csv`. Epitope conservation
is not among them: it proxies cross-reactivity from sequence identity, and the
counter-screen measures the same thing directly, so it adds nothing to the
ranking. `09_select_candidates.py` still accepts `--conservation-csv` and
ignores it, so older command lines keep working.

### 9. Candidate selection

The one stage that decides. Joins everything steps 4-8 annotated, canonicalises
each macrocycle to the intein's +1 nucleophile, clusters, and selects N designs
ranked best to worst.

```bash
python ${PIPE}/09_select_candidates.py -n 200 \
  --sequences   ${OUT}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
  --rosetta-csv ${OUT}/07_rosetta_outputs/Mcl1/rosetta_metrics.csv \
  --gap-csv     ${OUT}/08_specificity/Mcl1/counter/counter_screen_gap.csv \
  --hits-tsv    ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --strata 4 --max-n-bound 1 --controls-pct 100 \
  --out-dir     ${OUT}/09_selection/Mcl1
```

> **This assumes 05b was run with its own `--afcyc-csv`.** If it wasn't, the
> five confidence metrics are absent from `consensus_hits.csv` and this command
> ranks on the rosetta and gap axes alone. It still runs and still looks
> normal — the only signal is a shorter `composite over` line. See
> [below](#afcyc) for the two-flag form, and note that `--hits-tsv` is not a
> substitute: it only fills the `pdb` column.

Every metric source is optional; give what you have. **Read the `composite
over` line in the output before trusting a ranking** — it names every axis
actually used, and is the one place a silently missing input shows up.
Outputs `candidates.csv`, `candidates.fasta`, `controls.csv`, `controls.fasta`
and `selection_params.json`.

#### `candidates.csv` columns

| column | meaning |
|---|---|
| `rank` | 1 = best composite. The file is ordered by it. |
| `design` | design id, as it appears everywhere upstream |
| `sequence` | **what to order**: canonicalised so the intein's +1 residue is first |
| `length` | residues in the ring |
| `minus1` | last residue of `sequence` — the N-extein junction (see below) |
| `composite` | 0 = best. Mean percentile rank across the metrics; see *Composite score*. |
| `stratum` | which score band it came from, 1 = best. Regress hit rate against this. |
| `cluster` | id of its sequence cluster — the design that leads that cluster |
| `cluster_size` | how many designs are in it. Large = a heavily resampled motif. |
| `ddg` | Rosetta interface ΔΔG, kcal/mol, from step 7. More negative = tighter. |
| `sap` | spatial aggregation propensity of the macrocycle. Lower = less sticky. |
| `cms` | contact molecular surface, Å². Higher = more interface buried. |
| `gap` | `ddG(worst paralog) − ddG(target)` from 8e. Higher = more selective. |
| `n_bound` | off-targets bound at ddG < −20, of those screened. Lower = cleaner. |
| `worst_paralog` | which relative it binds best — its specific liability |
| `iptm`, `confidence_score`, `rmsd_binder` | AlphaFold/Boltz confidence and pose agreement from step 5 |
| `pdb` | path to the design model. **Empty unless `--hits-tsv` is given.** |

Only the metrics you supplied appear. Every component is written out, so the
ranking can be recomputed with different weights without rerunning anything.

#### `controls.csv` columns

| column | meaning |
|---|---|
| `id` | `neg_001` / `scr_001`, so a control is never mistaken for a candidate |
| `type` | `negative` or `scramble` |
| `parent` | the candidate this control is paired with. Always set. |
| `design` | for a negative, the real design used. Empty for a scramble, which is synthetic. |
| `sequence` | what to order |
| `length`, `minus1` | as above |
| `minus1_match` | does it keep the parent's junction residue? See below. |
| `identity_to_parent` | fraction of identical positions. **Read this** — it says how matched the control really is. |
| `composite` | the negative's own composite score. Empty for scrambles. |
| `note` | plain-language description, including `matched` / `partially matched` / `UNMATCHED` for negatives |

#### Ser+1

CfaGEP and Gp41-1 splice onto a +1 nucleophile, so every ordered sequence must
start with the ring's Ser. A macrocycle has no inherent start, so this is a
**rotation, not a filter** — and it must happen before deduplication.

Measured on the Mcl1 set: every design carries **exactly one** Ser (step 3
enforces it), so the rotation is unambiguous, but only **479/4,885 already
start there**. Rotating first collapses **818** duplicate designs where a plain
string comparison finds 589 — the extra 229 are the same ring written from a
different start point, which would otherwise occupy two wells each.

`--nucleophile` takes C or T for other inteins.

#### The −1 residue (`minus1`) is confounded by accident

A macrocycle is a ring, so it has no beginning. Making it with an intein means
opening the ring, and the intein dictates where: at the Ser, which must be +1.
Whatever preceded that Ser in the ring therefore becomes the **last** residue of
the linear peptide, sitting at the junction the intein ligates:

```
ring:    ...V-G-A-[S]-K-P-D...      Ser is the forced opening point
opened:  S K P D V V H R Y I G A    -> minus1 = A
                               ^ the N-extein junction residue
```

Nobody chose it — RFdiffusion did, by where it placed the Ser. It is a known
splicing determinant and far from uniform:

Measured on `05_cyclicboltz_outputs/Mcl1/consensus_hits.csv` (the Mcl1
campaign, 5,606 designs): each sequence rotated so its Ser sits at +1, then
the final residue of the rotated ring counted.

| −1 residue | G | Y | V | E | I | K | L | 10 others |
|---|---|---|---|---|---|---|---|---|
| share | 31.4% | 12.6% | 9.3% | 9.3% | 9.0% | 8.2% | 7.7% | ≤3.6% each |

Deduplicating to the 4,431 distinct rings barely moves it (G 26.9%), and
neither does `--max-n-bound`, so this is a property of what RFdiffusion and
MPNN produce rather than of any filter. Recompute it for your own target
before relying on the shares — the skew is general, the values are not:

```bash
python3 -c '
import csv, sys
from collections import Counter
rows = [r["sequence"] for r in csv.DictReader(open(sys.argv[1])) if r.get("sequence")]
rings = [s[s.find("S"):] + s[:s.find("S")] for s in rows if "S" in s]
c = Counter(r[-1] for r in rings); n = len(rings)
print(f"n={n}")
for aa, k in c.most_common():
    print(f"  {aa} {k:>5} {100*k/n:5.1f}%")
' ${OUT}/05_cyclicboltz_outputs/${DNAME}/consensus_hits.csv
```

Left alone, roughly a third of any selection is glycine at −1 and a dead well
cannot be told apart from a badly-splicing junction. `--balance minus1` is
therefore **on by default**; it spreads the selection over the junction
residue, which also yields junction-preference data from the same experiment.

#### Why not just take the top N

The top of a design list is near-duplicates — a few backbones resampled with
one or two substitutions and almost no predictor variance. Selection is
therefore **best-in-cluster**: designs are clustered at `--seq-identity`
(default 0.8, within a length), and `--max-per-cluster` (default 1) caps how
many of a cluster can be taken.

#### `--strata`: sampling across the score range

`--strata N` splits the ranked list into N equal contiguous bands and takes an
equal share from each, instead of taking the best N overall. With `-n 64
--strata 4` over 4,431 distinct designs:

```
ranked list       band 1         band 2          band 3          band 4
(best -> worst) [ 1..1108 ]  [ 1109..2216 ]  [ 2217..3324 ]  [ 3325..4431 ]
                     |             |               |               |
 16 taken from each: 16            16              16              16
```

Band 1 is still best-in-cluster from the top quarter, so the best designs are
kept. The other 48 wells deliberately test designs the pipeline rates
progressively worse.

**Why.** If all 64 come from the top and the plate comes back dead, nothing has
been learned: "the scores are meaningless" and "the scores are right and this
family is bad" look identical. With a spread the predictions are testable — a
hit rate that falls from band 1 to band 4 says the scoring works and can be
trusted harder next round; a flat rate says it does not, before another
campaign is built on it. The `stratum` column in `candidates.csv` is what the
hit rate gets regressed against.

**Choosing `--strata`.** Set it from `-n`, not from the size of the pool. What
matters is designs per band, `n / strata`, because that is the sample size
behind "did band 1 beat band 4?".

| `-n` | `--strata` | per band |
|---|---|---|
| 16–24 | 2 | 8–12 |
| 32–48 | 3 | 11–16 |
| 48–96 | **4** | 12–24 |
| 96+ | 4–6 | 16–24 |

Aim for 12–20 per band and never go below ~8: with 5 per band, two hits versus
one is noise. `--strata 4` is a sound default for anything in the 48–96 range.

The pool size only decides whether each band holds enough distinct clusters to
fill its quota. On the Mcl1 set — 5,606 designs → 4,431 distinct rings → 2,554
clusters — a quarter-band holds ~640 clusters for 16 picks, a 40× margin. If a
band ever runs short the cluster cap is relaxed to fill it, visible as
`selected X/N ... in Y cluster(s)` with Y well below N.

**It can be inert, and that is informative.** On the Mcl1 data `--strata`
barely changes the selection, because `--max-per-cluster 1` already forces the
picks deep into the ranked list — even `--strata 1` reaches the 67th percentile
of the composite:

| | composite range | ddG | clusters |
|---|---|---|---|
| `--strata 1` | 0.096–0.669 | −61.5…−37.1 | 58 |
| `--strata 4` | 0.096–0.669 | −61.5…−36.0 | 63 |
| `--strata 8` | 0.096–0.699 | −62.6…−37.6 | 63 |

The top of that list is the near-duplicate pile-up, so the cluster cap is
already doing the stratification. It would matter more with a higher
`--max-per-cluster`, or on a less redundant campaign — so keep it rather than
assume it is always inert.

#### Off-target engagement: `n_bound` and `--max-n-bound`

`gap` compares the target with the **single worst** paralog. `n_bound` (from
08e) counts how many off-targets the design engages at all. They are related
but not redundant — Pearson r = −0.47 on the Mcl1 set — so both are in the
composite, and `--max-n-bound K` additionally gates on the count *before*
ranking.

Mcl1 control, 5,606 designs against 12 relatives:

| paralogs bound (ddG < −20) | designs | cumulative |
|---|---|---|
| 0 | 396 | 7.1% |
| 1 | 1,049 | 25.8% |
| 2 | 1,633 | 54.9% |
| 3+ | 2,528 | 100% |

With `-n 64 --strata 4`:

| | mean n_bound | gap range | ddG range | clusters |
|---|---|---|---|---|
| no gate | 2.4 | 9.2–40.8 | −61.5…−34.8 | 64 |
| `--max-n-bound 1` | 0.6 | 14.6–42.0 | −61.5…−36.0 | 63 |
| `--max-n-bound 0` | 0.0 | 16.0–39.3 | −57.0…−34.2 | 63 |

`--max-n-bound 1` is free: same ddG range, same clusters, better gap range than
no gate. `0` leaves only 396 designs to pick from and the best ddG slips to
−57. As one of eight equally-weighted composite terms `n_bound` barely moves
the selection on its own (2.4 vs a 2.3 population mean) — gate on it, or raise
its weight with `--weights n_bound=4`.

#### Controls (separate file)

`--controls-pct P` generates `round(N x P/100)` controls into **their own**
`controls.csv` / `controls.fasta`. They are extra entries, not carved out of
`-n`: candidates are the result, controls are plate design, and mixing them
invites a control being reported as a hit.

| type | what it is | controls for |
|---|---|---|
| `scramble` | the candidate's own composition reordered, with **both** junction residues held — Ser at +1 and the −1 residue — so only positions 2..n−1 move | sequence ORDER — matched by construction |
| `negative` | a real design predicted not to bind, as close in sequence to the parent as the low-scoring pool allows | the design being a binder at all |

**Candidates spread the junction residue; controls match it.** The two goals
are opposite. Candidates vary `minus1` so the junction's effect can be learned.
A control exists to isolate one variable, so it should keep its parent's
junction — otherwise a dead well could be a splicing failure rather than
evidence about binding, which is the very confound `--balance minus1` exists to
remove, reintroduced inside the control pair.

So scrambles hold **both** ends: the +1 nucleophile and the parent's −1
residue, shuffling only the interior (`--scramble-free-minus1` disables).
Negatives trade junction against family membership, since insisting on the
junction drags identity to zero and a negative at 0.0 identity is not a matched
control at all. `--neg-minus1-bonus` (default 0.15) sets the exchange rate, in
units of sequence identity:

| `--neg-minus1-bonus` | identity to parent (median) | junction matched |
|---|---|---|
| 0 | 0.33 | 2/8 |
| **0.15** | **0.33** | **5/8** |
| 0.5 | 0.23 | 8/8 |

0.15 buys junction matches for free; 0.5 starts paying for them with family
membership.

Both carry `parent` (the candidate they derive from), `identity_to_parent` and
a `note`. **Read the identity.** A negative at 0.7 identity isolates a few
substitutions; one at 0.15 is a generic non-binder and the `note` says
`UNMATCHED`, with a `[WARN]` when the median is below 0.35. In that case the
low-scoring pool simply holds nothing closer — widen it with `--neg-quantile`,
or rely on scrambles, which are matched by definition. `--neg-min-identity`
refuses weak matches outright instead of labelling them.

`--seed` makes the scrambles reproducible.

#### `--mode dopt`

Best-in-cluster answers "which designs score well". D-optimal answers "which
set tells me most about **why**": it greedily maximises the determinant of the
information matrix over the metric values, length and junction residue, so the
chosen set spreads across the feature space and each feature's effect becomes
estimable. On the synthetic set, `-n 20`:

| mode | ddG range | gap range |
|---|---|---|
| `cluster`, `--strata 1` | −72.1 to −56.7 | 16.7 to 33.8 |
| `cluster`, `--strata 4` | −72.1 to −28.8 | 8.7 to 33.8 |
| `dopt` | −72.1 to −23.1 | 5.5 to 39.6 |

Needs numpy.

**Which to use depends on what the plate is for.** `cluster` is the **default**
— you get it unless you pass `--mode dopt`. It takes the top of each cluster,
so the plate is concentrated where the scores are good, which is what you want
when the goal is for something on it to bind. Pass `--mode dopt` when the goal
is instead to learn *which properties* make a design work, so the next campaign
can be filtered harder: it deliberately includes weak designs and spreads the
selection across length, junction residue and the metric ranges, because a
feature that barely varies on the plate cannot have its effect measured.

The table shows the cost: `dopt` reaches down to ddG −23.1 where `cluster
--strata 1` stops at −56.7. Those weak designs are the ones that make the
comparison possible, and they are also the ones least likely to be hits. A
first campaign against a new target usually wants `cluster`; `dopt` earns its
place once you have hits and want to know what they have in common.

#### Composite score

Percentile rank per metric (0 = best), averaged. Direction is handled per
metric: ddG, SAP, iPAE, RMSD and `n_bound` lower-is-better; CMS, `gap`, iPTM
and `confidence_score` higher-is-better. `--weights gap=3,ddg=1,sap=0,cms=0` reweights or
drops any of them; weight 0 removes a metric entirely. Every component is
written to `candidates.csv` so the ranking can be recomputed differently
without rerunning anything.

### Wall-time reporting (any stage)

```bash
rod_walltime () {   # usage: rod_walltime 04_afcycdesign_outputs
    local ids
    ids=$(ls "$1"/*/logs/*.log 2>/dev/null | grep -oE '[0-9]{6}' | paste -sd, -)
    [ -z "$ids" ] && { echo "No log files or valid 6-digit job IDs found."; return; }
    echo -e "jobid\twall time used (seconds)"
    sacct -j "$ids" --format=JobID,ElapsedRaw --noheader --parsable2 \
      | grep -v -E '(\.batch|\.extern)' | awk -F'|' '{print $1 "\t" $2}' | sort -n
}
```

## Step 6 (Chai-1 tiebreak): retired

Step 6 was meant to arbitrate the designs where AfCycDesign and CyclicBoltz1
disagree, by folding them a third time with Chai-1 and taking a majority vote.
**It does not work and its rescues are excluded from the final hit list.**

A paired positive control over 100 step-05 consensus designs (Mcl1, chai-lab
commit 27e6055), where both existing predictors already agree on the pose:

| | pose recovery < 2 Å | median RMSD |
|---|---|---|
| linear binder (default) | 4 / 100 | 9.20 Å |
| head-to-tail covalent bond (`--cyclic`) | 3 / 100 | 8.97 Å |

McNemar exact p = 1; Wilcoxon signed-rank p = 0.60 on the paired RMSD
differences. Target RMSD median 1.44 Å, so the measurement itself is sound.
ipTM tracks gross placement but not binding mode — the most confident
quartile (ipTM 0.83–0.90) still recovered only 2/25 at median 5.23 Å — so no
confidence threshold salvages it either.

Chai-1 has no cyclic position encoding. `--cyclic` declares the macrocycle as
an intra-chain covalent bond through `--constraint-path`, which chai-lab
accepts but was never trained on (`examples/covalent_bonds/README.md`: *"Chai-1
was not trained on intra-chain bonds (e.g., disulfides), and we have not
evaluated whether specifying such bond information yields expected
behaviors."*). The restraint file parses under chai-lab's own
`parse_pairwise_table`, so the null result is the model's response, not a
malformed input.

The scripts are kept so this can be re-tested against a future chai-lab
release — one that adds cyclic position encoding, rather than only a bond in
the graph, would be worth re-running:

```bash
# two arms, same 100 designs (seeded sampling), differing only in --cyclic
for ARM in linear cyclic; do
  [ $ARM = cyclic ] && CYC=--cyclic || CYC=
  python ${PIPE}/QC/06_generate_chai_tiebreak_pipeline.py \
    --cboltz-out ${BASE}/05_cyclicboltz_outputs/Mcl1 \
    --out-dir ${BASE}/06_chai_outputs/Mcl1/control_${ARM} \
    --chai-sif ${PIPE}/containers/chai-1_gh200.sif \
    --control-from ${BASE}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
    --control-n 100 --workers 15 --queue 'gh-bio,gh-preempt-low' $CYC
  bash ${BASE}/06_chai_outputs/Mcl1/control_${ARM}/submit_chai.sh
done

python ${PIPE}/QC/06c_compare_chai_arms.py \
  --linear ${BASE}/06_chai_outputs/Mcl1/control_linear \
  --cyclic ${BASE}/06_chai_outputs/Mcl1/control_cyclic \
  --out-csv ${BASE}/06_chai_outputs/Mcl1/control_paired.csv
```

Copy an existing `msa/dir` into both output directories first to skip the
ColabFold prep job (`submit_chai.sh` skips prep when it finds `msa/dir/READY`).

To run step 6 as a tiebreaker anyway, generate without `--control-from`, then
pass `--include-rescues` to `06b` — it will warn, because the verdicts are
not validated evidence.

## 2b. Why chain normalization is required

**RFdiffusion does not reliably put the diffused macrocycle on chain A.**
It honors whatever letter the contig gives the fixed/target block, and
assigns the unlabeled diffused block whatever letter is left over — so if
your target's own chain happens to be `A` (very common), the macrocycle
often comes out as chain `B` and the target keeps `A`.

**Step 3 hard-codes chain A** in three places: ProteinMPNN's
`--pdb_path_chains "A"`, `fast_relax_cyclize.xml`'s `<Chain chains="A"/>`,
and `03b_fastrelax_worker.py`, which threads the
designed sequence onto chain A. If the macrocycle is on B instead,
ProteinMPNN redesigns the *target*, and `PeptideCyclizeMover` then fails
with `res2.is_bonded(res1)` trying to close a peptide bond on a chain that
was never diffused as cyclic.

Later stages are more forgiving — `07_rosetta_metrics.py` and
`08d_build_counter_complexes.py` detect the macrocycle as the shorter chain
and accept `--macrocycle-chain` / `--target-chain` to override — but step 3
runs first, so unnormalized backbones never reach them.

`02b_normalize_chains.py` relabels the chain with fewer residues to `A` (the
macrocycle is always far shorter than the target domains here — 8–18 vs.
70–300+ residues) and everything else to `B`, `C`, … A backbone where this
heuristic looks unsafe (fewer than 2 chains, or the "short" chain
implausibly long) is skipped with a warning rather than silently
mislabeled — check those by hand rather than assume they're fine.

Point step 3's `--backbones-dir` at the **normalized** output directory,
not RFdiffusion's raw output.

## Input TSV format

Tab-separated, header required. `design_name` and `pdb_path` are required;
every other column is optional.

```
design_name	pdb_path	target_chain	hotspots	length	target_pos
MCL1_campaign	/data/targets/mcl1.pdb	A	A224,A227,A252,A263,A266	10-14	A170-320
MDM2_campaign	/data/targets/mdm2.pdb	A	A54,A57,A72,A93,A96	16-18
GABARAP_campaign	/data/targets/gabarap.pdb	A		12-18
```

- `target_chain`: the chain of the target to design against. Required when a
  row has no hotspots (unless the PDB has a single chain); optional
  otherwise, but must match the hotspot chain.
- `hotspots`: comma-separated `<chain><resnum>` tokens, all on the same
  target chain for a row. Becomes `ppi.hotspot_res`. May be left empty to
  design without hotspot guidance.
- `length`: macrocycle length, single int or `min-max`. Falls back to
  `--default-length` (default `8-18`) if blank/absent. The paper used 16 for
  MCL1, 16-18 for MDM2, 12-18 for GABARAP/RbtA — chosen per-target, not
  universal.
- `target_pos`: restrict design to part of the target chain — one contiguous
  range in the input PDB's own numbering, e.g. `1-66` or `A1-66`. Empty or
  absent = whole chain. See the note below.

Step 0 writes `targets_processed.tsv` with `pdb_path` repointed at the
cleaned files and `target_chain` / `target_pos` always present (blank when
not given). Only the target chain is written to the cleaned PDB; pass
`--keep-all-chains` to keep the others.

Each design gets `contigmap.contigs=[<length> <chain><lo>-<hi>/0]`,
`inference.cyclic=True`, `inference.cyc_chains='a'`, `diffuser.T=50`, and
`ppi.hotspot_res=[...]` — the exact flags from
[`design_macrocyclic_binder.sh`](https://github.com/RosettaCommons/RFdiffusion/blob/main/examples/design_macrocyclic_binder.sh).

## Containers

Definition files are in `containers/`; build each with
`apptainer build <name>.sif <name>.def` on a GH200 node.
`containers/macrocyclic_design_pipeline.programs.install` documents the
non-container installs.

| `.def` | Used by |
|---|---|
| `rfdiffusion_gh200.def` | step 1 |
| `proteinmpnn.def` | step 3 |
| `rosetta_pyrosetta_build.def` | step 3 (FastRelax), step 7 |
| `afcycdesign_gh200.def` | step 4 |
| `CyclicBoltz1_gh200.def` | step 5 |
| `chai-1_gh200.def` | step 6 (builds chai-lab from **unpinned git HEAD** — record the commit) |
| `foldseek_gh200.def` | not yet wired in |

## Notes / things you'll likely need to adjust

- **Merge scripts are not optional.** Each stage's SLURM array writes one CSV
  per task under `logs/`; the stage is not finished until its `*_merge_*`
  script has run. Pass `--expected-tasks N` so missing tasks are reported
  rather than silently dropped.
- Designs that error out are written to a per-stage errors CSV and dropped
  from the hit list. They are neither hits nor non-hits — check the counts
  before treating a stage as complete.
- **Duplicate designs are real and rotation hides them.** On the Mcl1
  consensus list, 4,850 of 5,606 sequences are distinct as strings (13.5%
  share one outright), but only **4,431 are distinct macrocycles** — 21% are
  the same ring as another design, reachable from it by rotation. A `sort -u`
  on the sequence column reports 4,850 and looks like it has deduplicated the
  list while 419 pairs of identical molecules remain in it.
  [3f](#3f-deduplicate-before-folding) collapses them properly, and belongs
  before step 4 so the duplicates are never folded; step 9 collapses them
  again on its own input. Check `dedup_report.csv`'s `representative` column
  when a ring recurs: the same backbone converging across MPNN rounds is weak
  evidence, whereas independent backbones arriving at the same macrocycle is
  real signal.
- Chain conventions differ slightly between the RFpeptides output (macrocycle
  = chain A) and the paper's Rosetta/AfCycDesign scripts (which sometimes
  put the macrocycle on chain B) — each script's chain labeling is matched to
  its own upstream source rather than harmonized, since guessing wrong here
  silently breaks selectors. Check chain IDs in your actual output PDBs
  before running steps 3-5 at scale, and adjust the
  `Chain`/`binder_chain`/`target_chain` arguments accordingly.
- **Designing against part of a target: use `target_pos`, don't crop the
  PDB.** Set the `target_pos` column in the TSV to one contiguous range in
  the input PDB's own numbering (`1-66`, or `A1-66` with the chain letter).
  Step 0 validates that the range lies inside the chain, is not reversed,
  and contains every hotspot; step 1 applies it through the RFdiffusion
  contig (`contigmap.contigs=[<length> <chain><lo>-<hi>/0]`). The cleaned
  PDB is deliberately *not* cropped, so hotspot numbering refers to the same
  residues throughout and nothing needs renumbering. Left empty,
  `01_build_rfpeptides_runs.py` derives the chain's full residue range and
  uses that as the fixed motif.


## Metric sources for step 9 (`--afcyc-csv`)

<a name="afcyc"></a>

**`--afcyc-csv` is not needed at all when `--sequences` already carries the
metrics.** The sequences file is scanned for metric columns itself, so a
`consensus_hits.csv` built by 05b with its own `--afcyc-csv` supplies all five
confidence metrics with no extra flag. The run prints which columns it picked
up, and a closing line naming any metric no input supplied.

An explicit `--*-csv` always wins over the sequences file, and says so when it
shadows a column.

For a consensus file built **before** 05b gained that flag, `ipae` and `rmsd`
are simply missing from it; pass the step-4 file alongside:

| file | supplies |
|---|---|
| `04b afcyc_filter_summary.csv` | `ipae`, `rmsd` |
| `05 consensus_hits.csv` | `rmsd_binder`, `iptm`, `confidence_score` |

All four metric flags are repeatable and also accept a comma-separated list.
Re-running 05b with `--afcyc-csv` is cheaper than remembering any of this — it
only re-merges the task CSVs, and then step 9 needs no afcyc flag.

The two files are not interchangeable where names overlap: `consensus_hits.csv`
holds step-5 **consensus** values (it has `ref_source` and `agree` columns),
not AF-cyclic ones. When several files supply the same column the later
`--afcyc-csv` wins, and the run says so.
