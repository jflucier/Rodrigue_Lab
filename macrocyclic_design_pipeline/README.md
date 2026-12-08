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

| Step | Script | What it does |
|---|---|---|
| 0 | `00_preprocess_pdb.py` | Strips waters/ligands from target PDBs (Methods 2.2.1); writes `targets_processed.tsv` |
| 1 | `01_build_rfpeptides_runs.py` | TSV → per-target RFdiffusion SLURM scripts (RFpeptides cyclic flags) |
| 2b | `02b_normalize_chains.py` | **Required.** Relabels chains so macrocycle=A, target=B (see caveat below) |
| 3 | `03_generate_sequence_design_cycle_pipeline.py` | N× [ProteinMPNN → PyRosetta FastRelax + `PeptideCyclizeMover`] |
| 3c | `03c_bin_by_length_round.py` | Design counts per length per round (reporting only) |
| 3d | `03d_check_cyclization.py` | **QC: measures the macrocycle N-to-C gap.** Run after every step-3 round |
| 3e | `03e_recyclize.py` | Re-closes existing design models with the relax half of step 3 only |
| 4 | `04_generate_afcyc_pipeline.py` | AfCycDesign re-prediction; filters on normalized iPAE / Cα RMSD |
| 4b | `04b_merge_afcyc_csvs.py` | Merges every round's task CSVs → one `afcyc_filter_summary.csv` |
| 4c | `04c_derive_target_cutoff.py` | Derives an RMSD/iPAE cutoff from the score distribution |
| 4d | `04d_check_rmsd.py` | Cross-checks predicted vs relaxed-input RMSD |
| 5 | `05_generate_cyclicboltz_pipeline.py` | CyclicBoltz1 re-prediction; pose agreement with AfCycDesign |
| 5b | `05b_merge_cyclicboltz_csvs.py` | → `consensus_hits.csv` (both agree) + `tiebreak_candidates.csv` (they don't) |
| 6 | `06_generate_chai_tiebreak_pipeline.py` | **Retired as a tiebreaker** — see "Step 6" below. Kept for control runs. |
| 6b | `06b_merge_chai_csvs.py` | Merges Chai CSVs; builds the final hit list. Excludes rescues by default. |
| 6c | `06c_compare_chai_arms.py` | Paired comparison of two Chai control runs |
| 7 | `07_generate_rosetta_pipeline.py` | Rosetta ddG / SAP / CMS on the hit list (Methods 2.4) |
| 7b | `07b_merge_rosetta_csvs.py` | Merges task CSVs; optional cutoff-based selection |

### Scripts you don't call directly

Invoked by the generated SLURM scripts on the compute nodes, inside the
relevant container. Listed here so the numbering isn't confusing — note in
particular that `04_generate_afcyc_pipeline.py` (you run it) and
`04_afcycdesign_filter.py` (the job runs it) are different scripts.

| Script | Called by |
|---|---|
| `03b_fastrelax_worker.py` | step 3's FastRelax array |
| `04_afcycdesign_filter.py` | step 4's array — does the prediction and scoring |
| `05_cyclicboltz_validate.py` | step 5's array — pose comparison and RMSD |
| `06_prep_chai_msas.py` | step 6's MSA prep job |
| `06_chai_score.py` | step 6's array — pose comparison vs AfCycDesign and CyclicBoltz1 |
| `07_rosetta_metrics.py` | step 7's array — runs `interface_metrics.xml`, parses `score.sc` |
| `compare_pdb_input_vs_prediction.py` | standalone debugging utility |

The hit list comes out of step 5 (`consensus_hits.csv`), carried through 6b;
step 7 then measures each hit with Rosetta. `07_rosetta_filter.py` is the
superseded single-process stub — it hard-codes a `rosetta/` subdirectory that
does not exist and runs serially — and can be deleted.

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

Three things bite here. Read them before launching: this stage is the longest
in the pipeline and all three failure modes are silent.

**1. The score function must carry `chainbreak`.** `03b_fastrelax_worker.py`
declares the head-to-tail bond and adds the CUTPOINT variants, but FastRelax
only closes what the score function charges it for. Without a `chainbreak`
weight in `fast_relax_cyclize.xml`, rings drift open a little more each MPNN
round and the pipeline quietly produces peptides that are not macrocycles. In
the first Mcl1 campaign this left only 19% of the hit list closed to within
1.5 A, with the median gap rising 2.00 → 2.55 → 2.71 → 2.74 A over rounds 1-4.
Nothing downstream can detect it: AfCycDesign and CyclicBoltz1 both impose
cyclic position encoding and will predict a closed macrocycle from an open
backbone. Verify before every run:

```bash
grep -c '<Reweight scoretype="chainbreak"' ${PIPE}/fast_relax_cyclize.xml   # must print 1
```

(Match the `Reweight` element, not the bare word: the comment above it also
says "chainbreak", so a plain `grep -c chainbreak` prints 2 and tells you
nothing about whether the weight is actually set.)

**2. There is no `--xml` option.** The generator copies
`fast_relax_cyclize.xml` from beside itself into `<out-dir>` at generation
time, and the jobs read that copy. A stale `${PIPE}` means a whole campaign
run with the wrong score function.

**3. Re-running into an existing `--out-dir` is a no-op.** Every task hits a
resume guard (`round N MPNN output exists, skipping` /
`round N already relaxed, skipping`) and returns immediately. To genuinely
rerun, use a new `--out-dir` or delete the old one first. Note that deleting
it orphans steps 4-7, which reference those PDBs by path.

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

**Check closure after round 1, not after round 4.** The job chain runs all
rounds; a bad score function is cheapest to catch early.

```bash
for f in ${BASE}/03_mpnn_outputs/Mcl1/*/round1/*_r1.pdb; do
  printf '%s\t%s\n' "$(basename "$f" .pdb)" "$f"
done > /tmp/r1.tsv
python ${PIPE}/03d_check_cyclization.py /tmp/r1.tsv --out /tmp/r1_cyc.csv
```

Expect a median near 1.3-1.5 A with most designs under 2.0. A median around
2.0 A with only ~30% closed means the `chainbreak` weight is not in effect --
kill the chain and fix it rather than paying for three more rounds.

`03e_recyclize.py` re-closes existing design models using only the relax half
of this step (no ProteinMPNN, sequences unchanged). It is the cheap way to
test a change to the closure protocol, and `--worst-first` puts the most open
backbones first, where a fix has to prove itself.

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
  ${BASE}/05_cyclicboltz_outputs/Mcl1 --expected-tasks 9
```

Produces `consensus_hits.csv` (AfCycDesign and CyclicBoltz1 agree on the
binder pose within 2 Å) and `tiebreak_candidates.csv` (they don't).
**`consensus_hits.csv` is the hit list.** For Mcl1: 4,864 hits.

### 6. Final hit list

```bash
python ${PIPE}/06b_merge_chai_csvs.py \
  ${BASE}/06_chai_outputs/Mcl1 \
  --cboltz-out ${BASE}/05_cyclicboltz_outputs/Mcl1 \
  --afcyc-csv ${BASE}/04_afcycdesign_outputs/Mcl1/afcyc_filter_summary.csv
```

Writes `final_consensus_hits.csv` (one row per design, carrying the step-04,
step-05 and step-06 metrics side by side) and `final_unique_sequences.csv`
(one row per distinct sequence, best design kept, with `n_designs` /
`n_rounds` / `designs` recording multiplicity). For Mcl1: 4,885 designs →
4,296 unique sequences.

If step 6 was never run, skip this and take `consensus_hits.csv` directly.

### 7. Rosetta interface metrics

```bash
python ${PIPE}/07_generate_rosetta_pipeline.py \
  --designs-csv ${BASE}/06_chai_outputs/Mcl1/final_consensus_hits.csv \
  --cboltz-out ${BASE}/05_cyclicboltz_outputs/Mcl1 \
  --out-dir ${BASE}/07_rosetta_outputs/Mcl1 \
  --rosetta-sif ${PIPE}/containers/rosetta_pyrosetta.sif \
  --max-designs 20 --chunk-size 20 --workers 16 --queue 'gh-preempt-low'

bash ${BASE}/07_rosetta_outputs/Mcl1/submit_rosetta.sh 1-1   # smoke test first

python ${PIPE}/07b_merge_rosetta_csvs.py ${BASE}/07_rosetta_outputs/Mcl1 \
  --expected-tasks 1 \
  --cboltz-csv ${BASE}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
  --afcyc-csv ${BASE}/04_afcycdesign_outputs/Mcl1/afcyc_filter_summary.csv
```

With step 6 retired there is no `06b` output to join against, so `07b` does the
join itself: `--cboltz-csv` brings the sequence, round and CyclicBoltz1 metrics,
`--afcyc-csv` the iPAE / RMSD / pLDDT, under the same column names `06b` used.
(`--hits-csv final_consensus_hits.csv` still works if a step-6 run exists.)
`--select` needs `ipae_afcyc`, so it needs `--afcyc-csv`.

**This is a measurement step, not a filter.** It computes ddG, SAP and CMS for
every design and writes `rosetta_metrics.csv` with the full distribution;
`07b` prints the quartiles so you can choose cutoffs for *your* target, as the
paper did per target (Supplementary Fig. 4). Pass `--select` to `07b` to also
write `rosetta_selection.csv`, which reproduces the paper's union of two
candidate lists — one passing the Rosetta cutoffs, one passing an iPAE cutoff
— with a `selection` column recording which (`rosetta` / `ipae` / `both`).

**CPU only** — no `--gres=gpu`, unlike steps 1 and 3–6. Rosetta is
single-threaded, so `--workers` is one process per core and `--cpus` defaults
to `1 × workers`. ddG uses `repeats=5` with a relax mover, so budget minutes
per design: run the `--max-designs 20` smoke test above, read the median from
`07b`'s `time` line, and size `--chunk-size` and `--time` from that before
launching the full ~4,900.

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
  python ${PIPE}/06_generate_chai_tiebreak_pipeline.py \
    --cboltz-out ${BASE}/05_cyclicboltz_outputs/Mcl1 \
    --out-dir ${BASE}/06_chai_outputs/Mcl1/control_${ARM} \
    --chai-sif ${PIPE}/containers/chai-1_gh200.sif \
    --control-from ${BASE}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \
    --control-n 100 --workers 15 --queue 'gh-bio,gh-preempt-low' $CYC
  bash ${BASE}/06_chai_outputs/Mcl1/control_${ARM}/submit_chai.sh
done

python ${PIPE}/06c_compare_chai_arms.py \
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
often comes out as chain `B` and the target keeps `A`. Every downstream
piece of this pipeline (`fast_relax_cyclize.xml`, `interface_metrics.xml`,
`03b_fastrelax_worker.py`, ProteinMPNN's `--pdb_path_chains`) assumes
macrocycle=A, target=B. If that assumption is wrong for a given backbone,
ProteinMPNN redesigns the *target* instead of the macrocycle, and
`PeptideCyclizeMover` then fails with `res2.is_bonded(res1)` trying to
close a peptide bond on a chain that was never diffused as cyclic — this
is exactly what happened with the dnaJ campaign backbones.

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
- ~12% of final designs share a sequence with another design (different
  backbone or MPNN round converging on the same peptide). Use
  `final_unique_sequences.csv` before ordering anything, and check the
  `designs` column: the same backbone recurring across rounds is weak
  evidence, whereas independent backbones converging is real signal.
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
