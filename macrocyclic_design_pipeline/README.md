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
| 8 | `08_resolve_accession.py` | Gene name → UniProt accession, read from the proteome's own DBREF lines |
| 8 | `08_generate_specificity_pipeline.py` | Foldseek specificity gate: does the **target** have structural relatives in the host proteome (Methods 2.4, Stage 4) |
| 8b | `08b_merge_specificity_csvs.py` | Stitches per-shard CSVs when `--workers`/`--n-shards` > 1 |
| 8c | `08c_generate_conservation_pipeline.py` | Writes the SLURM job for the conservation pass (one small CPU job) |
| 8c | `08c_epitope_conservation.py` | Worker: per design, how much of its epitope is conserved in each step-8 hit |
| 8d | `08d_generate_counter_pipeline.py` | Writes the SLURM job for the grafting (one job, forked workers) |
| 8d | `08d_build_counter_complexes.py` | Worker: grafts each design's macrocycle onto the paralogs, via the step-8 alignment |
| 8e | `08e_counter_screen_gap.py` | `ddG(paralog) − ddG(target)` per design, with the distribution |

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

### 8. Specificity gate (Foldseek vs the host proteome)

Everything step 8 produces lives under one root, one subdirectory per target.
**Pass `--out-dir <out>/08_specificity/<target>` and the generators add the
`target/` or `counter/` leaf themselves** — passing the full path works too, and
`--no-subdir` opts out:

```
08_specificity/<target>/
    target/     the Foldseek search: specificity.csv, foldseek_hits.tsv,
                queries/, logs/, params.json
                ... and 8c's epitope_conservation*.csv, which reads them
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
X=$(python ${PIPE}/08_resolve_accession.py \
      --proteome-dir ${OUT}/genome/human_UP000005640 --name Mcl1)

python ${PIPE}/08_generate_specificity_pipeline.py \
  --hits-tsv ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --proteome-dir ${OUT}/genome/ecoli_UP000000625 \
  --out-dir ${OUT}/08_specificity/Mcl1 \
  --sif ${PIPE}/containers/foldseek_gh200.sif \
  --exclude Q07820                      # the target's own accession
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
* exhaustive (`--prefilter-mode 2`), one design, ranked by query-TM:

| rank of 23,586 | hit | query-TM |
|---|---|---|
| 1–15 | unrelated proteins | 0.53–0.60 |
| 486 | Q07817 Bcl-xL | 0.439 |
| **849** | **Q07820 Mcl1 — the protein the patch was cut from** | 0.425 |
| 13,686 | Q07812 Bax | 0.321 |

A 27-residue discontinuous contact patch cannot find its own parent structure.
It superposes onto almost anything with a couple of helices, so TM carries no
signal at that size. Foldseek's k-mer prefilter rejecting these queries was a
symptom; bypassing it only exposes the saturation.

There is also no per-design signal to look for in the first place: all designs
in a campaign share one epitope on one target, so the question has one answer
per campaign. Both modes still run, and print this evidence when they do.

#### 8c. Epitope conservation (what to do with a non-empty hit list)

Step 8 finds relatives of the target; it cannot say whether they would bind the
same designs. Two paralogs at the same TM can differ completely in the groove.
`08c_epitope_conservation.py` answers that per design, with no new structure
prediction: the target-mode search already produced a residue-level alignment,
so each design's contact residues are mapped through it and checked for
identity in the hit.

```bash
python ${PIPE}/08c_generate_conservation_pipeline.py \
  --hits-tsv      ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \
  --foldseek-hits ${OUT}/08_specificity/Mcl1/target/foldseek_hits.tsv \
  --out-dir       ${OUT}/08_specificity/Mcl1/target \
  --designs-csv   ${OUT}/07_rosetta_outputs/Mcl1/rosetta_selection.csv \
  --exclude Q07820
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
| `epitope_conservation_by_design.csv` | one row per design: its worst hit, `worst_pct_identical` and `worst_wpct_identical` |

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

**This requires the alignment columns** (`qstart..taln`) in `foldseek_hits.tsv`,
added to step 8 on 2026-12-08. An older search has 7 columns and the script
says so; re-run step 8, it takes seconds.

Conservation is a prioritisation signal, not a verdict — a shared groove makes
binding plausible, not certain. Tier 2 below measures it.

#### 8d/8e. Counter-screen (tier 2): ddG on the paralogs

The specificity work is a three-tier funnel, each tier an order of magnitude
more expensive and an order of magnitude smaller:

| tier | what | cost | scope |
|---|---|---|---|
| 1 | 8c burial-weighted conservation | free | every design |
| 2 | **8d graft + step 7 + 8e gap** | ~8 core-h per paralog per 5,606 designs | every design × every paralog |
| 3 | full AfCycDesign/CyclicBoltz co-folding | GPU hours | the few dozen finalists |

**Steps 7 and 8 annotate; they do not filter.** Every design that reaches them
gets a ddG, a SAP, a CMS, a conservation fraction and a selectivity gap. The
ranking and cutoffs belong to the final clustering stage, which can then be
re-run with different weights without recomputing any of this. `07b --select`
exists for exploring the distributions, not as a gate in the pipeline.

Tier 2 needs **no structure prediction**. Step 8 already aligned the target to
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
  --proteome-dir  ${OUT}/genome/human_UP000005640 \
  --designs-csv   ${OUT}/07_rosetta_outputs/Mcl1/rosetta_metrics.csv \
  --out-dir       ${OUT}/08_specificity/Mcl1 \
  --exclude Q07820 --workers 8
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
host the macrocycle in this pose, which is exactly what tier 2 is asking.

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
   genuine; ddG did it.
4. **The liability is BCL2, not Bcl-xL.** P10415 is the worst case for 2,119
   designs against Bcl-xL's 481, with BCL2L13 (1,191) and BCL2L10 (1,168) next.
   So the gap is a genuine multi-paralog score rather than a disguised Bcl-xL
   metric — which is not what the Mcl1 selectivity literature would predict.

Measured 2026-12-09.

**The approximation:** the macrocycle keeps the pose it adopted on the target,
and only step 7's FastRelax moves anything. That is standard cross-docking
practice and it is a *ranking*, not a verdict — it cannot find a paralog that
binds the same macrocycle in a different mode. Designs in the middle of the
distribution are the ones that deserve tier 3; designs at the extremes rarely
change their verdict.

Needs numpy (for the Kabsch fit), so pass `--sif` if your compute nodes lack it.

**Disk.** Each complex is a paralog plus a macrocycle, ~150 KB. 5,606 designs ×
12 paralogs is about 10 GB under `complexes/`. They regenerate from the
alignment in minutes, so delete them once step 7 has scored them. Raise step 7's
`--chunk-size` (1000 rather than the default 200) so 67k complexes become ~67
array tasks instead of ~337 — per-task PyRosetta startup is the only fixed cost.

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
