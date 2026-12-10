#!/usr/bin/env python3
"""
09_select_candidates.py

Picks N designs to order, ranked best to worst, with structural diversity
enforced rather than hoped for.

Steps 4-8 annotate; this is the one stage that decides. It joins everything
they produced, canonicalises each macrocycle to Ser+1, clusters, and selects.

WHY NOT JUST TAKE THE TOP N. The top of a design list is near-duplicates: a
handful of backbones resampled with one or two substitutions, with almost no
spread in any predictor. Ordering them tells you whether that one backbone
works and nothing else. Selection here is therefore best-IN-CLUSTER, and
optionally spread across the score range (--strata) so a failed plate still
discriminates between "the scores mean nothing" and "the scores are right and
these designs are bad".

SER+1. CfaGEP and Gp41-1 splice onto a +1 nucleophile, so every ordered
sequence must begin with the ring's Ser. A macrocycle has no inherent start,
so this is a rotation, not a filter -- but it must happen BEFORE deduplication,
or the same ring written from two different start points occupies two wells. In
the Mcl1 set that is 818 duplicate designs rather than the 589 a string
comparison finds.

The residue that ends up at the ring's C-terminus (position -1, the N-extein
junction) is decided by where the Ser happened to sit. It is a known splicing
determinant and it is NOT uniform -- 28% glycine in the Mcl1 set -- so
--balance minus1 is on by default: without it a plate can confound "does not
bind" with "does not splice".

Inputs are whatever you have; each is optional except --sequences and at least
one metric source.

    python 09_select_candidates.py -n 64 \\
      --sequences        ${OUT}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \\
      --rosetta-csv      ${OUT}/07_rosetta_outputs/Mcl1/rosetta_metrics.csv \\
      --gap-csv          ${OUT}/08_specificity/Mcl1/counter/counter_screen_gap.csv \\
      --hits-tsv         ${OUT}/05_cyclicboltz_outputs/Mcl1/hits.tsv \\
      --out-dir          ${OUT}/09_selection/Mcl1

THAT EXAMPLE ASSUMES 05b WAS RUN WITH ITS OWN --afcyc-csv. The sequences file
is scanned for metric columns, so a consensus_hits.csv carrying the step-4 join
supplies ipae, rmsd, rmsd_binder, iptm and confidence_score with no extra flag.
Without that join those five are simply absent and the composite is built from
the rosetta and gap axes alone -- it still runs, and says so in the "composite
over" line, which is the line to read before trusting a ranking. Either re-run
05b with --afcyc-csv (it only re-merges the task CSVs), or pass both sources
here, since --afcyc-csv is repeatable:

      --afcyc-csv ${OUT}/04_afcycdesign_outputs/Mcl1/afcyc_filter_summary.csv \\
      --afcyc-csv ${OUT}/05_cyclicboltz_outputs/Mcl1/consensus_hits.csv \\

--hits-tsv is NOT a substitute for either: it only records each design's
structure path in the pdb column and contributes nothing to scoring.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# column -> (source flag, lower_is_better)
METRICS = {
    "ddg":                 ("rosetta", True),
    "sap":                 ("rosetta", True),
    "cms":                 ("rosetta", False),
    "gap":                 ("gap", False),
    # 08e carries the target ddG too, so --gap-csv alone is enough to rank on
    # binding and selectivity when the step-7 merge is not to hand.
    "target_ddg":          ("gap", True),
    # How many off-targets the design engages at all. 'gap' only compares the
    # target with the SINGLE worst paralog; n_bound counts them. Related but
    # not redundant (r = -0.47 on the Mcl1 set), so both earn a place.
    "n_bound":             ("gap", True),
    "ipae":                ("afcyc", True),
    "rmsd":                ("afcyc", True),
    # as written by 05b_merge_cyclicboltz_csvs.py
    "rmsd_binder":         ("afcyc", True),
    "iptm":                ("afcyc", False),
    "confidence_score":    ("afcyc", False),
}


def fnum(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


# File column -> the METRICS key it means. 06b, 07b and 05b all disambiguate
# the step-4 numbers by suffix, because a bare "rmsd" would be ambiguous beside
# rmsd_binder and rmsd_target. Step 9 accepts either spelling.
COLUMN_ALIASES = {"ipae_afcyc": "ipae",
                  "rmsd_afcyc_vs_input": "rmsd",
                  "plddt_afcyc": "plddt"}


def read_table(path, want):
    """{design: {metric: value}} for the metrics in `want` the file can supply.

    Returns the METRICS key, not the column name it came from, so an aliased
    column feeds the composite under the same name as a direct one.
    """
    out = {}
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh)
        fn = rdr.fieldnames or []
        if "design" not in fn:
            raise SystemExit(f"[FATAL] {path} has no 'design' column")
        pick = {}
        for c in want:
            if c in fn:
                pick[c] = c
                continue
            for alt, canon in COLUMN_ALIASES.items():
                if canon == c and alt in fn:
                    pick[c] = alt
                    break
        cols = list(pick)
        for r in rdr:
            d = r.get("design")
            if d:
                out[d] = {k: fnum(r[src]) for k, src in pick.items()}
    aliased = {k: v for k, v in pick.items() if k != v}
    read_table.last_fieldnames = fn
    return out, cols, aliased


def read_sequences(path: Path):
    seqs = {}
    if path.suffix.lower() in (".fa", ".fasta", ".faa"):
        name = None
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = ""
            elif name:
                seqs[name] += line
    else:
        with open(path, newline="") as fh:
            rdr = csv.DictReader(fh)
            f = rdr.fieldnames or []
            dcol = "design" if "design" in f else f[0]
            scol = next((c for c in ("sequence", "seq", "sequences") if c in f), None)
            if not scol:
                raise SystemExit(f"[FATAL] {path} has no 'sequence' column "
                                 f"(columns: {f})")
            for r in rdr:
                if r.get(dcol) and r.get(scol):
                    seqs[r[dcol]] = r[scol].strip().upper()
    return {k: v for k, v in seqs.items() if v}


def canonicalise(seq, nucleophile="S"):
    """Rotate so the ring starts at its nucleophile. (sequence, n_sites)."""
    sites = [i for i, c in enumerate(seq) if c == nucleophile]
    if not sites:
        return None, 0
    i = sites[0]
    return seq[i:] + seq[:i], len(sites)


def percentile_ranks(values):
    """0.0 = best. None stays None. Ties share the mean rank."""
    have = [(v, i) for i, v in enumerate(values) if v is not None]
    out = [None] * len(values)
    if not have:
        return out
    have.sort()
    n = len(have)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and have[j + 1][0] == have[i][0]:
            j += 1
        r = (i + j) / 2.0 / max(1, n - 1)
        for k in range(i, j + 1):
            out[have[k][1]] = r
        i = j + 1
    return out


def sequence_clusters(designs, seqs, cutoff):
    """Greedy leader clustering on Hamming identity, within each length.

    Lengths differ by design, and a length change is a real difference rather
    than a near-duplicate, so sequences of different length never share a
    cluster. That also keeps this O(n x leaders) instead of O(n^2) alignments.
    """
    cl = {}
    leaders = defaultdict(list)          # length -> [(leader design, seq)]
    for d in designs:                    # caller passes these in rank order
        s = seqs[d]
        hit = None
        for ld, ls in leaders[len(s)]:
            same = sum(1 for a, b in zip(s, ls) if a == b)
            if same / len(s) >= cutoff:
                hit = ld
                break
        if hit is None:
            leaders[len(s)].append((d, s))
            cl[d] = d
        else:
            cl[d] = hit
    return cl



def identity(a, b):
    """Fraction of identical positions; 0 for different lengths."""
    if len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def d_optimal(features, n, seed_idx=()):
    """Greedy D-optimal: repeatedly add the row that most increases log|X'X|.

    Picking the best of each cluster answers "which designs score well".
    D-optimal answers "which set tells me most about WHY" -- it spreads the
    selection over the feature space so the effect of each feature can be
    estimated. Equivalent to maximising the determinant of the information
    matrix, greedily.
    """
    import numpy as np                                        # noqa: PLC0415
    X = np.asarray(features, dtype=float)
    X = (X - X.mean(0)) / np.where(X.std(0) < 1e-12, 1.0, X.std(0))
    X = np.hstack([np.ones((len(X), 1)), X])                  # intercept
    d = X.shape[1]
    A = np.eye(d) * 1e-6                                      # ridge, keeps it invertible
    chosen = list(seed_idx)
    for i in chosen:
        A += np.outer(X[i], X[i])
    left = [i for i in range(len(X)) if i not in set(chosen)]
    while len(chosen) < n and left:
        Ainv = np.linalg.inv(A)
        # leverage: how much each candidate would add to the determinant
        gain = np.einsum("ij,jk,ik->i", X[left], Ainv, X[left])
        j = int(np.argmax(gain))
        i = left.pop(j)
        chosen.append(i)
        A += np.outer(X[i], X[i])
    return chosen


def make_scramble(seq, rng, forbidden, fix_minus1=True, tries=50):
    """Reorder a sequence, keeping length, composition and BOTH junctions.

    A generic scramble controls for "is it a peptide". Scrambling the
    candidate's OWN composition controls for composition, so a difference
    between the two is about order -- the thing the design claims to have got
    right.

    Both ends are held, not just +1. The residue at -1 is the N-extein
    junction and affects splicing, so letting the shuffle move it means a dead
    scramble could be a splicing failure rather than evidence that order
    matters. Holding it costs two positions of shuffle space and removes the
    confound.
    """
    if fix_minus1 and len(seq) >= 4:
        head, tail, mid = seq[0], seq[-1], list(seq[1:-1])
    else:
        head, tail, mid = seq[0], "", list(seq[1:])
    for _ in range(tries):
        rng.shuffle(mid)
        cand = head + "".join(mid) + tail
        if cand != seq and cand not in forbidden:
            return cand
    return None

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--n-candidates", type=int, required=True,
                    help="how many designs to select")
    ap.add_argument("--sequences", required=True,
                    help="FASTA, or CSV with design + sequence columns")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rosetta-csv", default=None, action="append",
                    help="REPEATABLE (or comma-separated). 07b rosetta_metrics.csv")
    ap.add_argument("--gap-csv", default=None, action="append",
                    help="REPEATABLE (or comma-separated). 08e counter_screen_gap.csv")
    # Accepted and ignored, so saved command lines keep working. 08c measured
    # how conserved the epitope is in each homologue -- a sequence proxy for
    # cross-reactivity. --gap-csv now carries the grafted ddG against every
    # one of those same homologues, which measures it directly, so the proxy
    # adds nothing. 08c itself still runs; it is just not a ranking input.
    ap.add_argument("--conservation-csv", default=None, action="append",
                    help=argparse.SUPPRESS)
    ap.add_argument("--afcyc-csv", default=None, action="append",
                    help="REPEATABLE (or comma-separated). AF-cyclic/confidence metrics. 04b afcyc_filter_summary.csv has ipae+rmsd; 05 consensus_hits.csv has rmsd_binder+iptm+confidence_score -- pass both to use all five.")
    ap.add_argument("--hits-tsv", default=None,
                    help="design<TAB>pdb; only needed to record the structure path")
    ap.add_argument("--weights", default=None,
                    help="comma-separated col=weight, e.g. ddg=2,gap=2,sap=1. "
                         "Unlisted metrics get weight 1; weight 0 drops one.")
    ap.add_argument("--nucleophile", default="S",
                    help="intein +1 residue the ring must start at (S for "
                         "CfaGEP/Gp41-1; C and T are the other natural ones)")
    ap.add_argument("--seq-identity", type=float, default=0.8,
                    help="above this fraction of identical positions, two "
                         "equal-length designs are the same cluster")
    ap.add_argument("--max-per-cluster", type=int, default=1)
    ap.add_argument("--strata", type=int, default=1,
                    help="1 (default) = best-first. >1 splits the ranked list "
                         "into that many equal bands and takes an equal share "
                         "from each, so the set spans the score range instead "
                         "of crowding the top.")
    ap.add_argument("--balance", default="minus1",
                    help="comma-separated columns to spread the selection over "
                         "(minus1, length, worst_paralog). '' disables.")
    ap.add_argument("--mode", choices=("cluster", "dopt"), default="cluster",
                    help="cluster (default): best-in-cluster, one per cluster, "
                         "optionally stratified. dopt: greedy D-optimal over the "
                         "metric/length/junction feature space -- maximises the "
                         "information the set carries about which features "
                         "matter, rather than picking the best of each group. "
                         "Needs numpy.")
    ap.add_argument("--controls-pct", type=float, default=0.0,
                    help="controls to generate, as a percentage of -n. 25 with "
                         "-n 64 gives 16 controls in a SEPARATE file. They are "
                         "extra entries, not taken out of -n.")
    ap.add_argument("--control-types", default="negative,scramble",
                    help="negative = a real design from the same sequence family "
                         "predicted NOT to bind, so the contrast is a few "
                         "substitutions rather than a different molecule. "
                         "scramble = the candidate's own composition reordered, "
                         "nucleophile held at +1.")
    ap.add_argument("--neg-quantile", type=float, default=0.8,
                    help="a matched negative must sit in the worst (1 - this) "
                         "fraction of the composite")
    ap.add_argument("--neg-minus1-bonus", type=float, default=0.15,
                    help="how much a matching -1 residue is worth, in units of "
                         "sequence identity, when choosing a negative. 0.15 "
                         "means a junction match beats 15 percentage points of "
                         "identity. 0 ignores the junction; a large value "
                         "insists on it and drives identity to zero.")
    ap.add_argument("--neg-min-identity", type=float, default=0.0,
                    help="refuse a negative less similar than this to its "
                         "parent. 0 (default) takes the closest available and "
                         "labels how close it actually was -- a negative at low "
                         "identity is a generic non-binder, not a matched "
                         "control, and the CSV says so.")
    ap.add_argument("--scramble-free-minus1", action="store_true",
                    help="let the scramble move the -1 residue. Off by default: "
                         "holding the parent's junction keeps the control a test "
                         "of sequence ORDER rather than of splicing.")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for scramble shuffling, so a plate is reproducible")
    ap.add_argument("--max-n-bound", type=int, default=None,
                    help="drop designs that bind more than this many off-targets "
                         "(n_bound from 08e). A hard specificity gate applied "
                         "BEFORE ranking, for when 'binds nothing else' is a "
                         "requirement rather than one term among several.")
    ap.add_argument("--min-metrics", type=int, default=1,
                    help="drop designs scored by fewer than this many metrics")
    a = ap.parse_args()

    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    seqs_raw = read_sequences(Path(a.sequences))
    if not seqs_raw:
        raise SystemExit(f"[FATAL] no sequences in {a.sequences}")
    print(f"[*] {len(seqs_raw)} sequence(s)")

    # --- Ser+1 canonicalisation, then dedup on the ring ------------------
    canon, no_site, multi = {}, [], 0
    for d, s in seqs_raw.items():
        c, n = canonicalise(s, a.nucleophile)
        if c is None:
            no_site.append(d)
            continue
        if n > 1:
            multi += 1
        canon[d] = c
    if no_site:
        print(f"[WARN] {len(no_site)} design(s) contain no {a.nucleophile} and "
              f"cannot be spliced; dropped (e.g. {no_site[:3]})")
    if multi:
        print(f"[*] {multi} design(s) have more than one {a.nucleophile}; the "
              f"first was used. The others are different constructs for the "
              f"same ring -- rerun with --nucleophile if you want another.")
    started = sum(1 for d, s in seqs_raw.items()
                  if d in canon and s == canon[d])
    print(f"[*] canonicalised to {a.nucleophile}+1: {started}/{len(canon)} "
          f"already started there, {len(canon) - started} rotated")

    # --- metrics ---------------------------------------------------------
    # Where the rest of a stage's metrics usually live, when one file has
    # only some of them. Hint text only -- never assume the layout.
    SOURCE_HINT = {"afcyc": "04b afcyc_filter_summary.csv has ipae/rmsd; "
                            "05 consensus_hits.csv has rmsd_binder/iptm/"
                            "confidence_score. "}
    sources = {"rosetta": a.rosetta_csv, "gap": a.gap_csv,
               "afcyc": a.afcyc_csv}
    if a.conservation_csv:
        print("[*] --conservation-csv is no longer used and was ignored: "
              "--gap-csv measures cross-reactivity directly (grafted ddG per "
              "homologue) where 08c only proxied it by epitope identity.")

    data, used = defaultdict(dict), []
    extra = defaultdict(dict)

    # The sequences file is scanned for metrics too. Since 05b joins step 4
    # into consensus_hits.csv, that single file can carry every confidence
    # metric -- and making the user name it twice is what produced quietly
    # half-populated composites before. Explicit --*-csv flags override this,
    # because they are read afterwards.
    seq_tbl, seq_cols, seq_alias = read_table(
        Path(a.sequences), list(METRICS) + ["worst_paralog", "n_bound"])
    seq_cols = [c for c in seq_cols if c in METRICS]
    if seq_cols:
        shown = [f"{c} (from {seq_alias[c]})" if c in seq_alias else c
                 for c in seq_cols]
        print(f"[*] {a.sequences}: metric column(s) found in the sequences "
              f"file, used unless a --*-csv overrides them: {shown}")
        for d, row in seq_tbl.items():
            for c in seq_cols:
                if row.get(c) is not None:
                    data[d][c] = row[c]
        used += seq_cols
    for src, paths in sources.items():
        if not paths:
            continue
        # One stage's metrics can be split across files: 04b carries ipae and
        # rmsd, step 5's consensus_hits.csv carries rmsd_binder, iptm and
        # confidence_score. Neither is wrong; the flag takes both.
        paths = [x for p in paths for x in str(p).split(",") if x]
        want = [c for c, (s_, _) in METRICS.items() if s_ == src]
        got = []
        for path in paths:
            tbl, cols, aliased = read_table(
                Path(path), want + ["worst_paralog", "n_bound"])
            cols = list(dict.fromkeys(cols))   # "n_bound" is both a METRIC and
                                               # explicitly requested above
            dup = [c for c in cols if c in got]
            for d, row in tbl.items():
                for c in cols:
                    if c in METRICS and row.get(c) is not None:
                        data[d][c] = row[c]
            shadow = [c for c in cols
                      if c in METRICS and c in seq_cols and c not in got]
            got += [c for c in cols if c in METRICS and c not in got]
            if src == "gap":
                with open(path, newline="") as fh:
                    for r in csv.DictReader(fh):
                        if r.get("design"):
                            extra[r["design"]]["worst_paralog"] = r.get("worst_paralog", "")
            shown = [f"{c} (from {aliased[c]})" if c in aliased else c
                     for c in cols]
            print(f"[*] {path}: {len(tbl)} row(s), "
                  f"columns {shown or '(none usable)'}")
            if not cols:
                # "(none usable)" on its own sends people looking for a broken
                # path or a bad join. Nearly always the file is simply from an
                # older run of that stage and the column was renamed.
                have = [c for c in read_table.last_fieldnames if c != "design"]
                print(f"[WARN] none of {want} are in this file. It has: "
                      f"{have[:12]}{' ...' if len(have) > 12 else ''}")
                near = [c for c in have
                        if any(k.split('_')[-1] == c.split('_')[-1]
                               for k in want)]
                if near:
                    print(f"[WARN] {near} look(s) related but is not the same "
                          f"metric -- this file is probably from an older run "
                          f"of that stage. Re-run it rather than renaming the "
                          f"column: the values differ, not just the name.")
            if shadow:
                print(f"[*]   {shadow} taken from here, not from the "
                      f"sequences file, which also supplied them")
            if dup:
                print(f"[WARN] {dup} also came from an earlier --{src}-csv "
                      f"file; this file's values win.")
        used += got
        # A file can be a partially valid source for a stage -- step 5's
        # consensus_hits.csv carries iptm/confidence_score/rmsd_binder but not
        # ipae/rmsd. Without this the composite silently loses those axes and
        # the only clue is counting names in the "composite over" line.
        # A metric the sequences file already supplied is in the composite,
        # whatever this particular file lacks -- warning about it would send
        # the user hunting for a column they already have.
        gone = [c for c in want if c not in got and c not in seq_cols]
        if gone and got:
            print(f"[WARN] --{src.replace('_', '-')}-csv supplied "
                  f"{len(got)}/{len(want)} of the {src} metrics; missing "
                  f"{gone}. They are absent from the composite. "
                  f"{SOURCE_HINT.get(src, '')}The flag is repeatable: pass it "
                  f"again with the file holding the rest.")
    if not used:
        raise SystemExit("[FATAL] no metric columns found in any input")
    absent = [c for c in METRICS if c not in used]
    if absent:
        print(f"[*] not in the composite (no input supplied them): {absent}")

    designs = [d for d in canon if d in data and len(data[d]) >= a.min_metrics]
    # The specificity gate applies to CANDIDATES. A matched negative is a
    # non-binder control, so excluding designs that bind off-targets would
    # only starve the pool it is drawn from.
    ungated = list(designs)
    if a.max_n_bound is not None:
        before = len(designs)
        missing = sum(1 for d in designs if data[d].get("n_bound") is None)
        designs = [d for d in designs
                   if data[d].get("n_bound") is not None
                   and data[d]["n_bound"] <= a.max_n_bound]
        print(f"[*] --max-n-bound {a.max_n_bound}: {len(designs)}/{before} "
              f"design(s) bind at most {a.max_n_bound} off-target(s)")
        if missing:
            print(f"[WARN] {missing} design(s) had no n_bound and were dropped by "
                  f"the gate; they come from --gap-csv (08e).")
        if not designs:
            raise SystemExit("[FATAL] --max-n-bound removed every design")
    if not designs:
        raise SystemExit("[FATAL] no design has both a sequence and a metric")
    print(f"[*] {len(designs)} design(s) with sequence + >= {a.min_metrics} metric(s)")

    # --- composite ------------------------------------------------------
    w = {c: 1.0 for c in used}
    if a.weights:
        for part in a.weights.split(","):
            k, _, v = part.partition("=")
            k = k.strip()
            if k not in METRICS:
                raise SystemExit(f"[FATAL] --weights: unknown metric {k!r}. "
                                 f"Known: {', '.join(METRICS)}")
            w[k] = float(v)
    w = {k: v for k, v in w.items() if v}

    # 08e carries the target ddG forward, so --rosetta-csv and --gap-csv both
    # supply it. Counting it twice silently doubles its weight in the
    # composite, which is the kind of thing nobody notices in a ranked list.
    if "ddg" in w and "target_ddg" in w:
        both = [d for d in designs
                if data[d].get("ddg") is not None
                and data[d].get("target_ddg") is not None]
        same = sum(1 for d in both
                   if abs(data[d]["ddg"] - data[d]["target_ddg"]) < 0.05)
        if both and same / len(both) > 0.95:
            print(f"[*] target_ddg equals ddg for {same}/{len(both)} design(s); "
                  f"dropping target_ddg so binding energy is not weighted twice. "
                  f"Use --weights target_ddg=1,ddg=0 to keep the other one.")
            del w["target_ddg"]
    ranks = {}
    for c in w:
        vals = [data[d].get(c) for d in ungated]
        if METRICS[c][1] is False:                  # higher is better
            vals = [None if v is None else -v for v in vals]
        ranks[c] = percentile_ranks(vals)
    comp_all = {}
    for i, d in enumerate(ungated):
        num = [(w[c], ranks[c][i]) for c in w if ranks[c][i] is not None]
        comp_all[d] = (sum(x * r for x, r in num) / sum(x for x, _ in num)
                       if num else 1.0)
    comp = [comp_all[d] for d in designs]
    order = sorted(range(len(designs)), key=lambda i: comp[i])
    ranked = [designs[i] for i in order]

    # Collapse identical rings. Two designs that canonicalise to the same
    # sequence ARE the same molecule -- usually the same ring sampled twice and
    # opened at different points -- so ordering both wastes a well. Keep the
    # better-ranked one; the dropped ids go in the report.
    seen_seq, dedup, collapsed = {}, [], []
    for d in ranked:
        k = canon[d]
        if k in seen_seq:
            collapsed.append((d, seen_seq[k]))
            continue
        seen_seq[k] = d
        dedup.append(d)
    if collapsed:
        print(f"[*] {len(collapsed)} design(s) are the same ring as a "
              f"better-ranked one and were collapsed "
              f"({len(dedup)} distinct sequences remain)")
    ranked = dedup
    print(f"[*] composite over {', '.join(f'{c}x{w[c]:g}' for c in sorted(w))}")

    # --- clusters (in rank order, so each leader is its cluster's best) ---
    cl = sequence_clusters(ranked, canon, a.seq_identity)
    sizes = Counter(cl.values())
    print(f"[*] {len(sizes)} sequence cluster(s) at >= {a.seq_identity:.0%} "
          f"identity; largest {max(sizes.values())}, singletons "
          f"{sum(1 for v in sizes.values() if v == 1)}")

    # --- selection -------------------------------------------------------
    bal = [c for c in a.balance.split(",") if c.strip()]
    def cat(d):
        return tuple(("len" if c == "length" else c,
                      len(canon[d]) if c == "length" else
                      canon[d][-1] if c == "minus1" else
                      extra.get(d, {}).get(c, "")) for c in bal)

    strata = max(1, a.strata)
    # Contiguous bands, not interleaved: band 1 must be the best slice and the
    # last band the worst, or "take an equal share from each" still crowds the
    # top and the stratum label means nothing.
    if strata > 1:
        edges = [round(i * len(ranked) / strata) for i in range(strata + 1)]
        bands = [ranked[edges[i]:edges[i + 1]] for i in range(strata)]
    else:
        bands = [ranked]
    quota = [a.n_candidates // strata] * strata
    for i in range(a.n_candidates - sum(quota)):
        quota[i] += 1

    if a.mode == "dopt":
        try:
            import numpy  # noqa: F401,PLC0415
        except ImportError:
            raise SystemExit("[FATAL] --mode dopt needs numpy")
        lens = sorted({len(canon[d]) for d in ranked})
        aas = sorted({canon[d][-1] for d in ranked})
        feats = []
        for d in ranked:
            row = [data[d].get(c, 0.5) for c in sorted(w)]
            row += [1.0 if len(canon[d]) == L else 0.0 for L in lens]
            row += [1.0 if canon[d][-1] == x else 0.0 for x in aas]
            feats.append(row)
        idx = d_optimal(feats, a.n_candidates)
        picked = [ranked[i] for i in idx]
        used_cl = Counter(cl[d] for d in picked)
        print(f"[*] D-optimal over {len(feats[0])} feature(s): "
              f"{len(w)} metric(s), {len(lens)} length(s), "
              f"{len(aas)} junction residue(s)")
    else:
        picked, used_cl, seen_cat = [], Counter(), Counter()
        for band, q in zip(bands, quota):
            taken = 0
            for relax in (False, True):  # second pass ignores the cluster cap
                for d in band:
                    if taken >= q or d in picked:
                        continue
                    if not relax and used_cl[cl[d]] >= a.max_per_cluster:
                        continue
                    if bal and not relax:
                        # prefer the least-represented category so far
                        c = cat(d)
                        best = min((seen_cat[cat(x)] for x in band
                                    if x not in picked
                                    and used_cl[cl[x]] < a.max_per_cluster),
                                   default=0)
                        if seen_cat[c] > best:
                            continue
                    picked.append(d)
                    used_cl[cl[d]] += 1
                    seen_cat[cat(d)] += 1
                    taken += 1
                if taken >= q:
                    break
    # top up from anywhere if strata could not fill their quota
    for d in ranked:
        if len(picked) >= a.n_candidates:
            break
        if d not in picked:
            picked.append(d)
            used_cl[cl[d]] += 1

    pos = {d: i for i, d in enumerate(ranked)}
    picked.sort(key=lambda d: pos[d])

    # --- write -----------------------------------------------------------
    paths = {}
    if a.hits_tsv:
        for line in Path(a.hits_tsv).read_text().splitlines():
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0] != "design":
                paths[p[0]] = p[1]
        hit = sum(1 for d in picked if d in paths)
        if not hit:
            print(f"[WARN] --hits-tsv {a.hits_tsv} matched none of the selected "
                  f"designs, so the pdb column is empty. Is it the right file? "
                  f"It should be design<TAB>path, one line per design.")
        elif hit < len(picked):
            print(f"[WARN] --hits-tsv covers {hit}/{len(picked)} selected "
                  f"design(s); the rest have no pdb path.")
    else:
        print("[*] no --hits-tsv given, so the pdb column will be empty. Pass "
              "05_cyclicboltz_outputs/<target>/hits.tsv to record where each "
              "selected design's structure is.")
    cols = (["rank", "design", "sequence", "length", "minus1", "composite",
             "stratum", "cluster", "cluster_size"] + sorted(w)
            + ["worst_paralog", "pdb"])
    band_of = {d: i for i, b in enumerate(bands) for d in b}
    rows = []
    for i, d in enumerate(picked, 1):
        r = {"rank": i, "design": d, "sequence": canon[d],
             "length": len(canon[d]), "minus1": canon[d][-1],
             "composite": f"{comp[designs.index(d)]:.4f}",
             "stratum": band_of.get(d, 0) + 1,
             "cluster": cl[d], "cluster_size": sizes[cl[d]],
             "worst_paralog": extra.get(d, {}).get("worst_paralog", ""),
             "pdb": paths.get(d, "")}
        for c in w:
            v = data[d].get(c)
            r[c] = "" if v is None else f"{v:.4f}"
        rows.append(r)
    with open(out / "candidates.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "candidates.fasta", "w") as fh:
        for r in rows:
            fh.write(f">{r['design']} rank={r['rank']} "
                     f"composite={r['composite']}\n{r['sequence']}\n")
    # --- controls, in their own file ------------------------------------
    # Kept separate on purpose: candidates.csv is the result, controls.csv is
    # plate design. Mixing them makes both harder to read and invites a control
    # being reported as a hit.
    ctypes = [t.strip() for t in a.control_types.split(",") if t.strip()]
    n_ctrl = int(round(a.n_candidates * a.controls_pct / 100.0))
    ctrl_rows = []
    if n_ctrl and ctypes:
        import random                                          # noqa: PLC0415
        rng = random.Random(a.seed)
        comp_of = comp_all
        vals = sorted(comp_of[d] for d in ungated)
        cut = vals[min(len(vals) - 1, int(a.neg_quantile * len(vals)))]
        # Exclude by SEQUENCE, not just by design id. Two designs can share a
        # canonical sequence with different backbones and therefore different
        # metrics: one scores well and becomes a candidate, its twin scores
        # badly and lands here. Ordering the same peptide as both a predicted
        # binder and a predicted non-binder is a contradiction, not a control.
        chosen_seqs = {canon[d] for d in picked}
        pool = sorted((d for d in ungated
                       if comp_of[d] >= cut and canon[d] not in chosen_seqs),
                      key=lambda d: comp_of[d])
        print(f"[*] negative pool: {len(pool)} design(s) below the "
              f"{a.neg_quantile:.0%} quantile, drawn from all {len(ungated)} "
              f"scored design(s)")
        taken_seqs = {canon[d] for d in picked}
        used_neg = set()
        per = {t: n_ctrl // len(ctypes) for t in ctypes}
        for i in range(n_ctrl - sum(per.values())):
            per[ctypes[i % len(ctypes)]] += 1

        if "negative" in ctypes:
            made = 0
            for parent in picked:                     # cycle through candidates
                if made >= per["negative"]:
                    break
                # Prefer a negative with the parent's own -1 residue: the
                # junction affects splicing, so letting it differ confounds
                # "does not bind" with "does not splice" inside the one
                # comparison the control exists to make.
                pm = canon[parent][-1]
                pl = len(canon[parent])
                best, bid, bkey = None, -1.0, -1.0
                for d in pool:
                    if canon[d] in chosen_seqs or len(canon[d]) != pl:
                        # Same length, always. identity() is 0 across lengths,
                        # so a different-length design looks maximally
                        # unrelated and then wins on the junction bonus alone
                        # -- 18 of 100 negatives in one run were picked that
                        # way. Length is also its own splicing variable.
                        continue
                    sim = identity(canon[parent], canon[d])
                    # Both matter, so trade them rather than ordering them.
                    # Insisting on the junction first drags identity to zero:
                    # the control stops being matched at all, which is worse
                    # than a junction mismatch.
                    key = sim + (a.neg_minus1_bonus if canon[d][-1] == pm else 0.0)
                    if key > bkey:
                        best, bid, bkey = d, sim, key
                if best is None or bid < a.neg_min_identity:
                    break
                used_neg.add(best)
                chosen_seqs.add(canon[best])
                # Say what this control actually is. A negative that shares
                # most of its sequence with the parent isolates the few
                # substitutions; one that shares little is a generic
                # non-binder and controls for much less.
                kind = ("matched: same family as the parent" if bid >= 0.6 else
                        "partially matched" if bid >= 0.35 else
                        "UNMATCHED -- closest available in the low-scoring "
                        "pool, controls only for 'is it a peptide'")
                ctrl_rows.append({
                    "id": f"neg_{made + 1:03d}", "type": "negative",
                    "parent": parent, "design": best, "sequence": canon[best],
                    "length": len(canon[best]), "minus1": canon[best][-1],
                    "identity_to_parent": f"{bid:.3f}",
                    "minus1_match": "True" if canon[best][-1] == pm else "False",
                    "composite": f"{comp_of[best]:.4f}",
                    "note": f"predicted non-binder; {kind}",
                })
                made += 1
            if made < per["negative"]:
                print(f"[WARN] only {made}/{per['negative']} matched negative(s): "
                      f"the pool below the {a.neg_quantile:.0%} quantile ran out")

        if "scramble" in ctypes:
            made = 0
            forbidden = set(taken_seqs) | {r["sequence"] for r in ctrl_rows}
            for parent in picked:
                if made >= per["scramble"]:
                    break
                sc = make_scramble(canon[parent], rng, forbidden,
                                   not a.scramble_free_minus1)
                if sc is None:
                    continue
                forbidden.add(sc)
                ctrl_rows.append({
                    "id": f"scr_{made + 1:03d}", "type": "scramble",
                    "parent": parent, "design": "", "sequence": sc,
                    "length": len(sc), "minus1": sc[-1],
                    "identity_to_parent": f"{identity(canon[parent], sc):.3f}",
                    "minus1_match": "True" if sc[-1] == canon[parent][-1] else "False",
                    "composite": "",
                    "note": f"composition of {parent} reordered, "
                            f"{a.nucleophile}+1 held",
                })
                made += 1
            if made < per["scramble"]:
                print(f"[WARN] only {made}/{per['scramble']} scramble(s) could be "
                      f"made distinct from their parent")

        ccols = ["id", "type", "parent", "design", "sequence", "length",
                 "minus1", "minus1_match", "identity_to_parent", "composite",
                 "note"]
        with open(out / "controls.csv", "w", newline="") as fh:
            wc = csv.DictWriter(fh, fieldnames=ccols, lineterminator="\n")
            wc.writeheader()
            wc.writerows(ctrl_rows)
        with open(out / "controls.fasta", "w") as fh:
            for r in ctrl_rows:
                fh.write(f">{r['id']} type={r['type']} parent={r['parent']}\n"
                         f"{r['sequence']}\n")

    (out / "selection_params.json").write_text(json.dumps(
        {"n": a.n_candidates, "weights": w, "strata": strata,
         "seq_identity": a.seq_identity, "max_per_cluster": a.max_per_cluster,
         "balance": bal, "nucleophile": a.nucleophile,
         "n_input": len(seqs_raw), "n_scored": len(designs),
         "n_clusters": len(sizes), "mode": a.mode,
         "controls_pct": a.controls_pct, "n_controls": len(ctrl_rows),
         "control_types": ctypes if n_ctrl else [],
         "neg_quantile": a.neg_quantile, "seed": a.seed}, indent=2) + "\n")

    # --- report ----------------------------------------------------------
    n_cl = len(set(cl[d] for d in picked))
    print(f"\nselected {len(rows)}/{a.n_candidates} from {len(designs)} scored "
          f"design(s) in {n_cl} cluster(s)")
    if n_cl < len(picked):
        print(f"[*] {len(picked) - n_cl} design(s) share a cluster with another "
              f"pick: a band ran out of distinct clusters and the "
              f"--max-per-cluster cap was relaxed to fill its quota. Lower "
              f"--strata, lower -n, or loosen --seq-identity to avoid it.")
    for c in sorted(w):
        v = sorted(float(r[c]) for r in rows if r[c])
        if v:
            print(f"  {c:<22} min {v[0]:9.3f}  median {v[len(v)//2]:9.3f}  "
                  f"max {v[-1]:9.3f}")
    for label, key in (("length", "length"), ("-1 residue", "minus1")):
        cnt = Counter(r[key] for r in rows)
        print(f"  {label:<22} " + "  ".join(f"{k}:{n}" for k, n in
                                            sorted(cnt.items(), key=lambda kv: str(kv[0]))))
    if strata > 1:
        cnt = Counter(r["stratum"] for r in rows)
        print(f"  stratum (1=best)       " + "  ".join(
            f"{k}:{cnt[k]}" for k in sorted(cnt)))
    dup = len(rows) - len({r["sequence"] for r in rows})
    if dup:
        print(f"[WARN] {dup} duplicate sequence(s) in the selection")
    print(f"\n-> {out}/candidates.csv")
    print(f"-> {out}/candidates.fasta")
    if ctrl_rows:
        cc = Counter(r["type"] for r in ctrl_rows)
        print(f"\ncontrols ({a.controls_pct:g}% of {a.n_candidates}): "
              + ", ".join(f"{n} {t}" for t, n in sorted(cc.items())))
        ids = [float(r["identity_to_parent"]) for r in ctrl_rows
               if r["type"] == "negative"]
        if ids:
            med = sorted(ids)[len(ids) // 2]
            print(f"  negatives: identity to parent {min(ids):.2f}-{max(ids):.2f} "
                  f"(median {med:.2f})")
            mm = sum(1 for r in ctrl_rows
                     if r["type"] == "negative" and r["minus1_match"] == "True")
            print(f"  negatives keeping the parent's -1 residue: "
                  f"{mm}/{len(ids)}")
            if med < 0.35:
                print(f"  [WARN] these negatives share little with their "
                      f"parents, so they are generic non-binders rather than "
                      f"matched controls -- the low-scoring pool holds nothing "
                      f"closer. Raise --neg-quantile to widen the pool, or drop "
                      f"'negative' from --control-types and use scrambles, which "
                      f"are matched by construction.")
        print(f"-> {out}/controls.csv")
        print(f"-> {out}/controls.fasta")
        print(f"   total wells: {len(rows)} candidate(s) + {len(ctrl_rows)} "
              f"control(s) = {len(rows) + len(ctrl_rows)}")


if __name__ == "__main__":
    main()
