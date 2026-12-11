#!/usr/bin/env python3
"""
06c_compare_chai_arms.py

Compares two Chai-1 control runs produced by 06_generate_chai_tiebreak_pipeline.py
--control-from (normally one arm with --cyclic and one without) and reports whether
cyclization actually improves Chai's binding-pose predictions.

    python 06c_compare_chai_arms.py --linear <06 out>/control_linear \
                                    --cyclic <06 out>/control_cyclic \
                                    [--out-csv paired.csv]

WHY A CONTROL RUN: on the tiebreak set there is no ground truth, so "Chai agrees more
often" cannot be distinguished from "Chai agrees wrongly". Run on step-05 consensus hits
(where AfCycDesign and CyclicBoltz1 already agree), recovering that pose is a defensible
success criterion, so the difference between arms is interpretable.

WHY PAIRED STATISTICS: both arms fold the SAME designs (--control-from samples with a
seeded RNG), so the arms are paired. Comparing two independent proportions would throw
away that pairing and lose power. Recovery is compared with an exact McNemar test on the
discordant pairs, and RMSD with a Wilcoxon signed-rank test on the per-design differences.

Stdlib only; scipy is not required.
"""
import argparse
import csv
import glob
import json
import math
import statistics
from pathlib import Path

SWEEP = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def read_arm(d):
    """Load every per-task CSV of an arm, keyed by design. Errored rows are dropped
    but counted -- a design that failed to fold is not evidence either way."""
    d = Path(d)
    rows, n_err = {}, 0
    files = sorted(glob.glob(str(d / "logs" / "chai_task*.csv")))
    if not files:
        raise SystemExit(f"No logs/chai_task*.csv under {d}")
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("error"):
                    n_err += 1
                    continue
                rows[r["design"]] = r
    params = {}
    pj = d / "params.json"
    if pj.is_file():
        try:
            params = json.loads(pj.read_text())
        except (ValueError, OSError):
            pass
    return rows, n_err, params, len(files)


def fnum(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def binom_two_sided(k, n):
    """Exact two-sided binomial test against p=0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def wilcoxon(diffs):
    """Wilcoxon signed-rank, normal approximation with tie correction and continuity
    correction. Returns (p, n_nonzero). n>=20 or so for the approximation to hold."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n < 6:
        return None, n
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie_adj = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        t = j - i + 1
        if t > 1:
            tie_adj += t ** 3 - t
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_adj / 48
    if var <= 0:
        return None, n
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    p = math.erfc(z / math.sqrt(2))
    return min(1.0, p), n


def q(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = p * (len(s) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def arm_block(name, rows, n_err, n_files, cutoff, ref):
    col = f"rmsd_chai_vs_{ref}"
    v = [fnum(r[col]) for r in rows.values()]
    v = [x for x in v if x is not None]
    rec = sum(1 for x in v if x < cutoff)
    print(f"  {name:8s} n={len(rows):4d}  errors={n_err:3d}  tasks={n_files}")
    print(f"           recovery @{cutoff} A : {rec}/{len(v)} ({100 * rec / len(v):.1f}%)"
          if v else "           no usable RMSDs")
    if v:
        print(f"           RMSD vs {ref:5s}    : median {statistics.median(v):6.2f}  "
              f"p25 {q(v, .25):5.2f}  p75 {q(v, .75):6.2f}  min {min(v):5.2f}")
    ip = [fnum(r.get("iptm")) for r in rows.values()]
    ip = [x for x in ip if x is not None]
    if ip:
        print(f"           ipTM             : median {statistics.median(ip):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--linear", required=True, help="control run WITHOUT --cyclic")
    ap.add_argument("--cyclic", required=True, help="control run WITH --cyclic")
    ap.add_argument("--ref", choices=("afcyc", "boltz"), default="afcyc",
                    help="reference pose for recovery. On consensus hits the two agree "
                         "by construction, so this should barely matter -- if it does, "
                         "say so in the write-up.")
    ap.add_argument("--cutoff", type=float, default=None,
                    help="recovery cutoff in A; default: the rmsd_cutoff recorded in the runs")
    ap.add_argument("--out-csv", default=None, help="per-design paired table")
    a = ap.parse_args()

    lin, lin_err, lin_p, lin_f = read_arm(a.linear)
    cyc, cyc_err, cyc_p, cyc_f = read_arm(a.cyclic)

    # sanity: the arms must be the same experiment, differing only in cyclization
    if lin_p and cyc_p:
        if lin_p.get("cyclic") or not cyc_p.get("cyclic"):
            print("[WARN] params.json says --linear/--cyclic are not what their names claim "
                  f"(linear.cyclic={lin_p.get('cyclic')}, cyclic.cyclic={cyc_p.get('cyclic')})")
        for k in ("candidate_source", "num_samples", "trunk_recycles", "diffn_steps",
                  "seed", "esm_embeddings", "control_n"):
            if lin_p.get(k) != cyc_p.get(k):
                print(f"[WARN] arms differ in {k}: {lin_p.get(k)!r} vs {cyc_p.get(k)!r} "
                      f"-- the comparison is confounded")
        if lin_p.get("mode") != "control":
            print("[WARN] these are not --control-from runs; there is no reference pose, "
                  "so 'recovery' below is not measuring correctness")
    cutoff = a.cutoff or fnum((lin_p or {}).get("rmsd_cutoff")) or 2.0
    col = f"rmsd_chai_vs_{a.ref}"

    print("=" * 78)
    print(f"Chai-1 cyclization control: recovery of the {a.ref} pose at < {cutoff} A")
    print("=" * 78)
    arm_block("linear", lin, lin_err, lin_f, cutoff, a.ref)
    arm_block("cyclic", cyc, cyc_err, cyc_f, cutoff, a.ref)

    shared = sorted(set(lin) & set(cyc))
    only_l, only_c = len(set(lin) - set(cyc)), len(set(cyc) - set(lin))
    print(f"\nPaired designs: {len(shared)}"
          + (f"  [dropped: {only_l} linear-only, {only_c} cyclic-only]" if only_l or only_c else ""))
    if not shared:
        raise SystemExit("No designs in common; the arms did not fold the same set.")

    pairs = []
    for d in shared:
        xl, xc = fnum(lin[d][col]), fnum(cyc[d][col])
        if xl is None or xc is None:
            continue
        pairs.append((d, xl, xc))
    if not pairs:
        raise SystemExit("No design has a usable RMSD in both arms.")

    # --- recovery, paired (McNemar) ---
    both = sum(1 for _, l, c in pairs if l < cutoff and c < cutoff)
    neither = sum(1 for _, l, c in pairs if l >= cutoff and c >= cutoff)
    gained = sum(1 for _, l, c in pairs if l >= cutoff and c < cutoff)   # cyclic fixed it
    lost = sum(1 for _, l, c in pairs if l < cutoff and c >= cutoff)     # cyclic broke it
    n = len(pairs)
    print(f"\nRecovery @ {cutoff} A, paired over {n} designs")
    print(f"  both arms recover      {both:4d}")
    print(f"  neither recovers       {neither:4d}")
    print(f"  cyclic only (gained)   {gained:4d}")
    print(f"  linear only (lost)     {lost:4d}")
    print(f"  linear {100 * (both + lost) / n:5.1f}%  ->  cyclic {100 * (both + gained) / n:5.1f}%"
          f"   (delta {100 * (gained - lost) / n:+.1f} pp)")
    print(f"  McNemar exact p = {binom_two_sided(gained, gained + lost):.4g} "
          f"on {gained + lost} discordant pair(s)")

    # --- RMSD, paired (Wilcoxon signed-rank) ---
    diffs = [c - l for _, l, c in pairs]          # negative = cyclic better
    better = sum(1 for x in diffs if x < 0)
    worse = sum(1 for x in diffs if x > 0)
    p_w, n_nz = wilcoxon(diffs)
    print(f"\nRMSD change (cyclic - linear), paired")
    print(f"  median delta           {statistics.median(diffs):+6.2f} A   (negative = cyclic better)")
    print(f"  improved / worsened    {better} / {worse}")
    print(f"  sign test p = {binom_two_sided(better, better + worse):.4g}"
          + (f" | Wilcoxon signed-rank p = {p_w:.4g} (n={n_nz})" if p_w is not None
             else " | Wilcoxon: too few non-zero differences"))

    # --- cutoff sweep ---
    print(f"\nRecovery vs cutoff (paired, n={n})")
    print(f"  {'cutoff':>7} {'linear':>8} {'cyclic':>8} {'delta':>8}")
    for c_ in SWEEP:
        rl = sum(1 for _, l, _c in pairs if l < c_) / n
        rc = sum(1 for _, _l, c2 in pairs if c2 < c_) / n
        print(f"  {c_:7.1f} {100 * rl:7.1f}% {100 * rc:7.1f}% {100 * (rc - rl):+7.1f}pp")

    print("\n" + "-" * 78)
    print("Reading this: the linear arm is the baseline you already have. Cyclization is")
    print("worth keeping only if recovery rises by a margin that matters at a cutoff you")
    print("would actually use -- a significant p on a handful of discordant pairs is not")
    print("the same as a useful effect. If recovery stays low in BOTH arms, Chai-1 cannot")
    print("arbitrate macrocycle poses at this commit and step 06 should be dropped rather")
    print("than retuned: a tiebreaker that cannot recover known-good poses adds noise.")
    print("-" * 78)

    if a.out_csv:
        with open(a.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["design", f"{col}_linear", f"{col}_cyclic", "delta",
                        "recovered_linear", "recovered_cyclic", "outcome"])
            for d, l, c_ in pairs:
                rl, rc = l < cutoff, c_ < cutoff
                w.writerow([d, f"{l:.3f}", f"{c_:.3f}", f"{c_ - l:+.3f}", rl, rc,
                            "gained" if rc and not rl else "lost" if rl and not rc
                            else "both" if rl else "neither"])
        print(f"\nPer-design table -> {a.out_csv}")


if __name__ == "__main__":
    main()
