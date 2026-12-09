#!/usr/bin/env python3
"""
08e_counter_screen_gap.py

Joins the two step-7 runs -- designs on the target, and the same designs
grafted onto each paralog by 08d -- and reports the selectivity gap

    gap = ddG(paralog) - ddG(target)

ddG is negative for favourable binding, so a LARGE POSITIVE gap is what you
want: the design binds the target much better than the paralog. A gap near
zero means the design cannot tell them apart. A negative gap means it prefers
the paralog.

The graft is rigid, so a paralog that cannot accommodate the macrocycle at all
scores +2,480 rather than +12. The sign carries the information; the magnitude
does not. `gap` therefore clamps the paralog ddG at --clamp-at (0 by default)
before subtracting, which bounds it at |ddG(target)| and means "no measurable
binding to any paralog". `gap_raw` keeps the unclamped number, and `n_bound`
counts how many paralogs the design actually binds.

Also prints the gap distribution, which is how you decide whether a cutoff is
possible at all: a clean bimodal split invites one, a smooth continuum means
you should rank and take a top fraction instead of pretending there is a
threshold.

    python 08e_counter_screen_gap.py \\
      --target-csv  ${OUT}/07_rosetta_outputs/Mcl1/rosetta_metrics.csv \\
      --counter-csv ${OUT}/08_specificity/Mcl1/counter/rosetta/rosetta_metrics.csv \\
      --out-dir     ${OUT}/08_specificity/Mcl1/counter
"""
import argparse
import csv
from pathlib import Path

COLS = ["design", "target_ddg", "worst_paralog", "worst_paralog_ddg", "gap",
        "gap_raw", "n_paralogs", "n_bound", "per_paralog", "error"]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_metrics(path: Path, label):
    rows = {}
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh)
        if not rdr.fieldnames or "design" not in rdr.fieldnames:
            raise SystemExit(f"[FATAL] {path} has no 'design' column")
        if "ddg" not in rdr.fieldnames:
            raise SystemExit(f"[FATAL] {path} has no 'ddg' column -- is it a "
                             f"step-7 rosetta_metrics.csv?")
        for r in rdr:
            v = fnum(r.get("ddg"))
            if r.get("design") and v is not None:
                rows[r["design"]] = v
    if not rows:
        raise SystemExit(f"[FATAL] no scored rows in {path}")
    print(f"[*] {len(rows)} scored {label}")
    return rows


def describe(name, vals, unit=""):
    if not vals:
        print(f"{name}: none")
        return
    v = sorted(vals)
    n = len(v)
    q = lambda f: v[min(n - 1, int(f * n))]           # noqa: E731
    print(f"{name:<22} n {n}  min {v[0]:.2f}  q1 {q(0.25):.2f}  "
          f"median {q(0.5):.2f}  q3 {q(0.75):.2f}  max {v[-1]:.2f} {unit}")


def histogram(vals, width=46, bins=14):
    if not vals:
        return
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        print(f"  all values {lo:.2f}")
        return
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in vals:
        counts[min(bins - 1, int((v - lo) / step))] += 1
    top = max(counts)
    print("\ngap distribution (kcal/mol)")
    for i, c in enumerate(counts):
        a, b = lo + i * step, lo + (i + 1) * step
        bar = "#" * int(round(width * c / top)) if c else ""
        print(f"  {a:7.1f}..{b:7.1f} | {bar} {c}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-csv", required=True,
                    help="step-7 rosetta_metrics.csv for designs on the target")
    ap.add_argument("--counter-csv", required=True,
                    help="step-7 rosetta_metrics.csv for the 08d complexes")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sep", default="__",
                    help="separator 08d used between design and hit")
    ap.add_argument("--clamp-at", type=float, default=0.0,
                    help="paralog ddG above this is treated as this value when "
                         "computing the gap. The graft is rigid, so a paralog "
                         "whose groove cannot accommodate the macrocycle scores "
                         "+2,480 rather than +12 -- the sign is meaningful, the "
                         "magnitude is not, and ranking on it would put the worst "
                         "clashes at the top. gap_raw keeps the unclamped value.")
    ap.add_argument("--bind-threshold", type=float, default=-20.0,
                    help="a paralog with ddG below this counts as bound, for "
                         "n_bound")
    ap.add_argument("--gap-cutoff", type=float, default=None,
                    help="report how many designs clear this gap. Set it from "
                         "the printed distribution, not in advance.")
    a = ap.parse_args()

    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    tgt = read_metrics(Path(a.target_csv), "design(s) on the target")
    ctr = read_metrics(Path(a.counter_csv), "grafted complex(es)")

    per = {}
    bad_tags = 0
    for tag, ddg in ctr.items():
        if a.sep not in tag:
            bad_tags += 1
            continue
        design, hit = tag.split(a.sep, 1)
        per.setdefault(design, {})[hit] = ddg
    if bad_tags:
        print(f"[WARN] {bad_tags} counter row(s) had no '{a.sep}' in the design "
              f"name and were skipped -- is this really an 08d run?")
    if not per:
        raise SystemExit("[FATAL] no counter rows could be split into design/hit")

    rows = []
    for design in sorted(per):
        hits = per[design]
        t = tgt.get(design)
        if t is None:
            rows.append({c: "" for c in COLS} |
                        {"design": design, "n_paralogs": len(hits),
                         "error": "no target ddG for this design"})
            continue
        # worst case = the paralog it binds best (most negative ddG)
        worst_hit = min(hits, key=lambda h: hits[h])
        w = hits[worst_hit]
        rows.append({
            "design": design, "target_ddg": f"{t:.2f}",
            "worst_paralog": worst_hit,
            "worst_paralog_ddg": f"{w:.2f}",
            "gap": f"{min(w, a.clamp_at) - t:.2f}",
            "gap_raw": f"{w - t:.2f}",
            "n_paralogs": len(hits),
            "n_bound": sum(1 for v in hits.values() if v < a.bind_threshold),
            "per_paralog": ";".join(f"{h}={hits[h]:.2f}" for h in sorted(hits)),
            "error": "",
        })

    with open(out / "counter_screen_gap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: -(fnum(r["gap"]) or -1e9)))

    ok = [r for r in rows if not r["error"]]
    miss = [r for r in rows if r["error"]]
    if miss:
        print(f"[WARN] {len(miss)} design(s) had no target ddG; left unscored")
    gaps = [fnum(r["gap"]) for r in ok]
    describe("target ddG", [fnum(r["target_ddg"]) for r in ok], "kcal/mol")
    describe("worst-paralog ddG", [fnum(r["worst_paralog_ddg"]) for r in ok],
             "kcal/mol")
    describe("gap (clamped)", gaps, "kcal/mol")
    describe("gap (raw)", [fnum(r["gap_raw"]) for r in ok], "kcal/mol")
    histogram(gaps)
    nb = [int(r["n_bound"]) for r in ok]
    print(f"\nparalogs bound (ddG < {a.bind_threshold}): "
          f"{sum(1 for v in nb if v)}/{len(nb)} design(s) bind at least one; "
          f"{sum(nb)} (design, paralog) pair(s) in total")

    n_neg = sum(1 for g in gaps if g <= 0)
    print(f"\n{n_neg}/{len(gaps)} design(s) bind a paralog at least as well as "
          f"the target (gap <= 0)")
    if a.gap_cutoff is not None:
        keep = [g for g in gaps if g >= a.gap_cutoff]
        print(f"{len(keep)}/{len(gaps)} clear gap >= {a.gap_cutoff}")
    per_hit = {}
    for r in ok:
        per_hit[r["worst_paralog"]] = per_hit.get(r["worst_paralog"], 0) + 1
    print("\nworst paralog, by how often it is the worst case:")
    for h, n in sorted(per_hit.items(), key=lambda kv: -kv[1]):
        print(f"  {h:<34} {n}")
    print(f"\n-> {out}/counter_screen_gap.csv")
    print("\nThis is a rigid-graft ranking, not a verdict: the macrocycle kept "
          "the pose it took on the target. Designs near the middle of the "
          "distribution are the ones worth co-folding properly (tier 3).")


if __name__ == "__main__":
    main()
