#!/usr/bin/env python3
"""
03g_generate_temp_sweep.py

Sets up a controlled test of ProteinMPNN sampling temperature: does a hotter
list give more distinct macrocycles, and what does it cost in design quality?

WHY THE TEMPERATURE LIST, NOT "THE TEMPERATURE". Step 3 asks ProteinMPNN for
--num-seq-per-temp samples at each of --mpnn-temps, and its selection loop
takes the FIRST sample that satisfies the one-serine constraint, then breaks.
ProteinMPNN emits samples in the order the temperatures are given, so with the
pre-2026-12 list starting at 0.0001 the accepted sequence was almost always
a near-argmax one. The effective sampling temperature is the MINIMUM of the
list, and raising the others changes nothing. So an arm is defined by its
whole list, and the useful arms start hotter.

Every arm runs the same backbones -- a fixed random subsample, linked into
<out-dir>/backbones/ -- so arms differ only in temperature.

    python 03g_generate_temp_sweep.py \\
      --backbones-dir ${OUT}/02_rfdiffusion_outputs/Mcl1 \\
      --out-dir       ${OUT}/03g_temp_sweep/Mcl1 \\
      --sif           ${PIPE}/containers/proteinmpnn.sif \\
      --n-backbones 300

Then run the arms (they are ordinary step-3 pipelines), fold each with step 4,
and compare with 03h_compare_temp_arms.py.

Cost: n_backbones x n_arms x n_rounds designs through step 3, then the same
through step 4. 300 backbones x 3 arms x 4 rounds is ~3,600 designs -- a small
fraction of a campaign, and the only way to know whether uniqueness is free.
"""
import argparse
import json
import os
import shlex
import random
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
STEP3 = SCRIPT_DIR / "03_generate_sequence_design_cycle_pipeline.py"

# name -> --mpnn-temps. 'baseline' is pinned to the PRE-2026-12 ladder, which
# is no longer step 3's default -- it is the historical arm, kept literal so
# past sweeps stay reproducible. 'warm' is now step 3's default.
DEFAULT_ARMS = {
    "baseline": "0.0001 0.02 0.04 0.06 0.08 0.10 0.12 0.14",
    "warm":     "0.05 0.08 0.10 0.15 0.20",
    "hot":      "0.15 0.20 0.25 0.30",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbones-dir", required=True,
                    help="the full RFdiffusion output; a subsample is taken")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sif", required=True)
    ap.add_argument("--n-backbones", type=int, default=300,
                    help="backbones per arm. Same set for every arm.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=TEMPS",
                    help="override the arms, e.g. --arm cold='0.0001 0.05' "
                         "--arm hot='0.2 0.3'. Repeatable.")
    ap.add_argument("--n-rounds", type=int, default=4)
    ap.add_argument("--num-seq-per-temp", type=int, default=20,
                    help="samples per temperature for the FIRST arm. With "
                         "--equal-budget the other arms get whatever value "
                         "gives them the same TOTAL.")
    ap.add_argument("--mpnn-batch-size", type=int, default=1,
                    help="passed to step 3, which requires it to divide "
                         "--num-seq-per-temp; the budget arithmetic respects that")
    ap.add_argument("--no-equal-budget", action="store_true",
                    help="let every arm use --num-seq-per-temp as given. Off by "
                         "default because arms have different numbers of "
                         "temperatures: at 10 per temperature an 8-temperature "
                         "arm draws 80 samples and a 4-temperature arm 40, so "
                         "the hotter arm would satisfy the one-serine "
                         "constraint less often for a reason that has nothing "
                         "to do with temperature.")
    ap.add_argument("--pass-through", default="",
                    help="extra arguments handed to every step-3 generator, "
                         "split with shell quoting rules, e.g. "
                         "--pass-through \"--mpnn-workers 48 --queue \'a,b\'\"")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()

    if not STEP3.is_file():
        sys.exit(f"[FATAL] missing {STEP3}")
    src = Path(a.backbones_dir).resolve()
    if not src.is_dir():
        sys.exit(f"[FATAL] no such directory: {src}")
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    arms = dict(DEFAULT_ARMS)
    if a.arm:
        arms = {}
        for spec in a.arm:
            name, _, temps = spec.partition("=")
            if not temps:
                sys.exit(f"[FATAL] --arm wants NAME=TEMPS, got {spec!r}")
            arms[name.strip()] = temps.strip()
    for name, temps in arms.items():
        try:
            vals = [float(t) for t in temps.split()]
        except ValueError:
            sys.exit(f"[FATAL] arm {name!r}: temperatures are not numbers: {temps!r}")
        if min(vals) != vals[0]:
            print(f"[WARN] arm {name!r}: {min(vals)} is not first in the list. "
                  f"Step 3 takes the first acceptable sample, so the arm is "
                  f"really sampling at {vals[0]}, not {min(vals)}.")

    # Equalise the sampling budget across arms.
    first = next(iter(arms))
    n_first = len(arms[first].split())
    budget = n_first * a.num_seq_per_temp
    nseq = {}
    for name, temps in arms.items():
        nt = len(temps.split())
        if a.no_equal_budget:
            nseq[name] = a.num_seq_per_temp
            continue
        b = max(1, a.mpnn_batch_size)
        # Round to the NEAREST multiple of the batch size, not down: step 3
        # requires batch | nseq, and flooring can halve an arm's budget.
        want = max(b, int(round(budget / nt / b)) * b)
        nseq[name] = want
    if not a.no_equal_budget:
        print(f"[*] equal sampling budget, from arm {first!r}: "
              f"{n_first} temps x {a.num_seq_per_temp} = {budget} samples")
        for name, temps in arms.items():
            nt = len(temps.split())
            tot = nt * nseq[name]
            flag = "" if tot == budget else f"   [{tot - budget:+d} vs budget]"
            print(f"      {name:<10} {nt} temp(s) x {nseq[name]:>3} = {tot:>4}{flag}")
        off = [(n, len(t.split()) * nseq[n] - budget) for n, t in arms.items()]
        worst = max(abs(d) for _n, d in off)
        if worst > 0.15 * budget:
            b = max(1, a.mpnn_batch_size)
            print(f"[WARN] the closest reachable budget is {worst} sample(s) off "
                  f"for some arm, because --mpnn-batch-size {b} must divide the "
                  f"per-temperature count. An arm that draws fewer samples "
                  f"satisfies the one-serine constraint less often for a reason "
                  f"unrelated to temperature. A smaller --mpnn-batch-size gives "
                  f"finer granularity, or pick arms whose temperature counts "
                  f"divide {budget // b}.")

    # One subsample, shared by every arm, so temperature is the only difference.
    pdbs = sorted(p for p in src.glob("*.pdb"))
    if not pdbs:
        sys.exit(f"[FATAL] no *.pdb under {src}")
    n = min(a.n_backbones, len(pdbs))
    chosen = random.Random(a.seed).sample(pdbs, n)
    bb = out / "backbones"
    bb.mkdir(exist_ok=True)
    linked = 0
    for p in chosen:
        dest = bb / p.name
        if dest.exists() or dest.is_symlink():
            continue
        try:
            os.symlink(p, dest)
        except OSError:
            import shutil
            shutil.copy2(p, dest)
        linked += 1
    print(f"[*] {n}/{len(pdbs)} backbone(s) sampled (seed {a.seed}), "
          f"{linked} newly linked into {bb}")

    launch = []
    for name, temps in arms.items():
        arm_out = out / name
        cmd = [sys.executable, str(STEP3),
               "--backbones-dir", str(bb),
               "--out-dir", str(arm_out),
               "--sif", str(Path(a.sif).resolve()),
               "--n-rounds", str(a.n_rounds),
               "--num-seq-per-temp", str(nseq[name]),
               "--mpnn-batch-size", str(a.mpnn_batch_size),
               "--mpnn-temps", temps] + shlex.split(a.pass_through)
        print(f"\n[*] arm {name!r}: temps {temps}  "
              f"({nseq[name]} per temp)")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:])
            print(r.stderr[-2000:])
            sys.exit(f"[FATAL] step-3 generator failed for arm {name!r}")
        sub = arm_out / "submit_all.sh"
        if not sub.is_file():
            cands = sorted(arm_out.glob("submit*.sh"))
            sub = cands[0] if cands else None
        print(f"    -> {arm_out}" + (f"   launch: bash {sub}" if sub else ""))
        launch.append((name, str(sub) if sub else ""))

    master = out / "submit_all_arms.sh"
    master.write_text("#!/bin/bash\nset -uo pipefail\n"
                      + "".join(f'echo "=== arm {n} ==="\nbash "{s}"\n'
                                for n, s in launch if s))
    master.chmod(0o755)
    (out / "sweep_params.json").write_text(json.dumps(
        {"backbones_dir": str(src), "n_backbones": n, "seed": a.seed,
         "arms": arms, "n_rounds": a.n_rounds,
         "num_seq_per_temp": nseq, "mpnn_batch_size": a.mpnn_batch_size,
         "equal_budget": not a.no_equal_budget,
         "pass_through": a.pass_through}, indent=2) + "\n")

    print("\n" + "=" * 70)
    print(f"{len(arms)} arm(s), {n} shared backbone(s), {a.n_rounds} round(s)")
    print(f"Launch all          : bash {master}")
    print(f"Then fold each arm with step 4, and compare:")
    print(f"  python {SCRIPT_DIR}/03h_compare_temp_arms.py \\")
    print("    " + " \\\n    ".join(f"--arm {n}={out / n}" for n in arms))
    print("=" * 70)
    if a.submit:
        subprocess.run(["bash", str(master)], check=True)


if __name__ == "__main__":
    main()
