import os
import glob
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from Bio.PDB import PDBParser

try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# Columns written to the output file, in order. The first three are unchanged from the
# original script so existing downstream code keeps working; everything after is new.
COLUMNS = [
    "PDB_File",
    "Interface_Density_Pct",      # % of BAIT residues touching the target (original metric)
    "Bait_Contact_Residues",
    "Target_Contact_Residues",
    "Target_Density_Pct",         # % of TARGET residues touching the bait
    "Interface_pLDDT",            # mean pLDDT over contacting residues of BOTH chains
    "Bait_Interface_pLDDT",
    "Target_Interface_pLDDT",
    "Bait_Mean_pLDDT",
    "Target_Mean_pLDDT",
    "Contact_Pairs",              # residue-residue pairs within the cutoff
    "Min_CA_Distance",
    "Bait_Len",
    "Target_Len",
    "Bait_Interface_pLDDT_Gain",  # bait interface pLDDT minus bait mean pLDDT
]


def _ca_coords_and_plddt(chain):
    """Return (N,3) CA coordinates and the matching per-residue pLDDT array.

    ESMFold writes pLDDT into the B-factor column. Some builds write it on a 0-1
    scale instead of 0-100, so rescale when the values are clearly fractional.
    """
    coords, plddt = [], []
    for atom in chain.get_atoms():
        if atom.get_name() == "CA":
            coords.append(atom.get_coord())
            plddt.append(atom.get_bfactor())
    if not coords:
        return None, None
    plddt = np.array(plddt, dtype=float)
    if plddt.size and np.nanmax(plddt) <= 1.5:
        plddt = plddt * 100.0
    return np.array(coords, dtype=float), plddt


def process_single_pdb(pdb_path, distance_threshold, min_density_pct, min_interface_plddt,
                       regions=()):
    """Score one predicted complex.

    The original script ranked hits on interface density alone, i.e. the fraction of the
    bait that touches the target. That number depends only on the bait, so for a long
    disordered bait it rewards non-specific wrapping around any large partner, and it
    carries no confidence information. Interface pLDDT -- how confident the model is
    about the residues that actually form the contact -- separates a real interface from
    a draped chain far better, and costs nothing extra: it is already in the B-factors.
    """
    filename = os.path.basename(pdb_path)
    try:
        pdb_parser = PDBParser(QUIET=True)
        structure = pdb_parser.get_structure("complex", pdb_path)
        model = structure

        chains = list(model.get_chains())
        if len(chains) < 2:
            return None

        chain_A = chains[0]  # Bait protein
        chain_B = chains[1]  # Target protein from Arabidopsis proteome

        a_arr, plddt_A = _ca_coords_and_plddt(chain_A)
        b_arr, plddt_B = _ca_coords_and_plddt(chain_B)
        if a_arr is None or b_arr is None:
            return None

        bait_length = len(a_arr)
        target_length = len(b_arr)

        # Full CA-CA distance matrix (bait residues x target residues)
        distances = np.linalg.norm(a_arr[:, np.newaxis, :] - b_arr[np.newaxis, :, :], axis=2)
        contact = distances < distance_threshold

        interacting_bait_residues = np.any(contact, axis=1)
        interacting_target_residues = np.any(contact, axis=0)
        contacting_bait_count = int(np.sum(interacting_bait_residues))
        contacting_target_count = int(np.sum(interacting_target_residues))

        interface_density = (contacting_bait_count / bait_length) * 100.0
        target_density = (contacting_target_count / target_length) * 100.0

        if interface_density < min_density_pct:
            return None

        # Confidence of the interface itself
        if contacting_bait_count and contacting_target_count:
            ip_bait = float(np.mean(plddt_A[interacting_bait_residues]))
            ip_target = float(np.mean(plddt_B[interacting_target_residues]))
            interface_plddt = float(np.mean(np.concatenate(
                [plddt_A[interacting_bait_residues], plddt_B[interacting_target_residues]])))
        else:
            ip_bait = ip_target = interface_plddt = 0.0

        if interface_plddt < min_interface_plddt:
            return None

        extra = []
        for _label, start, end in regions:
            # residues of the BAIT inside [start, end], 1-based inclusive
            idx = np.arange(1, bait_length + 1)
            in_region = (idx >= start) & (idx <= end)
            n_region = int(in_region.sum())
            if n_region == 0:
                extra += [0, 0.0, 0.0, 0.0]
                continue
            hit_mask = in_region & interacting_bait_residues
            n_hit = int(hit_mask.sum())
            share = (n_hit / contacting_bait_count * 100.0) if contacting_bait_count else 0.0
            pl = float(np.mean(plddt_A[hit_mask])) if n_hit else 0.0
            extra += [n_hit, round(n_hit / n_region * 100.0, 2), round(share, 2), round(pl, 2)]

        return (
            filename,
            round(interface_density, 2),
            contacting_bait_count,
            contacting_target_count,
            round(target_density, 2),
            round(interface_plddt, 2),
            round(ip_bait, 2),
            round(ip_target, 2),
            round(float(np.mean(plddt_A)), 2),
            round(float(np.mean(plddt_B)), 2),
            int(np.sum(contact)),
            round(float(np.min(distances)), 2),
            bait_length,
            target_length,
            round(ip_bait - float(np.mean(plddt_A)), 2),
        ) + tuple(extra)

    except Exception as e:
        return ("ERROR", f"Error parsing {filename}: {str(e)}")


def main():
    parser = argparse.ArgumentParser(
        description="Interface screener for ESMFold two-chain predictions. Reports interface "
                    "pLDDT alongside the original interface-density metric so hits can be "
                    "ranked on model confidence rather than on bait coverage alone.")

    parser.add_argument("-i", "--input_dir", required=True,
                        help="Path to the directory containing ESMFold .pdb files")
    parser.add_argument("-o", "--output", required=True,
                        help="Path to save the output tab-separated results file")
    parser.add_argument("-d", "--distance", type=float, default=4.5,
                        help="CA-CA distance threshold in Angstroms for a contact (default: 4.5). "
                             "Note 4.5 is a heavy-atom value; the usual CA-CA cutoff is 8.0, which "
                             "finds interfaces this one misses. Keep 4.5 to reproduce earlier runs.")
    parser.add_argument("-p", "--min_density", type=float, default=10.0,
                        help="Minimum %% of BAIT residues touching the target (default: 10.0)")
    parser.add_argument("--min_interface_plddt", type=float, default=0.0,
                        help="Minimum interface pLDDT to keep a hit (default: 0, keep all). "
                             "Try 70 for a confident-interface shortlist.")
    parser.add_argument("-s", "--sort",
                        choices=["bait_gain", "interface_plddt", "density", "pairs"],
                        default="bait_gain",
                        help="Column to rank hits by (default: bait_gain). bait_gain is how much "
                             "more confident the bait's own interface residues are than the bait "
                             "average: a disordered bait that genuinely docks a segment gains "
                             "confidence there, while a non-specific drape does not. Raw "
                             "interface_plddt mostly tracks how well-folded the PARTNER is, so it "
                             "ranks big well-folded proteins first regardless of the interface.")
    parser.add_argument("-R", "--region", metavar="[LABEL=]START-END", action="append",
                        help="Decompose the BAIT interface over a residue range, e.g. "
                             "core=151-210. Repeat for several regions. Each adds four columns: "
                             "<label>_res (bait residues of the region in contact), <label>_frac "
                             "(%% of the region in contact), <label>_share (%% of ALL bait contacts "
                             "falling in the region) and <label>_plddt (mean pLDDT of those "
                             "residues). _share is the discriminating one: it says WHERE on the "
                             "bait the partner sits, which raw density cannot.")
    parser.add_argument("-w", "--workers", type=int, default=None,
                        help="Number of parallel CPU processes. (Default: Auto-detects all cores)")

    args = parser.parse_args()

    import re as _re
    regions = []
    for spec in (args.region or []):
        spec = spec.strip()
        label = None
        if "=" in spec:
            label, spec = spec.split("=", 1)
        m = _re.match(r"^(\d+)-(\d+)$", spec)
        if not m:
            parser.error("--region must look like [LABEL=]START-END, e.g. core=151-210")
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            parser.error(f"--region {spec}: START must not be greater than END")
        if label is None:
            label = f"r{a}_{b}"
        label = _re.sub(r"[^0-9A-Za-z_]", "_", label)
        if label in [r[0] for r in regions]:
            parser.error(f"--region: duplicate label '{label}'")
        regions.append((label, a, b))
    regions = tuple(regions)

    out_columns = list(COLUMNS)
    for label, _a, _b in regions:
        out_columns += [f"{label}_res", f"{label}_frac", f"{label}_share", f"{label}_plddt"]

    pdb_files = glob.glob(os.path.join(args.input_dir, "*.pdb"))
    total_files = len(pdb_files)

    if total_files == 0:
        print(f"Error: No .pdb files found in {args.input_dir}")
        return

    if regions:
        print("Regions on the bait: " + ", ".join(f"{l} = {a}-{b}" for l, a, b in regions))
    print(f"Found {total_files:,} structures. Interface density >= {args.min_density}% "
          f"at {args.distance} A, interface pLDDT >= {args.min_interface_plddt}; "
          f"ranking by {args.sort}.")

    hits = []
    errors = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_pdb = {
            executor.submit(process_single_pdb, path, args.distance, args.min_density,
                            args.min_interface_plddt, regions): path
            for path in pdb_files
        }

        if HAS_TQDM:
            progress_bar = tqdm(as_completed(future_to_pdb), total=total_files, desc="Screening")
        else:
            progress_bar = as_completed(future_to_pdb)
            print("Processing structures...")

        count = 0
        for future in progress_bar:
            count += 1
            if not HAS_TQDM and count % 5000 == 0:
                print(f"Progress: Processed {count:,} / {total_files:,} files...")

            result = future.result()
            if result:
                if result[0] == "ERROR":
                    errors.append(result[1])
                else:
                    hits.append(result)

    sort_col = {"bait_gain": 14, "interface_plddt": 5, "density": 1, "pairs": 10}[args.sort]
    # tie-break on the other two so equal scores come out in a stable, sensible order
    hits.sort(key=lambda x: (x[sort_col], x[5], x[1]), reverse=True)

    with open(args.output, "w") as f:
        f.write("\t".join(out_columns) + "\n")
        for h in hits:
            row = list(h)
            row[1] = f"{row[1]}%"          # keep the original "12.91%" formatting
            row[4] = f"{row[4]}%"
            f.write("\t".join(str(v) for v in row) + "\n")

    print(f"\n Screening Complete!")
    print(f"Total Processed: {total_files:,} | Hits: {len(hits):,} | Errors: {len(errors):,}")
    if hits:
        top = hits[0]
        print(f"Top hit: {top[0]}  bait gain {top[14]:+}  interface pLDDT {top[5]}")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
