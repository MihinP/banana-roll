"""
Inspect beta-strand and helix records in a mmCIF/PDB file.
"""

import argparse
import sys

from banana_roll.analysis import inspect_secondary_structure


def parse_args():
    p = argparse.ArgumentParser(
        description="List _struct_sheet_range and _struct_conf for a structure")
    p.add_argument("cif", help="mmCIF or PDB file")
    p.add_argument("--chain", default=None,
                   help="Filter summary to one chain (optional)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.chain:
        inspect_secondary_structure(args.cif, args.chain)
    else:
        # Full file listing (all chains) — reuse per-chain printer for each
        import gemmi
        doc = gemmi.cif.read(args.cif)
        block = doc.sole_block()
        sr = block.find("_struct_sheet_range.",
                        ["sheet_id", "id",
                         "beg_auth_asym_id", "beg_auth_seq_id",
                         "end_auth_asym_id", "end_auth_seq_id"])
        chains = sorted({str(row[2]) for row in sr})
        if not chains:
            print("No _struct_sheet_range records found.")
            sys.exit(1)
        for ch in chains:
            inspect_secondary_structure(args.cif, ch)


if __name__ == "__main__":
    main()
