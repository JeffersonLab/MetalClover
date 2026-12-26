"""Paired fine-only vs fine and coarse smoother sweep with independent Chroma verification."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m5-pro-amg-arnoldi"))
from run import WIDTHS, sweep

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int, choices=WIDTHS, nargs="+")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    os.environ.update(METALCLOVER_AMG_HALF="1", METALCLOVER_AMG_MODE="one",
                      METALCLOVER_AMG_SMOOTHER="both", METALCLOVER_BLOCK_LDL="1",
                      METALCLOVER_GAUGE12="0", VECLIB_MAXIMUM_THREADS="1",
                      OMP_NUM_THREADS="12", OMPI_MCA_btl="self")
    for lattice in args.L:
        sweep(lattice, args.out, binary_dir=Path("build/m5-amg-coarse"), coarse=True)
