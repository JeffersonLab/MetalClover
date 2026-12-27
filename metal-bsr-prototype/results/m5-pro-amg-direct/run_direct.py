"""Compare bottom solvers at fixed AMG settings. Run from metal-bsr-prototype."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m5-pro-amg-arnoldi"))
from run import snapshot, verify

BIN = Path("build/m5-amg-direct")


def sweep(L, out):
    name = f"L{L}"
    field = Path("build/field") / name
    out.mkdir(parents=True, exist_ok=True)
    os.environ["METALCLOVER_AMG_SMOOTHER"] = "both" if L == 20 else "simple"
    with tempfile.TemporaryDirectory(dir=BIN, prefix=name+"-") as tmp:
        work = Path(tmp)
        cmd = [BIN / "direct", field / "cfg1000.bridge", work / name, HERE / "reduce.metal"]
        with (out / f"{name}.log").open("x") as log, (out / f"{name}.vm.csv").open("x") as vm:
            print("epoch,event,call,page_bytes,swapins,swapouts", file=vm)
            snapshot(vm, "SETUP", 0)
            with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as proc:
                for line in proc.stdout:
                    print(line, end="", file=log, flush=True)
                    if line.startswith(("BEGIN ", "RESULT ")):
                        snapshot(vm, line.split()[0], int(re.search(r"call=(\d+)", line)[1]))
                    if not line.startswith("NEAR_NULL "):
                        print(line, end="", flush=True)
            snapshot(vm, "DONE", 0)
        for f in work.glob(name+"*.csv"):
            shutil.copy(f, out / f.name)
        if proc.returncode:
            raise RuntimeError(f"{name} failed with status {proc.returncode}")
        with (out / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 12:
            raise RuntimeError(f"incomplete sweep {name}")
        verify(L, field, work, out, rows)
        print("DONE", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int, choices=(20, 24, 32), nargs="+")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    os.environ.update(METALCLOVER_AMG_HALF="1", METALCLOVER_AMG_MODE="one",
                      METALCLOVER_BLOCK_LDL="1", METALCLOVER_GAUGE12="0",
                      VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="12", OMPI_MCA_btl="self")
    for lattice in args.L:
        sweep(lattice, args.out)
