"""Run a field at a time with one hierarchy and temporary Chroma inputs."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
BIN = Path("build/m5-amg-arnoldi")
WIDTHS = {20: [1, 2, 4, 8, 16], 24: [1, 2, 4, 6, 8], 32: [1, 2, 4]}


def snapshot(file, event, number):
    text = subprocess.check_output(["vm_stat"], text=True)
    values = [int(re.search(pattern, text)[1]) for pattern in
              (r"page size of (\d+)", r"Swapins:\s+(\d+)", r"Swapouts:\s+(\d+)")]
    print(int(time.time()), event, number, *values, sep=",", file=file, flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def verify(L, field, work, out, rows):
    with (out / f"L{L}.solutions.csv").open("x") as hashes:
        table = csv.writer(hashes, lineterminator="\n")
        table.writerow(["call", "width", "mode", "gram", "rhs", "tag", "solution_sha256"])
        for row in rows:
            i, w = int(row["call"]), int(row["width"])
            key = f"L{L}-c{i}"
            target = out / f"{key}.native.csv"
            with (out / f"{key}.native.log").open("x") as v:
                subprocess.run(["build/low_memory_verify", field / "action.xml",
                                field / "cfg1000", work / key, "metal-mg", str(w), target],
                               stdout=v, stderr=subprocess.STDOUT, check=True)
            with target.open() as f:
                checks = list(csv.DictReader(f))
            if len(checks) != w or "PASS original Chroma" not in (out / f"{key}.native.log").read_text():
                raise RuntimeError(key)
            for r, check in enumerate(checks):
                p = work / f"{key}.metal-mg.rhs{r}.bin"
                if (check["method"] != "metal-mg" or int(check["rhs"]) != r or
                        not 0 <= float(check["full_relative"]) <= 1.e-12 or
                        p.stat().st_size != L**3 * 256 * 192):
                    raise RuntimeError(key)
                table.writerow([i, w, row["mode"], row["gram"], r, 20261107+r, digest(p)])
            hashes.flush()
            print("VERIFIED", key, row["mode"], w, flush=True)


def sweep(L, out, *, binary_dir=BIN, smoother=False, coarse=False):
    name = f"L{L}"
    field = Path("build/field") / name
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=binary_dir, prefix=name+"-") as tmp:
        work = Path(tmp)
        cmd = [binary_dir / "sweep"]
        if smoother or coarse:
            cmd.append("--coarse" if coarse else "--smoother")
        cmd.extend([field / "cfg1000.bridge", work / name, *map(str, WIDTHS[L])])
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
        with (out / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        verify(L, field, work, out, rows)
        if proc.returncode or len(rows) != (4 if smoother or coarse else 3) * len(WIDTHS[L]) + (6 if L == 32 else 2):
            raise RuntimeError(f"incomplete sweep {name}")
        print("DONE", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int, choices=WIDTHS, nargs="+")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    os.environ.update(METALCLOVER_AMG_HALF="1", METALCLOVER_AMG_MODE="baseline", METALCLOVER_AMG_SMOOTHER="standard",
                      METALCLOVER_BLOCK_LDL="1", METALCLOVER_GAUGE12="0",
                      VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="12", OMPI_MCA_btl="self")
    for lattice in args.L:
        sweep(lattice, args.out)
