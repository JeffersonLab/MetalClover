"""One hierarchy and one paired tile on a 32³ × 256 field. Run from metal-bsr-prototype."""
import argparse
from array import array
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from prepare import digest, prepare, inspect_lime

HERE = Path(__file__).resolve().parent
DIRECT = HERE.parent / "m5-pro-amg-direct"
sys.path.insert(0, str(HERE.parent / "m5-pro-amg-arnoldi"))
from run import snapshot

DATA = Path.home() / "Downloads/download/prop_tests"
STEM = "szscl21_32_256_b1p50_t_x4p300_um0p0860_sm0p0743_n1p265"
BIN = Path("build/m5-amg-860")
DRIVER = Path("build/m5-amg-direct/direct")
SHADER = DIRECT / "reduce.metal"
CONFIGS = [f"{n}{s}" for n in range(1000, 1081, 20) for s in "ab"]


def paths(cfg, root, kind):
    files = [root / f"{STEM}_cfg_{cfg}.lime"]
    if kind != "z4":
        files.extend([root / f"{STEM}.3d.eigs.mod{cfg}",
                      root / f"{STEM}.prop.n384.light.t0_0.sdb{cfg}",
                      root / f"{STEM}.prop.n384.light.{'diag_t0' if kind == 'diagonal' else 't0_32'}.sdb{cfg}"])
    return files


def stamp(files):
    return [(x.st_ino, x.st_size, x.st_mtime_ns) for x in (p.stat() for p in files)]


def sources(files, kind, partial, prefix, out):
    if kind == "z4":
        return [-1, -1]
    _, mod, first, second = files
    cmd = [sys.executable, "-B", HERE / "peram.py", "extract", mod, partial, first]
    if kind == "diagonal":
        cmd.append("--diagonal")
    subprocess.run([*cmd, second], check=True)
    metadata = partial / "metadata.json"
    shutil.copy(metadata, out / "sources.json")
    spins = json.loads(metadata.read_text())["sources"]
    times = [s["t"] for s in spins]
    if len(times) != 2 or any(t not in range(256) for t in times) or times[0] == times[1]:
        raise ValueError(times)
    if sys.byteorder != "little":
        raise RuntimeError("expected little-endian FP64")
    for r,t in enumerate(times):
        raw = (partial / f"rhs{r}.bin").read_bytes()
        if len(raw) != 32**3 * 3 * 16:
            raise ValueError("wrong source vector size")
        x = array("d")
        x.frombytes(raw)
        norm = math.fsum(v*v for v in x)
        if not abs(norm-1) < 1.e-4:
            raise ValueError(f"source norm {norm}")
        # x fastest, then y,z,t. The site index precedes color and spin.
        slice0 = array("d", [0.]) * (len(x)*4)
        slice0[0::8] = x[0::2]
        slice0[1::8] = x[1::2]
        with Path(f"{prefix}.source.rhs{r}.bin").open("xb") as f:
            f.truncate(32**3 * 256 * 192)
            f.seek(t * 32**3 * 192)
            slice0.tofile(f)
        print(f"SOURCE rhs={r} t={t} spin=0 vec=0 norm2={norm:.12g}", flush=True)
    return times


def solve(field, prefix, out, times):
    cmd = [DRIVER, field / "cfg1000.bridge", prefix, SHADER, *map(str, times)]
    with (out / "run.log").open("x") as log, (out / "vm.csv").open("x") as vm:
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
    for f in prefix.parent.glob(prefix.name+"*.csv"):
        shutil.copy(f, out / f.name)
    if proc.returncode:
        raise RuntimeError(f"solver failed {proc.returncode}")
    with (out / "tile.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 7:
        raise ValueError("incomplete comparisons")
    return rows


def verify(field, prefix, out, partial, rows, kind):
    with (out / "solutions.csv").open("x") as ledger:
        writer = csv.writer(ledger, lineterminator="\n")
        writer.writerow(["call", "mode", "gram", "rhs", "full_relative", "solution_sha256"])
        for row in rows:
            i = row["call"]
            tile = Path(f"{prefix}-c{i}")
            native = out / f"c{i}.native.csv"
            if kind == "z4":
                cmd = ["build/low_memory_verify", field/"action.xml", field/"cfg1000",
                       tile, "metal-mg", "2", native]
            else:
                for r in range(2):
                    Path(f"{tile}.source.rhs{r}.bin").symlink_to(
                        Path(f"{prefix}.source.rhs{r}.bin").resolve())
                cmd = [BIN/"verify", field/"action.xml", field/"cfg1000", tile, "2", native]
            log = out / f"c{i}.native.log"
            with log.open("x") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            with native.open() as f:
                checked = list(csv.DictReader(f))
            if len(checked) != 2 or "PASS original Chroma" not in log.read_text():
                raise ValueError(native)
            for r,p in enumerate(checked):
                if int(p["rhs"]) != r or not 0 <= float(p["full_relative"]) <= 1e-12:
                    raise ValueError(p)
                writer.writerow([i,row["mode"],row["gram"],r,p["full_relative"],
                                 digest(Path(f"{tile}.metal-mg.rhs{r}.bin"))])
            ledger.flush()
            print("VERIFIED", i, row["mode"], flush=True)
    if kind != "z4":
        for row in rows:
            i = row["call"]
            subprocess.run([sys.executable, "-B", HERE/"peram.py", "compare", partial,
                            f"{prefix}-c{i}", out/f"c{i}.projected.csv"], check=True)


def sweep(cfg, data, kind, results):
    files = paths(cfg, data, kind)
    before = stamp(files)
    inspect_lime(files[0])
    time.sleep(5)
    if before != stamp(files):
        raise ValueError(f"{cfg} input still changing")
    out = results / cfg
    out.mkdir(parents=True, exist_ok=False)
    print("FIELD", cfg, kind, time.ctime(), flush=True)
    with tempfile.TemporaryDirectory(dir=BIN, prefix=cfg+"-") as tmp:
        work = Path(tmp)
        partial = work / "peram"
        prefix = work / "tile"
        times = sources(files, kind, partial, prefix, out)
        field = work / "field"
        print("EXPORT", cfg, flush=True)
        try:
            info = prepare(files[0], field)
        finally:
            if (field/"export.log").exists():
                shutil.copy(field/"export.log",out)
        info.update(cfg=cfg, kind=kind, times=times, driver_sha256=digest(DRIVER),
                    shader_sha256=digest(SHADER))
        (out/"input.json").write_text(json.dumps(info,indent=2)+"\n")
        rows = solve(field, prefix, out, times)
        verify(field, prefix, out, partial, rows, kind)
        if stamp(files) != before:
            raise ValueError("input changed during experiment")
    print("DONE", cfg, time.ctime(), flush=True)


def setup():
    os.environ.update(METALCLOVER_AMG_HALF="1", METALCLOVER_AMG_MODE="one",
                      METALCLOVER_AMG_SMOOTHER="simple", METALCLOVER_BLOCK_LDL="1",
                      METALCLOVER_GAUGE12="0", VECLIB_MAXIMUM_THREADS="1",
                      OMP_NUM_THREADS="12", OMPI_MCA_btl="self")
    BIN.mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", choices=CONFIGS, nargs="+")
    ap.add_argument("--kind", choices=["pair","diagonal","z4"], default="pair")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    setup()
    for cfg in args.cfg:
        sweep(cfg, args.data, args.kind, args.out)
