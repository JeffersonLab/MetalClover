"""Extract spin-0 v0 sources and compare selected light perambulator entries.

    python3 -B peram.py extract EIG_MOD OUT T0_0_SDB [T0_32_SDB]
    python3 -B peram.py extract EIG_MOD OUT T0_0_SDB --diagonal DIAG_SDB
    python3 -B peram.py compare OUT SOLUTION_PREFIX REPORT.csv

The optional diagonal control uses the first actual source time plus 32,
modulo 256. Only the equal-time sink is available for that control.
"""
import argparse
from array import array
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zlib

SHAPE = [32, 32, 32, 256]
NC = 32**3 * 3
NT = SHAPE[-1]
MASS = "U-0.0860"
DEFAULT_FILEDB = Path.home() / "Downloads/macos-datalib-reorg/install/filedb-standalone-001"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_record(stream, n):
    data = stream.read(n)
    require(len(data) == n and stream.read(4) == struct.pack(">I", zlib.crc32(data)),
            f"{stream.name}: incomplete record or CRC mismatch at {stream.tell()}")
    return data


def check_shape(root):
    require(list(map(int, root.findtext("lattSize").split())) == SHAPE and
            int(root.findtext("decay_dir")) == 3, "expected 32^3 x 256, time last")


def eigen_index(stream):
    """QDP MapObjectDisk v1, 16-byte positions and KeyTimeSliceColorVec_t."""
    magic = b"XXXXQDPLazyDiskMapObjFileXXXX"
    require(stream.read(37) == struct.pack(">I", len(magic)) + magic + struct.pack(">I", 1),
            "unsupported MOD format")
    size, = struct.unpack(">I", stream.read(4))
    require(0 < size <= 16 << 20, "invalid MOD metadata size")
    root = ET.fromstring(stream.read(size))
    check_shape(root)
    nvec = int(root.findtext("num_vecs"))
    require(root.findtext("id") == "eigenVecsTimeSlice" and 384 <= nvec <= 4096,
            "expected at least 384 time-slice eigenvectors")
    high, pos = struct.unpack(">QQ", stream.read(16))
    start = stream.tell()
    count = nvec * NT
    length = 4 + count * 28
    require(not high and start < pos and pos + length + 4 <= os.fstat(stream.fileno()).st_size,
            f"{stream.name}: incomplete MOD file or missing index at {pos}")
    stream.seek(pos)
    index = checked_record(stream, length)
    require(struct.unpack_from(">I", index)[0] == count, "unexpected MOD key count")
    offsets = {}
    for size, t, vec, high, offset in struct.iter_unpack(">IIIQQ", memoryview(index)[4:]):
        require(size == 8 and not high and t < NT and vec < nvec and
                start <= offset <= pos - NC * 8 - 4, "invalid MOD key or position")
        if vec == 0:
            require(t not in offsets, "duplicate v0 key")
            offsets[t] = offset
    require(len(offsets) == NT, "missing v0 keys")
    return nvec, offsets


def eigen_slice(stream, offset):
    # QDP TimeSliceIO stores big-endian FP32 in lexicographic order.
    stream.seek(offset)
    data = array("f")
    data.frombytes(checked_record(stream, NC * 8))
    if sys.byteorder == "little":
        data.byteswap()
    norm2 = math.fsum(x * x for x in data)
    require(abs(norm2 - 1.) <= 1.e-5, f"unexpected v0 norm squared {norm2}")
    packed = array("d", data)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes(), norm2


def reference(exe, path, diagonal_time=None):
    xml = subprocess.check_output([exe, path])
    root = ET.fromstring(xml)
    check_shape(root)
    params = root.find("Params/Contractions")
    require(root.findtext("id") == "propElemOp" and int(root.findtext("num_vecs")) == 384
            and params.findtext("mass_label") == MASS, "expected n384 light propagator")
    times = list(map(int, params.findtext("t_sources").split()))
    forward = int(params.findtext("Nt_forward"))
    if diagonal_time is None:
        require(len(times) == 1 and 2 <= forward <= NT, "expected one forward window")
        t = times[0]
        sinks = [(t + dt) % NT for dt in (0, 1, 8, 32) if dt < forward]
    else:
        require(diagonal_time in times and forward == 1, "missing equal-time reference")
        t = diagonal_time
        sinks = [t]
    require(0 <= t < NT, "invalid source time")
    # Chroma KeyPropElementalOperator_t in binary order. Confirm every
    # selected (sink time, source time, source spin, sink spin, mass) key.
    keys = b"".join(struct.pack(">4i", u, t, 0, spin) + (MASS + "\n").encode()
                    for u in sinks for spin in range(4))
    result = subprocess.check_output([exe, path, "entries"], input=keys)
    require(len(result) == 24 * 4 * len(sinks), "incomplete perambulator results")
    targets = []
    for i, (n, m, re, im) in enumerate(struct.iter_unpack(">2i2d", result)):
        require(n == m == 384 and math.isfinite(re) and math.isfinite(im),
                "invalid perambulator matrix")
        targets.append(dict(t=sinks[i // 4], spin=i % 4, real=re, imag=im))
    return dict(t=t, spin=0, sdb=path.name, sdb_metadata_sha256=hashlib.sha256(xml).hexdigest(),
                diagonal=diagonal_time is not None, targets=targets)


def extract(args):
    require(len(args.prop) + bool(args.diagonal) <= 2, "expected one or two databases")
    with args.eigen.open("rb") as stream:
        nvec, offsets = eigen_index(stream)
        with tempfile.TemporaryDirectory() as scratch:
            exe = Path(scratch) / "peram_db"
            lib = Path(os.environ.get("FILEDB_ROOT", DEFAULT_FILEDB))
            subprocess.run(["cc", "-O2", "-I", lib / "include", Path(__file__).with_name("peram_db.c"),
                            lib / "lib/libfilehash.a", "-o", exe], check=True)
            sources = [reference(exe, path) for path in args.prop]
            if args.diagonal:
                sources.append(reference(exe, args.diagonal, (sources[0]["t"] + 32) % NT))
        require(len({s["t"] for s in sources}) == len(sources), "duplicate source time")
        args.out.mkdir(parents=True, exist_ok=True)
        slices = {}
        for i, src in enumerate(sources):
            src.update(file=f"rhs{i}.bin", rhs=i)
        filenames = {s["t"]: s["file"] for s in sources}
        for t in sorted({v["t"] for s in sources for v in s["targets"]}):
            data, norm2 = eigen_slice(stream, offsets[t])
            name = filenames.get(t, f"sink{t}.bin")
            with (args.out / name).open("xb") as f:
                f.write(data)
            slices[str(t)] = dict(file=name, offset=offsets[t], norm2=norm2,
                                  sha256=hashlib.sha256(data).hexdigest())
        meta = dict(shape=SHAPE, eigen=args.eigen.name, num_vecs=nvec, vector=0, mass=MASS,
                    layout="little-endian complex FP64 [z,y,x,color]", sources=sources,
                    slices=slices)
        with (args.out / "metadata.json").open("x") as f:
            json.dump(meta, f, indent=2, allow_nan=False)
            f.write("\n")
        for s in sources:
            print(f'{s["file"]} t={s["t"]} spin=0 targets={len(s["targets"])}')


def project(stream, directory, meta, t):
    entry = meta["slices"][str(t)]
    raw = (directory / entry["file"]).read_bytes()
    require(len(raw) == NC * 16 and hashlib.sha256(raw).hexdigest() == entry["sha256"],
            f"invalid v0 slice t={t}")
    stream.seek(t * NC * 64)
    solution = stream.read(NC * 64)
    require(len(solution) == NC * 64, "short solution field")
    # Solution ordering is [t,z,y,x,color,spin]. Contract v0^dagger x in FP64.
    sums = [0j] * 4
    for (re, im), row in zip(struct.iter_unpack("<2d", raw), struct.iter_unpack("<8d", solution)):
        v = complex(re, -im)
        for s in range(4):
            sums[s] += v * complex(row[2 * s], row[2 * s + 1])
    return sums


def compare(args):
    meta = json.loads((args.out / "metadata.json").read_text())
    require(meta["shape"] == SHAPE and meta["vector"] == 0 and meta["mass"] == MASS,
            "unexpected perambulator metadata")
    rows = []
    for i, src in enumerate(meta["sources"]):
        path = Path(f"{args.prefix}.metal-mg.rhs{i}.bin")
        require(path.stat().st_size == NT * NC * 64 and src["rhs"] == i and src["spin"] == 0,
                f"unexpected field or source for {path}")
        with path.open("rb") as stream:
            values = {t: project(stream, args.out, meta, t)
                      for t in sorted({v["t"] for v in src["targets"]})}
        error2 = ref2 = 0.
        for target in src["targets"]:
            t, spin = target["t"], target["spin"]
            x = values[t][spin]
            ref = complex(target["real"], target["imag"])
            diff = abs(x - ref)
            require(math.isfinite(diff), "nonfinite projected discrepancy")
            error2 += diff**2
            ref2 += abs(ref)**2
            rows.append([i, src["t"], t, 0, spin, x.real, x.imag, ref.real, ref.imag, diff])
        require(ref2 > 0, "empty reference")
        print(f'rhs={i} source={src["t"]} entries={len(src["targets"])} '
              f'relative_l2={math.sqrt(error2 / ref2):.9g}')
    with args.report.open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rhs", "t_source", "t_sink", "spin_source", "spin_sink", "real", "imag",
                    "stored_real", "stored_imag", "absolute_difference"])
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    ext = commands.add_parser("extract")
    ext.add_argument("eigen", type=Path)
    ext.add_argument("out", type=Path)
    ext.add_argument("prop", type=Path, nargs="+")
    ext.add_argument("--diagonal", type=Path)
    comp = commands.add_parser("compare")
    comp.add_argument("out", type=Path)
    comp.add_argument("prefix", type=Path)
    comp.add_argument("report", type=Path)
    args = ap.parse_args()
    (extract if args.command == "extract" else compare)(args)
