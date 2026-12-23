"""Verify every physical RHS and recover the end-to-end nominal rates."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

here = Path(__file__).resolve().parent
pions = {20: 391, 24: 280, 32: 236}


def check(test, msg):
    if not test:
        raise ValueError(msg)


def load(p):
    with p.open() as handle:
        return list(csv.DictReader(handle))


def save(path, data):
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 << 20):
            sha.update(chunk)
    return sha.hexdigest()


def analyze(tiles_path, scratch=None):
    out = tiles_path.parent
    name = tiles_path.name.split(".")[0]
    tiles = load(tiles_path)
    cols = load(out/f"{name}.columns.csv")
    L, w = int(tiles[0]["L"]), int(tiles[0]["width"])
    check(name == f"L{L}-w{w}", name)
    check("READY device=Apple M5 Pro" in (out/f"{name}.log").read_text(), name)
    check(len(cols) == len(tiles)*w, name)
    check(len({t["mode"] for t in tiles}) == len(tiles), name)
    ref = [t for t in tiles if t["mode"] == "stock"]
    check(len(ref)==1, name)
    base_s, base_f = float(ref[0]["solve_s"]), int(ref[0]["flops"])
    previous = load(here.parent/"m5-pro-amg-batch"/f"L{L}.solutions.csv")
    hashes = {int(r["rhs"]):r["solution_sha256"] for r in previous if int(r["width"]) == w}
    records = []
    for rank, t in enumerate(tiles,1):
        mode = t["mode"]
        key = f"{name}-{mode}"
        check(int(t["L"]) == L and int(t["width"]) == w and int(t["rank"]) == rank, key)
        check("PASS original Chroma" in (out/f"{key}.native.log").read_text(), key)
        native = load(out/f"{key}.native.csv")
        k = [r for r in cols if r["mode"] == mode]
        check(len(native) == len(k) == w, key)
        for i, (col, v) in enumerate(zip(k,native)):
            check(int(col["L"])==L and int(col["width"])==w and int(col["tag"])==20261107+i, key)
            check(int(v["rhs"])==int(col["rhs"])==i and v["method"]=="metal-mg", key)
            check(0 <= float(v["full_relative"]) <= 1e-12 and 0 <= float(col["relative"]) <= 1e-12, key)
            if scratch:
                file = scratch/f"{key}.metal-mg.rhs{i}.bin"
                check(not file.is_symlink() and file.stat().st_size == L**3*256*192, file)
                h = digest(file)
                if mode=="stock":
                    check(h == hashes[i], f"{key} prior stock SHA mismatch at {i}")
                records.append(dict(L=L,width=w,mode=mode,rhs=i,solution_sha256=h))
        s, f = float(t["solve_s"]), int(t["flops"])
        check(s>0 and f>0 and math.isclose(f/s/1e9,float(t["gflops"])), key)
        check(sum(int(t[z]) for z in ("fine","coarse","transfer","local")) == f, key)
        outer = max(int(r["outer"]) for r in k)
        check(outer==int(t["outer"]), key)
        check(int(t["fine"]) == L**3*128*w*(11808*int(t["schur"]) + 11760*outer), key)
        check(int(t["bottom_slots"]) == int(t["level1_steps"])*(8 if L==32 else 4), key)
        iters = [int(r["krylov"]) for r in k]
        check(int(t["fg_steps"]) >= max(iters), key)
        # Discard even *active* bottom BiCGStab masked BSR products for
        # a sensitivity check. An odd Schur edge spans two nearest-neighbor
        # hops. With these contiguous aggregates (extent >= 2), the projected
        # row has at most 1 self + 8 faces + C(4,2)*4 corners. Duplicates
        # from wrapping small grids only reduce the count.
        n2 = {20: 2**3*64, 24: 4**3*16, 32: 4**3*32}[L]
        removed = 2 * int(t["bottom_slots"]) * w * n2 * 33 * 16**2 * 8
        check(removed < int(t["coarse"]), key)
        prepared = s + float(t["prepare_s"])
        yield dict(L=L,pion_MeV=pions[L],width=w,mode=mode,seconds_per_rhs=s/w,
                   solve_speedup=base_s/s, time_change_pct=100*(s/base_s-1),
                   nominal_operator_gflops=f/s/1e9,rate_change_pct=100*(f*base_s/(s*base_f)-1),
                   tflop_per_rhs=f/1e12/w,work_change_pct=100*(f/base_f-1),
                   setup_workspace_s=t["prepare_s"],s_per_rhs_with_workspace=prepared/w,
                   gflops_with_workspace=f/prepared/1e9,
                   gflops_less_maskable_bottom_bound=(f-removed)/prepared/1e9,
                   residual_s_per_rhs=float(t["residual_s"])/w,metal_GiB=t["metal_GiB"],
                   mean_iterations=sum(iters)/w,dispatched_iterations=t["fg_steps"],
                   coarse_steps=t["level1_steps"],max_outer=outer,
                   max_native_relative=max(float(c["full_relative"]) for c in native))
    if scratch:
        save(out/f"{name}.solutions.csv", records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--dir",type=Path,default=here)
    cli.add_argument("--hash",type=Path)
    a = cli.parse_args()
    rows = [r for path in sorted(a.dir.glob("L*-w*.tiles.csv")) for r in analyze(path,a.hash)]
    check(rows, "no measurements")
    save(a.dir/"summary.csv",rows)
    for r in rows:
        print("{L} w{width} {mode:8s} {seconds_per_rhs:7.3f} s {time_change_pct:+6.2f}%"
              " {nominal_operator_gflops:7.1f} GF/s  {mean_iterations:6.1f} it  {max_native_relative:.2e}".format(**r))
