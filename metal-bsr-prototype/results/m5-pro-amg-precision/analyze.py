"""Validate original Chroma checks and compare paired single-RHS runs."""
import csv
import hashlib
import math
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else here
scratch = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("build/m5-amg-precision")
prior = here.parent / "m5-pro-amg-batch"
masses = {20: 391, 24: 280, 32: 236}
modes = ("fp32", "gauge12", "store16", "math16")


def require(test, key):
    if not test:
        raise ValueError(key)


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with file.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha256(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def hash_field(L):
    old = {int(r["rhs"]): r["solution_sha256"]
           for r in read(prior / f"L{L}.solutions.csv") if r["width"] == "1"}
    rows = []
    for mode in modes:
        for i in range(2):
            file = scratch / f"L{L}-{mode}.metal-mg.rhs{i}.bin"
            require(file.stat().st_size == L**3 * 256 * 192 and not file.is_symlink(), file)
            h = sha256(file)
            rows.append(dict(L=L, mode=mode, rhs=i, solution_sha256=h,
                             same_as_previous_fp32=int(h == old[i])))
    write(out / f"L{L}.solutions.csv", rows)


def measure(L):
    log = (out / f"L{L}.log").read_text()
    require("READY device=Apple M5 Pro" in log and f"FINISHED L={L}" in log, L)
    raw = read(out / f"L{L}.csv")
    require([(c["mode"], int(c["rhs"])) for c in raw] ==
            [(m, 0) for m in modes] + [(m, 1) for m in reversed(modes)], L)
    require(len({c["packed_bytes"] for c in raw}) == 1, L)
    previous = read(prior / f"L{L}.tiles.csv")
    times = {}
    for mode in modes:
        key = f"L{L}-{mode}"
        require("PASS original Chroma" in (out / f"{key}.native.log").read_text(), key)
        native = read(out / f"{key}.native.csv")
        require(len(native) == 2, key)
        data = sorted((c for c in raw if c["mode"] == mode), key=lambda c: int(c["rhs"]))
        times[mode] = [float(c["solve_s"]) for c in data]
        for i, (c, v) in enumerate(zip(data, native)):
            require(int(c["tag"]) == 20261107+i and int(c["L"]) == L, key)
            require(int(v["rhs"]) == int(c["rhs"]) == i and v["method"] == "metal-mg", key)
            require(0 <= float(c["relative"]) <= 1e-12 and
                    0 <= float(v["full_relative"]) <= 1e-12, key)
            flop = int(c["nominal_flops"])
            require(sum(int(c[s + "_flops"]) for s in ("fine", "coarse", "transfer", "local"))
                    == flop, key)
            require(math.isclose(float(c["operator_gflops"]),
                                 flop / times[mode][i] / 1e9), key)
            fine, outer = int(c["fine_iters"]), int(c["outer"])
            require(int(c["pre_schur_products"]) == 2*fine, key)
            require(int(c["fine_flops"]) == L**3 * 128 *
                    (11808*int(c["schur_products"]) + 11760*outer), key)
            require(int(c["coarse_iters"]) == int(c["bottom_calls"]) > 0, key)
            require(int(c["level2_products"]) == int(c["bottom_calls"]) +
                    2*int(c["bottom_slots"]), key)
            require(0 < int(c["bottom_iters"]) <= int(c["bottom_slots"]), key)
            if mode == "fp32" and int(previous[i]["nominal_flops"]) != flop:
                print(f"Check previous work for {key} source {i}")
        def total(field):
            return sum(int(c[field]) for c in data)
        secs = sum(times[mode])
        rate = total("nominal_flops") / secs / 1e9
        if mode == "fp32":
            base_rate = rate
        changes = [100*(a/b-1) for a, b in zip(times[mode], times["fp32"])]
        yield dict(L=L, pion_MeV=masses[L], mode=mode, rhs_count=len(data),
                   seconds_per_rhs=secs/2, time_change_pct=100*(secs/sum(times["fp32"])-1),
                   source0_time_change_pct=changes[0], source1_time_change_pct=changes[1],
                   nominal_operator_gflops=rate, rate_change_pct=100*(rate/base_rate-1),
                   nominal_tflop_per_rhs=total("nominal_flops")/2e12,
                   mean_outer=total("outer")/2, mean_fine_iters=total("fine_iters")/2,
                   mean_coarse_iters=total("coarse_iters")/2,
                   mean_bottom_iters=total("bottom_iters")/2,
                   mean_bottom_slots=total("bottom_slots")/2,
                   setup_s=float(data[0]["setup_s"]),
                   extra_pack_s=float(data[0]["pack_s"]) if mode in ("store16", "math16") else 0,
                   max_native_relative=max(float(v["full_relative"]) for v in native))


if __name__ == "__main__":
    rows = []
    for L in masses:
        if not (out / f"L{L}.csv").exists():
            continue
        rows.extend(measure(L))
        if "--hash" in sys.argv[3:]:
            hash_field(L)
    require(rows, "no scalar measurements")
    write(out / "summary.csv", rows)
    for r in rows:
        print("{L} {mode:7} {seconds_per_rhs:.3f} s {time_change_pct:+.2f}% "
              "{nominal_operator_gflops:.2f} GF/s {mean_fine_iters:.1f} fine "
              "{mean_coarse_iters:.1f} coarse {max_native_relative:.3e}".format(**r))
