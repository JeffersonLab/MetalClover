"""Join verified BiCGStab and AMG sweeps on matched fields, sources and widths."""
import csv
import json
import math
import sys
from pathlib import Path

from summarize import meta, out, require

amg = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "m5-pro-amg-batch"


def rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def cases(folder):
    return {(r["lattice"], int(r["batch_width"])): r for r in rows(folder / "summary.csv")}


def sources(folder, L):
    return [(r["width"], r["rhs"], r["tag"]) for r in rows(folder / f"L{L}.columns.csv")]


def compare():
    prev = json.loads((amg / "inputs.json").read_text())
    require(prev["fields"] == meta["fields"], "gauge or action mismatch")
    for path in prev["sha256"].keys() & meta["sha256"].keys():
        require(prev["sha256"][path] == meta["sha256"][path], path)
    for field in meta["fields"]:
        L = field["shape"][0]
        require(sources(out, L) == sources(amg, L), f"L{L} source tags or widths")
    bi, mg = cases(out), cases(amg)
    require(len(bi) == 9 and bi.keys() == mg.keys(), "unpaired row")
    for (lattice, width), b in sorted(bi.items()):
        a = mg[lattice, width]
        n = int(b["total_rhs"])
        require(n == int(a["total_rhs"]) == width * int(a["calls"]), lattice)
        pair = dict(lattice=lattice, pion_MeV=b["pion_MeV"], batch_width=width, rhs=n)
        for name, r in [("bicg", b), ("amg", a)]:
            elapsed = float(r["seconds_per_rhs"])
            rate = float(r["nominal_operator_gflops"])
            work = float(r["nominal_tflop_per_rhs"])
            require(math.isclose(work * 1000, elapsed * rate), f"{name} nominal rate")
            pair.update({
                name+"_s_per_rhs": elapsed,
                name+"_gflops": rate,
                name+"_speedup_vs_width1": float(r["speedup"]),
                name+"_tflop_per_rhs": work,
                name+"_s_per_rhs_with_setup": elapsed + float(r["context_setup_s"]) / n,
                name+"_metal_GiB": float(r["metal_GiB"]),
                name+"_max_native_relative": float(r["max_native_relative"]),
            })
        for label, key in [("amg_solve_speedup", "_s_per_rhs"),
                           ("amg_speedup_with_setup", "_s_per_rhs_with_setup"),
                           ("bicg_to_amg_work", "_tflop_per_rhs")]:
            pair[label] = pair["bicg"+key] / pair["amg"+key]
        yield pair


if __name__ == "__main__":
    result = list(compare())
    with (out / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for r in result:
        print("{lattice} w={batch_width} BiCGStab {bicg_s_per_rhs:.3f} s, {bicg_gflops:.1f} GFLOP/s "
              "AMG {amg_s_per_rhs:.3f} s, {amg_gflops:.1f} GFLOP/s "
              "speedup {amg_solve_speedup:.2f}x or {amg_speedup_with_setup:.2f}x with setup".format(**r))
