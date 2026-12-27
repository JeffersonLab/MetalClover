"""Audit full solutions, repeated work, bottom timings and matched controls."""
import argparse
import csv
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "m5-pro-amg-coarse"
# mass, batch, time slices, dimension per slice, L2 blocks, BiCGStab cap
FIELDS = {20: (391, 8, 64, 128, 7680, 4),
          24: (280, 6, 16, 1024, 33792, 4),
          32: (236, 2, 32, 1024, 67584, 8)}
MODES = ("bicg", "cr32", "cr16")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(ok, where):
    if not ok:
        raise ValueError(where)


def bottom_work(L, w, mode):
    _, _, t, s, blocks, k = FIELDS[L]
    if mode == "bicg":
        return w*((2*k+1)*(2048*blocks+128*t*s)+2*t*s)
    return w*(8*(5*t-6)*s*s+2*(t-2)*s)


def work(L, row):
    """Reconstruct work with the same nominal convention as the previous sweep."""
    _, _, t, s, blocks, k = FIELDS[L]
    w, f, c, schur, outer, count = (int(row[x]) for x in
        ("width", "fine_steps", "coarse_steps", "schur", "outer", "nominal_flops"))
    where = (L, row["call"])
    check([int(row[x]) for x in ("slices", "slice_dofs", "entries", "bottom_blocks",
                                "bottom_limit")] == [t, s, (5*t-6)*s*s, blocks, k], where)
    bottom = c * bottom_work(L, w, row["mode"])
    check(bottom == int(row["bottom_flops"]), (where, "bottom"))
    sites, n1 = L**3 * 128, t*s*16
    n0 = 12 * sites
    blocks1 = (n1//16)*33
    fine = sites*(11808*schur + 11256*2*f + 11760*outer)
    transfer = 128*(n0*f + n1*c)
    # Each L1 step has two smoothing products and a Krylov product.
    base = 1008*sites*f + 2048*(3*blocks1 - (2*n1//16 if L == 20 else 0))*c + 256*n1*c
    local = 2*(n0*(2*outer + (schur-f) + 2*f) + n1*(2 if L == 20 else 4)*c)
    # Each L1 restart adds one full matrix product and residual difference.
    restarts, rem = divmod(count-bottom-w*(fine+transfer+base+local), w*(2048*blocks1+2*n1))
    check(rem == 0 and max(f, ceil(c/8)) <= restarts <= c, (where, "work", restarts, rem))
    seconds = float(row["solve_s"])
    check(0 < seconds < float("inf") and isclose(seconds/w, float(row["seconds_per_rhs"]))
          and isclose(count/seconds/1e9, float(row["gflops"])), (where, "rates"))
    return restarts


def field(out, L):
    mass, batch, _, _, _, _ = FIELDS[L]
    key = f"L{L}"
    calls, solutions, cols, probes, vm = [read(out / f"{key}{suffix}.csv")
        for suffix in ("", ".solutions", ".columns", ".bottom", ".vm")]
    oldmode = "both" if L == 20 else "simple"
    hashes = {(int(r["width"]), int(r["tag"])): r["solution_sha256"]
              for r in read(OLD / f"{key}.solutions.csv")
              if r["mode"] == oldmode and r["gram"] == "0"}
    timeline = {(r["call"], r["event"]): r for r in vm}
    check(len(calls) == 12 and len(probes) == 36 and len(timeline) == 26 and
          len(solutions) == len(cols) == 6*(1+batch), (L, "row counts"))
    results, seen = [], {}
    for w in (1, batch):
        order = MODES if w == 1 else ("cr16", "bicg", "cr32")
        subset = [x for x in calls if int(x["width"]) == w]
        check(tuple(x["mode"] for x in subset) == order+order[::-1], (L, w, "order"))
        for mode in MODES:
            rows = [x for x in subset if x["mode"] == mode]
            where = (L, w, mode)
            parts = [p for p in probes if int(p["width"]) == w and p["mode"] == mode]
            check([int(x["trial"]) for x in parts] == list(range(1,7)), (where, "trials"))
            for p in parts:
                check(int(p["flops"]) == bottom_work(L, w, mode) and
                      0 < float(p["gpu_ms"]) < float("inf") and
                      0 <= float(p["relative"]) < {"bicg": float("inf"), "cr32": 1e-4,
                                                  "cr16": 0.01}[mode], (where, p))
            native, swap, samples = [], 0, []
            for r in rows:
                i = r["call"]
                restarts = work(L, r)
                check(int(r["L"]) == L and 0 <= float(r["max_relative"]) <= 1e-12 and
                      isfinite(float(r["bottom_last_rel"])), (where, i, "residual"))
                files = f"{key}-c{i}.native"
                check("PASS original Chroma" in (out / (files+".log")).read_text(), files)
                data = read(out / (files+".csv"))
                sol = [v for v in solutions if v["call"] == i]
                col = [v for v in cols if v["call"] == i]
                check(len(sol) == len(col) == len(data) == w, (where, "RHS"))
                for j, (v, a, d) in enumerate(zip(sol, col, data)):
                    ident = (w, mode, j)
                    tag = 20261107+j
                    check(int(v["tag"]) == int(a["tag"]) == tag and d["method"] == "metal-mg"
                          and int(v["rhs"]) == int(a["rhs"]) == int(d["rhs"]) == j and
                          v["mode"] == mode and int(v["width"]) == w, (where, i, j))
                    digest = v["solution_sha256"]
                    stamp = (digest, a["krylov"], a["outer"], a["relative"])
                    check(seen.setdefault(ident, stamp) == stamp, (where, "repeat", j))
                    if mode == "bicg":
                        check(digest == hashes[w,tag], (where, "historical control", j))
                    native.append(float(d["full_relative"]))
                    check(0 <= native[-1] <= 1e-12 and 0 <= float(a["relative"]) <= 1e-12, files)
                begin, end = timeline[i,"BEGIN"], timeline[i,"RESULT"]
                swap += (int(end["swapouts"])-int(begin["swapouts"]))*int(begin["page_bytes"])
                samples.append(float(r["seconds_per_rhs"]))
            a,b = rows
            same = ("nominal_flops","fine_steps","coarse_steps","schur","outer","factor_s","pack_s")
            check(all(a[x] == b[x] for x in same), (where, "repeat work"))
            sec = mean(samples)
            rate = sum(int(r["nominal_flops"]) for r in rows)/sum(float(r["solve_s"]) for r in rows)/1e9
            if mode == "bicg":
                ref, pair = sec, samples
            extra = 0 if mode == "bicg" else float(a["factor_s"])
            if mode == "cr16":
                extra += float(a["pack_s"])
            footprint = int(a["entries"])*{"bicg":0, "cr32":8, "cr16":4}[mode]/2**20
            gpu = median(float(p["gpu_ms"]) for p in parts)
            inner = max(float(p["relative"]) for p in parts)
            results.append(dict(L=L, pion_MeV=mass, width=w, mode=mode, seconds_per_rhs=sec,
                gflops=rate, saved_pct=100*(1-sec/ref), s1=samples[0], s2=samples[1],
                saved1_pct=100*(1-samples[0]/pair[0]), saved2_pct=100*(1-samples[1]/pair[1]),
                extra_setup_s=extra, factor_MiB=footprint,
                batches_to_pay_for_factors=ceil(extra/((ref-sec)*w)) if ref>sec else "",
                bottom_gpu_ms_per_tile=gpu, bottom_probe_relative=inner,
                last_bottom_relative=max(float(r["bottom_last_rel"]) for r in rows),
                max_chroma=max(native), columns=len(native), outer=a["outer"], fine=a["fine_steps"],
                level1=a["coarse_steps"], level1_restarts=restarts,
                nominal_TF_per_rhs=int(a["nominal_flops"])/1e12/w,
                bottom_TF_per_rhs=int(a["bottom_flops"])/1e12/w, system_swapout_GiB=swap/2**30))
            print(f"{L} {w} {mode:4} {sec:7.3f}s {rate:6.1f}G {100*(1-sec/ref):+5.1f}% "
                  f"{gpu:.3f}ms r={inner:.3g} steps={a['fine_steps']}/{a['coarse_steps']} "
                  f"native={max(native):.3g} swap={swap/2**30:.3g}GiB")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--fields", type=int, nargs="+", choices=FIELDS, default=list(FIELDS))
    args = parser.parse_args()
    all_rows = [row for L in args.fields for row in field(args.dir, L)]
    if args.fields == list(FIELDS):
        with (args.dir / "comparison.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_rows)
