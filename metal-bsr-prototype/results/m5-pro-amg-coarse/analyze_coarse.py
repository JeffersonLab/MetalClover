"""Audit complete AMG solves, level-1 diagnostics and separate GPU measurements."""
import argparse
from pathlib import Path
import math
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m5-pro-amg-smoother"))
from compare import MASSES, WIDTHS, check, field, read, write

MODES = ("simple", "both")


def level1(out, L):
    """Match each coarse Gram matrix to its QR records and active batch length."""
    base = out / f"L{L}"
    calls = read(base.with_suffix(".csv"))
    counts = read(base.with_suffix(".work.csv"))
    grams = read(base.with_suffix(".level1.gram.csv"))
    trace = read(base.with_suffix(".level1.restart.csv"))
    diag = {v["call"] for v in calls if v["gram"] == "1"}
    check({v["call"] for v in grams} == {v["call"] for v in trace} == diag, L)
    rows = []
    for t, work in zip(calls, counts):
        i, w = t["call"], int(t["width"])
        if i not in diag:
            continue
        steps = int(t["coarse_steps"])
        cycles = int(work["level1_products"]) - 3*steps
        gs = [g for g in grams if g["call"] == i]
        rs = [v for v in trace if v["call"] == i]
        where = (L, i, w)
        used, gaps, lengths = {}, [], {}
        for v in rs:
            j, r, a = (int(v[k]) for k in ("cycle", "rhs", "used"))
            check(1 <= j <= cycles and 0 <= r < w and 1 <= a <= 8 and (j,r) not in used, where)
            used[j,r] = a
            lengths[j] = max(lengths.get(j,0), a)
            qr, actual = float(v["qr"]), float(v["refreshed"])
            check(math.isfinite(qr) and math.isfinite(actual) and qr >= 0 and actual > 0, where)
            gaps.append(abs(qr-actual)/actual)
        check(len(lengths) == cycles and sum(lengths.values()) == steps, where)
        seen = set()
        for v in gs:
            j, r, a = (int(v[k]) for k in ("cycle", "rhs", "active"))
            check(0 <= r < w and int(v["k"]) == lengths[j] and a == used.get((j,r),0), where)
            check(int(v["pairs"]) == a*(a-1)//2 and
                  0 <= float(v["max_offdiag"]) <= 1.000001 and
                  0 <= float(v["max_diag_defect"]) < 1, where)
            seen.add((j,r))
        check(len(gs) == len(seen) == cycles*w, where)
        rows.append(dict(L=L, pion_MeV=MASSES[L], width=w, mode=t["mode"], call=i,
                         steps=steps, cycles=cycles, active_checks=len(rs),
                         pairs=sum(int(v["pairs"]) for v in gs),
                         max_offdiag=max(float(v["max_offdiag"]) for v in gs),
                         max_diag_defect=max(float(v["max_diag_defect"]) for v in gs),
                         max_qr_relative_gap=max(gaps)))
    return rows


def isolated(out, L):
    """Aggregate eight order-balanced pairs, each with four repetitions."""
    raw = read(out / f"L{L}.level1.gpu.csv")
    counts = read(out / f"L{L}.work.csv")
    blocks, n1 = int(counts[0]["blocks1"]), int(counts[0]["n1"])
    seen, rows = {}, []
    for t in raw:
        w, p, order, count = (int(t[k]) for k in ("width", "pair", "order", "repeats"))
        mode = t["mode"]
        k = (w, p, mode)
        check(w in WIDTHS[L] and 1 <= p <= 8 and order in (0,1) and count == 4 and
              mode == MODES[(p+order)%2] and k not in seen, k)
        expected = w * (4096*blocks + (392 if mode == "simple" else 132)*n1)
        check(int(t["nominal_flops"]) == count*expected, k)
        seconds = float(t["gpu_s"]) / count
        check(math.isfinite(seconds) and seconds > 0, k)
        seen[k] = seconds
    for w in WIDTHS[L]:
        times = [[seen[w,p,m] for p in range(1,9)] for m in MODES]
        a,b = times
        saved = [100*(1-y/x) for x,y in zip(a,b)]
        rows.append(dict(L=L, pion_MeV=MASSES[L], width=w,
                         simple_median_ms=1000*median(a), both_median_ms=1000*median(b),
                         paired_median_saved_pct=median(saved), pairs_faster=sum(x>0 for x in saved),
                         simple_gflops=w*(4096*blocks+392*n1)/median(a)/1e9,
                         both_gflops=w*(4096*blocks+132*n1)/median(b)/1e9))
        print(f"  L1 width {w}: {1000*median(a):.3f} -> {1000*median(b):.3f} ms, "
              f"paired median {median(saved):+.2f}% saved, {rows[-1]['pairs_faster']}/8 faster")
    return rows


def summarize(folder, fields, save):
    data, fine, coarse, gpu = [], [], [], []
    for L in fields:
        table, stability = field(folder, L, coarse=True)
        data.extend(table)
        fine.extend(stability)
        coarse.extend(level1(folder, L))
        gpu.extend(isolated(folder, L))
    if save:
        for name, result in [("comparison", data), ("stability", fine),
                             ("level1_stability", coarse), ("level1_gpu", gpu)]:
            write(folder / f"{name}.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--fields", nargs="+", type=int, choices=MASSES, default=list(MASSES))
    args = parser.parse_args()
    complete = args.fields == list(MASSES)
    summarize(args.dir, args.fields, complete)
    # The first two fields were repeated after other system load subsided.
    # Keep both sets and check that only timings and system counters changed.
    busy = args.dir / "busy"
    if complete and busy.is_dir():
        print("Earlier busy-machine measurements")
        summarize(busy, [20, 24], True)
        for L in (20, 24):
            for suffix in ("solutions", "work", "columns", "restart", "level1.restart"):
                name = f"L{L}.{suffix}.csv"
                check(read(args.dir / name) == read(busy / name), (name, "repeat mismatch"))
