"""Audit operator counts, QR gaps, half-basis Gram products and Chroma residuals."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from run import HERE, WIDTHS

MASSES = {20: 391, 24: 280, 32: 236}
MODES = ("baseline", "two", "one")


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def for_call(rows, i):
    return [r for r in rows if int(r["call"]) == i]


def historical(L):
    """Original mixed AMG outputs from the two preceding studies."""
    known = {}
    for subdir in ("m5-pro-amg-fast/public", "m5-pro-amg-fast/fixed", "m5-pro-bicg-half/amg"):
        path = HERE.parent / subdir / f"L{L}.solutions.csv"
        if path.exists():
            for r in read(path):
                key = (int(r["width"]), int(r["rhs"]))
                known.setdefault(key, set()).add(r["solution_sha256"])
    return known


def audit(out, L, *, smoother=False, coarse=False):
    """Validate individual solves in either the Arnoldi or the paired smoother sweep."""
    smoother = smoother or coarse
    modes = ("simple", "both") if coarse else ("one", "simple") if smoother else MODES
    control = modes[0]
    base = out / f"L{L}"
    log = base.with_suffix(".log").read_text()
    check("device=Apple M5 Pro" in log and "FAIL " not in log, base)
    calls = read(base.with_suffix(".csv"))
    cols = read(base.with_suffix(".columns.csv"))
    solutions = read(base.with_suffix(".solutions.csv"))
    trace = read(base.with_suffix(".restart.csv"))
    grams = read(base.with_suffix(".gram.csv"))
    vm = read(base.with_suffix(".vm.csv"))
    if smoother:
        previous = HERE.parent / "m5-pro-amg-smoother" if coarse else HERE
        prior = {(int(r["width"]), int(r["rhs"])): {r["solution_sha256"]}
                 for r in read(previous / f"L{L}.solutions.csv")
                 if r["mode"] == control and r["gram"] == "0"}
    else:
        prior = historical(L)
    by_key, hashes, stability = {}, {}, []
    for i, t in enumerate(calls, 1):
        prefix = out / f"L{L}-c{i}"
        w, mode, diagnostic = int(t["width"]), t["mode"], int(t["gram"])
        check(diagnostic in (0, 1), prefix)
        sample = "gram" if diagnostic else "timed"
        if smoother and not diagnostic and (w, mode, sample) in by_key:
            sample = "repeat"
        key = (w, mode, sample)
        check(int(t["call"]) == i and int(t["L"]) == L and key not in by_key, prefix)
        check(f"RESULT call={i} width={w} mode={mode} gram={diagnostic} " in log, prefix)
        restart = int(t["restart"])
        check(restart == ((3 if w == 4 else 8) if L == 32 else 12), prefix)
        solve = float(t["solve_s"])
        check(solve > 0 and abs(float(t["awake_s"]) - solve) <= max(.25, solve*.001), prefix)
        check(math.isclose(float(t["seconds_per_rhs"]), solve/w) and
              math.isclose(float(t["gflops"]), int(t["nominal_flops"])/solve/1e9), prefix)
        snapshots = for_call(vm, i)
        check([v["event"] for v in snapshots] == ["BEGIN", "RESULT"], prefix)
        pages = int(snapshots[1]["swapouts"]) - int(snapshots[0]["swapouts"])
        swap = pages * int(snapshots[0]["page_bytes"]) / 2**30

        native = read(prefix.with_suffix(".native.csv"))
        check("PASS original Chroma" in prefix.with_suffix(".native.log").read_text(), prefix)
        cs, hs = for_call(cols, i), for_call(solutions, i)
        check(len(native) == len(cs) == len(hs) == w, prefix)
        hashes[key] = []
        for r, (v, c, h) in enumerate(zip(native, cs, hs)):
            check(int(v["rhs"]) == int(c["rhs"]) == int(h["rhs"]) == r and
                  int(h["tag"]) == int(c["tag"]) == 20261107 + r and v["method"] == "metal-mg", prefix)
            check(int(h["width"]) == w and h["mode"] == mode and int(h["gram"]) == diagnostic, prefix)
            check(0 <= float(v["full_relative"]) <= 1e-12 and
                  0 <= float(c["relative"]) <= 1e-12 and int(c["krylov"]) <= 20000, prefix)
            check(len(bytes.fromhex(h["solution_sha256"])) == 32, prefix)
            hashes[key].append(h["solution_sha256"])
        check(max(float(c["relative"]) for c in cs) == float(t["max_relative"]), prefix)
        check(max(int(c["outer"]) for c in cs) == int(t["outer"]) <= 16, prefix)
        matches = sum(h in prior.get((w, r), ()) for r, h in enumerate(hashes[key])) if mode == control else ""

        rs = for_call(trace, i)
        steps, cycles = int(t["fine_steps"]), int(t["cycles"])
        check(int(t["schur"]) == (1 if mode in ("simple", "both") else 3)*steps + cycles and cycles > 0, prefix)
        used = {(int(r["cycle"]), int(r["rhs"])): int(r["used"]) for r in rs}
        check(len(used) == len(rs) and all(1 <= j <= cycles and 0 <= r < w and
              1 <= k <= restart for (j, r), k in used.items()), prefix)
        lengths = {j: max(used.get((j, r), 0) for r in range(w)) for j in range(1, cycles+1)}
        check(min(lengths.values()) > 0 and sum(lengths.values()) == steps, prefix)
        for r in range(w):
            check(sum(used.get((j, r), 0) for j in lengths) == int(cs[r]["krylov"]), prefix)
        # Compare residual norms at identical points. The reduced residual
        # refers to the correction, not the full-system acceptance check.
        gaps = []
        for record in rs:
            qr, actual = float(record["qr"]), float(record["refreshed"])
            check(math.isfinite(qr) and math.isfinite(actual) and qr >= 0 and actual > 0, prefix)
            gaps.append(abs(actual-qr)/actual)
        result = dict(L=L, pion_MeV=MASSES[L], width=w, mode=mode,
                      seconds_per_rhs=solve/w, gflops=int(t["nominal_flops"])/solve/1e9,
                      restart=restart, call=i, fine_steps=steps, mean_krylov=mean(int(c["krylov"]) for c in cs),
                      coarse_steps=int(t["coarse_steps"]), schur=int(t["schur"]), cycles=cycles,
                      outer=int(t["outer"]), tf_per_rhs=int(t["nominal_flops"])/w/1e12,
                      residual_s_per_rhs=float(t["residual_s"])/w,
                      max_chroma=max(float(v["full_relative"]) for v in native),
                      max_qr_relative_gap=max(gaps), restart_checks=len(rs),
                      historical_matches=matches, system_swapout_GiB=swap)
        if smoother and sample != "timed":
            check(hashes[key] == hashes[w, mode, "timed"], (prefix, "repeat solution"))
        by_key[key] = result
        gs = for_call(grams, i)
        if not diagnostic:
            check(not gs, prefix)
            continue

        # Every component of each nonzero stored Arnoldi column participates.
        timed = (w, mode, "timed")
        check(len(gs) == len({(v["cycle"], v["rhs"]) for v in gs}) == cycles*w, prefix)
        for v in gs:
            j, r = int(v["cycle"]), int(v["rhs"])
            a = int(v["active"])
            check(0 <= r < w and int(v["k"]) == lengths[j] and a == used.get((j, r), 0), prefix)
            check(int(v["pairs"]) == a*(a-1)//2, prefix)
            check(0 <= float(v["max_offdiag"]) <= 1.000001 and
                  0 <= float(v["max_diag_defect"]) < 1, prefix)
        same = sum(x == y for x, y in zip(hashes[timed], hashes[key]))
        stability.append(dict(L=L, pion_MeV=MASSES[L], width=w, restart=restart, mode=mode,
                              call=i, timed_call=by_key[timed]["call"], same_hashes=same,
                              pairs=sum(int(v["pairs"]) for v in gs),
                              max_offdiag=max(float(v["max_offdiag"]) for v in gs),
                              max_diag_defect=max(float(v["max_diag_defect"]) for v in gs),
                              max_qr_relative_gap=max(gaps), max_chroma=result["max_chroma"]))

    samples = ("timed", "repeat") if smoother else ("timed",)
    expected = {(w, m, sample) for w in WIDTHS[L] for m in modes for sample in samples}
    expected |= {(w, m, "gram") for w in WIDTHS[L] if w == 1 or L == 32 for m in modes if m != "baseline"}
    check(set(by_key) == expected, set(by_key) ^ expected)
    check(len(solutions) == len(cols) == sum(k[0] for k in expected), L)
    print(f"{L}³ {len(solutions)} Chroma checks, worst {max(v['max_chroma'] for v in by_key.values()):.4g}")
    return by_key, sorted(stability, key=lambda v: (v["width"], modes.index(v["mode"])))


def field(out, L):
    by_key, stability = audit(out, L)
    rollup = []
    for w in WIDTHS[L]:
        b, t, a = [by_key[w, mode, "timed"] for mode in MODES]
        for row in (b, t, a):
            s = row["seconds_per_rhs"]
            row["saved_vs_baseline_pct"] = 100*(1-s/b["seconds_per_rhs"])
            row["saved_vs_two_pct"] = 100*(1-s/t["seconds_per_rhs"])
            row["speedup_vs_scalar"] = by_key[1, row["mode"], "timed"]["seconds_per_rhs"]/s
            rollup.append(row)
        print(f"{L:2d} {w:2d}", *(f"{v['seconds_per_rhs']:7.3f}s {v['gflops']:6.1f}G" for v in (b,t,a)),
              f"one vs baseline {a['saved_vs_baseline_pct']:5.1f}%")
    return rollup, stability


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--fields", nargs="+", type=int, choices=MASSES, default=list(MASSES))
    args = parser.parse_args()
    data, stats = [], []
    for L in args.fields:
        table, checks = field(args.dir, L)
        data.extend(table)
        stats.extend(checks)
    if args.fields == list(MASSES):
        write(args.dir / "comparison.csv", data)
        write(args.dir / "stability.csv", stats)
    else:
        for r in stats:
            print(r["L"], r["width"], r["mode"], r["same_hashes"], r["max_offdiag"], r["max_qr_relative_gap"])
