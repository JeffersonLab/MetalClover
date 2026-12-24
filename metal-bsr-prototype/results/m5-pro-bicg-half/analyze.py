"""Check every RHS, recover dispatch and active rates and join matching widths."""
import argparse
import csv
import hashlib
import math
import re
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
prior = here.parent / "m5-pro-amg-fast"
masses = {20: 391, 24: 280, 32: 236}
widths = {20: (1, 2, 4, 8, 16), 24: (1, 2, 4, 6, 8), 32: (1, 2, 4)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def measure(out, scratch):
    measurements, solutions = [], []
    hashes = {}
    for path in sorted(out.glob("L*.tile.csv")):
        key = path.name.split(".")[0]
        t, = read(path)
        L, w, mode = int(t["L"]), int(t["width"]), t["mode"]
        check(key == f"L{L}-{mode}-w{w}" and w in widths[L], key)
        log = (out / f"{key}.log").read_text()
        vm = (out / f"{key}.vm.txt").read_text()
        swap = [int(x) for x in re.findall(r"Swapouts:\s+(\d+)", vm)]
        pagesize = int(re.search(r"page size of (\d+)", vm)[1])
        check(len(swap) == 2 and swap[1] >= swap[0], key)
        check("device=Apple M5 Pro" in log and f"RESULT L={L} mode={mode} width={w} " in log, key)
        check("PASS original Chroma" in (out / f"{key}.native.log").read_text(), key)
        cols, native = read(out / f"{key}.columns.csv"), read(out / f"{key}.native.csv")
        check(len(cols) == len(native) == w, key)
        for i, (c, v) in enumerate(zip(cols, native)):
            check((c["mode"], int(c["L"]), int(c["width"])) == (mode, L, w), key)
            check(int(c["rhs"]) == int(v["rhs"]) == i and int(c["tag"]) == 20261107+i, key)
            check(v["method"] == "metal-bicgstab", key)
            check(0 <= float(v["full_relative"]) <= 1e-12 and 0 <= float(c["relative"]) <= 1e-12, key)
            if scratch:
                file = scratch / f"{key}.metal-bicgstab.rhs{i}.bin"
                check(not file.is_symlink() and file.stat().st_size == L**3*256*192, file)
                sha = digest(file)
                same = hashes.setdefault((L, mode, i), sha) == sha
                solutions.append(dict(L=L, mode=mode, width=w, rhs=i, tag=c["tag"],
                                      solution_sha256=sha, matches_first_width=int(same)))
        its = [int(c["krylov"]) for c in cols]
        outer = [int(c["outer"]) for c in cols]
        n = L**3 * 128 * 11808
        s, dispatch = float(t["solve_s"]), int(t["schur"])
        check(s > 0 and abs(s-float(t["awake_s"])) < max(.25, .001*s), f"{key} check sleep")
        check(0 <= float(t["workspace_s"]) < s and 0 <= float(t["residual_s"]) < s, key)
        check(int(t["outer"]) == max(outer) and 0 < min(outer) <= max(outer) <= 16, key)
        check(dispatch % 2 == 0 and 0 < max(its) <= dispatch//2 <= sum(its), key)
        work, active = n*w*(dispatch+max(outer)), n*(2*sum(its)+sum(outer))
        check(0 < active <= work == int(t["nominal_flops"]) and active == int(t["active_flops"]), key)
        check(math.isclose(work/s/1e9, float(t["operator_gflops"])), key)
        measurements.append(dict(L=L, mode=mode, width=w, seconds_per_rhs=s/w,
                                 gflops=work/s/1e9, active_gflops=active/s/1e9,
                                 tflop_per_rhs=work/w/1e12, active_iterations=sum(its),
                                 mean_iterations=sum(its)/w, min_outer=min(outer), max_outer=max(outer),
                                 inactive_fraction=1-sum(its)/(dispatch*w/2),
                                 setup_s=t["setup_s"], workspace_s=t["workspace_s"],
                                 residual_s=t["residual_s"], metal_GiB=t["metal_GiB"],
                                 system_swapout_GiB=(swap[1]-swap[0])*pagesize/2**30,
                                 max_native_relative=max(float(v["full_relative"]) for v in native)))
    measurements.sort(key=lambda r: (r["L"], r["width"], r["mode"]))
    check(measurements, "no complete measurements")
    write(out / "summary.csv", measurements)
    if solutions:
        write(out / "solutions.csv", solutions)
    return {(r["L"], r["width"], r["mode"]): r for r in measurements}


def amg_data(out):
    calls = {}
    for folder in (prior / "public", prior / "fixed", out / "amg"):
        for t in read(folder / "summary.csv"):
            L, w, call = int(t["L"]), int(t["width"]), int(t["call"])
            path = folder / f"L{L}-c{call}.native.csv"
            native = read(path)
            check(len(native) == w and "PASS original Chroma" in path.with_suffix(".log").read_text(), path)
            check(all(v["method"] == "metal-mg" and int(v["rhs"]) == r and
                      0 <= float(v["full_relative"]) <= 1e-12 for r, v in enumerate(native)), path)
            check(math.isclose(float(t["gflops"]), int(t["nominal_flops"])/float(t["solve_s"])/1e9), path)
            calls.setdefault((L, w), []).append(t)
    return calls


def fp32_reference(L, w):
    # Pick only the first call, which uses exactly the same source tags.
    for study in ("m5-pro-bicg-batch", "m5-pro-bicg-wide"):
        base = here.parent / study
        for t in read(base / f"L{L}.tiles.csv"):
            if int(t["width"]) == w and int(t["offset"]) == 0:
                check(int(t["resident"]) == w and int(t["tiles"]) == 1, t)
                check("PASS original Chroma" in (base / f"L{L}-w{w}.native.log").read_text(), t)
                return float(t["seconds"])/w, float(t["operator_gflops"])
    return "", ""


def compare(out, bi, mode, repeats):
    calls, rows, failures = amg_data(out), [], []
    for L in widths:
        for w in widths[L]:
            if (L, w, mode) not in bi:
                key = f"L{L}-{mode}-w{w}"
                log = (out / f"{key}.log").read_text()
                check("FAIL GPU BiCGStab scalar breakdown" in log, key)
                cols = re.findall(r"INCOMPLETE rhs=(\d+) outer=(\d+) iters=(\d+) rel=(\S+)", log)
                check(len(cols) == w and not (out / f"{key}.native.csv").exists(), key)
                for i, outer, iters, rel in cols:
                    failures.append(dict(L=L, width=w, mode=mode, rhs=i, last_completed_outer=outer,
                                         previous_iterations=iters, previous_relative=rel,
                                         batch_status="GPU BiCGStab scalar breakdown"))
                print(f"{key}: breakdown, excluded from rates")
                continue
            b = bi[L, w, mode]
            samples = [b]
            for run in repeats:
                if (L, w, mode) not in run:
                    continue
                samples.append(run[L, w, mode])
                for name in ("tflop_per_rhs", "active_iterations", "min_outer", "max_outer"):
                    check(samples[-1][name] == b[name], f"repeat work changed at {L} w{w}")
            ts = calls[L, w]
            elapsed = sum(float(t["solve_s"]) for t in ts)
            work = sum(int(t["nominal_flops"]) for t in ts)
            a_s = elapsed/(w*len(ts))
            times = [s["seconds_per_rhs"] for s in samples]
            b_s = median(times)
            b_g = b["tflop_per_rhs"]*1000/b_s
            useful = b["active_gflops"]*b["seconds_per_rhs"]/b_s
            fp_s, fp_g = fp32_reference(L, w)
            if w == 1:
                a_base, b_base = a_s, b_s
            rows.append(dict(lattice=f"{L}x{L}x{L}x256", pion_MeV=masses[L], batch_width=w, mode=mode,
                             bicg_s_per_rhs=b_s, bicg_gflops=b_g, bicg_active_gflops=useful, bicg_calls=len(samples),
                             bicg_min_s_per_rhs=min(times), bicg_max_s_per_rhs=max(times),
                             bicg_inactive_fraction=b["inactive_fraction"], bicg_mean_iterations=b["mean_iterations"],
                             bicg_speedup_vs_width1=b_base/b_s, bicg_tflop_per_rhs=b["tflop_per_rhs"],
                             amg_s_per_rhs=a_s, amg_gflops=work/elapsed/1e9, amg_speedup_vs_width1=a_base/a_s,
                             amg_tflop_per_rhs=work/(w*len(ts))/1e12, amg_solve_speedup=b_s/a_s,
                             amg_restart=ts[0]["restart"], amg_calls=len(ts),
                             stock_bicg_s_per_rhs=fp_s, stock_bicg_gflops=fp_g,
                             bicg_time_saved_pct=100*(1-b_s/fp_s) if fp_s else ""))
    write(out / ("comparison.csv" if mode == "store12" else f"{mode}.comparison.csv"), rows)
    if failures:
        write(out / f"{mode}.failures.csv", failures)
    for r in rows:
        print("{pion_MeV} {batch_width:2} BiCG {bicg_s_per_rhs:8.3f} {bicg_gflops:7.1f}  "
              "AMG {amg_s_per_rhs:7.3f} {amg_gflops:7.1f} {amg_solve_speedup:5.2f}x".format(**r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=here)
    ap.add_argument("--hash", type=Path)
    ap.add_argument("--mode", default="store12")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    data = measure(args.dir, args.hash)
    repeats = []
    for name in ("repeat", "recheck"):
        if not (args.dir / name).exists():
            continue
        repeats.append(measure(args.dir / name, args.hash / name if args.hash else None))
        if args.hash:
            hashes = {(r["L"], r["mode"], r["width"], r["rhs"]): r["solution_sha256"]
                      for r in read(args.dir / "solutions.csv")}
            for r in read(args.dir / name / "solutions.csv"):
                key = r["L"], r["mode"], r["width"], r["rhs"]
                check(hashes[key] == r["solution_sha256"], f"different repeat {key}")
    if not args.partial:
        compare(args.dir, data, args.mode, repeats)
