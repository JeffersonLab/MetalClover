"""Check native results and aggregate full BiCGStab array calls by actual GPU width."""
import csv
import json
import math
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else here
meta = json.loads((here / "inputs.json").read_text())


def read_csv(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


def require(test, message):
    if not test:
        raise ValueError(message)


def measure(field):
    L = field["shape"][0]
    prefix = f"L{L}"
    count = {20: 16, 24: 8, 32: 4}[L]
    log = (out / f"{prefix}.log").read_text()
    setup = float(re.search(r"READY device=Apple M5 Pro setup_s=(\S+)", log)[1])
    tiles = read_csv(f"{prefix}.tiles.csv")
    columns = read_csv(f"{prefix}.columns.csv")
    require(len(tiles) == 3 and len(columns) == count * 2, prefix)
    reference = {}
    for w in (count // 2, count):
        key = f"{prefix}-w{w}"
        batch = [t for t in tiles if int(t["width"]) == w]
        solutions = [c for c in columns if int(c["width"]) == w]
        native = read_csv(f"{key}.native.csv")
        require("PASS original Chroma" in (out / f"{key}.native.log").read_text(), key)
        require([int(t["offset"]) for t in batch] == list(range(0, count, w)), key)
        require(len(native) == len(solutions) == count, key)
        for i, (c, chk) in enumerate(zip(solutions, native)):
            require(int(c["L"]) == L and int(c["tag"]) == 20261107+i, key)
            require(int(c["rhs"]) == int(chk["rhs"]) == i, key)
            require(chk["method"] == "metal-bicgstab", key)
            for val in (c["relative"], chk["full_relative"]):
                require(0 <= float(val) <= 1e-12, f"{key} RHS {i} residual")
            if w == count // 2:
                reference[i] = int(c["krylov"])
        for t in batch:
            i = int(t["offset"])
            require(int(t["L"]) == L and int(t["tiles"]) == 1 and int(t["resident"]) == w, key)
            require(int(t["coarse_flops"]) == int(t["transfer_flops"]) == 0, key)
            it = [int(c["krylov"]) for c in solutions[i:i+w]]
            dispatch = int(t["fine_schur_dispatches"])
            require(dispatch % 2 == 0 and 2*max(it) <= dispatch <= 2*sum(it), key)
            seconds, flops = float(t["seconds"]), int(t["nominal_flops"])
            require(seconds > 0 and flops > 0, key)
            require(math.isclose(flops / seconds / 1e9, float(t["operator_gflops"])), key)
            require(sum(int(t[k + "_flops"]) for k in ("fine", "coarse", "transfer", "local_vector")) == flops, key)
            outer = max(int(c["outer"]) for c in solutions[i:i+w])
            expected = w * (math.prod(field["shape"]) // 2) * (
                11808 * int(t["fine_schur_dispatches"]) + 11760 * outer)
            require(expected == int(t["fine_flops"]), f"{key} fine FLOPs")
            require(int(t["local_vector_flops"]) == w * (math.prod(field["shape"]) // 2)
                    * 48 * outer, f"{key} reduction and reconstruction")
        elapsed = sum(float(t["seconds"]) for t in batch)
        work = sum(int(t["nominal_flops"]) for t in batch)
        if w == count // 2:
            baseline_s, baseline_work = elapsed, work
        # Same work model with the slots for converged columns removed.
        active_work = (math.prod(field["shape"]) // 2) * 11808 * sum(
            2 * int(c["krylov"]) + int(c["outer"]) for c in solutions)
        require(0 < active_work <= work, key)
        iters = [int(c["krylov"]) for c in solutions]
        slots = sum(w * int(t["fine_schur_dispatches"]) // 2 for t in batch)
        yield dict(
            lattice="x".join(map(str, field["shape"])), pion_MeV=field["pion_MeV"],
            batch_width=w, total_rhs=count, calls=len(batch), solve_s=elapsed,
            seconds_per_rhs=elapsed / count, speedup=baseline_s / elapsed,
            nominal_operator_gflops=work / elapsed / 1e9,
            nominal_tflop_per_rhs=work / count / 1e12, work_ratio=work/baseline_work,
            time_change_pct=100*(elapsed/baseline_s - 1),
            rate_change_pct=100*(work*baseline_s/(baseline_work*elapsed) - 1),
            active_operator_gflops=active_work / elapsed / 1e9,
            workspace_s=sum(float(t["workspace_seconds"]) for t in batch),
            residual_s=sum(float(t["residual_seconds"]) for t in batch),
            context_setup_s=setup, metal_GiB=max(float(t["metal_GiB"]) for t in batch),
            min_iterations=min(iters), max_iterations=max(iters),
            dispatched_iterations=slots, active_iterations=sum(iters),
            inactive_fraction=1-sum(iters)/slots,
            max_iter_change=max(abs(k - reference[i]) for i,k in enumerate(iters)),
            max_native_relative=max(float(c["full_relative"]) for c in native),
        )


if __name__ == "__main__":
    rows = [r for field in meta["fields"] for r in measure(field)]
    require(len(rows) == 6 and sum(r["total_rhs"] for r in rows) == 56, "incomplete sweep")
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print("{lattice} w={batch_width} {seconds_per_rhs:.3f} s/RHS "
              "{speedup:.3f}x {nominal_operator_gflops:.2f} GFLOP/s "
              "work={work_ratio:.3f} native={max_native_relative:.3e}".format(**r))
