"""Check public API timings, deterministic repeats and independent residuals."""
import argparse
import math
from pathlib import Path

from analyze import check, digest, here, load, save


def verify(csv_path, scratch, screen):
    out = csv_path.parent
    calls = load(csv_path)
    lattice = int(calls[0]["L"])
    check(csv_path.stem == f"L{lattice}", csv_path)
    log = csv_path.with_suffix(".log").read_text()
    reference = {}
    for p in screen.glob(f"L{lattice}-w*.solutions.csv"):
        for r in load(p):
            if r["mode"] == "mixed":
                reference[int(r["width"]), int(r["rhs"])] = r["solution_sha256"]
    seen = {}
    solutions = []
    for call, row in enumerate(calls, 1):
        key = f"L{lattice}-c{call}"
        w = int(row["width"])
        check(int(row["L"]) == lattice and int(row["call"]) == call, key)
        check(f"PUBLIC result call={call} width={w} " in log, key)
        check("PASS original Chroma" in (out / f"{key}.native.log").read_text(), key)
        vs = load(out / f"{key}.native.csv")
        check(len(vs) == w and 0 <= float(row["max_relative"]) <= 1e-12, key)
        secs, flop = float(row["solve_s"]), int(row["nominal_flops"])
        check(0 <= float(row["workspace_s"]) < secs and flop > 0, key)
        check(math.isclose(flop / secs / 1e9, float(row["gflops"])), key)
        check(math.isclose(secs / w, float(row["seconds_per_rhs"])), key)
        for i, v in enumerate(vs):
            check(int(v["rhs"]) == i and v["method"] == "metal-mg", key)
            check(0 <= float(v["full_relative"]) <= 1e-12, key)
            if scratch:
                f = scratch / f"{key}.metal-mg.rhs{i}.bin"
                check(not f.is_symlink() and f.stat().st_size == lattice**3*256*192, f)
                h = digest(f)
                check(h == seen.setdefault((w, i), h), f"{key} repeat changed at {i}")
                default_restart = 8 if lattice == 32 else 12
                same = (int(reference[w, i] == h) if (w, i) in reference
                        and int(row["restart"]) == default_restart else "")
                solutions.append(dict(L=lattice, call=call, width=w, rhs=i,
                                      solution_sha256=h, matches_screen=same))
        yield dict(**row, max_native_relative=max(float(v["full_relative"]) for v in vs))
    if solutions:
        save(csv_path.with_suffix(".solutions.csv"), solutions)
        matches = [r["matches_screen"] for r in solutions if r["matches_screen"] != ""]
        print(f"L{lattice} equal to screened mixed solutions: {sum(matches)}/{len(matches)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--dir", type=Path, default=here / "public")
    cli.add_argument("--screen", type=Path, default=here)
    cli.add_argument("--hash", type=Path)
    args = cli.parse_args()
    rows = [r for p in sorted(args.dir.glob("L[0-9][0-9].csv"))
            for r in verify(p, args.hash, args.screen)]
    check(rows, "no public measurements")
    save(args.dir / "summary.csv", rows)
    for r in rows:
        print(f'L{r["L"]} call {r["call"]} width {r["width"]} '
              f'{float(r["seconds_per_rhs"]):.4f} s/RHS '
              f'{float(r["gflops"]):.2f} GF/s {r["max_native_relative"]:.3e}')
