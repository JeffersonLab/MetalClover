"""Check paired timings, work counts, hashes, QR records, Gram products and Chroma residuals."""
import argparse
from pathlib import Path
from statistics import mean

from sweep import HERE, WIDTHS
from analyze import MASSES, audit, check, read, write

MODES = ("one", "simple")


def work_check(out, L):
    calls = read(out / f"L{L}.csv")
    work = read(out / f"L{L}.work.csv")
    check(len(work) == len(calls), L)
    sites = L**3 * 256 // 2
    n0 = sites * 12
    for t, counts in zip(calls, work):
        k = {name: int(v) for name, v in counts.items()}
        w, f, c, cycles, outer = (int(t[name]) for name in
                                  ("width", "fine_steps", "coarse_steps", "cycles", "outer"))
        simple = t["mode"] in ("simple", "both")
        both = t["mode"] == "both"
        where = (L, w, t["mode"], k["call"])
        check(k["call"] == int(t["call"]) and k["schur"] == int(t["schur"]), where)
        check(k["two_hop"] == (2*f if simple else 0), where)
        # Full Schur applications, standalone K products and reduction/reconstruction.
        check(k["fine"] == sites*w*(11808*k["schur"] + 11256*k["two_hop"] + 11760*outer), where)
        n1, n2 = k["n1"], k["n2"]
        refresh = k["level1_products"] - 3*c
        check(refresh > 0 and k["transfer"] == 128*w*(n0*f+n1*c), where)
        if "off_diagonal" in k:
            skipped = k["off_diagonal"]
            check(skipped == (2*c if both else 0), where)
            # Each retained 16 x 16 complex block has 2048 nominal FLOPs.
            # Count both odd LDL solves and all padded bottom BiCGStab slots.
            blocks = k["blocks1"] * k["level1_products"] - (n1//16)*skipped
            bottom = (2*k["bottom_limit"]+1)*c*(2048*k["blocks2"] + 128*n2)
            expected = w*(1008*sites*f + 2048*blocks + 256*n1*c + bottom)
            check(k["coarse"] == expected, (where, "coarse", k["coarse"], expected))
        # Complex adds/differences at the fine, intermediate and bottom levels.
        expected = 2*w*(n0*(2*outer + cycles + (2 if simple else 4)*f)
                        + n1*((2 if both else 4)*c + refresh) + n2*c)
        check(k["local"] == expected, (where, "local", k["local"], expected))
        check(sum(k[x] for x in ("fine", "coarse", "transfer", "local")) == int(t["nominal_flops"]), where)
    return calls


def field(out, L, *, coarse=False):
    modes = ("simple", "both") if coarse else MODES
    samples, stability = audit(out, L, smoother=True, coarse=coarse)
    calls = work_check(out, L)
    rows = []
    for index, w in enumerate(WIDTHS[L]):
        order = modes[::-1] if index % 2 else modes
        timed = [t for t in calls if int(t["width"]) == w and t["gram"] == "0"]
        check(tuple(t["mode"] for t in timed) == order + order[::-1], (L, w, "pair order"))
        pair = {}
        for mode in modes:
            a, b = [samples[w, mode, s] for s in ("timed", "repeat")]
            keys = ("restart", "fine_steps", "coarse_steps", "schur", "cycles", "outer",
                    "mean_krylov", "tf_per_rhs", "restart_checks", "historical_matches")
            check(all(a[k] == b[k] for k in keys), (L, w, mode, "repeat work"))
            ta, tb = a["seconds_per_rhs"], b["seconds_per_rhs"]
            seconds = mean([ta, tb])
            raw = [t for t in timed if t["mode"] == mode]
            rate = sum(int(t["nominal_flops"]) for t in raw) / sum(float(t["solve_s"]) for t in raw) / 1e9
            pair[mode] = dict(L=L, pion_MeV=MASSES[L], width=w, mode=mode,
                              seconds_per_rhs=seconds, gflops=rate,
                              first_s_per_rhs=ta, second_s_per_rhs=tb,
                              first_call=a["call"], second_call=b["call"],
                              **{k: a[k] for k in keys},
                              max_chroma=max(a["max_chroma"], b["max_chroma"]),
                              max_qr_relative_gap=max(a["max_qr_relative_gap"], b["max_qr_relative_gap"]),
                              residual_s_per_rhs=mean(v["residual_s_per_rhs"] for v in (a,b)),
                              system_swapout_GiB=sum(v["system_swapout_GiB"] for v in (a,b)))
        control, variant = pair.values()
        for mode, row in pair.items():
            if w == 1:
                row["speedup_vs_scalar"] = 1.
            else:
                scalar = next(v for v in rows if v["mode"] == mode and v["width"] == 1)
                row["speedup_vs_scalar"] = scalar["seconds_per_rhs"] / row["seconds_per_rhs"]
            for col, label in [("seconds_per_rhs", "saved_pct"), ("first_s_per_rhs", "first_saved_pct"),
                               ("second_s_per_rhs", "second_saved_pct"), ("tf_per_rhs", "work_saved_pct")]:
                row[label] = 100*(1-row[col]/control[col])
            rows.append(row)
        print(f"{L:2d} {w:2d}", *(f"{v['seconds_per_rhs']:7.3f}s {v['gflops']:6.1f}G" for v in pair.values()),
              f"saved {variant['saved_pct']:5.1f}% ({variant['first_saved_pct']:.1f}, {variant['second_saved_pct']:.1f})",
              f"steps {control['fine_steps']}/{variant['fine_steps']}")
    return rows, stability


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
