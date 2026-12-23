"""Check timings and report paired fine-grid Schur measurements."""
import csv
import math
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def check(valid, message):
    if not valid:
        raise ValueError(message)


def analyze(L, high):
    with (out / f"L{L}.csv").open() as f:
        data = list(csv.DictReader(f))
    check(len(data) == 4, L)
    for width in (1, high):
        group = {int(c["reals"]): c for c in data if int(c["width"]) == width}
        for size in (18, 12):
            c = group[size]
            check(int(c["link_bytes"]) == L**3 * 256 * 4 * size * 4, "link bytes")
            check(0 <= float(c["max_rhs_relative_l2"]) < 1e-6, "output")
            check(int(c["nominal_flops_per_rhs"]) == L**3*128*11808, "work")
            for tag, field in (("wall", "seconds_per_rhs"), ("gpu", "gpu_seconds_per_rhs")):
                times = [float(c[f"{tag}_s_{i}"]) for i in range(1, 7)]
                check(min(times) > 0 and math.isclose(statistics.median(times) / (4*width),
                                                      float(c[field])), tag)
            check(math.isclose(float(c["operator_gflops"])*1e9*float(c["seconds_per_rhs"]),
                               int(c["nominal_flops_per_rhs"])), "rate")
        def pair(field):
            return (float(group[n][field]) for n in (18, 12))
        a, b = pair("seconds_per_rhs")
        u, v = pair("operator_gflops")
        g, h = pair("gpu_seconds_per_rhs")
        yield dict(L=L, batch_width=width, ms_per_rhs_18=1e3*a, ms_per_rhs_12=1e3*b,
                   time_change_pct=100*(b/a-1), speedup=a/b, gflops_18=u, gflops_12=v,
                   gpu_ms_per_rhs_18=1e3*g, gpu_ms_per_rhs_12=1e3*h,
                   gauge_saved_MiB=L**3*256*96/2**20,
                   max_rhs_relative_l2=group[12]["max_rhs_relative_l2"])


rows = [r for L, high in ((20,16),(24,8),(32,4)) for r in analyze(L, high)]
with (out / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print("{L} w={batch_width}: {ms_per_rhs_18:.3f} -> {ms_per_rhs_12:.3f} ms "
          "({time_change_pct:+.2f}%) {gflops_18:.1f} -> {gflops_12:.1f} GF/s".format(**r))
