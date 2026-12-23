# Doubling the BiCGStab batch on Apple M5 Pro

The wider calls saved **10.8%, 5.2% and 9.7%** of the solve time per right-hand side (RHS). Each larger batch fit in a single Metal tile. The comparison holds the set of sources fixed within each row. It compares two half-width calls to a single full-width call.

| Spatial size × T | mπ (MeV) | Width | s/RHS | Change | Nominal GFLOP/s | Change | Metal GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20³×256 | 391 | 8 → 16 | 60.46 → 53.96 | −10.8% | 724.3 → 835.6 | +15.4% | 9.96 → 18.76 |
| 24³×256 | 280 | 4 → 8 | 307.58 → 291.68 | −5.2% | 676.9 → 730.6 | +7.9% | 9.62 → 17.22 |
| 32³×256 | 236 | 2 → 4 | 1,132.28 → 1,022.64 | −9.7% | 544.6 → 634.7 | +16.5% | 13.79 → 22.79 |

The [earlier BiCGStab and AMG comparison](../m5-pro-bicg-batch/README.md) used half as many sources. Here the original sources form the first half of each expanded set. The smaller width was rerun on the entire expanded set to control for conditioning and variation in the number of Krylov iterations. The pion mass is a proxy for conditioning. It is tied to the volume and configuration in these tests.

## Why GFLOP/s grows faster than physical throughput

The GPU keeps a batch together until the last active column in each correction finishes. At width four on 32³, the solver dispatched 26,200 iteration slots and used 24,040. The same four RHS took 24,892 slots in two width-two calls. The increase in nominal work accounts for the difference between the 16.5% rise in GFLOP/s and the 10.7% rise in solutions per second.

| Lattice | Speedup in RHS/s | Inactive iteration slots | Nominal TFLOP/RHS | GFLOP/s counting only active steps |
|---|---:|---:|---:|---:|
| 20³×256 | 1.120× | 11.3% → 13.9% | 43.80 → 45.09 | 642.4 → 719.8 |
| 24³×256 | 1.054× | 9.0% → 11.1% | 208.19 → 213.10 | 616.1 → 649.7 |
| 32³×256 | 1.107× | 3.4% → 8.2% | 616.65 → 649.04 | 526.0 → 582.4 |

Each M5 block LDL Schur product counts 11,808 FLOPs per odd site per lane. A full reduction and reconstruction together add 11,808 per odd site per correction. The nominal rate counts dispatched slots. The active estimate uses two products per actual Krylov iteration plus the actual corrections, summed by column. Neither rate is based on hardware counters. Both divide by total API solve seconds, including workspace allocation, field copies, Krylov updates and CPU FP64 residuals. Context setup, source generation, explicit file flushing and independent verification are excluded. See [the work model](../../OPERATOR_WORK.md).

## Checks and limits

- One pass per width in increasing order, no estimate of timing variability. Identical unit-norm Z₄ sources with tags starting at 20261107, zero guesses, one context per field, eight workers, block LDL and a 10⁻¹² full-system tolerance. The harness releases scalar-only buffers before batching. The run used the original 18-real GPU links.
- All 56 solves passed native Chroma FP64 checks. The largest relative residual was 2.881 × 10⁻¹⁴ or less. Each of the 28 paired solutions had identical iteration counts and SHA-256 at both widths. Every overlapping scalar solution from the previous sweep also matched exactly.
- Metal allocation excludes host arrays and the operating system. On the 64 GiB machine the 32³ run showed substantial system-wide compression and swapping. Across both widths swap in use rose from roughly 2.0 to 4.9 GiB. Timed CPU residual checks took 8.15 s across the two width-two calls and 50.32 s in the single width-four call. The reported solve times include this cost. See the [system snapshots](L32.vm.txt) and [tile data](L32.tiles.csv).

[Summary CSV](summary.csv) · [Source hashes](inputs.json) · [Harness](sweep.mm) · [Verification and aggregation](summarize.py)

To repeat from metal-bsr-prototype with the prepared Chroma bridges and verifier, choose fresh output paths. Keep gauge compression off to reproduce this sweep.

```bash
d=results/m5-pro-bicg-wide
export OUT=build/repeat-bicg/logs SCRATCH=build/repeat-bicg/fields METALCLOVER_GAUGE12=0
bash "$d/build.sh"
bash "$d/run.sh"
python3 -B "$d/summarize.py" "$OUT"
python3 -B "$d/check_solutions.py" "$SCRATCH" "$OUT"
```
