# BiCGStab and AMG batch scaling on Apple M5 Pro

**AMG solved every matched batch faster.** At the widest tested batch on each lattice, AMG was 4.98× faster on 20³×256, 12.44× on 24³×256 and 10.43× on 32³×256. Including one setup per solver for those batches reduces the advantages to 1.87×, 2.97× and 2.48×, respectively.

BiCGStab achieved a higher nominal operator rate in eight of nine comparisons. Its lower memory use can also matter on this 64 GiB machine. Its disadvantage was the work required to converge. For example, at width four on 24³, BiCGStab dispatched 203.82 TFLOP per RHS and AMG dispatched 13.81. BiCGStab's 19% higher rate was too small to offset the 14.76× difference in work.

![Matched batch scaling on the three anisotropic fields](comparison.png)

## Measured solves

The comparison pairs a new BiCGStab sweep with the [previous AMG sweep](../m5-pro-amg-batch/README.md) on the same 20-core GPU. I checked the gauge export, action XML, source tags, API implementation, shader and verifier hashes or values against those used for AMG. Both solvers used the same full-system array interface. Each time is total solve seconds divided by the number of physical right-hand sides (RHS). AMG speedup divides the BiCGStab time by the AMG time at that width.

| Lattice | mπ (MeV) | Batch | BiCGStab s/RHS | AMG s/RHS | BiCGStab GFLOP/s | AMG GFLOP/s | AMG speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20³×256 | 391 | 1 | 88.47 | 26.03 | 437.6 | 323.8 | 3.40× |
| 20³×256 | 391 | 2 | 75.55 | 16.84 | 540.0 | 509.2 | 4.49× |
| 20³×256 | 391 | 4 | 66.47 | 12.56 | 646.2 | 691.4 | 5.29× |
| 20³×256 | 391 | 8 | 62.53 | 12.55 | 707.2 | 698.4 | 4.98× |
| 24³×256 | 280 | 1 | 440.83 | 39.51 | 422.9 | 338.0 | 11.16× |
| 24³×256 | 280 | 2 | 344.10 | 26.37 | 573.2 | 514.3 | 13.05× |
| 24³×256 | 280 | 4 | 300.89 | 24.18 | 677.4 | 571.2 | 12.44× |
| 32³×256 | 236 | 1 | 1,438.56 | 138.80 | 409.7 | 340.5 | 10.36× |
| 32³×256 | 236 | 2 | 1,108.58 | 106.28 | 548.7 | 450.2 | 10.43× |

Each lattice has a fixed set of unit-norm complex Z₄ sources, with tags starting at 20261107 and zero initial guesses. Both methods solve the same eight, four and two sources on the 20³, 24³ and 32³ spatial lattices, respectively. Width is the observed resident count in each GPU call. Calls have no partial tiles. Each width was measured once over its set of sources in ascending width order. The widest measurement on each lattice is one call, so these timings do not estimate run-to-run variance. The solvers ran separately. The [earlier low-memory scalar driver](../m5-pro-anisotropic/README.md) used a different refinement path and is excluded from these baselines.

## How batching changed throughput

Speedups here compare each solver with its own width-one baseline. Metal allocations are samples after an array call. They exclude other host allocations and do not represent total system memory.

| Lattice | Width | BiCGStab speedup | AMG speedup | BiCGStab inactive slots | BiCGStab Metal GiB | AMG Metal GiB |
|---|---:|---:|---:|---:|---:|---:|
| 20³×256 | 1 | 1.000× | 1.000× | 0.0% | 2.27 | 6.18 |
| 20³×256 | 2 | 1.171× | 1.545× | 5.1% | 3.37 | 9.89 |
| 20³×256 | 4 | 1.331× | 2.072× | 9.9% | 5.57 | 17.30 |
| 20³×256 | 8 | 1.415× | 2.075× | 12.5% | 9.96 | 32.11 |
| 24³×256 | 1 | 1.000× | 1.000× | 0.0% | 3.92 | 10.88 |
| 24³×256 | 2 | 1.281× | 1.498× | 5.5% | 5.82 | 17.31 |
| 24³×256 | 4 | 1.465× | 1.634× | 8.5% | 9.62 | 30.12 |
| 32³×256 | 1 | 1.000× | 1.000× | 0.0% | 9.28 | 22.33 |
| 32³×256 | 2 | 1.298× | 1.306× | 3.1% | 13.79 | 34.51 |

BiCGStab's fastest observed widths were 8, 4 and 2 on the three lattices. The sweep stopped at the widths measured for AMG to keep source sets identical. Wider BiCGStab batches remain untested. On 20³, AMG at width four was within 0.12% of width eight and used 14.81 GiB less Metal memory. The 32³ width-two AMG timing includes the memory pressure observed in the earlier run.

Each RHS has its own Krylov iteration count. Within a given defect correction the GPU keeps dispatching until the last active RHS finishes. A BiCGStab iteration dispatches two Schur products, so the total available iteration slots equal the sum of width times Schur dispatches divided by two. The inactive fraction is one minus the sum of actual per-column iterations divided by those slots. For the 20³ width-eight batch, 12,788 of 14,608 slots were active. This accounts for the gap between the 1.62× increase in nominal GFLOP/s and the 1.415× increase in physical RHS throughput.

## One setup per field

The comparison below charges each solver one measured context creation plus its widest batch. The per-RHS totals divide this sum by the actual number of sources in that batch. Common field staging, source generation and independent verification remain outside these times. The context setup time includes AMG hierarchy construction for AMG.

| Lattice | RHS | BiCGStab setup s | AMG setup s | BiCGStab s/RHS with setup | AMG s/RHS with setup | AMG speedup |
|---|---:|---:|---:|---:|---:|---:|
| 20³×256 | 8 | 5.71 | 170.49 | 63.24 | 33.86 | 1.87× |
| 24³×256 | 4 | 6.06 | 310.11 | 302.41 | 101.71 | 2.97× |
| 32³×256 | 2 | 13.29 | 688.22 | 1,115.23 | 450.39 | 2.48× |

## Accounting and validation

- Both methods ran with M5 block LDL kernels and cached CPU FP64 clover coefficients, eight solver workers and one hierarchy or operator context per field. Both benchmark drivers retire scalar-only storage before moving to exact-width batches, preserving the operator data. The library source was unchanged. The stock library may retain additional scalar storage.
- Rates equal total **nominal dispatched operator FLOPs** divided by total measured API seconds and 10⁹. Counts include work on masked lanes and padded coarse iterations. The timers include copies, workspace allocation, reduction, reconstruction, solver steps, updates and CPU FP64 residuals. Explicit file flushes and native Chroma verification are outside the timer. The numerator excludes Krylov-vector and CPU FP64 work. These are modeled rates, distinct from device-counter or peak hardware throughput.
- The M5 block kernels count 11,808 nominal FLOPs per odd site per Schur operation. Each outer reduction and reconstruction adds 11,760 fine and 48 adjacent vector FLOPs per odd site. The analysis checks component totals and nominal rates against each GPU call. See the [operator accounting conventions](../../OPERATOR_WORK.md).
- The 48 new BiCGStab solves passed independent native Chroma full-system checks at 10⁻¹². The largest relative residual was 2.6664 × 10⁻¹⁴. All 48 previous AMG checks also passed. Within each method, every batched field had the same iteration count and SHA-256 as its scalar solution. Hashes compare widths within the same solver. The two algorithms may give different final bits. Temporary BiCGStab spinors were removed after verification.

## Data and reproduction

[Direct comparison](comparison.csv) · [BiCGStab summary](summary.csv) · [AMG summary](../m5-pro-amg-batch/summary.csv) · [Input and build hashes](inputs.json)

Each lattice has per-call timings in `L*.tiles.csv`, per-RHS convergence in `L*.columns.csv`, independent native checks in `L*-w*.native.csv` and solution hashes in `L*.solutions.csv`. The corresponding logs contain setup and device details.

Run from `metal-bsr-prototype` on a Metal-capable Mac with the recorded M5 working tree, aligned Chroma bridges, action XML and double-precision verifier described in the [field preparation notes](../m5-pro-anisotropic/README.md). Use a new output directory and reserve 25.32 GiB for spinors plus temporary inputs.

```sh
d=results/m5-pro-bicg-batch
out=build/bicg-repeat/logs
bash "$d/build.sh"
SCRATCH=build/bicg-repeat OUT="$out" bash "$d/run.sh"
python3 -B "$d/summarize.py" "$out"
python3 -B "$d/comparison.py" "$out" results/m5-pro-amg-batch
xcrun swift "$d/plot.swift" "$out"
```
