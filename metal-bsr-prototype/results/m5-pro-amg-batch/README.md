# AMG batch scaling on Apple M5 Pro

**Four resident RHS are a good starting point for 20³×256 and 24³×256.** The largest measured improvement was 2.07× on 20³. Width eight saved just 0.11% more time there while raising Metal allocations from 17.30 to 32.11 GiB. On 24³, width four reduced time per RHS by 8.3% compared with width two. For 32³×256, width two improved throughput by 31% over scalar execution, with substantial unified-memory pressure.

![Seconds per physical RHS and nominal operator GFLOP/s by resident width](scaling.png)

## Matched-source timings

Each row measures all the sources for that lattice. The width is the actual number of RHS resident together on the GPU. The scalar baseline uses the same array solver as the wider calls. The speedup compares seconds per RHS to width one on the same field.

| Lattice | mπ (MeV) | Width | GPU calls | s/RHS | Speedup | Nominal GFLOP/s | TFLOP/RHS | Metal GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³×256 | 391 | 1 | 8 | 26.033 | 1.00× | 323.8 | 8.430 | 6.18 |
| 20³×256 | 391 | 2 | 4 | 16.845 | 1.55× | 509.2 | 8.577 | 9.89 |
| 20³×256 | 391 | 4 | 2 | 12.562 | 2.07× | 691.4 | 8.685 | 17.30 |
| 20³×256 | 391 | 8 | 1 | 12.548 | 2.07× | 698.4 | 8.764 | 32.11 |
| 24³×256 | 280 | 1 | 4 | 39.510 | 1.00× | 338.0 | 13.354 | 10.88 |
| 24³×256 | 280 | 2 | 2 | 26.370 | 1.50× | 514.3 | 13.562 | 17.31 |
| 24³×256 | 280 | 4 | 1 | 24.180 | 1.63× | 571.2 | 13.811 | 30.12 |
| 32³×256 | 236 | 1 | 2 | 138.799 | 1.00× | 340.5 | 47.260 | 22.33 |
| 32³×256 | 236 | 2 | 1 | 106.277 | 1.31× | 450.2 | 47.842 | 34.51 |

The sweep used one context and one three-level near-null/SVD AMG hierarchy per field on the 20-core M5 Pro with 64 GiB unified memory. The [anisotropic inputs and aggregation settings](../m5-pro-anisotropic/README.md) match the earlier single-source study. The earlier driver streamed its refinement work differently. All speedups here use new measurements from the full-system array API.

| Lattice | Distinct RHS at each width | Context setup (s) | Fine FGMRES iterations per RHS | Worst native relative residual |
|---|---:|---:|---:|---:|
| 20³×256 | 8 | 170.49 | 142–144 | 2.020 × 10⁻¹⁴ |
| 24³×256 | 4 | 310.11 | 134–136 | 1.636 × 10⁻¹⁴ |
| 32³×256 | 2 | 688.22 | 205–206 | 2.185 × 10⁻¹⁴ |

Each source was a unit-norm dense complex Z₄ spinor with tag 20261107 plus the zero-based source index and a zero initial guess. Each width processed the identical source list in ascending order. We measured one pass per width with no partial tiles. The largest width on each field therefore has a single timed call. Small differences, especially the 20³ width-four versus width-eight gap, may reflect run-to-run variation.

## Timing and FLOP counts

- **Seconds per RHS** divide the sum of API solve times by the number of physical sources. This includes width-specific workspace creation on first use, input and output copies, reduction and reconstruction, GPU solves, updates and CPU FP64 residuals. Context construction, external source generation, explicit file flushes and independent Chroma verification are outside the timer.
- **Nominal operator GFLOP/s** divide total dispatched operator FLOPs by total solve seconds and 10⁹. This weighted rate includes the fine Schur operator, smoothers, transfers, sparse coarse products and adjacent vector work. Padded coarse iterations and inactive lanes count. CPU checks and Krylov vector operations contribute time only. These modeled rates differ from hardware-counter throughput. The measured nominal work per source rose by up to 4.0% with batching, so time per source is the best comparison.
- The [driver](sweep.mm) checks fine FLOPs against 11,808 per odd site per Schur dispatch and 11,760 for reduction and reconstruction per outer correction, multiplied by width. It also checks the sum of fine, coarse, transfer and local vector counts against the aggregate API value. The M5 block LDL kernels count a six-component triangular operation once per block. See the [operator accounting conventions](../../OPERATOR_WORK.md).

## Memory and verification

The benchmark compiles the existing solver directly, retains the hierarchy and releases idle scalar-only vectors after finishing width one. It uses file-backed source and solution mappings and verifies every call ran as one tile at the requested width. This benchmark-specific memory management leaves the library source unchanged. Stock contexts retain scalar workspaces, so their footprints may be larger. Metal GiB is the largest sampled Metal allocation after a call at that width. It excludes other host allocations.

The 32³ two-RHS call used 34.51 GiB of Metal allocations. System-wide macOS swap and compression activity increased during that run. Its CPU residual work took 13.21 s across both RHS versus 5.35 s in the two scalar calls. The timing includes this cost. Available unified memory limited the widths tested on the larger fields. The sweep does not establish the fastest possible width beyond those tested.

All 48 solves passed the independent Chroma full FP64 residual check at 10⁻¹². For each of the 14 field/source pairs, all widths gave the same fine iteration count and identical SHA-256 hashes of the full solution. The temporary spinor files were discarded after verification. The solution hashes are retained for [20³](L20.solutions.csv), [24³](L24.solutions.csv) and [32³](L32.solutions.csv).

## Evidence and reproduction

[Summary CSV](summary.csv) · [Inputs and source hashes](inputs.json) · [20³ calls](L20.tiles.csv) · [24³ calls](L24.tiles.csv) · [32³ calls](L32.tiles.csv)

The matching `L*.columns.csv` files record per-source convergence. Each `L*-w*.native.csv` and corresponding log contain independent Chroma checks. The build uses the working tree's existing M5 changes, eight CPU workers for MetalClover and 12 OpenMP threads for verification.

Run from `metal-bsr-prototype` with the aligned Chroma bridges, action XML and FP64 verifier used in the [prior study](../m5-pro-anisotropic/README.md). Use new scratch and log directories. Allow roughly 26 GiB for output spinors in addition to transient source, gauge and system memory needs.

```sh
d=results/m5-pro-amg-batch
bash "$d/build.sh"
SCRATCH=build/amg-repeat OUT=build/amg-repeat/logs bash "$d/run.sh"
python3 "$d/summarize.py" build/amg-repeat/logs
```
