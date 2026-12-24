# BiCGStab and AMG on Apple M5 Pro

**Use FP16 coefficient storage, reconstruct the third gauge row and keep BiCGStab products in FP32.** This combination (`store12`) converged at all 13 batch sizes tested across the three fields. It exceeded 1 nominal TFLOP/s even with a single RHS on each field. Moving the products to FP16 (`math12`) increased iteration counts and caused all four multi-RHS batches on 24³ to break down.

**With a reusable hierarchy, AMG won every matched batch.** The table below selects the lowest measured seconds per source separately for each solver. The savings compare that point with the same solver at width one. Setup is separate.

| Lattice | Pion mass | BiCGStab RHS | s/RHS | Saved | AMG RHS | s/RHS | Saved | AMG speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³×256 | 391 MeV | 2 | 36.95 | 9.2% | 8 | 7.01 | 52.9% | 5.27× |
| 24³×256 | 280 MeV | 4 | 167.91 | 8.3% | 6 | 12.65 | 41.8% | 13.27× |
| 32³×256 | 236 MeV | 2 | 537.49 | 2.8% | 4 | 56.09 | 19.5% | 9.58× |

The 20³ BiCGStab result is sensitive to memory pressure. The four-RHS AMG result on 32³ also changes the fine restart length. Treat these as measured configurations, with no claim that the precise minimizing width is reproducible.

![Measured seconds per RHS and nominal TFLOP/s by lattice and batch size for both BiCGStab variants and AMG](comparison.png)

## Matched batches

Each pair of columns gives **seconds per RHS** and **nominal GFLOP/s**. The last column divides `store12` time by AMG time at the same width. Dashes indicate a failed batch with no rate. The [storage comparison](comparison.csv) includes active rates, work per source, original FP32 controls and repeat ranges. The [half arithmetic comparison](math12.comparison.csv) and [breakdown records](math12.failures.csv) keep completed and failed calls separate.

| L³ | RHS | Storage s/RHS | GFLOP/s | Half products s/RHS | GFLOP/s | AMG s/RHS | GFLOP/s | AMG speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³ | 1 | 40.69 | 1011 | 50.51 | 1080 | 14.90 | 566 | 2.73× |
| 20³ | 2 | 36.95 | 1160 | 90.90 | 728 | 10.57 | 814 | 3.50× |
| 20³ | 4 | 37.32 | 1231 | 94.11 | 762 | 8.13 | 1063 | 4.59× |
| 20³ | 8 | 50.68 | 913 | 98.85 | 736 | 7.01 | 1250 | 7.23× |
| 20³ | 16 | 42.87 | 1103 | 111.95 | 678 | 8.14 | 1089 | 5.27× |
| 24³ | 1 | 183.04 | 1090 | 309.76 | 1094 | 21.75 | 610 | 8.42× |
| 24³ | 2 | 170.05 | 1271 | — | — | 15.50 | 879 | 10.97× |
| 24³ | 4 | 167.91 | 1341 | — | — | 12.75 | 1083 | 13.17× |
| 24³ | 6 | 174.54 | 1317 | — | — | 12.65 | 1094 | 13.80× |
| 24³ | 8 | 175.89 | 1337 | — | — | 13.17 | 1055 | 13.35× |
| 32³ | 1 | 552.72 | 1084 | 1218.02 | 1047 | 69.70 | 677 | 7.93× |
| 32³ | 2 | 537.49 | 1223 | 2069.48 | 708 | 59.62 | 803 | 9.01× |
| 32³ | 4 | 550.04 | 1219 | 2184.35 | 737 | 56.09 | 1024 | 9.81× |

### What limits scaling

* **BiCGStab does more work per solution.** On 24³ at four RHS it sustained 1.341 TFLOP/s against AMG's 1.083, yet required 225.13 nominal TFLOP per RHS against 13.81 for AMG. This explains the 13.17× difference in time.
* **Independent columns finish at different times.** On 24³ the share of inactive BiCGStab iteration slots grew from 7.9% at width two to 19.5% at eight. The nominal rate increased from 1.271 to 1.337 TFLOP/s while the rate credited only to active columns fell from 1.170 to 1.077 TFLOP/s. At the lowest-time BiCGStab widths the active rates were 1.113, 1.124 and 1.125 TFLOP/s in order of increasing volume.
* **AMG setup matters for short jobs.** With a fresh context and one RHS, setup plus solve took about 189 s for BiCGStab versus 308 s for AMG on 24³, and 566 s versus 706 s on 32³. At two RHS on 24³ the corresponding totals were 343 s and 318 s. Use the fresh [24³ setup measurement](amg/summary.csv) of 286.55 s. The earlier 24³ hierarchy setup included system sleep.
* **The 32³ AMG comparison has a memory constraint.** The [two- and four-RHS driver](../m5-pro-amg-fast/fixed/summary.csv) releases idle scalar buffers. At four RHS it shortens the fine FGMRES restart from eight to three. Relative to two RHS, work per source rose 19.9% and time fell 5.9%. A standard library context retains those scalar buffers.

## What half precision changes

In `store12` the GPU stores 12 real FP16 numbers per forward link and the packed clover LDL† factors in FP16. The [packer](../../gauge12.hpp) checks the original SU(3) links and removes an embedded uniform temporal sign if present. The [hop kernel](../../amg-half/hop.metal) reconstructs row three as the complex conjugate of the cross product of rows one and two. It then applies the spatial factor ν/ξ₀ or the temporal seam sign, including backward hops. Reconstructing directly from two negated rows would lose the minus sign on the third row.

All three configuration 1000 fields use periodic space, antiperiodic time, ξ₀ = 4.3 and ν = 1.265. The unphased bridge and `apply_temporal_antiperiodic=1` give one minus sign on the seam. The [API guide](../../../docs/API.md#two-row-gauge-storage-on-the-fine-grid) covers links already carrying the sign and periodic time.

The two BiCGStab modes use FP32 vectors, recurrences, reductions and sums over hops. The CPU accumulates the solution and recomputes the full defect in FP64. In `store12` the products, reconstruction and local clover operations use FP32. In `math12` those operations use FP16, with a factor of 256 applied to inputs before conversion and undone on output. The changing search vectors now undergo rounding on each application. The tests show a convergence penalty even for one RHS with no recorded swap-outs.

| L³ | Three rows, FP16 storage s/RHS | Two rows, FP16 storage s/RHS | Storage iterations / corrections | Half product iterations / corrections |
|---|---:|---:|---:|---:|
| 20³ | 40.17 | 40.69 | 1699 / 6 | 2251 / 8 |
| 24³ | 198.03 | 183.04 | 4772 / 7 | 8105 / 10 |
| 32³ | 645.15 | 552.72 | 6044 / 7 | 12865 / 12 |

In these single-RHS controls, two rows saved 7.6% and 14.3% on the two larger fields. The 20³ difference is smaller than the run-to-run spread. Link rounding and iteration counts changed along with storage. On 24³, `math12` stopped with a scalar breakdown after three completed corrections at widths two and four, and after one at six and eight. The status identifies a batch failure. It cannot isolate which component first lost accuracy. No failed batch was retried at a different precision for the comparison.

The tuned paths also share spin projections over the three colors, parallelize GPU reductions and stage one FP64 residual at a time. On 20³ at width one the original FP32 time was 84.46 s, the tuned three-row FP32 control took 49.37 s and three-row half storage took 40.17 s. The [original batches](../m5-pro-bicg-batch/) and [wide runs](../m5-pro-bicg-wide/) come from separate sessions. Only their first tiles with matching source tags enter the CSV. There is no original six-RHS point on 24³.

AMG uses [three-level right-preconditioned FGMRES](../m5-pro-amg-precision/algorithm.md) with FP64 defect correction. The [mixed implementation](../m5-pro-amg-fast/README.md) uses reconstructed half links and half clover arithmetic in the fine V-cycle, FP16 storage with FP32 arithmetic for coarse operators and transfers, scaled FP16 fine bases and an FP32 outer fine product.

## Measurement and validation

The [driver](sweep.mm) calls `metalclover_solve_full_array` on one resident tile at a time, with a fresh BiCGStab context for each width. Sources are unit-norm Z₄ vectors with tags `20261107 + r` and zero initial guesses. Larger batches keep the same prefix and add more sources. Comparisons at a given width use the same sources. The three supplied pion masses label the fields as proxies for conditioning. Volume and quark mass both change between fields.

The solve clock covers width-specific allocation, data copies, GPU work, host updates and full FP64 stopping checks. It excludes context setup, source generation, output persistence and the separate native verifier. The [analysis](analyze.py) cross-checks the BiCGStab clock against awake time. AMG measurements combine the [previous library sweep](../m5-pro-amg-fast/public/summary.csv), [32³ tests](../m5-pro-amg-fast/fixed/summary.csv) and [four new calls](amg/summary.csv). The 20³ AMG widths four and eight pool work and time over two calls each. The other AMG entries use one call each.

For BiCGStab, the nominal operator count is `11808 × (V/2) × width × (Schur dispatches + maximum outer corrections)`, where V is the full four-volume. The active count replaces the last two factors with the sum of `2 × Krylov iterations + outer corrections` over RHS. AMG includes fine, coarse, inverse and transfer work under the [same dispatch convention](../../operator_work.hpp). The nominal counts include inactive lanes and give no extra credit for conversion, link reconstruction or Krylov reductions. Dividing by the solve clock gives an algorithmic rate. No hardware FLOP counters were used.

### Repeatability and memory pressure

The 20³ storage results use the median time at each width across three passes. Work counts and repeated solution hashes agreed. Each other new BiCGStab combination was attempted once.

| 20³ storage pass, s/RHS | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| [Ascending](summary.csv) | 58.46 | 52.48 | 54.43 | 50.68 | 42.87 |
| [Descending](repeat/summary.csv) | 38.07 | 34.07 | 34.32 | 33.49 | 35.29 |
| [Ascending again](recheck/summary.csv) | 40.69 | 36.95 | 37.32 | 55.82 | 68.36 |

The descending pass recorded zero system swap-outs across all five calls. Eight RHS reached 1.381 nominal TFLOP/s on that pass. In the final ascending pass the 16-RHS interval recorded 159.6 GiB of system swap-outs. Widths two and four are competitive with lower memory use. The multi-RHS half-product tests also coincided with substantial paging, especially 20³ at width 16 and 32³ at width four. Their elapsed times include contention. The VM deltas cover the system during setup and solve and cannot apportion the traffic to a particular process. The 24³ and 32³ storage calls each recorded less than 0.07 GiB of swap-outs.

### Accuracy

The [native Chroma verifier](../../low_memory_verify.cc) checked the original full FP64 operator at a relative residual target of 10⁻¹². All 164 completed BiCGStab columns passed, including 121 storage results with reconstruction, 39 half-product results and four controls. The worst relative residual was 8.65 × 10⁻¹³. All 71 AMG columns used here passed, including 20 new columns. Their worst residual was 2.19 × 10⁻¹⁴. The four breakdowns account for another 20 requested columns with no valid batch result.

Each repeated BiCGStab source was bitwise reproducible within its mode across widths and passes. See the [primary hashes](solutions.csv), [reverse pass](repeat/solutions.csv), [third pass](recheck/solutions.csv), [field and build manifest](inputs.json) and [C ABI tests](tests/).

## Running the experiment

The default solver remains unchanged. For applications using the [M5 library](../../../docs/API.md#mixed-precision-bicgstab-on-apple-m5), set the mode before creating the BiCGStab context.

```sh
make -C metal-bsr-prototype M5=1 library
export METALCLOVER_BLOCK_LDL=1 METALCLOVER_GAUGE12=0
export METALCLOVER_BICGSTAB_MODE=store12
```

The mode enables reconstruction itself. To regenerate both comparisons and the plot from committed records, run from `metal-bsr-prototype` on macOS.

```sh
d=results/m5-pro-bicg-half
python3 -B "$d/analyze.py"
python3 -B "$d/analyze.py" --mode math12
xcrun swift "$d/plot.swift"
```

A full GPU rerun uses the [prepared fields and verifier](../m5-pro-anisotropic/README.md), the small `build/field/m5real.bridge` test field and fresh output directories. Allow about 93 GiB for successful FP64 outputs, plus build files and input fields. The commands rerun the new measurements and reuse the specified earlier AMG and FP32 references.

```sh
d=results/m5-pro-bicg-half
bash "$d/build.sh"
export SCRATCH=build/reproduce-half OUT=build/reproduce-half/logs
bash "$d/check.sh"
bash "$d/run.sh" 20 store12 1 2 4 8 16
bash "$d/run.sh" 24 store12 1 2 4 6 8
bash "$d/run.sh" 32 store12 1 2 4
bash "$d/repeat.sh"
OUT="$OUT/recheck" SCRATCH="$SCRATCH/recheck" bash "$d/run.sh" 20 store12 1 2 4 8 16
for L in 20 24 32; do bash "$d/run.sh" "$L" store18 1; done
bash "$d/run.sh" 20 fast32 1
bash "$d/math.sh"
bash "$d/amg.sh"
python3 -B "$d/analyze.py" --dir "$OUT" --hash "$SCRATCH"
python3 -B "$d/analyze.py" --dir "$OUT" --mode math12
xcrun swift "$d/plot.swift" "$OUT"
```
