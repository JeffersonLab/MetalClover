# Faster mixed-precision AMG on Apple M5 Pro

**Single-pass fine orthogonalization with adaptive stopping and four-way dot products reduced solve time at all 13 widths compared with the original mixed-precision solver.** The reduction was 10.4–24.5%. Against the tuned two-pass solver, a single pass was faster in 11 of 13 cases. Both widest batches on the two smaller lattices experienced paging.

| Configuration | Fastest observed batch | s/RHS | Nominal TFLOP/s | Time saved vs original at that width | Time saved vs tuned two-pass |
|---|---:|---:|---:|---:|---:|
| 20³×256, 391 MeV | 8 | 5.45 | 1.434 | 24.5% | 8.4% |
| 24³×256, 280 MeV | 6 | 9.73 | 1.281 | 19.4% | 4.6% |
| 32³×256, 236 MeV | 2 | 47.69 | 0.891 | 10.4% | 13.0% |

For these fields I would choose `one` with eight RHS on 20³, four or six on 24³, and two on 32³. The 24³ times at four and six differ by only 0.03 s/RHS. The four-RHS 32³ configuration reached 1.044 nominal TFLOP/s but took 49.07 s/RHS. It did 51.22 TFLOP/RHS compared with 42.48 at width two. Choose `two` when preserving reorthogonalization matters more, particularly for a new field or a longer restart.

![Seconds per source and nominal operator rates by batch size for three AMG configurations](comparison.png)

## Batch scaling

The rates below are nominal operator GFLOP/s. Savings are relative to the original mixed solver at the same width. See [comparison.csv](comparison.csv) for full precision, correction and iteration counts, per-source work, time in FP64 residual checks, memory pressure and speedups relative to width one.

| L³ | RHS | Original s/RHS | GFLOP/s | Two-pass s/RHS | GFLOP/s | One-pass s/RHS | GFLOP/s | One-pass savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³ | 1 | 14.77 | 570.6 | 12.69 | 591.6 | 12.16 | 616.7 | 17.7% |
| 20³ | 2 | 10.32 | 832.7 | 9.03 | 842.3 | 8.34 | 911.6 | 19.2% |
| 20³ | 4 | 7.86 | 1099.6 | 6.62 | 1154.7 | 6.28 | 1218.3 | 20.2% |
| 20³ | 8 | 7.22 | 1214.2 | 5.95 | 1313.1 | 5.45 | 1434.2 | 24.5% |
| 20³ | 16 | 9.46 | 936.9 | 7.41 | 1068.1 | 7.83 | 1012.3 | 17.3% |
| 24³ | 1 | 21.67 | 611.9 | 18.30 | 645.1 | 17.40 | 678.2 | 19.7% |
| 24³ | 2 | 15.17 | 898.0 | 13.26 | 916.7 | 12.36 | 983.8 | 18.5% |
| 24³ | 4 | 12.08 | 1143.8 | 10.30 | 1198.5 | 9.76 | 1264.2 | 19.2% |
| 24³ | 6 | 12.07 | 1146.2 | 10.21 | 1211.2 | 9.73 | 1280.6 | 19.4% |
| 24³ | 8 | 14.33 | 969.0 | 11.44 | 1083.8 | 11.55 | 1081.2 | 19.4% |
| 32³ | 1 | 71.03 | 664.8 | 62.52 | 667.7 | 60.40 | 689.2 | 15.0% |
| 32³ | 2 | 53.23 | 899.9 | 54.84 | 776.8 | 47.69 | 890.8 | 10.4% |
| 32³ | 4 | 58.30 | 985.3 | 52.38 | 976.1 | 49.07 | 1043.7 | 15.8% |

The setup costs were 168.0, 287.6 and 648.6 seconds respectively. A job that builds a new hierarchy should add the setup cost divided by the total number of RHS served, plus any width preparation. The above throughput measurements assume reuse.

**Timing caveats.** In the widest 20³ and 24³ runs, the machine wrote approximately 4.0 and 2.0 GiB to swap during the two-pass intervals alone. The one-pass calls followed these runs. Their slower times relative to two passes at those widths do not establish a repeatable reversal. At 32³ with two RHS, residual checks took 4.58 s/RHS in the two-pass solve and 1.93 s/RHS in the one-pass solve. That difference accounts for part of the measured 7.15 s/RHS gap. The four-RHS 32³ configuration also changes restart length and memory use.

## Stability at 236 MeV

**All 35 returned solutions on 32³ passed the independent Chroma check.** The worst full relative residual was 4.98 × 10⁻¹³. Both tuned variants required five FP64 corrections. The one-pass basis was measurably less orthogonal, with no increase in dispatched fine iterations at any of the three widths.

| RHS | Fine restart | Fine steps, original | Fine steps, two / one | Largest basis overlap, two / one | Max relative QR discrepancy, two / one |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 205 | 181 / 181 | 8.45e−8 / 7.55e−6 | 0.00773% / 0.00751% |
| 2 | 8 | 207 | 184 / 184 | 8.45e−8 / 7.55e−6 | 0.00773% / 0.00769% |
| 4 | 3 | 236 | 210 / 210 | 8.37e−8 / 1.68e−6 | 0.000660% / 0.000633% |

At restart eight, the maximum normalized off-diagonal overlap grew by about 89× with a single pass. Its absolute magnitude stayed below 7.56 × 10⁻⁶. At restart three the basis has fewer vectors and therefore fewer opportunities for loss of orthogonality within each cycle. The 236 MeV evidence covers four distinct source vectors on one configuration, including only two distinct vectors at restart eight. The 35 checks include replays and repeated sources. These tests do not establish stability for arbitrary fields or restart lengths.

Across all three fields **195 of 195** returned solutions passed at 10⁻¹². That comprises 177 columns from 39 timed calls and 18 columns from ten diagnostic replays. All 18 replays were bitwise identical to the corresponding timed outputs. The 59 original-mode columns matched the previous study's hashes. The full test set contains 28 distinct field/source combinations.

At width one the maximum normalized overlap rose from 1.57 × 10⁻⁷ to 3.37 × 10⁻⁶ on 20³ and from 1.13 × 10⁻⁷ to 5.10 × 10⁻⁶ on 24³. At widths six and eight on 24³ the single-pass solve took 123 fine steps versus 122 for two passes. At all other widths the tuned modes took the same number of fine steps. The largest relative discrepancy over 1,031 active one-pass column/restart checks was 0.132%, compared with 0.133% for two passes.

See the [basis diagnostics](stability.csv), [236 MeV Gram results](L32.gram.csv), [236 MeV restart records](L32.restart.csv), [per-source iterations](L32.columns.csv) and [solution hashes](L32.solutions.csv).

## What changed

The library keeps the original behavior by default. Set `METALCLOVER_AMG_HALF=1` and choose `METALCLOVER_AMG_MODE` before creating an AMG context. The same options work for single and multiple RHS, full systems and odd Schur systems. These runs solve full systems.

| Mode | Fine Arnoldi projections | Inner relative target | Fine orthogonalization |
|---|---|---|---|
| `baseline` | Original dot kernel | 0.002 | Two passes |
| `two` | Four basis vectors per thread, with tails | Adaptive | Two passes |
| `one` | Same four-way kernel | Adaptive | One pass |

The [tiled dot product](../../amg-half/krylov.metal) reuses each FP32 work-vector load for up to four projections of the same RHS. It keeps the per-dot summation order. The [fine Krylov solver](../../fgmres.hpp) uses the same scaled FP16 bases and FP32 updates in all modes. Only the fine solver can skip the second projection. Setup and both coarse levels keep their original algorithms and precision. The comparison between `one` and `two` isolates the pass count. The comparison against `baseline` also includes adaptive stopping and four-way dots.

For a requested full relative tolerance ε and the largest current relative defect ρ among active columns, the [adaptive target](../../amg_half.hpp) is

```
inner_target = clamp(0.5 × ε / ρ, 0.002, 0.1)
```

The [refinement loop](../../metalclover_api.mm) allows one relaxed correction per tile. If further corrections are needed, it returns to 0.002. Each restart refreshes the reduced residual in FP32. The CPU accumulates the solution, recomputes the full-system defect and checks each source against ε in FP64. A smaller final residual in the original solver reflects extra work beyond the requested tolerance.

## How stability was tested

1. **Full residual.** Each returned FP64 spinor went through the [independent Chroma verifier](../../low_memory_verify.cc) using the original action and gauge field. For every RHS the acceptance criterion was ‖b − Dx‖₂ / ‖b‖₂ ≤ 10⁻¹². Native per-call logs and CSV files retain the individual values.
2. **Residual estimates at every restart.** For each active column, the [driver](sweep.mm) records the magnitude of the last rotated QR component at the column's own step count and the recomputed FP32 Schur residual norm. Both refer to the same correction and are normalized by its initial reduced norm. The relative discrepancy is the absolute difference divided by the recomputed norm. This compares norms, so the result does not measure the vector difference. The observer buffers records in memory until the solve returns.
3. **Direct basis check.** Separate replays compute the complex Gram matrix of the stored fine Arnoldi vectors for every cycle. The [FP64 diagnostic](gram.hpp) reverses the half scale of 256 and includes every component. It excludes zero padding after a column finishes. The off-diagonal metric is the maximum of |vᵢ†vⱼ| / (‖vᵢ‖₂ ‖vⱼ‖₂) for i ≠ j. The diagonal defect is max |‖vᵢ‖₂² − 1|. Replays cover width one on 20³ and 24³ and all three widths on 32³. They are excluded from the timing and rate plots.
4. **Consistency.** The [analysis](analyze.py) reconciles per-column iteration totals with QR records, active Gram columns with the corresponding Arnoldi lengths and fine Schur dispatches with three products per fine step plus one refresh per cycle. It compares solution hashes between diagnostics and timed solves, and baseline solutions against the previous mixed-precision measurements.

## Measurement conditions

The [field manifest](inputs.json) identifies the three anisotropic configuration 1000 fields, original LIME identities, matching action and bridge digests, and the benchmark build. All use ξ₀ = 4.3, ν = 1.265, periodic spatial boundaries and an antiperiodic temporal seam. The [three-level AMG setup](../m5-pro-amg-precision/algorithm.md) and the [mixed-precision V-cycle](../m5-pro-amg-fast/README.md) are unchanged. Pion masses label the fields. Changing volume and mass together limits conclusions about conditioning alone.

Each field uses a single hierarchy. Each width uses one resident tile, a zero initial guess and the same unit-norm Z₄ source prefix with tags starting at 20261107. Increasing the width adds distinct sources. At each width the driver rotates the order of the three modes. One timed call per configuration makes small differences uncertain. The diagnostic replays are reproducibility checks, not additional timing samples.

* The timer covers the full array solve, including input and output copies, residual checks, CPU correction and GPU execution. It excludes context creation, one-time width preparation, source generation, output flushing, SHA-256 hashing and independent verification. The width preparation time is recorded once per width and repeated on its rows. Earlier studies sometimes included it. The baseline here is a fresh control under the same timing rules.
* Nominal GFLOP/s divides [dispatched operator work](../../operator_work.hpp) by the measured solve time. It includes inactive lanes and fixed bottom iteration slots. Krylov dots, orthogonalization and host FP64 work contribute time without adding to the numerator. No hardware FLOP counters were used.
* The 32³ driver retires idle scalar scratch after width one. At width four it shortens the fine restart from eight to three for all three modes. These choices match the earlier [memory-constrained test](../m5-pro-amg-fast/fixed/summary.csv). A normal library context retains scalar scratch. The other two fields use restart 12 throughout.
* System-wide swap deltas approximately bracket each call. They include other applications and cannot identify the source of memory pressure. Solve durations were cross-checked against awake time. The original raw call CSV files include diagnostic rows marked `gram=1`. Filter those out before using the times.

## Reproduce

Run from `metal-bsr-prototype` on an M5 Pro with the [prepared fields and verifier](../m5-pro-anisotropic/README.md), including the small test bridge at `build/field/m5real.bridge`. The scripts use fresh output paths and a temporary directory per field. Budget around 53 GiB for temporary spinors on the largest field in addition to inputs and working storage.

```sh
d=results/m5-pro-amg-arnoldi
export OUT=build/repeat-arnoldi/logs
bash "$d/build.sh"
bash "$d/check.sh"
caffeinate -is python3 -B "$d/run.py" 20 32 24 --out "$OUT"
python3 -B "$d/analyze.py" --dir "$OUT"
xcrun swift "$d/plot.swift" "$OUT"
```

To regenerate the summaries and plot from the committed logs, run the last two commands with `OUT=results/m5-pro-amg-arnoldi`. The [API guide](../../../docs/API.md#fine-fgmres-orthogonalization-and-stopping) describes the library options. The [small-field checks](tests/) exercise scalar and array solves, reconstruction, early convergence, column budgets and configuration errors.
