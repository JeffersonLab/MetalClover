# Simplifying the first coarse-grid smoother on Apple M5 Pro

**Simplifying both grids sped up L1 smoothing and transfers in all 104 paired GPU tests in the primary sweep. The median saving was 6.7% for those stages and 0.7% for the complete solve across 13 batch settings.** The whole solve also includes the fine grid, Krylov work, bottom BiCGStab and host FP64 checks. The nominal work reduction for the whole solve was 0.28–0.61%.

Both modes use single-pass fine Arnoldi and the simplified fine smoother. The new `both` setting also simplifies the first coarse grid. It is opt-in. For these fields, the lowest observed mean times with a reused hierarchy were as follows.

| Field | Best measured mode | Batch | s/RHS | Nominal TFLOP/s | Other mode at that batch, s/RHS |
|---|---|---:|---:|---:|---:|
| 20³×256, 391 MeV | Both | 8 | 4.615 | 1.650 | 4.672 |
| 24³×256, 280 MeV | Fine only | 6 | 8.311 | 1.457 | 8.420 |
| 32³×256, 236 MeV | Fine only | 2 | 39.924 | 1.040 | 40.365 |

For workloads dominated by 236 MeV, keep fine-only simplification at batch two. At 391 MeV batch eight, both run orders favored simplifying both levels. At 280 MeV batch six the two orders disagreed. The differences are small enough to remeasure on new configurations. Setup took 172.6, 287.7 and 738.9 seconds respectively.

![Time per RHS and nominal throughput for fine-only and two-level simplification across all three fields](comparison.png)

## Batch scaling

Times and rates cover complete solves. Each percentage is the reduction relative to fine-only simplification, so a negative value means slower. The pair columns show the two separate timed comparisons with reversed order. The last column gives the median paired saving in **separate** GPU measurements of L1 smoothing and transfers, with no bottom solve.

| L³ | RHS | Fine only s/RHS | GFLOP/s | Both s/RHS | GFLOP/s | Time saved | Pair 1 / pair 2 | L1 saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³ | 1 | 11.275 | 651.8 | 11.344 | 644.8 | -0.6% | -0.6% / -0.6% | 4.4% |
| 20³ | 2 | 7.479 | 996.8 | 7.492 | 989.6 | -0.2% | -2.0% / 1.7% | 5.0% |
| 20³ | 4 | 5.402 | 1386.8 | 5.314 | 1402.6 | 1.6% | 2.6% / 0.7% | 6.7% |
| 20³ | 8 | 4.672 | 1639.8 | 4.615 | 1650.1 | 1.2% | 0.8% / 1.6% | 9.1% |
| 20³ | 16 | 5.976 | 1298.4 | 6.517 | 1183.4 | -9.1% | -18.8% / -0.8% | 13.7% |
| 24³ | 1 | 16.364 | 706.4 | 15.962 | 720.8 | 2.5% | 3.9% / 0.9% | 4.2% |
| 24³ | 2 | 11.116 | 1071.6 | 11.022 | 1075.4 | 0.8% | 0.1% / 1.6% | 4.7% |
| 24³ | 4 | 8.518 | 1419.8 | 8.409 | 1430.9 | 1.3% | 1.9% / 0.7% | 6.3% |
| 24³ | 6 | 8.311 | 1457.4 | 8.420 | 1431.4 | -1.3% | 3.5% / -6.1% | 8.1% |
| 24³ | 8 | 10.166 | 1194.8 | 9.988 | 1210.1 | 1.8% | 0.4% / 3.0% | 10.2% |
| 32³ | 1 | 54.684 | 747.4 | 54.505 | 745.9 | 0.3% | -0.2% / 0.8% | 8.2% |
| 32³ | 2 | 39.924 | 1040.1 | 40.365 | 1025.8 | -1.1% | -0.3% / -1.9% | 4.9% |
| 32³ | 4 | 44.212 | 1132.9 | 43.895 | 1137.9 | 0.7% | -0.2% / 1.6% | 7.4% |

Eight of 13 settings had a lower mean solve time with both levels simplified. Six favored both levels in both run orders. Two timed solves per mode cannot resolve very small differences reliably. At 20³ batch 16 the first control took 5.46 s/RHS and its repeat took 6.49. The two simplified runs took 6.49 and 6.54. Treat the 9.1% mean slowdown at that width cautiously. At 24³ batches four and six, simplifying both grids took 8.41 and 8.42 s/RHS respectively. At 32³ batch four the highest measured rate came with a shorter restart and longer time per RHS than batch two.

The [complete timing table](comparison.csv) includes both samples, restart and iteration counts, residual-check time and swap deltas. The [isolated GPU results](level1_gpu.csv) include median milliseconds per batch. On 20³ batch eight, the L1 stages fell from 2.77 to 2.52 ms per application. There were about 1,300 such applications in the batch. Multiplying that difference by the count gives roughly 0.04 s/RHS, comparable in scale to the observed 0.057 s/RHS total saving. This is an estimate from the separate GPU test.

### Timing conditions and repeatability

The first 20³ and 24³ sweeps ran alongside CPU- and memory-intensive work. On 20³ the machine wrote approximately 455 GiB to swap across the four batch-16 timing windows. We retained those [initial measurements](busy/comparison.csv) and [GPU measurements](busy/level1_gpu.csv), then repeated both complete fields after load subsided. The main table uses both full repeats and the 32³ run. Under the earlier high load, the simplified L1 stages won 69 of 80 pairs. No individual timing was selected by speed. In the main runs there was no observed swap-out through batch eight on 20³, six on 24³ and two on 32³. Across both modes at the widest batch on each field, swap-out totaled approximately 0.30, 1.49 and 3.45 GiB respectively. These system-wide counters cannot identify the responsible process.

**All 254 primary outputs and 212 earlier outputs passed independent Chroma checks at 10⁻¹².** The 254 primary outputs include 236 columns in 52 timed solves and 18 columns in ten diagnostic replays. They cover 28 distinct field/source pairs. All same-mode solution hashes matched across repeated timings and replays. All 59 fine-only control columns in the first timings matched the [previous study](../m5-pro-amg-smoother/README.md). The two sweeps on each smaller field gave identical solution hashes, work counts and iteration records despite the large timing differences.

## Stability on the 236 MeV field

**All 42 columns passed the independent full FP64 check** at a relative tolerance of 10⁻¹². The largest residual was 4.96 × 10⁻¹³ for fine-only simplification and 4.91 × 10⁻¹³ for both levels. Both modes used five outer corrections. This is one configuration with four distinct source vectors. The 42 columns include repeated solves, common source prefixes and diagnostic replays.

Pairs below give fine-only and both-level results in that order. Steps count work for a resident tile, including lanes that finish early.

| Batch | Fine restart | Fine steps | L1 steps | Max fine basis overlap | Max L1 basis overlap |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 181 / 181 | 1185 / 1180 | 4.19e−6 / 5.90e−6 | 2.21e−7 / 1.84e−7 |
| 2 | 8 | 183 / 184 | 1221 / 1210 | 4.26e−6 / 5.90e−6 | 2.51e−7 / 1.84e−7 |
| 4 | 3 | 210 / 210 | 1432 / 1438 | 2.10e−6 / 1.35e−6 | 2.58e−7 / 2.25e−7 |

With both smoothers simplified, the fine overlap increased modestly at restart eight. The largest relative gap between the predicted and refreshed fine residuals was 0.007625% across 355 active column/restart checks. The corresponding L1 maximum was 0.0001291% across 1,393 checks. The fine-only maxima were 0.007787% and 0.0001261%. The diagnostics show no loss of convergence here. Other gauge fields or longer restarts may give different results.

At batch two, simplifying both levels cost one more fine step and saved eleven L1 steps. Nominal work fell from 41.52 to 41.40 TFLOP/RHS while mean time rose from 39.92 to 40.36 s/RHS. The two batch-four control calls also coincided with 3.45 GiB of system-wide swap-out. At that width the shorter restart required 72 fine refreshes, compared with 24 at batch two. The highest operator rate and lowest time per RHS occurred at different widths.

See the [fine](stability.csv) and [L1](level1_stability.csv) diagnostics, [fine restart records](L32.restart.csv), [L1 restart records](L32.level1.restart.csv) and [solution hashes](L32.solutions.csv).

## Coarse-grid cancellation

Both variants use [single-pass fine FGMRES](../m5-pro-amg-arnoldi/README.md), [simplified fine smoothing](../m5-pro-amg-smoother/README.md), a three-level hierarchy and FP64 defect correction. The control is `METALCLOVER_AMG_SMOOTHER=simple`. The new `both` setting changes only the smoothing stages in the first coarse (L1) preconditioner. The bottom level uses diagonally preconditioned BiCGStab and has no matching pair of sweeps.

Write the L1 Galerkin matrix as $A_1=D+E$, with one full dense complex 16 × 16 block per aggregate in $D$ and the remaining signed blocks in $E$. One unit-weight pre-sweep gives $z_0=D^{-1}r$. The vector passed to restriction reduces to

$$
r-A_1z_0=-Ez_0.
$$

After adding the prolonged bottom correction, $z_1=z_0+Pe$, one unit-weight post-sweep gives

$$
z_1+D^{-1}(r-A_1z_1)=D^{-1}(r-Ez_1).
$$

The minus signs matter because the off-diagonal blocks already include the signs of the projected operator. The [Metal implementation](../../amg-half/coarse.metal) skips a block when its column equals its row. It handles one RHS and paired RHS with the existing sparse layout. The pre-sweep negates the off-diagonal sum. The post-sweep subtracts it from the original RHS once per output, then uses the usual dense inverse kernel. Neither operation uses the bottom solver's active-lane mask. All L1 FGMRES matrix applications and refreshes still include the diagonal.

These identities are exact with an exact block inverse. The code computes the inverse in FP64 during setup and packs the matrix and inverse separately into FP16 via FP32. L1 vectors, products and accumulations use FP32. The [CPU test](identity.py) models that rounding on 48 synthetic inputs. The maximum scaled pre/post discrepancies were 5.03 × 10⁻¹⁶ and 5.26 × 10⁻¹⁶ in FP64 and 3.00 × 10⁻⁴ and 2.88 × 10⁻⁴ in the mixed model. The actual GPU can round differently. The [API tests](tests/) exercise scalar and batched solves, reconstruction and invalid configurations.

## Measurement and validation

* [Inputs](inputs.json) are the three anisotropic configuration 1000 fields with ξ₀ = 4.3 and ν = 1.265, periodic space and an antiperiodic temporal seam. Both variants share one hierarchy per field and one resident tile per batch. They use identical prefixes of normalized Z₄ sources starting at tag 20261107, zero guesses, adaptive stopping, FP32 fine Arnoldi products, half-stored fine bases and a half-precision fine preconditioner with two-row gauge reconstruction. Mass and volume change together.
* The [driver](../m5-pro-amg-arnoldi/sweep.mm) runs a matched pair, reverses its order, and alternates the first variant across widths. Time per RHS is the mean of two array solve times divided by width. It includes CPU FP64 checks, transfers, updates and GPU work. It excludes hierarchy setup, width preparation, source generation, final disk flushes, hashing and independent native Chroma verification. The 20³ and 24³ fine restart is 12. On 32³ the driver releases idle scalar scratch after width one, uses restart eight at widths one and two, and shortens it to three at width four to fit memory. L1 FGMRES retains two-pass FP32 Arnoldi and restart eight throughout.
* Rates divide summed nominal operator FLOPs by summed solve time. They include padded bottom iterations and inactive lanes. Krylov reductions, vector updates outside the operator and CPU checks contribute time only. Each simplified L1 step saves two dense blocks and two net complex vector operations per row, or **4160 nominal FLOPs per aggregate per RHS** and three dispatches. [Accounting](../../OPERATOR_WORK.md) and the [analysis](analyze_coarse.py) reconcile the measured work with matrix sizes, skipped blocks, step counts, transfers, refreshes and bottom iteration limits. These are nominal rates, independent of hardware FLOP counters.
* The separate GPU test runs the L1 pre- and post-sweeps with restriction and prolongation. It freezes the last Arnoldi input and bottom correction after the solves at each width, so both variants see the same data. It excludes bottom BiCGStab, Krylov and host work. After one warm-up pair it measures eight pairs in alternating order, each variant running four repetitions per Metal command buffer. Times come from GPU timestamps divided by four. The medians of the two timing series and the median of the eight paired percentage differences are calculated separately. Command times cover all RHS in a batch.
* [Chroma](../../low_memory_verify.cc) checks the full FP64 residual against the original field for every output. Separate diagnostic replays cover all widths at 236 MeV and width one on the other fields. They compute [FP64 Gram matrices](../m5-pro-amg-arnoldi/gram.hpp) from all stored components of every active basis vector, both the scaled half fine columns and the FP32 L1 columns. The largest overlap is the maximum absolute normalized inner product of two distinct columns. The QR gap is the absolute difference between predicted and refreshed reduced residual norms divided by the refreshed norm. The full FP64 check decides acceptance.

## Reproduction

Run from `metal-bsr-prototype` on an M5 Pro with [prepared fields and native verifier](../m5-pro-anisotropic/README.md) and the test bridge `build/field/m5real.bridge`. Use a fresh output directory. Allow about 69 GiB of scratch for the 32³ temporary solution and source files, plus memory for the solve and space for swap. The runner cleans up these temporary files after each field.

```sh
d=results/m5-pro-amg-coarse
export OUT=build/repeat-coarse/logs
make metal-check
bash "$d/build.sh"
python3 -B "$d/identity.py"
bash "$d/check.sh"
caffeinate -is python3 -B "$d/sweep.py" 20 24 32 --out "$OUT"
python3 -B "$d/analyze_coarse.py" --dir "$OUT"
xcrun swift results/m5-pro-amg-smoother/plot.swift "$OUT"
```

To regenerate summaries from the committed data, use `OUT=results/m5-pro-amg-coarse` and run the last two commands. See the [library settings](../../../docs/API.md#simplified-coarse-smoother) for the opt-in selector.
