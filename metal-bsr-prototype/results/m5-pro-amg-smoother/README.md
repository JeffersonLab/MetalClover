# Single-pass AMG with a simplified fine smoother on the M5 Pro

**The median reduction in time per RHS was 9.3% across 13 matched comparisons.** Both timed pairs favored the change in 11 cases. At 236 MeV the reduction was 8.8–10.5%, with all 42 independent FP64 checks passing. The fastest mean on each lattice exceeded 1 nominal TFLOP/s.

| Field | Batch with lowest mean | Standard s/RHS | Simplified s/RHS | Simplified TFLOP/s | Time saved at that batch | Speedup over simplified batch 1 |
|---|---:|---:|---:|---:|---:|---:|
| 20³×256, 391 MeV | 8 | 5.81 | 5.34 | 1.434 | 8.0% | 2.08× |
| 24³×256, 280 MeV | 6 | 9.40 | 8.45 | 1.434 | 10.1% | 1.92× |
| 32³×256, 236 MeV | 2 | 42.67 | 38.91 | 1.067 | 8.8% | 1.47× |

These timings assume hierarchy reuse. Setup took 167.3, 286.6 and 692.9 seconds respectively. Both columns use single-pass orthogonalization on the fine grid. Select the new path with `METALCLOVER_AMG_SMOOTHER=simple` alongside `METALCLOVER_AMG_HALF=1` and `METALCLOVER_AMG_MODE=one`. The library default remains `standard`.

![Single-pass AMG time per RHS, relative time saved and nominal throughput by batch and lattice](comparison.png)

## Batch scaling

Time is the mean of two timed solves per mode. The last column shows the two separate paired reductions in time, with the execution order reversed for the second pair. Negative values indicate a slowdown. Rates use the work dispatched by each variant and exclude the eliminated operations.

| L³ | RHS | Standard s/RHS | GFLOP/s | Simplified s/RHS | GFLOP/s | Mean time saved | Pair 1 / pair 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20³ | 1 | 12.01 | 624.4 | 11.11 | 661.7 | 7.5% | 8.9% / 6.0% |
| 20³ | 2 | 8.17 | 930.7 | 7.49 | 995.2 | 8.3% | 7.9% / 8.8% |
| 20³ | 4 | 6.24 | 1225.3 | 5.46 | 1371.7 | 12.5% | 12.3% / 12.6% |
| 20³ | 8 | 5.81 | 1346.2 | 5.34 | 1434.0 | 8.0% | 16.7% / -0.5% |
| 20³ | 16 | 11.93 | 664.1 | 11.88 | 653.4 | 0.4% | -6.2% / 6.2% |
| 24³ | 1 | 17.85 | 661.2 | 16.19 | 713.8 | 9.3% | 9.0% / 9.6% |
| 24³ | 2 | 12.32 | 987.2 | 11.10 | 1073.1 | 9.9% | 9.6% / 10.1% |
| 24³ | 4 | 9.73 | 1268.6 | 8.55 | 1414.7 | 12.1% | 12.8% / 11.5% |
| 24³ | 6 | 9.40 | 1325.9 | 8.45 | 1433.5 | 10.1% | 13.7% / 6.5% |
| 24³ | 8 | 11.57 | 1079.6 | 10.60 | 1146.1 | 8.4% | 7.5% / 9.3% |
| 32³ | 1 | 63.21 | 658.6 | 57.18 | 714.7 | 9.5% | 11.8% / 6.9% |
| 32³ | 2 | 42.67 | 995.6 | 38.91 | 1067.1 | 8.8% | 7.8% / 9.8% |
| 32³ | 4 | 48.86 | 1048.2 | 43.75 | 1144.8 | 10.5% | 9.3% / 11.5% |

* **391 MeV.** Batch four was consistent at 5.47 and 5.45 s/RHS. Batch eight averaged only 0.12 s/RHS less, with runs at 4.78 and 5.91. Batch 16 was slower than a single RHS with the simplified smoother. System-wide swap-out totaled 33.5 GiB across those four timed calls, and the paired changes had opposite signs. The 0.4% difference there is inconclusive.
* **280 MeV.** Batches four and six were close. Six led by 0.10 s/RHS on average, less than the spread between its two runs. Batch eight took 10.60 s/RHS and coincided with 0.17 GiB of system-wide swap-out.
* **236 MeV.** Use batch two for the shortest observed time per RHS. Batch four reached 1.145 nominal TFLOP/s but took 12.4% longer per RHS than batch two. The shorter restart at width four makes this a comparison of feasible configurations on this machine.

Nominal work per RHS fell by 1.8–2.8%. The simplified cycle also removes five fine-grid dispatches per step and their intermediate vector traffic. Fine steps fell by one at 24³ batches six and eight and 32³ batch two. All other step counts were unchanged. The timings alone cannot separate the effects of memory traffic, dispatch overhead, coarse work and host-side checks.

**All 254 outputs passed independent Chroma verification** at 10⁻¹². These include 236 columns from 52 timed calls and 18 columns from 10 diagnostic replays, covering 28 distinct field/source pairs. The 59 control columns from the first timing at each width matched the [previous single-pass study](../m5-pro-amg-arnoldi/README.md) byte for byte. All solution hashes from the second timings and diagnostic replays matched the corresponding first runs. At width one the largest normalized overlap rose from 3.37 × 10⁻⁶ to 5.10 × 10⁻⁶ at 391 MeV and from 5.10 × 10⁻⁶ to 1.13 × 10⁻⁵ at 280 MeV. In both cases the fine step count stayed constant.

## Stability at 236 MeV

All **42 of 42** full solutions passed the independent FP64 Chroma check at 10⁻¹². The worst relative residual was 4.98 × 10⁻¹³ for the control and 4.96 × 10⁻¹³ for the simplified smoother. Both took five outer corrections. The 42 checks include repeats and replays on one field with four distinct sources. At restart eight the tests use two distinct sources.

Each pair below gives the standard and simplified values, in that order. A fine step includes the entire tile. A lane may finish earlier.

| Batch | Restart | Fine steps | Mean Krylov iterations/RHS | Largest normalized overlap | Largest relative QR gap |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 181 / 181 | 181 / 181 | 7.55e−6 / 4.19e−6 | 0.00751% / 0.00771% |
| 2 | 8 | 184 / 183 | 182.5 / 182 | 7.55e−6 / 4.26e−6 | 0.00769% / 0.00779% |
| 4 | 3 | 210 / 210 | 206.5 / 207 | 1.68e−6 / 2.10e−6 | 0.000633% / 0.000660% |

The simplified smoother reduced the maximum basis overlap at restart eight. At restart three the overlap rose slightly and the mean per-column count increased by half an iteration, without an additional tile step. The largest squared-norm defect in the simplified basis was 8.36 × 10⁻⁷. The QR gap remained below 0.008% across 355 active column/restart comparisons per mode in one sweep. All repeated timed calls and Gram replays reproduced their mode’s solution hashes. These checks show no loss of convergence on the tested field. Longer restarts and other configurations need separate tests.

The highest nominal rate came at batch four. **Batch two minimized elapsed time.** With the shorter restart at four, nominal work per RHS rose from 41.52 to 50.09 TFLOP and refreshes rose from 24 to 72. System-wide swap-out was 2.52 GiB during the two control calls at batch four and 0.01 GiB during the simplified calls. FP64 checking took 3.70 versus 2.65 s/RHS respectively, accounting for about one second of the 5.11 s/RHS time difference. Both reversed-order pairs favored the simplified smoother at all three widths.

See the [stability summary](stability.csv), [basis measurements](L32.gram.csv), [restart residuals](L32.restart.csv), [column iterations](L32.columns.csv) and [solution digests](L32.solutions.csv).

## What changed

Write the odd Schur complement as $S=C_o-K$, with $K=H_{oe}C_e^{-1}H_{eo}$. Both variants take one unit-weight block Jacobi sweep before the coarse correction and one after it. For input $v$, let $z_0=C_o^{-1}v$. The residual sent to restriction simplifies to

$$
v-Sz_0=v-C_o z_0+Kz_0=Kz_0.
$$

After prolongation, write $z_1=z_0+Pe$. The returned correction simplifies to

$$
z_1+C_o^{-1}(v-Sz_1)=C_o^{-1}(v+Kz_1).
$$

The [fine cycle](../../mg_real_tune.hpp) restricts the first two-hop product directly. The [post-solve kernel](../../amg-half/fine16.metal) forms the second sum in FP32 before scaling and converting to half for the odd LDL† solve. Per fine step this removes two odd clover multiplies, two residual differences and a separate post-add dispatch. Both even and odd solves remain. The [two-hop implementation](../../compact_clover.hpp) reuses the original hopping kernels, including two-row reconstruction in the preconditioner and the temporal boundary sign.

The cancellation is exact in real arithmetic. Half rounding changes the preconditioner, particularly where the conventional smoother subtracts nearly equal vectors. The [synthetic block test](identity.py) checks both identities for 48 synthetic inputs with varying source scales and prolonged corrections. Maximum scaled pre/post discrepancies were 1.98 × 10⁻¹⁶ and 3.22 × 10⁻¹⁶ in FP64, and 7.51 × 10⁻⁴ and 1.25 × 10⁻³ in a CPU half/float model. Fused Metal operations may round differently. The field tests check the resulting solver directly.

The two-hop product counts 11,256 nominal FLOPs per odd site and resident RHS, compared with 11,808 for a full Schur application. The two omitted odd multiplies with their combinations save 1,104 FLOPs. Replacing three vector operations by one saves another 48, for **1,152 fewer nominal FLOPs per odd site, resident RHS and fine step** at fixed iteration counts. See [work accounting](../../OPERATOR_WORK.md) and the per-call `L*.work.csv` files. A lower rate can accompany a faster solve.

## Measurement and checks

* The [input manifest](inputs.json) identifies each configuration 1000 field, bridge, action and build. All use ξ₀ = 4.3, ν = 1.265, periodic space and an antiperiodic temporal seam. Volume and mass change together. Each field has a single hierarchy, zero guesses and the same unit-norm Z₄ source prefix starting at tag 20261107. Wider batches add distinct sources.
* Both modes use [single-pass fine FGMRES](../m5-pro-amg-arnoldi/README.md) with four-way dots and adaptive stopping. Only the fine smoother changes. The fine Arnoldi operator and refresh use FP32 with all three gauge rows, the preconditioner uses the [mixed-precision hierarchy](../m5-pro-amg-fast/README.md), and full defect correction uses FP64. Each width runs in one resident tile. Fine restart is 12 for 20³ and 24³. At 32³ the driver releases unused scalar scratch after batch one and uses restart eight for batches one and two, then three for batch four to fit memory. A normal library context retains scalar scratch.
* The [driver](../m5-pro-amg-arnoldi/sweep.mm) runs each pair twice, reversing the order and alternating the first mode across widths. The control is `one` and the simplified variant is `simple`. Time per RHS is the mean of the two complete array-call times divided by width. Rates divide summed nominal work by summed time. The timer includes CPU FP64 checks, copies and updates. It excludes setup, width preparation, source generation, final disk flushes, hashing and independent verification. Both solves use the same hierarchy and prepared workspace. The nominal rate includes padded coarse iterations and inactive lanes. Krylov reductions and CPU work contribute time only. No hardware counters were used.
* [Independent Chroma verification](../../low_memory_verify.cc) evaluates the full residual against the original field for every output, including replays. At each fine restart the driver also compares the QR residual estimate with a refreshed reduced residual. The relative gap is the absolute difference divided by the refreshed norm. The [FP64 Gram calculation](../m5-pro-amg-arnoldi/gram.hpp) reads every component of the stored half Arnoldi columns for every active RHS. These separate replays (`gram=1`) cover all widths on 32³ and width one on 20³ and 24³. They do not enter the timings.
* [Analysis](compare.py) checks the paired order, work totals, per-column iterations, restart records, hashes and diagnostic coverage. [Detailed measurements](comparison.csv) include both timings, per-pair time savings, work per RHS, coarse and fine step counts, and system-wide swap-out deltas summed over the two timed calls. Swap counters cover all applications. Two timings give a check on sensitivity to order and system load. They cannot establish precise confidence intervals.

## Reproduce

Run from `metal-bsr-prototype` on an M5 Pro with the [prepared fields and Chroma verifier](../m5-pro-anisotropic/README.md) and the small test field at `build/field/m5real.bridge`. Choose a fresh output directory. The runner uses temporary mapped spinors and removes them after each field. Allow about 69 GiB for 32³ source and solution files, plus space for inputs, working storage and swap.

```sh
d=results/m5-pro-amg-smoother
export OUT=build/repeat-smoother/logs
bash "$d/build.sh"
python3 -B "$d/identity.py"
bash "$d/check.sh"
caffeinate -is python3 -B "$d/sweep.py" 20 32 24 --out "$OUT"
python3 -B "$d/compare.py" --dir "$OUT"
xcrun swift "$d/plot.swift" "$OUT"
```

For analysis of the committed logs, set `OUT=results/m5-pro-amg-smoother` and run the last two commands. The [API guide](../../../docs/API.md#simplified-fine-smoother) describes the opt-in setting. The [small-field checks](tests/) cover scalar and array solves, odd reduction, reconstruction, mixed sources, budgets and invalid settings.
