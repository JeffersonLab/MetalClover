# A direct coarsest-grid solve for AMG on Apple M5 Pro

**Half-stored cyclic reduction saved 10.1% of the full solve time on the 236 MeV field at batch two.** The mean fell from 40.21 to 36.15 seconds per RHS. The two paired savings were 11.1% and 9.1%. The measured throughput was 1.089 nominal TFLOP/s. The additional setup took 1.51 seconds for 616 MiB of reusable half-stored factors.

I would try half-stored direct factors first for a reusable hierarchy. This path had the lowest mean time in five of six settings. On 20³ at batch eight, FP32 storage edged ahead by 0.025 seconds per RHS, a gap small enough to remeasure. Both direct paths were faster than bottom BiCGStab in both run orders at all six settings. Each comparison covers one gauge configuration, two timings per method and a fixed set of sources. The experimental driver leaves the library defaults unchanged.

![Full solve savings with FP32 and FP16 factor storage, with ranges for the two run orders](comparison.png)

## Complete solves

Cells give mean **seconds per RHS / nominal GFLOP/s**. Each percentage compares FP16 storage to the matched BiCGStab control. The [full table](comparison.csv) includes both samples, individual paired savings, work and verification.

| Field | RHS | BiCGStab | Direct FP32 | Direct FP16 | FP16 time saved |
|---|---:|---:|---:|---:|---:|
| 20³×256, 391 MeV | 1 | 10.930 / 669 | 10.011 / 709 | **9.887 / 718** | 9.5% |
| | 8 | 4.660 / 1,634 | **4.442 / 1,680** | 4.467 / 1,671 | 4.1% |
| 24³×256, 280 MeV | 1 | 16.173 / 715 | 16.043 / 707 | **15.123 / 750** | 6.5% |
| | 6 | 8.634 / 1,403 | 8.396 / 1,425 | **8.212 / 1,457** | 4.9% |
| 32³×256, 236 MeV | 1 | 53.708 / 761 | 51.397 / 756 | **49.298 / 788** | 8.2% |
| | 2 | 40.209 / 1,033 | 36.863 / 1,068 | **36.146 / 1,089** | 10.1% |

## Where the time went

The first three numerical columns are isolated bottom times in **milliseconds per tile**. The last two give fine steps and L1 steps during a full solve. Each L1 step uses one bottom correction. Counts are for a resident tile, including work on any lanes that finish early.

| L | RHS | BiCGStab | Direct FP32 | Direct FP16 | BiCGStab steps | FP16 steps |
|---|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 0.708 | 0.264 | 0.165 | 127 / 1,189 | 127 / 1,150 |
| 20 | 8 | 1.969 | 0.274 | 0.246 | 129 / 1,306 | 130 / 1,283 |
| 24 | 1 | 2.539 | 2.334 | 1.400 | 119 / 802 | 118 / 770 |
| 24 | 6 | 5.272 | 2.582 | 2.092 | 122 / 888 | 122 / 857 |
| 32 | 1 | 3.835 | 4.868 | 2.425 | 181 / 1,185 | 180 / 1,122 |
| 32 | 2 | 4.733 | 4.765 | 2.430 | 183 / 1,221 | 182 / 1,147 |

The direct correction changed both the cost of each bottom visit and the convergence of L1. On 32³ at width two, the half-stored application took about half as long and L1 needed 74 fewer steps. FP32 and FP16 took identical step counts on this field. At width one, isolated FP32 direct took longer than BiCGStab, yet the complete FP32 solve was 4.3% faster. The isolated probe uses a different RHS and GPU scheduling from the full run. Multiplying its timings by the number of visits gives only an estimate of time in the bottom solver.

## Setup and storage

| L | Complex unknowns | T × s | Hierarchy (s) | FP32 factor (s) | Extra pack (s) | FP32 / FP16 factors (MiB) | Full dense FP32 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8,192 | 64 × 128 | 162.27 | 0.012 | 0.002 | 39.25 / 19.625 | 512 |
| 24 | 16,384 | 16 × 1,024 | 284.81 | 0.781 | 0.020 | 592 / 296 | 2,048 |
| 32 | 32,768 | 32 × 1,024 | 639.82 | 1.473 | 0.039 | 1,232 / 616 | 8,192 |

At the measured means, the time saved in one tile exceeds the extra factorization and packing time for FP16 in every tested setting. At 236 MeV and batch two, one tile saves 8.13 seconds before the 1.51-second cost of preparing factors. This comparison excludes pipeline compilation, workspace preparation and the common hierarchy build. Rebuild the factors whenever the projected matrix changes.

System-wide swap-out stayed at zero in the timing windows except for the last two calls on 32³, which recorded about 1.7 and 47.6 MiB. The OS counters do not attribute the pages to a process. The largest recorded Metal allocations with both factor sets resident were 19.61, 28.19 and 23.92 GiB on the respective fields.

## Accuracy and repeatability

Independent Chroma FP64 verification against the original gauge field passed for **all 114 output columns**. The largest relative residual was 4.963×10⁻¹³. All columns took five FP64 outer corrections. The 114 measurements cover 16 distinct field/source pairs across three methods, two widths and two run orders. Each repeated solution was bitwise identical for the same method, field, width and tag. All 38 control outputs matched the corresponding solution hashes in the earlier smoother sweep.

| Field | Verified columns | Worst full residual, BiCGStab | Direct FP32 | Direct FP16 | Largest FP16 bottom probe residual |
|---|---:|---:|---:|---:|---:|
| 391 MeV | 54 | 4.79×10⁻¹³ | 4.92×10⁻¹³ | 4.92×10⁻¹³ | 3.40×10⁻⁴ |
| 280 MeV | 42 | 4.86×10⁻¹³ | 4.72×10⁻¹³ | 4.72×10⁻¹³ | 3.62×10⁻⁴ |
| 236 MeV | 18 | 4.96×10⁻¹³ | 4.85×10⁻¹³ | 4.85×10⁻¹³ | 3.90×10⁻⁴ |

At 236 MeV the largest isolated bottom residuals were 8.57×10⁻² for BiCGStab, 1.95×10⁻⁶ for direct FP32 and 3.90×10⁻⁴ for direct FP16. The largest residual measured on the final actual half-stored bottom correction was 4.69×10⁻⁴. Direct refers to the elimination algorithm. The rounded factors produce an approximate correction. The independent check on the full system remains essential.

These tests cover a power-of-two number of time slices with only nearest-slice couplings. The algorithm pivots within a slice and within the final pair. An invertible matrix may have a singular or poorly conditioned intermediate slice. The prototype stops on factorization failures. For production use, retain BiCGStab as a fallback and test more gauge configurations before changing the default.

## One node, one GPU

The prior smoother sweep and this experiment use one Apple M5 Pro with 64 GiB of unified memory and 18 logical CPUs. MetalClover sets [eight host workers](../../metalclover_api.mm#L840). It [partitions loops with Grand Central Dispatch](../../solve_common.hpp#L18). The runtime schedules those pieces and the number of active OS threads changes as CPU and GPU phases alternate. [Once-per-second snapshots](L20.setup-threads.csv) of this experiment during 20³ setup reached eight runnable threads. The previous sweep used the same worker setting. It has no OS thread trace.

The solver uses [one Metal device and one command queue](../../bsr_common.hpp#L320). Metal dispatches the kernels directly. There is no OpenMP offload or MPI domain decomposition. The launcher sets VECLIB_MAXIMUM_THREADS=1 to limit Accelerate threading. It sets OMP_NUM_THREADS=12 for the separate QDP++/Chroma program, which runs after the GPU process exits. The [verifier log](L32-c1.native.log) records 12 OpenMP threads and a single node.

## Replacing the bottom solve

Only the L2 solve in the L1 preconditioner changes. The production control performs block-diagonally preconditioned BiCGStab, with a relative target of 0.1 and a cap of 4, 4 or 8 iterations. The bottom probe reports the *unpreconditioned* residual. Above it, L1 still uses restarted FGMRES(8) with up to 32 steps and an inexact stopping target of 0.1. The fine solver still uses single-pass Arnoldi, half storage and FP32 arithmetic. The full FP64 defect correction requires a relative residual at most 10⁻¹².

The coarsest projected matrix has 16 complex components per site. Group all spatial sites in each time slice. Every block then lies on the diagonal, on one neighboring time slice or on the wrap between the first and last slices. The constructor checks this property. It reads the same half-packed sparse matrix used by the iterative path. This preserves the original spatially periodic and temporally antiperiodic links. No extra boundary phase is applied.

1. [Factor once on the host](factors.hpp) in complex FP32. At each stage, eliminate all odd slices in parallel. For an odd slice $o$, compute $B_o=A_{oo}^{-1}$ with pivoted LAPACK LU and inversion. For the retained even slices form the Schur complement $A_{EE}-A_{EO} B A_{OE}$, where $B$ is the block diagonal of odd-slice inverses. Continue until two slices remain. Sum both paths to their shared neighbor and invert the coupled two-slice matrix.
2. [Prepare shared Metal buffers](device.hpp) for all the reduction and back-substitution weights. The FP16 variant rounds these weights once, after the FP32 factorization. We timed the conversion separately.
3. [Apply on the GPU](reduce.metal) with each tile of right-hand sides. Reduce $b_E$ to $b_E-A_{EO}B b_O$, solve the two-slice system and recover $x_O=B b_O-B A_{OE}x_E$ in reverse order. One SIMD group processes an output row across the tile. Both paths use FP32 vectors, products and sums. All stages share the existing preconditioner command encoder. The CPU does no triangular solves during the iterations.

For $T$ time slices of $s$ complex unknowns, the storage is $(5T-6)s^2$ complex weights. Each eliminated slice contributes five dense blocks, and the final pair contributes four. A dense inverse of the whole matrix would take $(Ts)^2$ complex weights. The two larger fields have eight times as many unknowns per time slice as 20³. That increases the size of every dense block by a factor of 64.

## Measurement protocol

* The [driver](direct.mm) uses the same anisotropic cfg1000 inputs, blocks, restart lengths and seeds as the [coarse-smoother study](../m5-pro-amg-coarse/README.md). For each field we fixed the smoother and batch at that study's fastest observed combination and also measured one RHS with the same smoother. Both grids use simplified smoothing on 20³. Only the fine grid uses it on 24³ and 32³. Gauge storage retains all three rows.
* There is one shared hierarchy per field. The six calls at each width run the three variants once and then in reverse order. The first order is BiCGStab, FP32, FP16 for scalar solves and FP16, BiCGStab, FP32 for batches. Each tile uses the same prefix of normalized Z4 sources starting at tag 20261107. The time per RHS includes host FP64 corrections and residuals. It excludes input generation, hierarchy setup, extra factorization, pipeline and workspace preparation, independent verification and isolated probes.
* Rates divide summed nominal operator work by summed solve time. The nominal work convention counts applied matrices, transfers and selected local operations, including padded slots for BiCGStab. A direct bottom application counts $8(5T-6)s^2+2(T-2)s$ FLOPs per RHS. Rates exclude Krylov scalar work and host verification and are estimates from dispatch counts. Compare time to a verified solution first, since the algorithms perform different amounts of work.
* The isolated test uses fixed independent Z4 bottom inputs starting at tag 20261207. After warm-up, six trials rotate the mode order. Each trial times four applications in one command buffer. The table reports median GPU milliseconds per application for the whole tile, using Metal timestamps. The CPU evaluates the worst per-column $\|b-A_2x\|_2/\|b\|_2$ in FP64 against the packed matrix. The separate last-bottom residual in the CSV samples the last application in each full solve. These probes do not bound all intermediate residuals.
* [Analysis](analyze.py) checks the solution hashes, work counts, repeated steps, timing denominators and [independent Chroma](../../low_memory_verify.cc) FP64 results. The harness retains BiCGStab scratch and both factor formats for every method. Metal allocation is therefore the common comparison footprint. Reported factor storage counts reusable weights alone and excludes transient CPU setup arrays and GPU RHS buffers.

## Reproduction

Run from `metal-bsr-prototype` on the M5 Pro with the [prepared fields and native verifier](../m5-pro-anisotropic/README.md). Use an empty output directory. The launcher releases temporary mapped files after each field. Allow about 32 GiB of scratch in addition to inputs and any system swap.

```sh
d=results/m5-pro-amg-direct
out=build/repeat-direct
bash "$d/build.sh" synthetic
VECLIB_MAXIMUM_THREADS=1 build/m5-amg-direct/synthetic
xcrun -sdk macosx metal -std=metal3.0 -c "$d/reduce.metal" -o build/m5-amg-direct/reduce.air
bash "$d/build.sh"
caffeinate -is python3 -B "$d/run_direct.py" 20 24 32 --out "$out"
python3 -B "$d/analyze.py" --dir "$out"
xcrun swift "$d/plot.swift" "$out"
```

Run `python3 -B results/m5-pro-amg-direct/analyze.py` to regenerate [comparison.csv](comparison.csv) from the supplied logs. Run `xcrun swift results/m5-pro-amg-direct/plot.swift` to redraw the figure. The [synthetic tests](synthetic.mm) cover complex cyclic matrices with asymmetric couplings at 2 through 64 time slices, singular diagonal blocks, nonfinite values and out-of-band couplings. Their largest [measured relative residual](synthetic.log) is 3.56×10⁻⁷.
