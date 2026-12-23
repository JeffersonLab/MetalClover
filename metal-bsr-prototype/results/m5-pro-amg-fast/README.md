# Half-precision AMG on Apple M5 Pro

**The M5 Pro averaged 1.250 nominal TFLOP/s at 7.01 s per RHS over two eight-source calls on 20³×256.** The library reached 1.094 TFLOP/s on 24³ with six RHS. On 32³ a separate four-RHS experiment reached 1.024 TFLOP/s with a shorter restart and a smaller workspace. Half storage of the coefficients and fine Krylov bases paid off more consistently than half arithmetic. All 127 solutions in the scalar, matched and follow-up experiments passed the original Chroma operator check at 10⁻¹².

[All follow-up timings and rates by batch size](throughput.csv) · [AMG algorithm and precision by level](../m5-pro-amg-precision/algorithm.md) · [Enable the library option](#using-the-library-and-repeating-the-runs)

## Matched full-system solves

Each row compares the same sources and the same three-level hierarchy, with a zero initial guess and a relative residual target of 10⁻¹². The timer includes the CPU FP64 refinement and residual checks. Setup and the variant-specific workspace are charged separately in this comparison. Rates use the nominal operator convention described below.

| Lattice | mπ (MeV) | Resident RHS | Stock s/RHS | Stock GFLOP/s | Mixed s/RHS | Mixed GFLOP/s | Time saved | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³×256 | 391 | 4 | 13.459 | 647.0 | 7.922 | **1,091.2** | 41.1% | 1.70× |
| 24³×256 | 280 | 4 | 21.841 | 632.3 | 12.702 | **1,087.6** | 41.8% | 1.72× |
| 32³×256 | 236 | 2 | 121.371 | 394.2 | 73.818 | **648.9** | 39.2% | 1.64× |

All **68** screened solutions passed a separate run of the original Chroma full FP64 operator. The largest relative residual was **2.185 × 10⁻¹⁴**. All ten stock solution hashes matched the earlier batch study. Each mixed solve needed five FP64 corrections. The mixed runs changed the nominal work per RHS by −0.73%, +0.03% and +0.12% in increasing volume order.

Shared setup took 175.3 s on 20³ and 680.6 s on 32³. The Mac slept during both 24³ hierarchy builds. Their logged wall times (564.1 s in the screen and 1,197.8 s in the library sweep) include sleep and are unsuitable for estimating setup cost. The macOS power log shows no sleep within the timed solves. To estimate the average cost of a job on a fresh hierarchy, divide setup by the total number of sources and add solve time plus any [workspace cost](summary.csv) per source.

On 32³, system-wide [swap activity](L32-w2.vm.txt) increased by about 24.4 GiB of swap-outs during the run. CPU FP64 residual time fell from 20.90 s to 10.68 s across the two RHS. The 39.2% reduction includes this change in memory behavior. The 20³ and 24³ screens recorded zero swap-outs.

## Which changes helped

The 20³×256 test varies the kernels and precision at a fixed batch of four. Steps through `tile` are cumulative. The final rows branch from the named controls so half storage and half arithmetic can be compared separately.

| Mode | Change from the indicated reference | s/RHS | GFLOP/s |
|---|---|---:|---:|
| `stock` | Original M5 block LDL† solver | 13.459 | 647.0 |
| `fp32` | Group three output colors per thread, interleave dot products and parallelize final reductions | 10.861 | 801.7 |
| `coarse` | Store both transfers, both coarse matrices and coarse inverse diagonals in half | 9.424 | 916.5 |
| `tile` | Compute two coarse rows and two RHS per thread | 9.293 | 929.3 |
| `store18` | Add half storage for all three fine link rows and clover factors in the V-cycle | 8.862 | 974.5 |
| `store12` | Reconstruct the last link row in `store18` | 8.878 | 972.8 |
| `math12` | Add half fine-grid V-cycle arithmetic to `store12` | 8.631 | 1,000.7 |
| `basis12` | Store the fine Krylov bases in scaled half starting from `store12` | 8.008 | 1,079.3 |
| `mixed` | Combine the half bases of `basis12` with the fine arithmetic of `math12` | **7.922** | **1,091.2** |

The FP32 kernel changes alone saved 19.3% of the stock time. Packing coarse coefficients and transfer weights saved another 13.2% relative to the tuned FP32 implementation. Compressing the two fine Krylov bases saved 9.8% relative to `store12`. The extra half arithmetic saved just 1.1% relative to `basis12`. The `math12` result alone falls below 1 TFLOP/s when its workspace setup is included.

### Does reconstructing the third row help?

Compare `basis18` and `basis12` to isolate the gauge representation with the same half bases and FP32 products. The final column enables actual half arithmetic in the fine V-cycle. The table entries give seconds per RHS and nominal GFLOP/s.

| Lattice | Three rows in half | Two rows in half | Two rows plus half arithmetic |
|---|---:|---:|---:|
| 24³×256 | 12.905 / 1,070.5 | **12.596 / 1,098.0** | 12.702 / 1,087.6 |
| 32³×256 | 80.915 / 590.4 | 76.161 / 631.7 | **73.818 / 648.9** |

On 20³ the analogous `store18` and `store12` pair with full FP32 bases differed by only 0.2%. With compressed bases, reconstructing the third row saved 2.4% on 24³ and 5.9% on 32³. Adding half arithmetic to that version cost 0.8% on 24³ and saved 3.1% on 32³. Timing differences of a few percent need repeats. Each variant in this screen ran once per field, with stock first.

A second, [single-RHS experiment](../m5-pro-amg-precision/summary.csv) on 20³ used two sources in opposite variant orders. Reconstruction alone in FP32 gave 25.38 versus 25.97 s/RHS. With three-row links, FP16 coefficient storage on all levels gave 18.19 s/RHS and 464 GFLOP/s. Half products on **both fine and coarse grids** gave 18.12 s/RHS and 466 GFLOP/s. Most of the gain came from reducing data traffic. The timings alone cannot establish the hardware bottleneck.

## Library performance at different batch sizes

The [public C API driver](public.cc) used an independently built M5 dynamic library and one reusable hierarchy per field. The API timer includes allocating the batch workspace, the full residual and the host update. All solution guesses start from zero on every call. The first two widths on 20³ use one call each. Widths four and eight use two calls each, with rates computed from total work divided by total time.

| Lattice | Resident RHS | Individual calls (s/RHS) | Mean s/RHS | GFLOP/s |
|---|---:|---:|---:|---:|
| 20³×256 | 1 | 14.897 | 14.897 | 565.7 |
| 20³×256 | 2 | 10.565 | 10.565 | 813.7 |
| 20³×256 | 4 | 8.268, 7.996 | 8.132 | 1,062.9 |
| 20³×256 | 8 | 7.038, 6.987 | **7.013** | **1,249.6** |
| 24³×256 | 4 | 12.753 | 12.753 | 1,083.2 |
| 24³×256 | 6 | 12.651 | **12.651** | **1,093.9** |
| 24³×256 | 8 | 13.170 | 13.170 | 1,054.6 |

On 20³, eight RHS cut time per source by 52.9% relative to one and 13.8% relative to four. The first eight-RHS call included 0.196 s of workspace allocation. With 182.23 s of one-time setup, that first batch alone would cost **29.82 s/RHS** from a cold start. All 27 [saved solutions](public/L20.solutions.csv) passed Chroma, with identical hashes for each repeated source across every width, including both calls matching the mixed four-RHS screen.

On 24³, widths four and six were within 0.8% on single calls. Width eight was 4.1% slower per RHS than six. The eight-RHS call spent 1.06 s per source on the CPU residual, versus 0.76 at width six. All 18 [24³ solutions](public/L24.solutions.csv) passed. Hashes were again identical for shared sources across widths and for the mixed four-RHS screen.

The [small-field API checks](public/checks/contract-10.log) also cover scalar and batched full and odd systems, exact and zero cases, mixed scales and iteration budgets. They passed in [stock mode](public/checks/contract-00.log) and [with additional FP32 link compression](public/checks/contract-11.log).

## How 32³ passed 1 TFLOP/s

The follow-up [fixed-width benchmark](fixed/summary.csv) uses the integrated kernels and the same array solver, with internal access to retire idle scalar buffers. It differs from the public library driver in that respect. It built the hierarchy once in 650.48 s using the original setup options. The two-RHS solutions matched the [screening hashes](fixed/L32.solutions.csv) exactly. Increasing width and shortening the fine restart together kept the sampled allocation below the earlier two-RHS screen.

| RHS | Fine restart | Metal GiB after solve | Mean fine iterations | TFLOP/RHS | s/RHS | GFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 22.12 | 205.50 | 47.900 | 59.623 | 803.4 |
| 4 | 3 | 27.28 | 232.75 | 57.446 | 56.090 | **1,024.2** |

**The four-RHS solve saved 5.9% per source.** The rate rose by 27.5% partly because nominal work per RHS rose by 19.9%. Holding the two-RHS work count fixed would give 854 GFLOP/s at the four-RHS time. This is a sensitivity comparison across different batch sizes and restart lengths. The second batch includes two extra sources. The measured rate narrowly exceeded the target on a single call, with no claim of a hardware-counter result. Both [two-RHS](fixed/L32-c1.native.csv) and [four-RHS](fixed/L32-c2.native.csv) Chroma checks passed, with the worst residual at 2.19 × 10⁻¹⁴. [System-wide swap-outs](fixed/L32.vm.txt) rose by 2.12 GiB over the run. A normal library context keeps scalar buffers and may require more memory.

## Precision and boundary conditions

The [algorithm writeup](../m5-pro-amg-precision/algorithm.md) covers the hierarchy, odd Schur complement, smoothers, inner tolerances and precision at every level. [The library](../../amg_half.hpp) implements the `mixed` variant.

* **FP64** on the CPU for full-system defect correction, accumulated solutions, stopping tests and the small GMRES QR problems. Hierarchy setup retains its original precision.
* **FP32** for the fine FGMRES matrix product and residual refresh, dot products, vector updates, coarse products and bottom BiCGStab. AMG is a right preconditioner to FGMRES. The two levels of FGMRES can use different numbers of coarse steps for different directions.
* **FP16** for the fine V-cycle link and clover coefficients and their local arithmetic, with FP32 sums over hopping contributions. Both coarse matrices, both transfers and both coarse diagonal inverses use FP16 storage with FP32 arithmetic. The [fine Arnoldi and preconditioned bases](../../amg-half/krylov.metal) use scaled FP16. The fine Schur product sees the same rounded direction used in the GMRES update. A fixed scale of 256 improves small-component range and can overflow for sufficiently large intermediates.

The gauge compression follows the supplied QUDA paper, *Parallelizing the QUDA Library for Multi-GPU Calculations in Lattice Quantum Chromodynamics*, arXiv:1011.0024v1, “Gauge field compression”. A link in the fine preconditioner takes 24 bytes for 12 half reals, down from 36 for all three rows in half or 72 in FP32. The original FP64 field and separate FP32 fine operator are still present.

For a temporal antiperiodic boundary, the cross product of two rows of −U gives the same result as for U. The [packer](../../gauge12.hpp) checks all links and removes an embedded seam sign. The [hop](../../amg-half/hop.metal) forms the conjugated cross product first and applies the sign once, including backward wraps. Spatial hops use periodic boundaries and weight ν/ξ₀. The implementation accepts periodic time, an explicit antiperiodic flag, or a uniform sign already applied to the temporal seam. Double application and unsupported phases are rejected. [36 directed FP32 hopping probes](../m5-pro-gauge12/test_bc.log) exercised all three conventions. These physical solves used antiperiodic time.

## Counting work and checking the answers

The rate is the solver's nominal dispatched operator work divided by elapsed solve time. It counts fine Schur and checkerboard operations, coarse block products and local inverses, transfers and selected local vector operations. The convention includes padded lanes and fixed bottom iteration slots. It gives no bonus for reconstructing links, converting precision or executing Krylov reductions. FP64 host work contributes to time. These are nominal solver rates. Hardware utilization and peak FP16 throughput were not measured.

[The analysis](analyze.py) checks operation categories and independently recomputes fine work as (volume / 2) × width × (11,808 × Schur dispatches + 11,760 × refinement dispatches). As a sensitivity test it also charges workspace preparation and subtracts an upper bound on **all** bottom BSR products subject to masking, including active products. Each projected row has at most 33 blocks, from the diagonal, 8 faces and 24 two-direction neighbors. Each bottom slot can apply that matrix twice. The resulting mixed rates are 1.038 TFLOP/s on 20³ and 1.042 TFLOP/s on 24³. This check isolates bottom masking and does not remove every source of batched overhead.

The [benchmark](fast.mm) releases idle scalar vectors and constructs one variant at a time. Metal allocations in the screening CSV can include copies of coefficients and temporary packing buffers. The library reuses scratch across stages and prepares normalized residuals one column at a time. Its timer includes width-specific workspace allocation. Neither timer includes generating sources, saving spinors or the separate [Chroma verification](../../low_memory_verify.cc).

[Screening CSV](summary.csv) · [Screening build and inputs](inputs.json) · [Library CSV](public/summary.csv) · [Library build and inputs](public/inputs.json) · [Action and lattice details](../m5-pro-anisotropic/README.md)

The largest independently measured relative residual across the 127 solves was 2.19 × 10⁻¹⁴. The native per-source checks and SHA-256 hashes are saved alongside the timing records. The temporary FP64 spinors were removed after checking their sizes, residuals and hashes, releasing 73.6 GiB.

The screening binary was built before integrating the library option. The manifests identify the two builds. The underlying fields are the supplied configuration 1000 LIME files. Pion masses are labels supplied as proxies for conditioning. The columns use unit-norm Z₄ sources starting at tag 20261107. Each field uses the [same aggregate geometry and solver parameters](../m5-pro-amg-precision/algorithm.md#setup-on-these-fields) as the earlier study unless stated otherwise.

## Using the library and repeating the runs

From the project root build the M5 library and set these variables for applications that create a `METALCLOVER_MG` context. Leave the half flag unset or set it to zero for the original solver.

```sh
make -C metal-bsr-prototype M5=1 library
export METALCLOVER_AMG_HALF=1
export METALCLOVER_BLOCK_LDL=1
export METALCLOVER_GAUGE12=0
```

The half preconditioner reconstructs the third row automatically. The separate `GAUGE12` flag controls compression of the FP32 operator. Use `metalclover_set_rhs_batch` and `metalclover_solve_full_array` to batch independent right-hand sides. Reuse the context across calls to amortize setup. See [API details](../../../docs/API.md#mixed-precision-amg-on-apple-m5).

Reproduction uses the prepared Chroma bridges, matching XML and native verifier described in the [input study](../m5-pro-anisotropic/README.md). Run from `metal-bsr-prototype` with fresh scratch and output directories. The scripts save large FP64 spinors until verification and hashing are complete.

```sh
d=results/m5-pro-amg-fast
root=build/repeat-amg-half
bash "$d/build.sh"
export SCRATCH="$root/screen" OUT="$root/screen/logs"
bash "$d/run.sh" 20 4 stock fp32 coarse tile store18 store12 math12 basis12 mixed
bash "$d/run.sh" 24 4 stock fp32 tile basis18 basis12 mixed
bash "$d/run.sh" 32 2 stock basis18 basis12 mixed
python3 -B "$d/analyze.py" --dir "$OUT" --hash "$SCRATCH"

bash "$d/build_public.sh"
export SCRATCH="$root/public" OUT="$root/public/logs"
bash "$d/check_api.sh"
bash "$d/public.sh" 20 1 2 4 4 8 8
bash "$d/public.sh" 24 4 6 8
python3 -B "$d/verify_public.py" --dir "$OUT" --screen "$root/screen/logs" --hash "$SCRATCH"

export SCRATCH="$root/fixed" OUT="$root/fixed/logs"
FIXED32=1 bash "$d/public.sh" 32 2 4
python3 -B "$d/verify_public.py" --dir "$OUT" --screen "$root/screen/logs" --hash "$SCRATCH"
```
