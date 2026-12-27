# Testing the direct AMG bottom solve on 236 MeV configurations

**The FP16 direct bottom solver converged on all ten 32³ × 256 configurations tested.** The [five-field follow-up](balanced/README.md) used two physical source times per configuration and rotated the order of the timed solves. FP16 reduced mean time per RHS from 40.76 to 37.64 seconds relative to bottom BiCGStab and finished faster in all 15 paired rounds. The prototype leaves the production solver unchanged.

Across ten fields, one diagnostic replay per field covered 10,817 coarsest applications. The worst relative residual of a bottom correction was 7.12×10⁻⁴ on 1080a. The largest independent FP64 Chroma residual for FP16 direct was 5.00×10⁻¹³ on 1080b against a 10⁻¹² target. Field 1040a remained the hardest by direct L1 iteration count at 1,323 steps. The [initial](stability.csv) and [follow-up](balanced/stability.csv) tables both include 1080a, which we counted only once.

## Initial study and control

Every column took five FP64 outer corrections. In this initial study, the largest independent Chroma relative residual across all three bottom methods was 4.974×10⁻¹³ at a tolerance of 10⁻¹².

We tested one batch of two right-hand sides per field on one Apple M5 Pro. Field 1000b repeats the [prior study's dense Z4 sources](../m5-pro-amg-direct/README.md). The other three fields use physical sources from both light databases. This covers eight distinct new field/source pairs, with three bottom solvers per pair. We also ran a control on 1000a while the files arrived. The following sections describe this first set of measurements.

## Stability at the lightest mass

The middle columns give fine / L1 steps for a two-RHS tile. FP32 and FP16 direct produced identical step counts on all four fields. The last two columns show the worst bottom and full residuals for the **half-stored** method.

| Gauge | Source times | BiCGStab steps | Direct steps | Worst bottom | Worst full FP64 |
|---|---|---:|---:|---:|---:|
| 1000b | Dense Z4 | 152 / 934 | 150 / 892 | 5.89×10⁻⁴ | 4.71×10⁻¹³ |
| 1020b | 3, 35 | 152 / 951 | 151 / 904 | 6.38×10⁻⁴ | 4.97×10⁻¹³ |
| 1040a | 86, 118 | 213 / 1,472 | 210 / 1,323 | 6.11×10⁻⁴ | 4.82×10⁻¹³ |
| 1080a | 252, 28 | 186 / 1,278 | 185 / 1,193 | 7.12×10⁻⁴ | 4.51×10⁻¹³ |

1040a took the most iterations and had the largest fine basis overlap. Its direct correction saved 149 L1 steps, or 10.1%. The fields share a pion mass and action, but the iteration counts vary substantially. This experiment measures convergence on particular sources. It does not estimate matrix condition numbers.

![All actual coarsest residuals on four 236 MeV configurations](stability.png)

The traces cover **4,312 actual applications** in one untimed FP16 replay on each new field. Every point is the worse of the two relative residuals, evaluated in FP64 against the original half-packed L2 matrix. On all four fields the largest residual occurred on the first bottom visit of a fine FGMRES cycle. The median residual at cycle starts ranged from 5.73×10⁻⁴ to 5.87×10⁻⁴, compared with 4.71×10⁻⁴ to 4.85×10⁻⁴ on the other visits. The peaks recur throughout the solve without sustained growth. Only the initial L1 solve of 1080a needed a second L1 restart cycle.

The [diagnostic checks](stability.csv) use the complete stored bases in both levels. The largest absolute normalized overlap between distinct basis vectors was 2.94×10⁻⁵ in single-pass fine Arnoldi and 1.25×10⁻⁷ in two-pass L1 Arnoldi. The largest relative difference between the QR estimate and the explicitly refreshed residual was 9.51×10⁻⁵ on the fine grid and 1.36×10⁻⁶ on L1.

## Propagator checks

The filenames use source offsets. We read absolute times from the database metadata and verified the selected keys. Each physical RHS uses eigenvector 0 at its source time, embedded in source spin 0. For each source we compared the sink-vector-0 projection in all four sink spins at separations 0, 1, 8 and 32. These are 96 distinct complex entries across the three new physical-source configurations, a small sample of the n384 matrices.

| Gauge | Relative difference from archive, first source | Second source | Largest FP16 vs BiCGStab difference |
|---|---:|---:|---:|
| 1020b | 1.71×10⁻⁶ | 2.32×10⁻⁶ | 2.74×10⁻¹⁴ |
| 1040a | 5.35×10⁻⁶ | 6.36×10⁻⁶ | 6.16×10⁻¹⁴ |
| 1080a | 3.37×10⁻⁶ | 3.01×10⁻⁶ | 1.39×10⁻¹⁴ |

All differences use the relative 2-norm over the sampled complex entries per source. The three bottom methods show the same discrepancy from the archived data to the precision shown. One should distinguish agreement with historical production data from the FP64 residual against the full Chroma operator. These measurements do not isolate the origin of the archive discrepancy.

**Temporal boundary check.** On 1080a the source at 252 reaches time 4 at separation 8 and time 28 at separation 32. Without any extra rephasing, the largest absolute differences across all four sink spins were 6.30×10⁻⁷ and 9.38×10⁻⁷ respectively. See the [projected values](1080a/cr16.projected.csv). A wrong overall sign across the boundary would produce a much larger difference.

## First timing sweep

Cells give mean **seconds per RHS / nominal GFLOP/s**. The percentages compare the mean FP16 time with the matched BiCGStab control. These times include full FP64 corrections and exclude setup, projections, independent verification and the diagnostic replay.

| Gauge | BiCGStab | Direct FP32 | Direct FP16 | FP16 time saved |
|---|---:|---:|---:|---:|
| 1000b | 42.08 / 804 | 47.03 / 683 | 41.57 / 772 | 1.2% |
| 1020b | 31.83 / 1,069 | 29.73 / 1,090 | 33.21 / 976 | −4.3% |
| 1040a | 59.37 / 823 | 55.40 / 819 | 57.79 / 785 | 2.7% |
| 1080a | 43.32 / 984 | 37.30 / 1,080 | 43.07 / 936 | 0.6% |

Use the [individual samples](comparison.csv) to evaluate these differences. The initial ordering was FP16, BiCGStab, FP32, FP32, BiCGStab, FP16. On 1000b the measurements overlapped file transfers. Across all four new fields the system swapped pages out during at least one timed FP16 run. The first FP16 sample always included the first full solve. The last always ran after full solutions had begun accumulating in memory for verification. The resulting bias makes the small time differences difficult to interpret.

## Warmed repeat with rotated run order on 1080a

We repeated the temporal-wrap case with a fresh hierarchy, discarded one full warm-up solve from timing and rotated each method through first, second and third positions. We delayed retaining solutions for Chroma until three separate verification calls at the end. The diagnostic replay was the last verification call. This isolates the nine timings from the accumulated memory cost of retaining prior solutions.

| Bottom method | Round 1 s/RHS | Round 2 | Round 3 | Median | Mean | Nominal GFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| BiCGStab | 51.95 | 63.32 | 55.22 | 55.22 | 56.83 | 750 |
| Direct FP32 | 49.08 | 47.60 | 56.32 | 49.08 | 51.00 | 790 |
| Direct FP16 | 45.03 | 46.39 | 54.96 | 46.39 | 48.80 | 826 |

The independent Chroma checks passed again. The full solution hashes, all 1,193 FP16 bottom residuals and the recorded QR and refreshed residual traces matched the initial 1080a run exactly.

**FP16 finished first in all three rounds.** It reduced mean time per RHS by 14.1% relative to BiCGStab and by 4.3% relative to FP32. Compare methods within the same run. The [warmed repeat](balanced/comparison.csv) ran more slowly overall than the [initial sweep](comparison.csv), and the three paired savings relative to BiCGStab ranged from 0.46% to 26.74%. In round two, BiCGStab spent 15.90 seconds per batch on host residual checks, versus 3.91 seconds in round one. The [system counters](balanced/1080a/vm.csv) recorded 1,503 MiB of swap-out during the second BiCGStab timing and 2,016 MiB during the third FP16 timing. The counters do not identify the process responsible. These measurements support testing FP16 as an option while retaining BiCGStab as a fallback. They do not establish a general speedup for the ensemble.

## Inputs and methods

* The [inventory](inventory.csv) covers all ten configurations. The gauge files are 2,415,945,160 to 2,415,947,120 bytes, with variable-length XML records. The [reader](prepare.py) checks record extents, geometry, light-quark action and boundary conditions. The [inventory script](inventory.py) recomputes both SciDAC checksum words from every gauge site and verifies unique SHA-256 digests. For the other large files we checked the MOD index and CRCs on the eigenvector slices used, and sampled the expected entries from both n384 SDBs. This is a partial integrity check on the eigenvectors and propagators.
* The [action](../m5-pro-anisotropic/L32.action.xml) has mass −0.0860, ξ₀ = 4.3, ν = 1.265, spatial and temporal clover coefficients 1.58932722549812 and 0.902783591772098, and two spatial stout steps with ρ = 0.14. The GPU and Chroma apply spatially periodic and temporally antiperiodic boundaries. Each gauge has a fresh hierarchy, reused across all three methods. Only the coarsest solve changes.
* [Block cyclic reduction](../m5-pro-amg-direct/README.md) factors the 32,768-component projected matrix in FP32. The FP16 option stores the resulting weights in half precision, with FP32 arithmetic on Metal. The comparison uses eight masked bottom BiCGStab iterations at most. The fine grid uses the simplified smoother and single-pass Arnoldi with restart eight. L1 uses the standard smoother and two-pass Arnoldi. On the host MetalClover schedules eight GCD work partitions, and Accelerate is limited to one thread. The native Chroma stages use 12 OpenMP threads.
* The [in-memory runner](run_stream.py) uses the native [QIO reader and Chroma verifier](stream.cc). It holds only the required copies of unique solutions and saves selected sink slices to temporary sparse files for [projection](peram.py). The input files remain read-only. Each distinct full solution is independently checked with Chroma's FP64 UnprecCloverLinOp. We compare hashes for all repeats, including the extra FP16 stability replay. Each of the four new fields has six distinct solver/source combinations checked this way. All references to the coarsest residual in the stability table refer to actual corrections. The separate synthetic bottom probe times in the CSV are medians of six Metal measurements on fixed Z4 input tiles.
* Timing rates divide nominal dispatch work by the full solve time. This counts padded slots in iterative BiCGStab. The direct method performs different work and typically needs fewer applications. Time per verified RHS is the primary performance measure.
* On the **1000a control**, the second complete forward database was still transferring. We used the diagonal light database at time 208 for the equal-time check, with the forward database at 176. The [file-backed runner](run860.py) and [standalone Chroma verifier](verify.cc) checked all 14 returned columns at 10⁻¹². This control had substantial paging and is excluded from the four-field summary.

## Reproduction

Run from `metal-bsr-prototype` on the M5 Pro with the native FP64 Chroma and FileDB installations. The scripts use the same dependencies as the [prior 32³ measurements](../m5-pro-anisotropic/README.md). Adjust `FILEDB_ROOT`, `CHROMA_SOURCE` and `CHROMA_CONFIG` if needed. Input paths default to `~/Downloads/download/prop_tests`. Choose a fresh output directory.

```sh
d=results/m5-pro-amg-860
out=build/repeat-860
mkdir -p "$out"
bash "$d/build_solver.sh"
bash "$d/build_stream.sh"
python3 -B "$d/inventory.py" --output "$out/inventory.csv"
caffeinate -is python3 -B "$d/run_stream.py" 1000b --kind z4 --out "$out"
caffeinate -is python3 -B "$d/run_stream.py" 1080a 1020b 1040a --out "$out"
caffeinate -is python3 -B "$d/run_stream.py" 1080a --balanced --out "$out/balanced"
python3 -B "$d/analyze860.py" --dir "$out"
python3 -B "$d/analyze860.py" --dir "$out/balanced"
xcrun swift "$d/plot.swift" "$out"
```

Use `out=results/m5-pro-amg-860` for the last three commands to analyze the recorded data. To reproduce the separate 1000a control with its original storage method, build the direct driver and standalone verifier with `bash results/m5-pro-amg-direct/build.sh` and `bash "$d/build_verify.sh"`, then run `caffeinate -is python3 -B "$d/run860.py" 1000a --kind diagonal --out "$out"` against a new output location. That control needs about 27 GiB of additional scratch plus system swap.
