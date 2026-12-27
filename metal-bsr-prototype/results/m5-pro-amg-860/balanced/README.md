# FP16 direct AMG on the remaining five 236 MeV fields

**Changing the coarsest solver from BiCGStab to FP16 direct saved 3.12 seconds per RHS, or 7.7%, on the M5 Pro.** All ten physical sources converged. FP16 finished faster in each of the 15 paired timing rounds and exceeded 1 nominal TFLOP/s on 1060a, 1060b and 1080b. The aggregate rate was 0.968 TFLOP/s.

![Full solve time, nominal rate and residual traces for the five new fields](five.png)

## Full solves

Each batch contains eigenvector 0 in spin 0 at the two physical times read from the light propagator databases. The lattice is anisotropic 32³ × 256 with periodic space and antiperiodic time. We used the [same action and AMG settings](../README.md#inputs-and-methods) on all five fields. Only the coarsest solver changes. The direct solver factors in FP32, stores the weights in FP16 and accumulates in FP32. The outer correction uses FP64.

| Gauge | Source times | BiCGStab s/RHS | FP16 s/RHS | Time saved | BiCGStab GFLOP/s | FP16 GFLOP/s |
|---|---|---:|---:|---:|---:|---:|
| 1020a | 3, 35 | 45.98 | 42.66 | 7.2% | 761 | 778 |
| 1040b | 86, 118 | 47.37 | 45.36 | 4.3% | 845 | 836 |
| 1060a | 169, 201 | 41.09 | 35.89 | 12.6% | 1,002 | 1,087 |
| 1060b | 169, 201 | 36.98 | 34.67 | 6.2% | 1,080 | 1,114 |
| 1080b | 252, 28 | 32.41 | 29.62 | 8.6% | 1,082 | 1,128 |
| **Five fields** | **10 sources** | **40.76** | **37.64** | **7.7%** | **938** | **968** |

The [five-field totals](five.csv) use 30 timed RHS per method, comprising three repetitions of ten distinct sources. Nominal rates divide total counted work by total solve time. FP16 reduced that work by 4.7%, from 38.24 to 36.43 trillion FLOPs per RHS. This explains how 1040b finished sooner even at a lower rate. The FP32 direct control averaged 39.57 s/RHS at 921 GFLOP/s, so storing the weights in half precision saved another 4.9% relative to FP32.

Times include host FP64 residuals and corrections. They exclude the shared hierarchy build (633–707 s per field), the additional direct factorization and packing (1.53–2.80 s per field), isolated probes, verification and the diagnostic replay. A reusable set of FP16 weights takes 616 MiB. The experimental driver also keeps the FP32 weights for comparison.

### Variation across rounds

The [driver](../../m5-pro-amg-direct/direct.mm) warms up with one FP16 solve. The three timed rounds rotate BiCGStab, FP32 direct and FP16 direct through each position once. Calls 2–10 supply the timings. Calls 11–13 retain complete solutions for verification. Call 13 also records every FP16 bottom residual and both Arnoldi bases. Each entry below gives **BiCGStab / FP16** seconds per RHS.

| Gauge | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| 1020a | 46.19 / 43.01 | 46.16 / 43.22 | 45.58 / 41.77 |
| 1040b | 49.93 / 48.01 | 45.95 / 45.23 | 46.23 / 42.83 |
| 1060a | 43.36 / 35.00 | 40.11 / 35.77 | 39.79 / 36.91 |
| 1060b | 37.67 / 34.75 | 36.60 / 34.50 | 36.66 / 34.75 |
| 1080b | 33.36 / 29.54 | 31.92 / 29.66 | 31.94 / 29.66 |

Individual savings ranged from 1.6% to 19.3%. The largest occurred during the first round on 1060a, when the system swapped out 1,607 MiB during the BiCGStab call. The counters cover the whole system. Restricting the comparison to the ten pairs with zero recorded swap-out in both calls gives a 7.0% time saving. All 15 pairs contribute to the main result. The [per-field data](comparison.csv) also contain the [earlier 1080a repeat](../README.md#warmed-repeat-with-rotated-run-order-on-1080a), which is excluded from the five-field totals.

## Coarsest grid alone

The [Metal probe](../../m5-pro-amg-direct/direct.mm) uses the same two synthetic Z4 inputs for each method. We warmed the kernels and took six measurements per method per field. Each measurement averages four applications within a command buffer. The table divides the median GPU time per application by two for time per RHS. The final row pools the 30 measurements per method.

| Gauge | BiCGStab ms/RHS | FP16 ms/RHS | BiCGStab GFLOP/s | FP16 GFLOP/s |
|---|---:|---:|---:|---:|
| 1020a | 2.422 | 1.341 | 1,001 | 964 |
| 1040b | 3.386 | 1.257 | 716 | 1,027 |
| 1060a | 2.535 | 1.377 | 956 | 938 |
| 1060b | 2.175 | 1.255 | 1,114 | 1,030 |
| 1080b | 2.435 | 1.239 | 996 | 1,043 |
| **Pooled median** | **2.427** | **1.284** | **999** | **1,006** |

FP16 reduced the median coarsest application time by **47.1%**. The rates are similar because the [nominal count](../../m5-pro-amg-direct/analyze.py) per two-RHS application falls from 4.849 billion FLOPs for eight masked BiCGStab steps to 2.584 billion for direct cyclic reduction. The timing probe measures an isolated application. The residuals below come from the actual AMG solves.

## Stability on physical sources

Each source took five FP64 outer corrections with every method. [Chroma](../stream.cc) independently checked all 30 distinct method/source solutions using the original FP64 operator. Every repeated solution had the same SHA-256 digest as its verified copy. FP16 and FP32 direct took identical fine and L1 step counts on every field.

| Gauge | BiCGStab fine / L1 | FP16 fine / L1 | Max FP16 bottom residual | Max FP16 full Chroma residual | Archive error at first / second source |
|---|---:|---:|---:|---:|---:|
| 1020a | 155 / 1,004 | 155 / 925 | 6.67×10⁻⁴ | 4.34×10⁻¹³ | 2.00 / 3.11 × 10⁻⁶ |
| 1040b | 177 / 1,168 | 176 / 1,090 | 6.30×10⁻⁴ | 4.54×10⁻¹³ | 5.20 / 1.71 × 10⁻⁶ |
| 1060a | 182 / 1,200 | 180 / 1,142 | 6.01×10⁻⁴ | 4.58×10⁻¹³ | 3.45 / 3.38 × 10⁻⁶ |
| 1060b | 178 / 1,133 | 179 / 1,108 | 7.02×10⁻⁴ | 4.45×10⁻¹³ | 3.72 / 2.55 × 10⁻⁶ |
| 1080b | 157 / 976 | 156 / 931 | 6.47×10⁻⁴ | 5.00×10⁻¹³ | 2.25 / 2.33 × 10⁻⁶ |

* Across **5,196 bottom applications** the largest FP64 relative residual against the packed L2 matrix was 7.016×10⁻⁴ on 1060b. Each field peaked at the first bottom visit of a fine restart cycle. No L1 system exhausted its 32-step limit above tolerance. The [stability data](stability.csv) give a maximum normalized basis overlap of 6.05×10⁻⁶ for single-pass fine Arnoldi and 1.53×10⁻⁷ for two-pass L1, rounded up. The maximum relative gap between the QR estimate and the refreshed fine residual was 1.20×10⁻⁵.
* The [projection check](../peram.py) sampled 16 complex entries per source, covering sink eigenvector 0, all four sink spins and separations 0, 1, 8 and 32. Relative 2-norm differences from the archive were at most 5.21×10⁻⁶. FP16 direct and BiCGStab agreed to within 4.80×10⁻¹⁴ on those projections. This samples 160 entries across ten sources, a small subset of the full n384 propagators.
* For [1080b at source time 252](1080b/cr16.projected.csv), separations 8 and 32 cross the antiperiodic boundary. Without further rephasing, the largest absolute differences from the archive at sink times 4 and 28 were 3.31×10⁻⁷ and 8.10×10⁻⁷.

## Reproduction

Run from `metal-bsr-prototype` with the [native dependencies](../README.md#reproduction) and a fresh output directory. To analyze the recorded results, set `out="$d/balanced"` and run only the two analysis commands and the plot command.

```sh
d=results/m5-pro-amg-860
out=build/repeat-860/balanced
bash "$d/build_solver.sh"
bash "$d/build_stream.sh"
caffeinate -is python3 -B "$d/run_stream.py" 1020a 1040b 1060a 1060b 1080b --balanced --out "$out"
python3 -B "$d/analyze860.py" --dir "$out"
python3 -B "$d/analyze860.py" --dir "$out" --pool "$out/five.csv" 1020a 1040b 1060a 1060b 1080b
xcrun swift "$d/plot.swift" "$out" --paired
```
