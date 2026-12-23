# MetalClover on the 20-core Apple M5 Pro

One dense complex Z₄ right-hand side (RHS) per solver on each of three real anisotropic gauge configurations. The same source tag, 20261107, was used in each case. All six solutions passed independent Chroma FP64 checks at a full relative residual target of 10⁻¹².

**AMG wins on the first RHS at 280 and 236 MeV.** At 391 MeV, BiCGStab finishes one source in 90.82 s versus 204.29 s for AMG including setup. With reuse, the measured times put the crossover at three sources. On the largest lattice, the AMG solve took 132.70 s, an 11.37× speedup over BiCGStab. Including setup, the speedup was 1.92×.

## Measured time in seconds

| Lattice | mπ (MeV) | Bare mass | BiCGStab | AMG setup | AMG solve | Setup + solve | Solve speedup | First RHS speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20³×256 | 391 | -0.0840 | 90.82 | 176.59 | 27.70 | 204.29 | 3.28× | 0.44× |
| 24³×256 | 280 | -0.0856 | 444.79 | 293.27 | 39.39 | 332.66 | 11.29× | 1.34× |
| 32³×256 | 236 | -0.0860 | 1,508.71 | 654.50 | 132.70 | 787.21 | 11.37× | 1.92× |

Speedup is BiCGStab time divided by the corresponding AMG time. Both solve timers include even/odd reduction and reconstruction, GPU iterations, FP64 updates, solution writeback and full CPU residual checks. Common field preparation, clover construction, operator probes, shader compilation, source generation and subsequent Chroma verification are outside these timers. The AMG setup column covers the basis, Galerkin operators, transfers and solver workspaces.

For **N sequential sources on a fixed gauge field and action**, the projected AMG seconds per RHS equal the measured solve time plus setup time divided by N. The projection assumes unchanged solve costs and a single reused hierarchy. Only one accepted timing per method and field was measured. These data do not estimate run-to-run variance or batched throughput.

## Solver work and accuracy

| Lattice | Solver | Fine iterations | Fine Schur products | Nominal operator GFLOP/s | Metal GiB at ready | Chroma ‖b−Dx‖/‖b‖ |
|---|---|---:|---:|---:|---:|---:|
| 20³×256 | BiCGStab | 1,622 | 3,244 | 432.5 | 2.27 | 2.0985e-14 |
| 20³×256 | AMG–FGMRES | 144 | 446 | 304.9 | 6.37 | 1.6711e-14 |
| 24³×256 | BiCGStab | 4,486 | 8,972 | 421.7 | 3.92 | 2.4544e-14 |
| 24³×256 | AMG–FGMRES | 134 | 416 | 336.8 | 11.20 | 1.5764e-14 |
| 32³×256 | BiCGStab | 6,346 | 12,692 | 416.8 | 9.28 | 2.3055e-14 |
| 32³×256 | AMG–FGMRES | 205 | 642 | 355.6 | 23.08 | 1.8269e-14 |

BiCGStab iteration counts rose from 1,622 to 4,486 to 6,346 as the supplied pion mass decreased. The fine-grid Schur products saved by AMG during the solve were 86.3%, 95.4% and 94.9%, respectively. AMG setup required 4,152, 4,152 and 4,272 additional fine products. Fine iterations count different Krylov algorithms, so elapsed time and fine products are more informative for comparison across methods.

Pion mass is a proxy for conditioning. Volume, gauge configuration and AMG geometry also vary here. These runs cannot isolate the effect of mass or determine a condition number.

Rates divide the driver's modeled operator FLOPs by solve time. They include padded coarse work and exclude Krylov vector operations, reductions and CPU checks from the numerator. The M5 block LDL kernels count 11,808 nominal FLOPs per odd site per fine Schur application. These rates describe [operator work](../../OPERATOR_WORK.md) and should be distinguished from hardware-counter throughput. Metal allocation at readiness is a snapshot of unified memory.

## Operator and setup

Each original LIME file matched the SHA-256 recorded for its cached Chroma export. The light-quark actions in the headers agreed with the action XML and the aligned Chroma bridge parameters. Chroma used FP64 reunitarization, two spatial stout steps with ρ = 0.14 and direction 3 excluded, periodic space and antiperiodic time. All three fields use ξ₀ = 4.3, ν = 1.265, cR = 1.58932722549812 and cT = 0.902783591772098. The pion-mass labels were supplied for these configurations.

The local M5 build used the packed CPU FP64 clover cache, block LDL Metal kernels, eight CPU workers and one resident RHS. Each solve required five mixed-precision defect corrections with an inner target of 0.002. The separate native verifier used Chroma's full unpreconditioned operator and 12 OpenMP threads. Its largest residual was 2.4544e-14.

AMG used three levels and flexible GMRES with a near-null basis compressed by local SVD. The 24 setup vectors were independent of the physical source. All reached the 128-iteration setup cap after 32 warm steps. The solver retained eight vectors per chirality. The inexact coarse solves serve as a preconditioner. The full physical residual controls acceptance.

| Spatial size | First aggregate | Fine and setup restart | Second filter steps | Bottom limit | SVD |
|---|---|---:|---:|---:|---|
| 20³ | 5×5×5×2 | 12 | 16 | 4 | Full |
| 24³ | 3×3×3×8 | 12 | 16 | 4 | Full |
| 32³ | 4×4×4×4 | 8 | 64 | 8 | Incremental, batch 4 |

The 24³ and 32³ cases follow the repository's [24³](../../NEAR_NULL_SVD.md) and [32³](../../NEAR_NULL_SVD32.md) settings. On 20³, 5×5×5×2 keeps the first coarse dimensions even for the second aggregation and gives 125 odd sites per aggregate. No parameter sweep was performed.

## Evidence and reproduction

[Comparison CSV](comparison.csv) · [All measurements](measurements.csv) · [Field, build and source hashes](inputs.json) · [Metal device](device.json) · [Commands](run.sh)

The L-prefixed logs and CSVs contain refinement traces, near-null candidate diagnostics and native verification. The first 32³ BiCGStab timing included an idle sleep during correction four. It was excluded in full and replaced by an uninterrupted repeat using the same executable, parameters and source. Both runs produced byte-identical solution fields.

Run from `metal-bsr-prototype` on a Metal-capable Mac with the recorded source state, Chroma verifier and aligned `build/field/L{20,24,32}/cfg1000.bridge` files and corresponding `action.xml`. The local working tree included M5 changes beyond the base commit. Use fresh directories for another run.

```sh
make M5=1 API_BUILD=build/m5-pro-bench build/m5-pro-bench/low_memory_solve
SCRATCH=build/m5-repeat OUT=build/m5-repeat/logs caffeinate -i bash results/m5-pro-anisotropic/run.sh
```

To regenerate a missing bridge with the FP64 Chroma exporter, substitute the matching LIME path from [the manifest](inputs.json) and lattice size in this example.

```sh
L=20
field=build/field/L$L
mkdir -p "$field"
cp "results/m5-pro-anisotropic/L$L.action.xml" "$field/action.xml"
METALCLOVER_ALIGNED_BRIDGE=1 build/production_export "$LIME" "$field/action.xml" - "$field/cfg1000"
```
