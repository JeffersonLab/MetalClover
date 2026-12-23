# How MetalClover solves the anisotropic clover system

**Flexible GMRES (FGMRES) uses AMG as a right preconditioner.** The outermost loop performs **iterative refinement in FP64** on the original lattice. Inside each refinement step, the outer Krylov method is FGMRES on the odd checkerboard. The baseline stores its vectors in FP32. The [optional half-precision solver](../m5-pro-amg-fast/README.md) stores the two fine Krylov bases in scaled FP16. A three-level adaptive algebraic multigrid hierarchy approximately inverts the odd operator for each FGMRES search direction.

“Flexible” means the preconditioner may change between Krylov iterations. The coarse iterations can stop at different points for different inputs. “Mixed precision” describes a separate choice about where to use FP64, FP32 or lower precision. The baseline uses FP32 for both large FGMRES vectors and AMG applications, with FP64 for the small GMRES least-squares problems, the full solution and the full residual.

This describes the M5 [full-system array implementation](../../metalclover_api.mm) and [benchmark settings](../m5-pro-amg-batch/sweep.mm). The [baseline measurements](../m5-pro-amg-batch/README.md) used independent, unit-norm complex Z₄ sources and zero initial guesses.

## From a physical RHS to a correction

The full Wilson–clover matrix has local clover blocks $C_e,C_o$ and signed nearest-neighbor hopping terms $H_{eo},H_{oe}$. The first subscript gives the destination parity. Each site has 12 complex components, from three colors and four spins.

$$
D=\begin{pmatrix}
 C_e & H_{eo}\\
 H_{oe} & C_o
\end{pmatrix},
\qquad
S=C_o-H_{oe}C_e^{-1}H_{eo}.
$$

1. **Measure the full defect.** Compute $r=b-Dx$ in CPU FP64. Accept each RHS when $\lVert r\rVert_2/\lVert b\rVert_2\le 10^{-12}$. The benchmark allows 16 refinement steps and a total of 20,000 fine Krylov iterations per RHS.
2. **Scale and reduce.** Set $s=\lVert r\rVert_2$, normalize $u=r/s$ before rounding to FP32, and form $g=u_o-H_{oe}C_e^{-1}u_e$. Normalizing each RHS separately keeps the scale of inner products stable as the full residual shrinks.
3. **Solve on odd sites.** Use restarted, AMG-preconditioned FGMRES to approximately solve $S d_o=g$, with relative target $2\times10^{-3}$. Each restart recomputes the reduced residual in FP32.
4. **Recover even sites.** Form $d_e=C_e^{-1}(u_e-H_{eo}d_o)$ on the GPU. Combine the checkerboards and update $x\leftarrow x+s d$ in CPU FP64. Return to step 1.

Batching shares the operator and GPU dispatches. Each RHS retains its own Krylov space, coefficients, scale and convergence decision.

[Refinement and stopping rules](../../metalclover_api.mm) · [Reduction and reconstruction](../../compact_solve.hpp) · [CPU residual](../../low_memory_clover.hpp)

## What happens at each multigrid level

Write $P_0$ and $P_1$ for the two prolongations. Restriction is the conjugate transpose $P_\ell^\dagger$. Each coarse unknown belongs to one aggregate and one of two chiral sectors. The basis retains eight vectors in each sector, giving 16 complex components per coarse site.

| Level | Operator and representation | Solver | Local relaxation or preconditioning |
|---|---|---|---|
| 0, odd sites | $A_0=S$, applied as two hops, an even clover solve and an odd clover multiply | FGMRES, restart 12 or 8 | One pre- and one post-sweep with $C_o^{-1}$, weight 1. Two independent 6×6 Hermitian LDL† solves per odd site |
| 1, first coarse grid | $A_1=P_0^\dagger S P_0$, explicit block sparse row (BSR) matrix with dense 16×16 complex blocks | FGMRES, restart 8, relative target 0.1, at most 32 iterations | One pre- and one post-sweep of block Jacobi, weight 1, using the inverse 16×16 diagonal block |
| 2, bottom grid | $A_2=P_1^\dagger A_1 P_1$, same BSR format | BiCGStab, relative target 0.1, cap of 4 or 8 iterations | Left block Jacobi, using the inverse 16×16 diagonal block |

The fine smoother is a Richardson step preconditioned with the inverse odd **clover** block. Forming the diagonal of the complete Schur complement would also include return paths through even sites. The bottom solver tests its left-preconditioned residual and masks converged RHS during a fixed number of GPU dispatches. It also evaluates the unpreconditioned coarse residual as a diagnostic. Both coarse solves may return inexact corrections at their caps. The bottom BiCGStab solves only the small projected problem.

For a preconditioner input $v$ on level 0 or 1, let $B$ denote the local inverse in the table. One application consists of the following steps.

| Step | Operation |
|---|---|
| Pre-smooth | $z\leftarrow Bv$ |
| Restrict the residual | $g_c\leftarrow P^\dagger(v-Az)$ |
| Solve the next level approximately | $e_c\approx A_c^{-1}g_c$ |
| Prolong and add | $z\leftarrow z+P e_c$ |
| Post-smooth | $z\leftarrow z+B(v-Az)$ |

The level-1 FGMRES solve can call its own two-level preconditioner several times during a single level-0 application. On both FGMRES levels the Arnoldi step saves $z_j=M_j^{-1}v_j$, applies $A z_j$, and orthogonalizes twice against the existing $v_i$. Storing the preconditioned directions separately allows the update $\Delta x=\sum_j z_j y_j$ even as the approximate inverse varies.

One fine Arnoldi step therefore uses **three Schur products** with these smoothers, two for the cycle residuals and one for Arnoldi. Each completed restart or shortened final cycle adds a residual refresh. For example, the first scalar RHS on 20³ took [144 fine iterations over five refinements](../m5-pro-amg-batch/L20.columns.csv) and [446 Schur products](../m5-pro-amg-batch/L20.tiles.csv), comprising 432 for the iterations and 14 refreshes.

[Fine operator](../../compact_clover.hpp) · [FGMRES and QR](../../fgmres.hpp) · [Cycle and smoothers](../../mg_real_tune.hpp) · [Bottom solver](../../sparse_coarse.hpp)

## Setup on these fields

The gauge and action are fixed across RHS. Chroma prepares the FP64 links with two spatial stout steps at ρ = 0.14. The fermion boundary is periodic in space and antiperiodic in time. MetalClover uses spatial hopping weights ν/ξ₀ and temporal weight 1, with ν = 1.265 and ξ₀ = 4.3. The magnetic and electric terms use cR/ξ₀ and cT, with cR = 1.58932722549812 and cT = 0.902783591772098. The [field manifest](../m5-pro-anisotropic/inputs.json) identifies the three configurations. The supplied pion masses label them and serve as a proxy for conditioning.

| Lattice | mπ (MeV) | Bare mass | First aggregate | Odd sites per aggregate | Level 1 grid | Level 2 grid |
|---|---:|---:|---|---:|---|---|
| 20³×256 | 391 | −0.0840 | 5³×2 | 125 | 4³×128 | 2³×64 |
| 24³×256 | 280 | −0.0856 | 3³×8 | 108 | 8³×32 | 4³×16 |
| 32³×256 | 236 | −0.0860 | 4³×4 | 128 | 8³×64 | 4³×32 |

1. **Generate slow error modes.** Start 24 deterministic Z₄ vectors independent of the physical RHS. For each vector $y$, take 32 damped steps $y\leftarrow y-0.65 C_o^{-1}Sy$. Use clover-preconditioned FGMRES to approximately solve $Sz=Sy$ to a relative target of 0.001 or 128 iterations. Normalize the remaining error $y-z$. All 72 setup solves reached the cap in the baseline logs.
2. **Build the first transfer.** Split the candidates by aggregate and chirality. A local complex thin SVD supplies the eight leading left singular vectors for each sector of $P_0$. On 32³ a 13-column pool carries nine singular-value-weighted directions between compressions and admits up to four new candidates at a time. The final basis still keeps eight per sector.
3. **Assemble and coarsen again.** Assemble $A_1$ directly from the fine stencil and $P_0$. For $P_1$, partition level 1 into 2×2×2×2 blocks. Filter eight deterministic random vectors with damped block Jacobi of weight 0.65 on $A_1$, then orthonormalize locally by chirality with two Gram–Schmidt passes. Project $A_2$ and invert its diagonal blocks. The weight 0.65 applies during setup only.

| Baseline log | Fine and near-null FGMRES restart | First SVD | Second filter steps | Bottom cap | Context setup (s) | Near-null stage (s) |
|---|---:|---|---:|---:|---:|---:|
| [20³](../m5-pro-amg-batch/L20.log) | 12 | Full | 16 | 4 | 170.49 | 159.32 |
| [24³](../m5-pro-amg-batch/L24.log) | 12 | Full | 16 | 4 | 310.11 | 292.62 |
| [32³](../m5-pro-amg-batch/L32.log) | 8 | Incremental | 64 | 8 | 688.22 | 635.95 |

The near-null stage includes candidate generation and compression. It accounted for 92–94% of context setup on these fields. Reusing the hierarchy amortizes that cost over physical RHS.

[Near-null construction and SVD](../../near_null_svd.hpp) · [Transfers and Galerkin assembly](../../three_level.hpp) · [M5 local factorization](../../low_memory_clover.hpp)

## Precision boundaries in the baseline

Precision below is per real component. A complex FP32 value occupies eight bytes.

| Operation | Storage and arithmetic |
|---|---|
| Original gauge, full RHS, accumulated solution, residual, norm and correction scaling | CPU FP64 |
| Local clover construction and LDL† factorization | CPU FP64. The GPU receives packed FP32 factors and scaled FP32 links |
| Near-null candidate solves | GPU FP32 vectors, products and reductions. CPU FP64 small QR and candidate normalization, with the normalized candidates stored in FP32 |
| Local SVD, coarse filtering, orthonormalization, Galerkin projections and diagonal inversions | CPU FP64. Transfer weights, coarse matrices and diagonal inverses are converted to FP32 for the solve |
| Both FGMRES levels | GPU FP32 Arnoldi and preconditioned bases, matrix products, dot products, norms and residual refreshes. CPU FP64 Givens rotations and triangular solves use the reduced FP32 data. Coefficients return to the GPU in FP32 |
| AMG transfers, smoothers and bottom BiCGStab | GPU FP32, including the bottom recurrence and reductions |
| Independent solution check | [Native Chroma](../../low_memory_verify.cc) applies the full unpreconditioned operator in FP64 to the saved solution |

## What the FP16 variants change

The experimental [fine-grid kernels](fine16.metal) and [coarse-grid and transfer kernels](coarse16.metal) expose two ways to reduce precision inside the preconditioner. Their scope depends on which kernels the benchmark selects.

| Variant | Coefficient storage | Arithmetic in the selected kernels |
|---|---|---|
| FP16 storage | Binary16 real and imaginary parts, or binary16 packed LDL† entries | Widen to FP32 on load. Compute products, local solves and sums in FP32 |
| FP16 arithmetic | Same binary16 storage | Half-precision complex products, including half-precision internal arithmetic in the six-component clover operations. Hopping, transfer and coarse matrix products sum their terms in FP32 |

The arithmetic variant scales input components by 256 before rounding to half and reverses the scaling on output. This power-of-two scaling protects small components from underflow but reduces headroom for large ones. The fields passed between kernels stay in FP32. Each mode can be used with a separate FP32 Schur operator for the FGMRES matrix product and residual refresh.

In the [scalar experiment on 20³×256](summary.csv), both FP16 variants keep the Krylov bases in FP32. With all three gauge rows, half coefficient storage reduced time from 25.97 to 18.19 s/RHS. Including half arithmetic on both fine and coarse levels gave 18.12 s/RHS. Each time averages two different sources, with the variant order reversed for the second source. Each saved solution passed the same independent full-system check.

## Mixed precision in the library

The [M5 library option](../../../docs/API.md#mixed-precision-amg-on-apple-m5) combines changes measured separately in the [batch study](../m5-pro-amg-fast/README.md). It retains the baseline setup, full FP64 residual, FP64 solution, FP64 small QR systems and inner stopping criteria.

| Part of the solve | Representation and arithmetic with `METALCLOVER_AMG_HALF=1` |
|---|---|
| Level 0 FGMRES | Store $V$ and $Z$ as binary16 scaled by 256. Round $z_j$ before applying the FP32 Schur operator so the subsequent update uses the same direction. Dot products, reorthogonalization, norms, combination and residual refresh use FP32. |
| Level 0 preconditioner | Store the first two rows of each link and the packed LDL† factors in FP16. Reconstruct the third row and perform spin projection, color products and local clover operations in half precision. Accumulate hopping contributions in FP32. |
| Both transfers, both coarse operators, both coarse diagonal inverses | Store coefficients in FP16. Widen for FP32 products and sums. |
| Coarse FGMRES and bottom BiCGStab | Use FP32 vectors and recurrences, with the small FGMRES QR in FP64. |

For $U\in SU(3)$, the omitted row is $r_2=\overline{r_0\times r_1}$. An antiperiodic temporal wrap can store $-U$ instead. The two minus signs cancel in the cross product, so the [packer](../../gauge12.hpp) removes a uniform embedded sign before discarding any rows. The [hop](../../amg-half/hop.metal) reconstructs the SU(3) matrix before applying the temporal sign on both forward and backward wraps and the spatial anisotropy on spatial hops. The full FP64 field stays unchanged.

Half storage reduces traffic for selected arrays. The separate FP32 fine operator still needs its own coefficients. Total memory also depends on restart length, batch width and scratch reuse. The most useful comparison is time to the **same independently verified full residual**.
