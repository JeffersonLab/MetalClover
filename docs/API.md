# MetalClover API guide

This guide describes the installed public interface in
[`metalclover/metalclover.h`](../metal-bsr-prototype/include/metalclover/metalclover.h)
and its implementation in
[`metalclover_api.mm`](../metal-bsr-prototype/metalclover_api.mm).
See [BUILD.md](BUILD.md) for compilation and linking. The current header defines
`METALCLOVER_ABI_VERSION == 1` and `METALCLOVER_BATCH_API_VERSION == 1`.
Check the batch macro when building clients that require the array extension.

## Lifecycle and solver choice

1. Call `metalclover_default_options(&options)`; then set geometry and action
   parameters to match your supplied gauge state.
2. Call `metalclover_create(&options, links, &context)`. Creation copies the
   supplied gauge and builds the operator and, for MG, one hierarchy. The input
   gauge buffer may be released after creation returns.
3. Optionally set the resident RHS cap with `metalclover_set_rhs_batch`.
4. Reuse the context for scalar or array solves with the same gauge and action.
5. Call `metalclover_destroy(context)` when finished.

`METALCLOVER_BICGSTAB` selects mixed-precision odd-Schur BiCGStab;
`METALCLOVER_MG` selects right-preconditioned flexible GMRES with a three-level
MG hierarchy. The public MG implementation uses near-null/SVD fine setup and
eight retained vectors per chirality at both transfers. The standalone drivers
expose other experimental setups, including filtered fine bases; those are not
additional public API option values.

Contexts own gauge/operator/hierarchy storage. Sources, solutions, pointer
arrays and result arrays belong to the caller. Calls on one context must be
serialized, including queries and helpers; concurrent use and distributed MPI
decomposition are unsupported. Recreate a context when changing gauge, action,
mass or hierarchy parameters. Changing the RHS cap reuses its hierarchy.

In C, the declarations are global. In C++, include the header and qualify names
with `MetalCloverEnv::`, or use `using namespace MetalCloverEnv;`. The exported
symbols have C linkage, allowing GCC-built clients to call the Apple Clang dylib.

## Exact buffer layout

All public fields use interleaved FP64 real/imaginary pairs (two `double`s per
complex value). A `double` array is a portable way to supply this representation;
the API takes `void *` and does not require a particular C++ complex type.

For shape `[Lx,Ly,Lz,Lt]`, let `V=Lx*Ly*Lz*Lt` and
`site=x+Lx*(y+Ly*(z+Lz*t))`. Directions `mu=0,1,2,3` correspond to x,y,z,t.

| Buffer | Complex count | Complex index |
| --- | ---: | --- |
| Full spinor | `12*V` | `(site*3+color)*4+spin` |
| Odd spinor | `12*V/2` | `(odd_index*3+color)*4+spin` |
| Forward gauge links | `36*V` | `((site*4+mu)*3+row)*3+col` |

Real and imaginary parts of complex index `i` occupy doubles `2*i` and `2*i+1`.
Colors and matrix row/column indices range from 0 to 2; spins range from 0 to 3.
Odd fields enumerate sites with `(x+y+z+t)%2 == 1` in the same lexicographic
order. This is the library's color-then-spin layout; do not pass another
framework's raw spinor storage without checking/repacking its order and basis.

The gauge argument contains already stout-smeared links in the action's gauge
state. The library does **not** smear links. Supply the corresponding mass,
anisotropy and clover coefficients, without baking those weights into links.
Set `apply_temporal_antiperiodic=1` for un-boundary-conditioned stout links
when temporal antiperiodicity is needed; set it to 0 when links already contain
the boundary condition (or when using unconditioned periodic links). Applying
the temporal sign twice changes the operator.

### Two-row gauge storage on the fine grid

Set `METALCLOVER_GAUGE12=1` before context creation to store 12 real FP32
values per forward link in Metal. The default `0` stores 18. The API still
takes all 18 real FP64 values. This option affects the fine level of both
BiCGStab and AMG, including array solves. Coarse blocks and the FP64
residual operator keep their original representations.

Compression requires SU(3) links, periodic space and a uniform real temporal
boundary sign. Use the following settings for the supplied gauge field.

| Temporal boundary | Input temporal links crossing from the last slice to the first | `apply_temporal_antiperiodic` |
|---|---|---:|
| Periodic | Unchanged | 0 |
| Antiperiodic | Unchanged | 1 |
| Antiperiodic | Already multiplied by −1 | 0 |

The packer checks both retained row norms, their inner product and the
discarded row against the conjugated cross product to a tolerance of
10⁻⁵. It factors out any embedded seam sign before packing. The shader
applies the effective sign once on either temporal crossing and multiplies
spatial links by ν/ξ₀ after reconstruction. The compressed path rejects
inconsistent signs, applying AP twice and links outside the tolerance.
Use the default representation for other link conventions.

### Mixed-precision BiCGStab on Apple M5

Build with `make -C metal-bsr-prototype M5=1 library`. Select
`METALCLOVER_BICGSTAB_MODE` before creating a `METALCLOVER_BICGSTAB`
context. The default remains `stock`. The setting covers scalar and array
solves, both parity hops, clover operations and the GPU reduction and
reconstruction of a full system. It leaves AMG's bottom solver unchanged.

| Mode | Gauge rows in Metal | Link and LDL† storage | Hopping products and local clover arithmetic |
|---|---|---|---|
| `stock` | 3 by default, 2 if `METALCLOVER_GAUGE12=1` | FP32 | FP32 |
| `fast32` | 3 | FP32 | FP32 |
| `store18` | 3 | FP16 | FP32 |
| `store12` | 2 | FP16 | FP32 |
| `math12` | 2 | FP16 | FP16 with FP32 sums over hops |

The two 12-real modes automatically reconstruct the third row with the
boundary conventions above. Leave `METALCLOVER_GAUGE12` unset or set it to
`0` for the full-row controls. Both `fast32` and `store18` reject a
conflicting `METALCLOVER_GAUGE12=1`. All four tuned modes require block
LDL† and 32-lane SIMD groups. They share spin projection over three colors,
parallelize dot reductions and reuse a single FP64 residual across a tile.
The reduction order can change convergence even in FP32.

BiCGStab vectors, recurrences and reductions use FP32. The full solution
and the independent defect calculation in the library use FP64. Start with
`store12` to keep the rounded operator coefficients fixed. The experimental
`math12` mode also rounds the changing search directions at each product.
It scales inputs by 256 before conversion and reverses the scale on output.
Large components can overflow, and extra refinement steps can outweigh the
faster arithmetic. Check solver status and the final residual for each RHS.
On the 24³×256 configuration, `math12` reported a scalar breakdown at
batch widths 2, 4, 6 and 8. The library returns the error without switching
precision. Use `store12` for the tested multi-RHS configurations.

See the [matched batch measurements](../metal-bsr-prototype/results/m5-pro-bicg-half/README.md)
for timings, nominal rates and the share of inactive iterations.

### Mixed-precision AMG on Apple M5

Build with `make -C metal-bsr-prototype M5=1 library`. Set
`METALCLOVER_AMG_HALF=1` before creating a `METALCLOVER_MG` context.
The default is `0`. This opt-in requires the block LDL kernels (enabled by
default in the M5 build, or set `METALCLOVER_BLOCK_LDL=1`) and 32-lane
SIMD groups. The option applies to the library's scalar and array solves.
Standalone low-memory drivers and BiCGStab keep their own precision choices.
The public C ABI and incoming FP64 field formats stay the same.

* Setup builds the original hierarchy. The V-cycle then uses binary16 links
  and clover factors for its fine-grid products and smoothers. It reconstructs
  the third SU(3) row using the boundary convention above. The fine FGMRES
  matrix product and residual refresh use FP32, with all three gauge rows
  stored unless `METALCLOVER_GAUGE12=1` is also set.
* Both transfers, both coarse operators and the coarse diagonal inverses use
  FP16 storage with FP32 multiply-accumulate. The bottom BiCGStab recurrence
  and all inter-kernel work vectors use FP32.
* The fine Arnoldi and preconditioned bases use scaled FP16 storage.
  Reductions and orthogonalization use FP32. The small QR solves and
  full-system defect correction use FP64. The requested accuracy still
  applies to the full FP64 residual for full solves.

The FP16 conversion scales vector entries by 256 to preserve small values.
The inverse scale is applied on readback. Very large intermediate entries
can overflow. Inspect the status and the achieved relative residual on
each new field. A failure is reported to the caller without silently
changing the precision or tolerance.

See the [AMG algorithm and precision table](../metal-bsr-prototype/results/m5-pro-amg-precision/algorithm.md)
and [M5 Pro measurements](../metal-bsr-prototype/results/m5-pro-amg-fast/README.md)
for timing, memory and accuracy on three anisotropic fields.

### Fine FGMRES orthogonalization and stopping

Set `METALCLOVER_AMG_MODE` before creating the MG context. Both tuned modes
require `METALCLOVER_AMG_HALF=1`. The setting applies to scalar and array
solves. It leaves setup, coarse Arnoldi, the V-cycle and BiCGStab unchanged.

| Mode | Fine projection | Passes | Inner relative target |
|---|---|---:|---|
| `baseline` (default) | One basis vector per dot product thread | 2 | 0.002 |
| `two` | Up to four basis vectors per thread | 2 | Adaptive |
| `one` | Up to four basis vectors per thread | 1 | Adaptive |

Four-way dots share each FP32 work-vector load across independent basis
projections of **one** RHS. This works at any batch width. The single-pass
variant skips reorthogonalization and can lose more orthogonality on
difficult systems. To retain reorthogonalization with the new kernels, use
`two`. There is no automatic pass-count change.

For a requested relative tolerance ε and the largest current FP64 relative
defect ρ among active columns, the adaptive modes use
`clamp(0.5 × ε / ρ, 0.002, 0.1)` for the inner solve. If a relaxed correction
misses the goal, subsequent corrections on that tile use 0.002. The solver
still refreshes the reduced residual in FP32 at every restart and checks
the requested FP64 tolerance independently for every RHS.

See the [matched batch timings and stability tests](../metal-bsr-prototype/results/m5-pro-amg-arnoldi/README.md)
for the measured effect of one versus two passes.

### Simplified fine smoother

Set `METALCLOVER_AMG_SMOOTHER=simple` before creating a mixed AMG context to
use the two-hop form of the fine pre- and post-smoother. The default is
`standard`. This setting needs `METALCLOVER_AMG_HALF=1` and applies to both
scalar and array solves. Orthogonalization is selected independently. To
use the [tested single-pass combination](../metal-bsr-prototype/results/m5-pro-amg-smoother/README.md),
set the following environment variables for an M5 build.

```sh
export METALCLOVER_AMG_HALF=1 METALCLOVER_AMG_MODE=one
export METALCLOVER_AMG_SMOOTHER=simple METALCLOVER_BLOCK_LDL=1 METALCLOVER_GAUGE12=0
```

With one unit-weight sweep on each side of the coarse correction, the
preconditioner can skip two odd clover multiplies and fuse the final vector
sum into the odd diagonal solve. This changes rounding in the half-precision
preconditioner. The FP32 fine FGMRES operator, residual refreshes and FP64
acceptance test are unchanged. Check convergence on each new field.

### Simplified coarse smoother

Use `METALCLOVER_AMG_SMOOTHER=both` in place of `simple` above to simplify
the fine grid **and** the first coarse grid (L1). The selector has three
values, with `standard` still the default and `simple` still fine-only.

On L1, let `D` contain the full diagonal blocks of the Galerkin matrix
and `E` the remaining signed blocks. The simplified pre-sweep restricts
`-E z` after the initial block Jacobi solve. The post-sweep computes
`D⁻¹(r - E z)` with the prolonged correction included in `z`. Both products
skip the diagonal blocks. The FP16 matrix and inverse are rounded separately
and the kernels accumulate in FP32. The L1 FGMRES operator, its residual
refreshes and the bottom BiCGStab solve still use their full matrices.
See [paired M5 Pro timings and stability checks](../metal-bsr-prototype/results/m5-pro-amg-coarse/README.md).

### Right-hand sides and outputs

Each pointer passed to a solve denotes one complete scalar-RHS field. Array
calls take arrays of field pointers; callers do not pack the GPU's internal
component-major tile format. Allocate the counts above times `2*sizeof(double)`
bytes for each field. All outputs must be distinct and disjoint from every
source field in an array call. Initialize every solution: `x` is an input guess
as well as an output. Use zeros to start from zero. Keep buffers and callback
state alive until the synchronous call returns.

## Options

Always obtain defaults from the library, rather than zero-initializing an
options struct alone. `shape` and `mass` default to zero; set them explicitly.

| Member | Default | Meaning / constraint |
| --- | --- | --- |
| `abi_version` | ABI macro | Must match the installed ABI. |
| `shape[4]` | all 0 | Positive even lattice extents, x,y,z,t. |
| `mass` | 0 | Bare mass for the supplied action; finite. |
| `xi0`, `nu` | 1, 1 | Action anisotropy parameters; positive and finite. |
| `clover_r`, `clover_t` | 1, 1 | Spatial/temporal clover coefficients; finite. |
| `apply_temporal_antiperiodic` | 1 | Apply temporal wrap sign to supplied links. |
| `method` | `METALCLOVER_MG` | MG or BiCGStab enum. |
| `workers` | 8 | CPU worker count, 1–64. |
| `restart` | 8 | Fine MG FGMRES restart, 2–12. |
| `blocks[4]` | 4,4,4,4 | Fine aggregate extents. Each must divide its lattice extent and leave an even coarse extent. |
| `null_candidates` | 24 | Fine setup candidates, 8–64 (at least retained basis size). |
| `null_iterations` | 128 | Positive setup FGMRES iteration cap per candidate. |
| `null_restart` | 8 | Setup FGMRES restart, 2–24. |
| `null_warm` | 32 | Nonnegative homogeneous warm-sweep count. |
| `null_batch` | 4 | Incremental candidate append width, 1–32; 0 keeps all candidates for a final SVD. |
| `null_tolerance` | 0.001 | Setup target, strictly between 0 and 1. Capped setup is allowed. |
| `second_filter` | 64 | Positive second-transfer filtering sweep count. |
| `bottom_iterations` | 8 | Positive bottom coarse-solver cap. |

MG-specific settings do not configure BiCGStab. The second aggregation uses
`2,2,2,2` coarse sites, hence the even first-coarse-extent requirement. For
example, a `12,12,12,96` lattice can use `3,3,3,8` fine blocks. Default `4^4`
blocks are invalid for that shape because the spatial first-coarse extents
would be odd. Creation may fail on unsuitable local clover pivots, rank-deficient
setup, unavailable Metal hardware or insufficient resources as well as invalid
parameters; these defaults are not a promise of convergence for every action.

## Full and reduced solves

```c
int metalclover_solve_full(context, b64, x64, tolerance, max_iterations,
                          apply, user, info);
int metalclover_solve_odd(context, b64, x64, tolerance, max_iterations,
                         apply, user, info);
```

These are signature summaries; use the header for typed declarations.
`tolerance` must be strictly between 0 and 1 and `max_iterations` must be
positive. It is the **total Krylov budget per RHS across FP64 defect corrections**,
not a budget reset at each refinement. The implementation also limits outer
refinement corrections to 16. Both source and solution are FP64.

The full solve accepts a full source and guess and handles parity reduction
and reconstruction. Success requires the full CPU FP64 residual norm ratio
to meet tolerance. For zero sources the norm is absolute.

The odd solve instead solves `S*x_o=b'_o`, where
`S=A_oo-H_oe*A_ee^-1*H_eo`. Its source must **already be reduced**. Its acceptance
residual is on that odd system, not the reconstructed full equation.
The following CPU FP64 helpers are provided:

| Function | Action |
| --- | --- |
| `metalclover_reduce_rhs(ctx, full_b, odd_b)` | `b'_o=b_o-H_oe*A_ee^-1*b_e` |
| `metalclover_reconstruct(ctx, full_b, odd_x, full_x)` | Copy odd solution and compute `x_e=A_ee^-1*(b_e-H_eo*x_o)` |
| `metalclover_apply_full(ctx, x, y)` | Compute `y=M*x` in CPU FP64 |
| `metalclover_apply_odd(ctx, x, y)` | Compute `y=S*x` in CPU FP64 |

Use distinct helper input/output buffers. For an odd workflow, reduce the
original full source, solve the reduced field, reconstruct with that original
source, and independently evaluate the full residual before accepting it.

## Multi-RHS arrays and actual GPU batching

```c
int metalclover_solve_full_array(ctx, rhs_count, b_ptrs, x_ptrs,
                                tolerance, max_iterations,
                                apply, user, info_array, failed_rhs);
int metalclover_solve_odd_array(ctx, rhs_count, b_ptrs, x_ptrs,
                               tolerance, max_iterations,
                               apply, user, info_array, failed_rhs);
```

For nonempty calls, supply `rhs_count` source pointers, output pointers and
`metalclover_solve_info` elements. `info_array[i]` corresponds to column `i`.
Every column has its own guess, source norm, Krylov history, convergence mask
and total iteration budget. Operator data and the hierarchy are shared. These
are independent solves in genuine GPU tiles, not a coupled block-Krylov method.
The library normalizes residuals before FP32 conversion and rescales corrections
in FP64 to support heterogeneous source magnitudes.

`metalclover_set_rhs_batch(ctx, cap)` accepts 1–64; the default is 8 and 1
selects scalar width. The cap is independent of `rhs_count`: a larger array is
split into sequential tiles, with a smaller tail. A memory-budget estimate
may lower the actual resident width. Changing widths can allocate/cache new
workspaces and pipelines without rebuilding the hierarchy. Bound caller-side
groups as well: a GPU cap does not eliminate memory occupied by the caller's
full FP64 spinors.

After a call, use `metalclover_get_batch_info(ctx, &batch)` to inspect actual
`maximum_resident_rhs` and `tiles`; do not infer width from array length alone.
An empty array succeeds with a valid context and need not supply fields/info.
`failed_rhs` is optional; when provided it is `SIZE_MAX` on success. On failure,
it identifies the first unaccepted column of a failed tile, or the precise
column for validation/callback failures. Read the status first. Preserve
columns whose `info[i].converged` is true; other outputs may contain partial
iterates and are not accepted solutions. Input-validation failures occur before
GPU execution. Do not blindly retry every source or assume failure rolled back
the entire array.

For distillation, one color eigenvector normally supplies **four source-spin
RHS**. Thus 24 color vectors correspond to 96 inversions, not 24. Source building
and sink projection are caller/Chroma operations, not C ABI array packing.

## FP64 callback and errors

The optional callback type is:

```c
typedef int (*metalclover_apply64)(void *user, const void *input,
                                 void *output, size_t n_complex);
```

It must overwrite `output` with the **PLUS-sign** action `M*input` for full
solves, or `S*input` for odd solves, in the same FP64 layout and subset.
It receives one scalar field at a time even in an array solve. Return 0 on
success; any other return fails the solve. The same `user` is forwarded on
each call. Match exactly the gauge, basis, action and boundary conventions
used at creation. Do not recursively call context operations from the callback.
Pass `nullptr, nullptr` (C: `NULL, NULL`) to use the library's CPU FP64 operator.
An independent callback, for example original Chroma, lets the outer refinement
check against the application operator.

Integer-returning API functions return 0 on success and nonzero on failure.
Read `metalclover_last_error()` immediately on the calling thread; copy it if
needed because a later successful protected call clears the thread-local error.
`metalclover_create` clears its output context on entry, including failures.
Destroy successful contexts exactly once. Required output arguments such as
solve info must be non-null. `default_options` and `destroy` return void;
`setup_seconds` returns a time rather than a status.

## Result fields

`metalclover_solve_info` reports `converged`, `relative_residual`,
`outer_iterations`, `krylov_iterations`, `fine_schur_applications`,
`seconds`, `residual_seconds`, and nominal operation counts/rates. Work fields
are `nominal_operator_flops`, `fine_flops`, `coarse_flops`, `transfer_flops`,
and `local_vector_flops`. Array column times are amortized shares of the total
array-call time, not independently measured column latencies. Dispatched work,
including inactive lanes, is apportioned over corrected columns.

`metalclover_batch_info` reports `rhs_count`, `configured_batch_rhs`,
`maximum_resident_rhs`, `tiles`, `seconds`, `workspace_seconds`,
`residual_seconds`, `nominal_operator_flops`, `fine_schur_dispatches`, and
`nominal_operator_gflops`. Use aggregate batch time/work/rate for throughput.
Fine Schur dispatches are not per-column Krylov iterations. First-use batch
workspace creation is included in call time and also reported separately.
The Schur counters count only complete products. Standalone two-hop products
in the simplified smoother contribute to `fine_flops` and the total work.

`metalclover_setup_seconds(ctx)` reports context setup separately. Nominal
GFLOP/s counts source-level dispatched operator work, including padded coarse
work; it excludes Krylov-vector and CPU FP64 work from the numerator while
including their time in the denominator. It is not a hardware-counter rate.
See [the detailed accounting](../metal-bsr-prototype/OPERATOR_WORK.md).

## C++ multi-RHS example

For a complete runnable program, see
[`examples/multi_rhs.cc`](../metal-bsr-prototype/examples/multi_rhs.cc).
It uses only the public header, builds an identity gauge on a small 4^4 lattice,
manufactures five different full sources from known solutions, and submits them
in one array call with a default cap of three. No external input files or
Chroma installation are required. From the repository root:

```sh
make api-example
VECLIB_MAXIMUM_THREADS=1 ./metal-bsr-prototype/build/api/multi_rhs bicg 5 3
# Or build and run that same default case:
make api-example-run
# Exercise the MG API with the same manufactured problem:
VECLIB_MAXIMUM_THREADS=1 ./metal-bsr-prototype/build/api/multi_rhs mg 5 3
```

Arguments are `[bicg|mg] [rhs_count=5] [batch_cap=3]`, with counts in 1–64;
`--help` prints usage. GPU execution requires Apple Metal access. The default
five-RHS/cap-three case exercises a partial tail (normally tiles of 3+2;
memory budgeting may lower the actual width). The program prints actual batch
statistics and per-column iterations, recomputes every full FP64 residual,
checks known-solution error, and exits nonzero on failure. It uses zero guesses
and RAII cleanup. Its operator self-check is not independent Chroma validation.
The example sets `second_filter=1`: long production setup filters can collapse
the sample rank on this tiny free field. This demonstration setting is not a
tuning recommendation for physical gauge configurations.
For performance runs, replace the synthetic data with your physical gauge and
action, and reuse a context across source groups to amortize setup.

### Embeddable function

This function accepts caller-prepared stout links and full spinor sources,
allocates zero guesses, submits one array call, and releases the context on
all exit paths. It can be compiled as a translation unit; supply your own
input reader and `main`. Keep/reuse a context outside such a wrapper for repeated
calls so hierarchy setup is amortized. The example throws on API failure
instead of accepting partial results.

```cpp
#include <metalclover/metalclover.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace MetalCloverEnv;

std::vector<std::vector<double>> solve_sources(
    const metalclover_options &options,
    const std::vector<double> &stout_links,
    const std::vector<std::vector<double>> &sources) {
  size_t volume = 1;
  for (auto extent : options.shape) volume *= extent;
  const size_t spinor_doubles = 24 * volume;
  if (stout_links.size() != 72 * volume)
    throw std::runtime_error("wrong gauge size");
  for (const auto &b : sources)
    if (b.size() != spinor_doubles)
      throw std::runtime_error("wrong source size");

  auto check = [](int status) {
    if (status) throw std::runtime_error(metalclover_last_error());
  };
  metalclover_context *raw = nullptr;
  check(metalclover_create(&options, stout_links.data(), &raw));
  std::unique_ptr<metalclover_context, decltype(&metalclover_destroy)>
      ctx(raw, metalclover_destroy);
  check(metalclover_set_rhs_batch(ctx.get(), 8));

  const size_t count = sources.size();
  std::vector<std::vector<double>> solutions(
      count, std::vector<double>(spinor_doubles, 0.0));
  std::vector<const void *> b(count);
  std::vector<void *> x(count);
  std::vector<metalclover_solve_info> info(count);
  for (size_t i = 0; i < count; ++i) {
    b[i] = sources[i].data();
    x[i] = solutions[i].data();
  }
  size_t failed = SIZE_MAX;
  int status = metalclover_solve_full_array(
      ctx.get(), count, b.data(), x.data(), 1e-12, 20000,
      nullptr, nullptr, info.data(), &failed);
  if (status) {
    // Copy the error before any other API query clears it.
    std::string error = metalclover_last_error();
    throw std::runtime_error("array failed at column " +
                             std::to_string(failed) + ": " + error);
  }
  for (const auto &result : info)
    if (!result.converged)
      throw std::runtime_error("unaccepted result");
  metalclover_batch_info batch{};
  check(metalclover_get_batch_info(ctx.get(), &batch));
  std::printf("%zu RHS, max resident %zu, %zu tiles, %.6f s\n",
              batch.rhs_count, batch.maximum_resident_rhs,
              batch.tiles, batch.seconds);
  return solutions;
}
```

Before calling this function, initialize options with `default_options`, then
set the actual action. For an isotropic 8^4 example, set all four shape entries
to 8 and set `mass=0.1`; the remaining action defaults are isotropic. This is
only an example configuration, not parameters for an arbitrary physical field.
For large arrays, call a reusable context with bounded groups rather than
allocating all sources/solutions as this small example does.
