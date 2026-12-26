#pragma once
#include "mg_real_tune.hpp"
#include <atomic>

namespace MetalCloverEnv {
  // Enable the mixed-precision solve only after the stock hierarchy is built.
  // The original FP64 field and the FP32 fine Krylov operator stay available.
  inline bool use_half_amg() {
    const char *s = std::getenv("METALCLOVER_AMG_HALF");
    if (!s || !std::strcmp(s, "0"))
      return false;
    if (!std::strcmp(s, "1"))
      return true;
    throw std::runtime_error("METALCLOVER_AMG_HALF must be 0 or 1");
  }

  enum class AMGSmoother { standard, simple, both };

  inline AMGSmoother amg_smoother(bool mixed) {
    const char *s = std::getenv("METALCLOVER_AMG_SMOOTHER");
    if (!s || !std::strcmp(s, "standard"))
      return AMGSmoother::standard;
    if (std::strcmp(s, "simple") && std::strcmp(s, "both"))
      throw std::runtime_error("invalid METALCLOVER_AMG_SMOOTHER");
    if (!mixed)
      throw std::runtime_error(std::string(s) +
                               " smoother requires METALCLOVER_AMG_HALF=1");
    return !std::strcmp(s, "simple") ? AMGSmoother::simple : AMGSmoother::both;
  }

  enum class AMGMode { baseline, two, one };

  inline AMGMode amg_mode(bool mixed) {
    const char *s = std::getenv("METALCLOVER_AMG_MODE");
    if (!s || !std::strcmp(s, "baseline"))
      return AMGMode::baseline;
    if (!mixed)
      throw std::runtime_error("tuned AMG requires METALCLOVER_AMG_HALF=1");
    if (!std::strcmp(s, "two"))
      return AMGMode::two;
    if (!std::strcmp(s, "one"))
      return AMGMode::one;
    throw std::runtime_error("invalid METALCLOVER_AMG_MODE");
  }

  // Relax only the anticipated final correction. The normalized Schur
  // residual is a predictor, so keep the full FP64 check and revert to the
  // original target for all further corrections if this one misses.
  inline double correction_target(AMGMode mode, double tol, double worst,
                                  bool &relaxed) {
    if (mode == AMGMode::baseline || relaxed)
      return .002;
    double target = std::clamp(.5 * tol / worst, .002, .1);
    relaxed = target > .002;
    return target;
  }

  inline id<MTLBuffer> half_coefficients(MetalRun &m, id<MTLBuffer> src,
                                         int workers) {
    static_assert(sizeof(_Float16) == 2);
    auto n = src.length / sizeof(float);
    if (!n || n > UINT32_MAX || n * sizeof(float) != src.length)
      throw std::runtime_error("invalid half coefficient buffer");
    auto dst = [m.device newBufferWithLength:n * sizeof(_Float16)
                                     options:MTLResourceStorageModeShared];
    if (!dst)
      throw std::runtime_error("half coefficient allocation");
    const auto *a = static_cast<const float *>([src contents]);
    auto *b = static_cast<_Float16 *>([dst contents]);
    std::atomic<bool> bad{false};
    chunks(uint32_t(n), workers, [&](int, uint32_t begin, uint32_t end) {
      for (size_t i = begin; i < end; ++i) {
        b[i] = _Float16(a[i]);
        if (!std::isfinite(float(b[i])))
          bad = true;
      }
    });
    if (bad)
      throw std::runtime_error("nonfinite half coefficient");
    return dst;
  }

  inline auto half_pipeline_factory(GPUCompactSchur &op) {
    auto &m = op.m;
    auto params = [MTLFunctionConstantValues new];
    [params setConstantValue:&op.rhs type:MTLDataTypeUInt atIndex:0];
    return [&m, params](NSString *name) {
      NSError *error = nil;
      auto f = [m.library newFunctionWithName:name
                               constantValues:params
                                        error:&error];
      if (!f)
        throw std::runtime_error([[error localizedDescription] UTF8String]);
      auto p = [m.device newComputePipelineStateWithFunction:f error:&error];
      if (!p)
        throw std::runtime_error([[error localizedDescription] UTF8String]);
      return p;
    };
  }

  struct HalfAMG {
    using Matrix = GPUBlockCoarseSolve<BlockMatrix>;
    id<MTLBuffer> links, even, odd;
    bool ap;
    // Pack the shared hierarchy once. Batch workspaces reference these same
    // buffers through the stock GPUCycle and GPUBlockCoarseSolve constructors.
    HalfAMG(GPUCompactSchur &op, TunedGPUCycle &pre, TunedGPUCycle &pre1,
            Matrix &matrix, Matrix &bottom) {
      auto &m = op.m;
      const auto &c = op.c;
      auto pack = [&](id<MTLBuffer> x) {
        return half_coefficients(m, x, c.workers);
      };
      @autoreleasepool {
        if (op.gauge12) {
          ap = op.gauge_ap;
          links = pack(op.links);
        } else {
          auto raw = [m.device
              newBufferWithLength:size_t(c.w.a.p.rows) * 24 * sizeof(Cx<float>)
                          options:MTLResourceStorageModeShared];
          if (!raw)
            throw std::runtime_error("two-row AMG gauge allocation");
          ap = pack_gauge12(c.w, static_cast<Cx<float> *>([raw contents]),
                            c.workers);
          links = pack(raw);
        }
      }
      even = pack(op.inv);
      odd = pack(op.Aodd);
      pre.inv = odd;
      pre.basis = pack(pre.basis);
      pre1.basis = pack(pre1.basis);
      pre1.inv = pack(pre1.inv);
      matrix.coeff = pack(matrix.coeff);
      bottom.coeff = pack(bottom.coeff);
      bottom.diag = pack(bottom.diag);
    }

    void bind(GPUCompactSchur &op, TunedGPUCycle &pre, TunedGPUCycle &pre1,
              Matrix &matrix, Matrix &bottom, AMGSmoother smoother) const {
      auto pipe = half_pipeline_factory(op);
      // The scalar and batched operators each get their own width-specialized
      // pipelines. Within a width the V-cycle and Arnoldi reuse scratch in
      // order.
      if (!op.gauge12) {
        op.triplet_hop = true;
        op.hopping = pipe(@"fast32");
      }
      auto fine = std::make_shared<GPUCompactSchur>(op);
      fine->gauge12 = true;
      fine->gauge_ap = ap;
      fine->links = links;
      fine->Aodd = odd;
      fine->inv = even;
      fine->hopping = pipe(@"fast12");
      fine->local = pipe(@"clover_ldl_multiply_block_fp16");
      fine->local_inverse = pipe(@"clover_ldl_solve_block_fp16");
      pre.product = [fine, &op](id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> x, id<MTLBuffer> y) {
        fine->encode(enc, x, y);
        ++op.applications; // include preconditioner products in the API count
      };
      pre.simplified = smoother != AMGSmoother::standard;
      if (pre.simplified) {
        pre.two_hop = [fine](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                             id<MTLBuffer> y) {
          fine->encode_two_hop(enc, x, y);
        };
        pre.pipes[6] = pipe(@"mg3_diagonal_ldl_solve_sum_fp16");
      }
      pre.pipes[0] = pipe(@"mg3_diagonal_ldl_solve_block_fp16");
      pre1.pipes[0] = pipe(@"mg3_diagonal_fp16");
      pre1.simplified = smoother == AMGSmoother::both;
      if (pre1.simplified) {
        // The sorted BSR pattern has one diagonal block per row. Its
        // position need not be the first entry, including at a seam.
        for (uint32_t i = 0; i < matrix.a.rows; ++i) {
          auto d = matrix.a.diagonal[i];
          if (d < matrix.a.row[i] || d >= matrix.a.row[i + 1] ||
              matrix.a.col[d] != i)
            throw std::runtime_error("missing coarse diagonal block");
        }
        matrix.pipes[10] = pipe(@"fast_sc_smooth");
        pre1.coarse_residual = [&matrix](id<MTLComputeCommandEncoder> enc,
                                         id<MTLBuffer> x, id<MTLBuffer> y,
                                         id<MTLBuffer> r) {
          matrix.smooth_product(enc, x, y, r);
        };
      }
      pre.pipes[1] = pre1.pipes[1] = pipe(@"mg3_restrict_fp16");
      pre.pipes[2] = pre1.pipes[2] = pipe(@"mg3_prolong_fp16");
      matrix.pipes[5] = bottom.pipes[5] = pipe(@"fast_sc_apply");
      matrix.tiled_pairs = bottom.tiled_pairs = true;
      bottom.pipes[6] = pipe(@"sc_diagonal_fp16");
    }
  };
} // namespace MetalCloverEnv
