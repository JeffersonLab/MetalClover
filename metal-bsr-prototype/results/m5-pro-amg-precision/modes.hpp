// A single hierarchy, with separate numerical coefficients for the V-cycle.
// The half tests leave the FGMRES operator in the original FP32 format.
#include "half_shaders.hpp"

struct Kernels {
  using Pipeline = id<MTLComputePipelineState>;
  Pipeline hop, multiply, solve, fine_smoother, restrict_p, prolong_p,
      coarse_smoother, apply, diagonal;
  explicit Kernels(bool arithmetic) {
    auto sources = std::string("#define MC_HALF_MATH ") +
                   (arithmetic ? "1\n" : "0\n") + metalclover_shader + "\n" +
                   extra_shaders;
    MetalRun run(sources);
    auto params = [MTLFunctionConstantValues new];
    uint32_t rhs = 1;
    [params setConstantValue:&rhs type:MTLDataTypeUInt atIndex:0];
    auto pipeline = [&](NSString *name) {
      NSError *err = nil;
      auto f = [run.library newFunctionWithName:name
                                 constantValues:params
                                          error:&err];
      if (!f)
        throw std::runtime_error([[err localizedDescription] UTF8String]);
      auto p = [run.device newComputePipelineStateWithFunction:f error:&err];
      if (!p)
        throw std::runtime_error([[err localizedDescription] UTF8String]);
      return p;
    };
    hop = pipeline(@"compact_hop_rect_fp16");
    multiply = pipeline(@"clover_ldl_multiply_block_fp16");
    solve = pipeline(@"clover_ldl_solve_block_fp16");
    fine_smoother = pipeline(@"mg3_diagonal_ldl_solve_block_fp16");
    restrict_p = pipeline(@"mg3_restrict_fp16");
    prolong_p = pipeline(@"mg3_prolong_fp16");
    coarse_smoother = pipeline(@"mg3_diagonal_fp16");
    apply = pipeline(@"sc_apply_fp16");
    diagonal = pipeline(@"sc_diagonal_fp16");
    std::cout << "COMPILED half_math=" << arithmetic
              << " device=" << [run.device.name UTF8String] << std::endl;
  }
};

struct Packed {
  size_t bytes = 0;
  id<MTLBuffer> links, even, odd, p0, p1, a1, a2, d1, d2;
  explicit Packed(Context &c) {
    static_assert(sizeof(_Float16) == 2);
    auto convert = [&](id<MTLBuffer> from) {
      const size_t n = from.length / sizeof(float);
      if (!n || n > UINT32_MAX || n * sizeof(float) != from.length)
        throw std::runtime_error("invalid coefficient buffer");
      auto to =
          [c.metal->device newBufferWithLength:n * sizeof(_Float16)
                                       options:MTLResourceStorageModeShared];
      if (!to)
        throw std::runtime_error("half buffer allocation");
      const float *src = static_cast<const float *>([from contents]);
      auto dst = static_cast<_Float16 *>([to contents]);
      std::atomic<bool> failed{false};
      chunks(uint32_t(n), c.options.workers,
             [&](int, uint32_t start, uint32_t end) {
               for (size_t i = start; i < end; ++i) {
                 dst[i] = _Float16(src[i]);
                 if (!std::isfinite(float(dst[i])))
                   failed = true;
               }
             });
      if (failed)
        throw std::runtime_error("nonfinite half coefficient");
      bytes += to.length;
      return to;
    };
    links = convert(c.op->links);
    even = convert(c.op->inv);
    odd = convert(c.op->Aodd);
    p0 = convert(c.pre->basis);
    p1 = convert(c.pre1->basis);
    a1 = convert(c.matrix1->coeff);
    a2 = convert(c.bottom->coeff);
    d1 = convert(c.pre1->inv);
    d2 = convert(c.bottom->diag);
  }
};

// Switch all participating buffers and pipelines together. The original
// resources stay alive for the reversed order on source 1. GPU calls serialize,
// so both GPUCompactSchur instances can share the scratch vectors.
struct Mode {
  const char *name;
  GPUCompactSchur fine;
  id<MTLBuffer> p0, p1, a1, a2, d1, d2;
  std::array<Kernels::Pipeline, 6> pre, pre1;
  std::array<Kernels::Pipeline, 10> matrix, bottom;
  Mode(const char *name, Context &c)
      : name(name), fine(*c.op), p0(c.pre->basis), p1(c.pre1->basis),
        a1(c.matrix1->coeff), a2(c.bottom->coeff), d1(c.pre1->inv),
        d2(c.bottom->diag), pre(c.pre->pipes), pre1(c.pre1->pipes),
        matrix(c.matrix1->pipes), bottom(c.bottom->pipes) {}
  Mode(const char *name, Context &c, const Packed &p, const Kernels &k)
      : Mode(name, c) {
    fine.links = p.links;
    fine.Aodd = p.odd;
    fine.inv = p.even;
    fine.hopping = k.hop;
    fine.local = k.multiply;
    fine.local_inverse = k.solve;
    p0 = p.p0;
    p1 = p.p1;
    a1 = p.a1;
    a2 = p.a2;
    d1 = p.d1;
    d2 = p.d2;
    pre[0] = k.fine_smoother;
    pre1[0] = k.coarse_smoother;
    pre[1] = pre1[1] = k.restrict_p;
    pre[2] = pre1[2] = k.prolong_p;
    matrix[5] = bottom[5] = k.apply;
    bottom[6] = k.diagonal;
  }
  // Share the hierarchy, clover and scratch. Switch just the gauge buffer and
  // hopping pipeline, including the hops that reduce and reconstruct the RHS.
  void compress_gauge() {
    auto &m = fine.m;
    fine.links = [m.device
        newBufferWithLength:size_t(fine.c.w.a.p.rows) * 24 * sizeof(Cx<float>)
                    options:MTLResourceStorageModeShared];
    if (!fine.links)
      throw std::runtime_error("compressed links allocation");
    fine.gauge12 = true;
    fine.gauge_ap =
        pack_gauge12(fine.c.w, static_cast<Cx<float> *>([fine.links contents]),
                     fine.c.workers);
    NSError *err = nil;
    auto params = [MTLFunctionConstantValues new];
    [params setConstantValue:&fine.rhs type:MTLDataTypeUInt atIndex:0];
    auto f = [m.library newFunctionWithName:@"compact_hop_rect12"
                             constantValues:params
                                      error:&err];
    if (!f)
      throw std::runtime_error([[err localizedDescription] UTF8String]);
    fine.hopping = [m.device newComputePipelineStateWithFunction:f error:&err];
    if (!fine.hopping)
      throw std::runtime_error([[err localizedDescription] UTF8String]);
  }
  void activate(Context &c, const Mode &base) {
    const auto &outer = fine.gauge12 ? fine : base.fine;
    c.op->links = outer.links;
    c.op->hopping = outer.hopping;
    c.op->gauge_ap = outer.gauge_ap;
    c.op->gauge12 = outer.gauge12;
    if (fine.hopping.device != c.metal->device || c.pre1->h.spin_layout ||
        !c.pre->h.spin_layout || !c.metal->block_ldl || fine.rhs != 1)
      throw std::runtime_error("unexpected device or smoother");
    c.pre->inv = fine.Aodd;
    c.pre->basis = p0;
    c.pre1->basis = p1;
    c.matrix1->coeff = a1;
    c.bottom->coeff = a2;
    c.pre1->inv = d1;
    c.bottom->diag = d2;
    c.pre->pipes = pre;
    c.pre1->pipes = pre1;
    c.matrix1->pipes = matrix;
    c.bottom->pipes = bottom;
    fine.applications = 0;
    c.pre->product = [this](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                            id<MTLBuffer> y) { fine.encode(enc, x, y); };
    c.bottom->reset();
    c.matrix1->reset();
    c.pre->calls = c.pre1->calls = 0;
  }
};
