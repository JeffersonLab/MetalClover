// Reuse the production hierarchy. Build alternative workspaces for one width.
#include "half_shaders.hpp"
struct ShaderSet {
  id<MTLLibrary> lib;
  id<MTLDevice> device;
  MTLFunctionConstantValues *values;
  ShaderSet(bool arithmetic, uint32_t width) {
    auto code = std::string("#define MC_HALF_MATH ") +
                (arithmetic ? "1\n" : "0\n") + metalclover_shader + "\n" +
                extra_shaders;
    MetalRun run(code);
    lib = run.library;
    device = run.device;
    values = [MTLFunctionConstantValues new];
    [values setConstantValue:&width type:MTLDataTypeUInt atIndex:0];
  }
  id<MTLComputePipelineState> operator()(NSString *name) const {
    NSError *err = nil;
    auto f = [lib newFunctionWithName:name constantValues:values error:&err];
    if (!f)
      throw std::runtime_error([[err localizedDescription] UTF8String]);
    auto p = [device newComputePipelineStateWithFunction:f error:&err];
    if (!p)
      throw std::runtime_error([[err localizedDescription] UTF8String]);
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)
      throw std::runtime_error("unsupported SIMD width or group size");
    return p;
  }
};

struct Options {
  bool parallel = false, triplet = false, coarse = false, fine = false,
       reconstruct = false, math = false, basis = false, tile = false;
  explicit Options(std::string name) {
    if (name == "stock")
      return;
    parallel = triplet = true;
    if (name == "fp32")
      return;
    coarse = true;
    if (name == "coarse")
      return;
    tile = true;
    if (name == "tile")
      return;
    fine = true;
    if (name == "store18")
      return;
    reconstruct = true;
    if (name == "store12")
      return;
    if (name == "math12") {
      math = true;
      return;
    }
    basis = true;
    if (name == "basis12")
      return;
    if (name == "basis18") {
      reconstruct = false;
      return;
    }
    if (name == "mixed") {
      math = true;
      return;
    }
    throw std::runtime_error("unknown mode " + name);
  }
};

// Binary16 coefficients are read once and widened where the selected operator
// needs float arithmetic. The canonical FP64 field and all full residuals stay
// intact.
id<MTLBuffer> packed16(MetalRun &m, id<MTLBuffer> src, int workers) {
  static_assert(sizeof(_Float16) == 2);
  const size_t n = src.length / sizeof(float);
  if (!n || n > UINT32_MAX || n * sizeof(float) != src.length)
    throw std::runtime_error("invalid buffer");
  auto dst = [m.device newBufferWithLength:n * sizeof(_Float16)
                                   options:MTLResourceStorageModeShared];
  if (!dst)
    throw std::runtime_error("packed allocation");
  const auto *a = static_cast<const float *>(src.contents);
  auto *b = static_cast<_Float16 *>(dst.contents);
  std::atomic<bool> bad{false};
  chunks(uint32_t(n), workers, [&](int, uint32_t begin, uint32_t end) {
    for (size_t i = begin; i < end; ++i) {
      b[i] = _Float16(a[i]);
      if (!std::isfinite(float(b[i])))
        bad = true;
    }
  });
  if (bad)
    throw std::runtime_error("nonfinite coefficient");
  return dst;
}
struct Workspace {
  std::shared_ptr<GPUCompactSchur> fine;
  double prepare = 0;
  Workspace(Context &c, unsigned width, const Options &opts,
            const ShaderSet &sp, const ShaderSet &hp) {
    c.batch.reset();
    auto started = Clock::now();
    if (c.batch_width(width) != width || width < 2 || !c.metal->block_ldl ||
        c.op->gauge12)
      throw std::runtime_error("expected one resident full-link batch");
    c.batch = std::make_unique<Context::BatchWorkspace>(c, width);
    auto &b = *c.batch;
    auto &fg = *b.mg;
    auto &m = *c.metal;
    auto pack = [&](id<MTLBuffer> x) {
      return packed16(m, x, c.options.workers);
    };
    if (opts.parallel) {
      fg.pipes[4] = sp(opts.basis ? @"hk_dots" : @"fk_dots");
      fg.pipes[5] = sp(@"fk_reduce");
      fg.pipes[7] = sp(@"fk_norm");
      fg.pipes[8] = sp(@"fk_norm_reduce");
      fg.parallel_reduction = true;
    }
    if (opts.basis) {
      fg.V = fg.Z = nil;
      fg.V = [m.device newBufferWithLength:(fg.restart + 1) * fg.n * 4
                                   options:MTLResourceStorageModeShared];
      fg.Z = [m.device newBufferWithLength:fg.restart * fg.n * 4
                                   options:MTLResourceStorageModeShared];
      if (!fg.V || !fg.Z)
        throw std::runtime_error("basis allocation");
      fg.pipes[1] = sp(@"hk_store");
      fg.pipes[2] = sp(@"hk_extract");
      fg.pipes[3] = sp(@"hk_normalize");
      fg.pipes[6] = sp(@"hk_orthogonalize");
      fg.pipes[9] = sp(@"hk_combine");
    }
    if (opts.triplet) {
      b.op.triplet_hop = true;
      b.op.hopping = sp(@"fast32");
    }
    if (opts.coarse) {
      for (auto *cy : {b.pre.get(), b.pre1.get()}) {
        cy->basis = pack(cy->basis);
        cy->pipes[1] = sp(@"mg3_restrict_fp16");
        cy->pipes[2] = sp(@"mg3_prolong_fp16");
      }
      b.pre1->inv = pack(b.pre1->inv);
      b.pre1->pipes[0] = sp(@"mg3_diagonal_fp16");
      for (auto *op : {b.matrix1.get(), b.bottom.get()}) {
        op->coeff = pack(op->coeff);
        op->tiled_pairs = opts.tile;
        op->pipes[5] = sp(opts.tile ? @"fast_sc_apply" : @"sc_apply_fp16");
      }
      b.bottom->diag = pack(b.bottom->diag);
      b.bottom->pipes[6] = sp(@"sc_diagonal_fp16");
    }
    if (opts.fine) {
      const auto &sh = opts.math ? hp : sp;
      fine = std::make_shared<GPUCompactSchur>(b.op);
      fine->applications = 0;
      if (opts.reconstruct) {
        auto buf = [m.device
            newBufferWithLength:size_t(c.c->w.a.p.rows) * 24 * sizeof(Cx<float>)
                        options:MTLResourceStorageModeShared];
        if (!buf)
          throw std::runtime_error("gauge allocation");
        fine->gauge_ap = pack_gauge12(
            c.c->w, static_cast<Cx<float> *>(buf.contents), c.options.workers);
        fine->gauge12 = true;
        fine->links = pack(buf);
      } else {
        fine->links = pack(b.op.links);
      }
      fine->Aodd = pack(b.op.Aodd);
      fine->inv = pack(b.op.inv);
      fine->hopping = sh(opts.reconstruct ? @"fast12" : @"fast18");
      fine->local = sh(@"clover_ldl_multiply_block_fp16");
      fine->local_inverse = sh(@"clover_ldl_solve_block_fp16");
      b.pre->inv = fine->Aodd;
      b.pre->pipes[0] = sh(@"mg3_diagonal_ldl_solve_block_fp16");
      b.pre->product = [op = fine](id<MTLComputeCommandEncoder> e,
                                   id<MTLBuffer> x,
                                   id<MTLBuffer> y) { op->encode(e, x, y); };
    }
    prepare = seconds(started);
  }
};
