#pragma once
#include "factors.hpp"

namespace direct {
  using namespace MetalCloverEnv;
  struct Layout {
    uint32_t t, s, stride;
  };

  struct Factors {
    MetalRun &m;
    unsigned T, s;
    uint64_t entries = 0;
    double elapsed = 0, packing = 0;
    id<MTLLibrary> library;
    struct Stage {
      Layout p;
      id<MTLBuffer> full, half;
    };
    std::vector<Stage> levels;

    Factors(Context &ctx, uint32_t nt, NSString *path)
        : m(*ctx.metal), T(nt), s(ctx.a2->n / nt) {
      NSError *err = nil;
      auto source = [NSString stringWithContentsOfFile:path
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
      if (!source)
        throw std::runtime_error(err.localizedDescription.UTF8String);
      auto opts = [MTLCompileOptions new];
      opts.languageVersion = MTLLanguageVersion3_1;
      if (@available(macOS 15.0, *))
        opts.mathMode = MTLMathModeSafe;
      library = [m.device newLibraryWithSource:source options:opts error:&err];
      if (!library)
        throw std::runtime_error(err.localizedDescription.UTF8String);
      auto start = Clock::now();
      factor(*ctx.a2, static_cast<const _Float16 *>(ctx.bottom->coeff.contents),
             T, ctx.options.workers, [&](unsigned t, const auto &a) {
               auto q = [m.device
                   newBufferWithBytes:a.data()
                               length:a.size() * sizeof(std::complex<float>)
                              options:MTLResourceStorageModeShared];
               if (!q)
                 throw std::runtime_error("direct factor allocation");
               auto t0 = Clock::now();
               auto h = half_coefficients(m, q, ctx.options.workers);
               packing += seconds(t0);
               entries += a.size();
               levels.push_back({{t, s, T / t}, q, h});
             });
      elapsed = seconds(start);
      if (levels.empty() || levels.back().p.t != 2 ||
          entries != uint64_t(5 * T - 6) * s * s)
        throw std::runtime_error("bad cyclic reduction shape");
    }
  };

  struct Apply {
    Factors &f;
    uint32_t w;
    uint64_t calls = 0;
    id<MTLComputePipelineState> kernel[2][3];
    std::vector<id<MTLBuffer>> rhs;
    Apply(Factors &f, uint32_t w) : f(f), w(w) {
      if ((w != 1 && w != 2 && w != 4 && w != 6 && w != 8) || f.s % 4)
        throw std::runtime_error("unsupported tile");
      for (unsigned h = 0; h < 2; ++h)
        for (uint32_t op = 0; op < 3; ++op) {
          auto params = [MTLFunctionConstantValues new];
          [params setConstantValue:&w type:MTLDataTypeUInt atIndex:0];
          [params setConstantValue:&op type:MTLDataTypeUInt atIndex:1];
          NSError *err = nil;
          auto fn = [f.library newFunctionWithName:h ? @"direct16" : @"direct32"
                                    constantValues:params
                                             error:&err];
          if (!fn)
            throw std::runtime_error(err.localizedDescription.UTF8String);
          auto p =
              [f.m.device newComputePipelineStateWithFunction:fn error:&err];
          if (!p)
            throw std::runtime_error(err.localizedDescription.UTF8String);
          if (p.threadExecutionWidth != 32 ||
              p.maxTotalThreadsPerThreadgroup < 128)
            throw std::runtime_error("unsupported SIMD group");
          kernel[h][op] = p;
        }
      for (auto &a : f.levels) {
        // The first level reads the original RHS without copying.
        id<MTLBuffer> b = nil;
        if (!rhs.empty()) {
          b = [f.m.device newBufferWithLength:size_t(a.p.t) * a.p.s * w * 8
                                      options:MTLResourceStorageModePrivate];
          if (!b)
            throw std::runtime_error("reduced RHS allocation");
        }
        rhs.push_back(b);
      }
    }

    void encode(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b,
                id<MTLBuffer> x, bool half) {
      ++calls;
      auto stage = [&](size_t i, int op) {
        auto &a = f.levels[i];
        [e setComputePipelineState:kernel[half][op]];
        [e setBuffer:half ? a.half : a.full offset:0 atIndex:0];
        [e setBuffer:i ? rhs[i] : b offset:0 atIndex:1];
        [e setBuffer:op == 0 ? rhs[i + 1] : x offset:0 atIndex:2];
        [e setBytes:&a.p length:sizeof(a.p) atIndex:3];
        size_t rows = size_t(op == 1 ? 2 : a.p.t / 2) * a.p.s;
        [e dispatchThreads:MTLSizeMake(rows * 32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
      };
      const int last = int(rhs.size()) - 1;
      for (int j = 0; j < last; ++j)
        stage(j, 0);
      stage(last, 1);
      for (int j = last - 1; j >= 0; --j)
        stage(j, 2);
      f.m.work.coarse += 8 * f.entries * w;
      f.m.work.local_vector += 2ull * (f.T - 2) * f.s * w;
    }
  };

  // Independent check of every component against the same packed L2 matrix.
  double residual(const Coarse &op, id<MTLBuffer> b, id<MTLBuffer> x,
                  int workers = 1) {
    const auto &a = op.a;
    auto weights = static_cast<const _Float16 *>(op.coeff.contents);
    auto rhs = static_cast<const float *>(b.contents);
    auto vec = static_cast<const float *>(x.contents);
    using C = std::complex<double>;
    if (op.rhs > 8 || workers < 1 || !weights || !rhs || !vec)
      throw std::runtime_error("invalid bottom check");
    struct alignas(128) Local {
      double errors[8]{}, norms[8]{};
    };
    std::vector<Local> parts(workers);
    chunks(a.n, workers, [&](int j, uint32_t begin, uint32_t end) {
      auto &errors = parts[j].errors;
      auto &norms = parts[j].norms;
      for (uint32_t i = begin; i < end; ++i) {
        uint32_t row = i / a.bs;
        C ax[8] = {};
        for (uint32_t e = a.row[row]; e < a.row[row + 1]; ++e)
          for (uint32_t k = 0; k < a.bs; ++k) {
            size_t p = 2 * ((size_t(e) * a.bs + i % a.bs) * a.bs + k);
            C z{double(weights[p]), double(weights[p + 1])};
            for (uint32_t r = 0; r < op.rhs; ++r) {
              size_t j = 2 * ((a.col[e] * a.bs + k) * op.rhs + r);
              ax[r] += z * C(vec[j], vec[j + 1]);
            }
          }
        for (uint32_t r = 0; r < op.rhs; ++r) {
          size_t j = 2 * (i * op.rhs + r);
          C v(rhs[j], rhs[j + 1]);
          errors[r] += std::norm(v - ax[r]);
          norms[r] += std::norm(v);
        }
      }
    });
    auto &errors = parts[0].errors;
    auto &norms = parts[0].norms;
    for (int j = 1; j < workers; ++j)
      for (uint32_t r = 0; r < op.rhs; ++r) {
        errors[r] += parts[j].errors[r];
        norms[r] += parts[j].norms[r];
      }
    double worst = 0;
    for (uint32_t r = 0; r < op.rhs; ++r) {
      double rel = std::sqrt(errors[r] / std::max(norms[r], 1.e-300));
      if (!std::isfinite(rel))
        throw std::runtime_error("nonfinite bottom residual");
      worst = std::max(worst, rel);
    }
    return worst;
  }
} // namespace direct
