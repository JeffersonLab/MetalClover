#pragma once
#include "amg_half.hpp"

namespace MetalCloverEnv {
  // Select at context creation. One precision and link convention throughout
  // reduction, both Schur products and reconstruction of the even solution.
  enum class BiCGMode { stock, fast32, store18, store12, math12 };

  inline BiCGMode bicg_mode() {
    const char *s = std::getenv("METALCLOVER_BICGSTAB_MODE");
    if (!s || !std::strcmp(s, "stock"))
      return BiCGMode::stock;
    if (!std::strcmp(s, "fast32"))
      return BiCGMode::fast32;
    if (!std::strcmp(s, "store18"))
      return BiCGMode::store18;
    if (!std::strcmp(s, "store12"))
      return BiCGMode::store12;
    if (!std::strcmp(s, "math12"))
      return BiCGMode::math12;
    throw std::runtime_error("invalid METALCLOVER_BICGSTAB_MODE");
  }

  inline void pack_bicg(GPUCompactSchur &op, BiCGMode mode) {
    if (!op.c.factorized || !op.m.block_ldl)
      throw std::runtime_error("tuned BiCGStab requires block LDL");
    if (mode == BiCGMode::fast32)
      return;
    auto pack = [&](id<MTLBuffer> src, bool ldl) {
      auto buf = half_coefficients(op.m, src, op.c.workers);
      if (ldl) {
        auto p = static_cast<const _Float16 *>(buf.contents);
        for (size_t i = 0; i < buf.length / sizeof(_Float16); i += 36)
          for (int j = 0; j < 6; ++j)
            if (!(float(p[i + j]) > 0))
              throw std::runtime_error("BiCGStab half LDL diagonal underflow");
      }
      return buf;
    };
    op.links = pack(op.links, false);
    op.inv = pack(op.inv, true);
    op.Aodd = pack(op.Aodd, true);
  }

  // GPUCompactSchur shares packed buffers, but each width specializes kernels.
  inline void bind_bicg(GPUCompactSchur &op, BiCGMode mode) {
    if (mode == BiCGMode::stock)
      return;
    auto pipe = half_pipeline_factory(op);
    op.triplet_hop = true;
    if (mode == BiCGMode::fast32) {
      op.hopping = pipe(@"fast32");
      return;
    }
    op.hopping = pipe(op.gauge12 ? @"fast12" : @"fast18");
    op.local = pipe(@"clover_ldl_multiply_block_fp16");
    op.local_inverse = pipe(@"clover_ldl_solve_block_fp16");
  }
} // namespace MetalCloverEnv
