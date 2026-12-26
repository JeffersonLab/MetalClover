#pragma once
#include "solve_common.hpp"

namespace MetalCloverEnv {

  inline constexpr const char *gram_header =
      "call,cycle,rhs,k,active,pairs,max_offdiag,max_diag_defect";

  // Untimed diagnostics only. Read the scaled fine half2 or coarse float2
  // columns in Arnoldi after their producing command buffer has completed.
  // Sample whole cycles rather than a subset of lattice sites or component
  // pairs.
  template <typename Scalar = _Float16>
  inline void record_gram(std::ostream &out, int call, int cycle, uint32_t k,
                          uint32_t rhs, uint32_t components, const void *V) {
    if (!V || !components || !rhs || !k || k > 12 || rhs > 16)
      throw std::runtime_error("invalid Arnoldi basis shape");
    using Entry = std::complex<double>;
    const auto *data = static_cast<const Scalar *>(V);
    constexpr double scale = std::is_same_v<Scalar, _Float16> ? 256. : 1.;
    const size_t per_worker = size_t(rhs) * k * k;
    constexpr uint32_t tile = 512;
    const int workers = std::min(8u, 1 + (components - 1) / tile);
    std::vector<Entry> gram(workers * per_worker);

    // Bounded scratch. Unpack [column][component][RHS] to a column-major
    // matrix per RHS. Accumulate just the upper triangle of V^H V in FP64.
    chunks(components, workers, [&](int worker, uint32_t begin, uint32_t end) {
      std::vector<Entry> block(size_t(rhs) * k * tile);
      while (begin < end) {
        uint32_t count = std::min(tile, end - begin);
        for (uint32_t j = 0; j < k; ++j) {
          auto *p = data + 2 * (size_t(j) * components + begin) * rhs;
          for (uint32_t i = 0; i < count; ++i) {
            for (uint32_t r = 0; r < rhs; ++r) {
              block[(r * k + j) * tile + i] = {double(p[0]) / scale,
                                               double(p[1]) / scale};
              p += 2;
            }
          }
        }
        for (uint32_t r = 0; r < rhs; ++r) {
          auto *a = block.data() + r * k * tile;
          auto *g = gram.data() + worker * per_worker + r * k * k;
          cblas_zherk(CblasColMajor, CblasUpper, CblasConjTrans, k, count, 1.,
                      reinterpret_cast<const __LAPACK_double_complex *>(a),
                      tile, 1., reinterpret_cast<__LAPACK_double_complex *>(g),
                      k);
        }
        begin += count;
      }
    });
    for (int w = 1; w < workers; ++w)
      for (size_t j = 0; j < per_worker; ++j)
        gram[j] += gram[w * per_worker + j];

    const auto precision = out.precision(17);
    for (uint32_t r = 0; r < rhs; ++r) {
      auto *g = gram.data() + r * k * k;
      uint32_t active = 0, pairs = 0;
      double off = 0, diag = 0;
      for (uint32_t j = 0; j < k; ++j) {
        double norm2 = g[j * k + j].real();
        if (!std::isfinite(norm2) || norm2 < 0)
          throw std::runtime_error("invalid Arnoldi basis norm");
        // Inactive lanes are normalized with a zero factor until restart.
        if (norm2 == 0)
          continue;
        if (j != active)
          throw std::runtime_error("noncontiguous Arnoldi basis");
        ++active;
        diag = std::max(diag, std::abs(norm2 - 1));
        for (uint32_t i = 0; i < j; ++i) {
          double dot =
              std::abs(g[j * k + i]) / std::sqrt(norm2 * g[i * k + i].real());
          if (!std::isfinite(dot))
            throw std::runtime_error("nonfinite Arnoldi basis overlap");
          off = std::max(off, dot);
          ++pairs;
        }
      }
      out << call << ',' << cycle << ',' << r << ',' << k << ',' << active
          << ',' << pairs << ',' << off << ',' << diag << '\n';
    }
    out.precision(precision);
  }

} // namespace MetalCloverEnv
