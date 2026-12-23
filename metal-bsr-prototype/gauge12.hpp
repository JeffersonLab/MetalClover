#pragma once
#include "wilson_common.hpp"

namespace MetalCloverEnv {

  inline bool use_gauge12() {
    const char *value = std::getenv("METALCLOVER_GAUGE12");
    if (!value || !std::strcmp(value, "0"))
      return false;
    if (!std::strcmp(value, "1"))
      return true;
    throw std::runtime_error("METALCLOVER_GAUGE12 must be 0 or 1");
  }

  // Store unweighted, unphased rows. In a state with an embedded AP sign the
  // temporal seam contains -U, whose third row has the opposite sign from
  // conj((-row0) x (-row1)). Recover that sign before discarding the row.
  inline bool pack_gauge12(const WilsonSystem &w, Cx<float> *packed,
                           int workers) {
    const uint32_t volume = w.a.p.rows;
    const uint32_t seam = volume - w.stride(3);
    auto third = [](const M3 &u, int j) {
      int a = (j + 1) % 3, b = (j + 2) % 3;
      return std::conj(u[a] * u[3 + b] - u[b] * u[3 + a]);
    };
    const M3 &first = w.link_at(size_t(seam) * 4 + 3);
    double sign = 0;
    for (int j = 0; j < 3; ++j)
      sign += (third(first, j) * std::conj(first[6 + j])).real();
    const bool embedded = sign < 0;
    if (embedded && w.antiperiodic)
      throw std::runtime_error(
          "temporal AP sign already present in gauge links");
    // Check all links before accepting a lossy representation. In particular,
    // require the same phase on every temporal link crossing the seam.
    std::vector<uint8_t> invalid(workers, 0);
    chunks(volume, workers, [&](int worker, uint32_t lo, uint32_t hi) {
      for (size_t site = lo; site < hi; ++site) {
        for (unsigned mu = 0; mu < 4; ++mu) {
          size_t index = site * 4 + mu;
          const auto &u = w.link_at(index);
          const double phase = (embedded && site >= seam && mu == 3) ? -1. : 1.;
          double n0 = 0, n1 = 0, error = 0;
          CD dot = 0;
          for (int j = 0; j < 3; ++j) {
            n0 += std::norm(u[j]);
            n1 += std::norm(u[3 + j]);
            dot += std::conj(u[j]) * u[3 + j];
            error += std::norm(third(u, j) - phase * u[6 + j]);
          }
          if (!(std::abs(n0 - 1) < 1.e-5 && std::abs(n1 - 1) < 1.e-5 &&
                std::norm(dot) < 1.e-10 && error < 1.e-10)) {
            invalid[worker] = 1;
            return;
          }
          for (int j = 0; j < 6; ++j)
            packed[index * 6 + j] = {float(phase * u[j].real()),
                                     float(phase * u[j].imag())};
        }
      }
    });
    if (std::find(invalid.begin(), invalid.end(), 1) != invalid.end())
      throw std::runtime_error("gauge12 needs SU(3) links with periodic space "
                               "and a uniform +/- temporal boundary");
    return embedded || w.antiperiodic;
  }
} // namespace MetalCloverEnv
