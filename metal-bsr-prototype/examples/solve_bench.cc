// Repeated full-system public API solves on a fixed, manufactured problem.
#include "../production_bridge.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <metalclover/metalclover.h>
#include <string>
#include <vector>

using namespace MetalCloverEnv;

namespace {
  using Z = std::complex<double>;
  using Field = std::vector<Z>;

  void check(int status) {
    if (status)
      throw std::runtime_error(metalclover_last_error());
  }

  size_t count(const std::string &s) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
      throw std::runtime_error("expected an integer");
    const size_t n = std::stoul(s);
    if (n < 1 || n > 64)
      throw std::runtime_error("expected a count in 1..64");
    return n;
  }

  Z phase(size_t i, uint32_t seed) {
    auto z = chroma_bridge::source(i, seed);
    return {z.re, z.im};
  }

  // Three embedded SU(2) rotations per link give noncommuting SU(3) links.
  Field gauge(const std::string &path, production::Header &h) {
    if (path != "-") {
      std::ifstream in(path, std::ios::binary);
      if (!in)
        throw std::runtime_error("cannot open " + path);
      h = production::read_header(in);
      Field links(size_t(h.volume()) * 36);
      chroma_bridge::read(in, links.data(), links.size());
      return links;
    }
    h.shape = {8, 8, 8, 16};
    h.mass = 0.2;
    Field links(size_t(h.volume()) * 36);
    const double c = std::cos(0.15), s = std::sin(0.15);
    for (size_t i = 0; i < links.size(); i += 9) {
      Z *u = links.data() + i;
      u[0] = u[4] = u[8] = 1;
      for (int a = 0; a < 3; ++a) {
        int b = (a + 1) % 3;
        Z z = s * phase(i + a, 12345);
        for (int j = 0; j < 3; ++j) {
          Z x = u[3 * a + j], y = u[3 * b + j];
          u[3 * a + j] = c * x + z * y;
          u[3 * b + j] = c * y - std::conj(z) * x;
        }
      }
    }
    return links;
  }

  double relative(const Field &x, const Field &ref) {
    double error = 0, norm = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      error += std::norm(x[i] - ref[i]);
      norm += std::norm(ref[i]);
    }
    return std::sqrt(error / norm);
  }

  double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
  }
} // namespace

int main(int argc, char **argv) {
  try {
    std::string path = argc > 1 ? argv[1] : "-";
    std::string method = argc > 2 ? argv[2] : "bicg";
    if (path == "--help" || argc > 5 || (method != "bicg" && method != "mg")) {
      std::printf("Usage: %s [bridge|-] [bicg|mg] [rhs=8] [repeats=3]\n"
                  "Use - for synthetic 8x8x8x16 links. Counts are 1..64.\n",
                  argv[0]);
      return path == "--help" ? 0 : 1;
    }
    const size_t rhs = argc > 3 ? count(argv[3]) : 8;
    const size_t repeats = argc > 4 ? count(argv[4]) : 3;
    production::Header h;
    metalclover_context *raw = nullptr;
    {
      auto links = gauge(path, h);
      metalclover_options o;
      metalclover_default_options(&o);
      std::copy(h.shape.begin(), h.shape.end(), o.shape);
      o.mass = h.mass;
      o.xi0 = h.xi0;
      o.nu = h.nu;
      o.clover_r = h.clover_r;
      o.clover_t = h.clover_t;
      o.method = method == "mg" ? METALCLOVER_MG : METALCLOVER_BICGSTAB;
      if (path == "-")
        o.second_filter = 4;
      if (h.shape == LatticeShape{12, 12, 12, 96}) {
        const LatticeShape blocks{3, 3, 3, 8};
        std::copy(blocks.begin(), blocks.end(), o.blocks);
      }
      check(metalclover_create(&o, links.data(), &raw));
    }
    std::unique_ptr<metalclover_context, decltype(&metalclover_destroy)> ctx(
        raw, metalclover_destroy);
    check(metalclover_set_rhs_batch(raw, rhs));
    const size_t n = size_t(h.volume()) * 12;
    std::vector<Field> exact(rhs, Field(n)), b(rhs, Field(n)), x(rhs, Field(n));
    std::vector<const void *> src(rhs);
    std::vector<void *> dst(rhs);
    for (size_t r = 0; r < rhs; ++r) {
      for (size_t i = 0; i < n; ++i)
        exact[r][i] = phase(i, 771337 + r);
      check(metalclover_apply_full(raw, exact[r].data(), b[r].data()));
      src[r] = b[r].data();
      dst[r] = x[r].data();
    }
    constexpr double tolerance = 1e-12;
    constexpr int limit = 20000;
    int min_iter = limit, max_iter = 0;
    double max_residual = 0, max_error = 0;
    std::vector<double> seconds, rates, residual_seconds;
    std::vector<metalclover_solve_info> info(rhs);
    metalclover_batch_info batch{};
    Field product(n);
    for (size_t trial = 0; trial <= repeats; ++trial) {
      for (auto &column : x)
        std::fill(column.begin(), column.end(), Z{});
      check(metalclover_solve_full_array(raw, rhs, src.data(), dst.data(),
                                         tolerance, limit, nullptr, nullptr,
                                         info.data(), nullptr));
      check(metalclover_get_batch_info(raw, &batch));
      if (trial) { // Exclude first-use pipeline and workspace creation.
        seconds.push_back(batch.seconds);
        rates.push_back(batch.nominal_operator_gflops);
        residual_seconds.push_back(batch.residual_seconds);
      }
      for (size_t r = 0; r < rhs; ++r) {
        check(metalclover_apply_full(raw, x[r].data(), product.data()));
        double residual = relative(product, b[r]);
        double error = relative(x[r], exact[r]);
        if (!info[r].converged || !(residual <= tolerance) || !(error <= 1e-9))
          throw std::runtime_error("FP64 check failed on RHS " +
                                   std::to_string(r));
        min_iter = std::min(min_iter, info[r].krylov_iterations);
        max_iter = std::max(max_iter, info[r].krylov_iterations);
        max_residual = std::max(max_residual, residual);
        max_error = std::max(max_error, error);
      }
    }
    double elapsed = median(seconds);
    std::printf("shape=%ux%ux%ux%u method=%s rhs=%zu width=%zu tiles=%zu "
                "repeats=%zu setup_s=%.6f median_s=%.6f s_per_rhs=%.6f "
                "nominal_operator_gflops=%.3f residual_s=%.6f "
                "iterations=%d..%d max_residual=%.3e max_solution_error=%.3e\n",
                h.shape[0], h.shape[1], h.shape[2], h.shape[3], method.c_str(),
                rhs, batch.maximum_resident_rhs, batch.tiles, repeats,
                metalclover_setup_seconds(raw), elapsed, elapsed / rhs,
                median(rates), median(residual_seconds), min_iter, max_iter,
                max_residual, max_error);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "solve_bench: %s\n", e.what());
    return 1;
  }
}
