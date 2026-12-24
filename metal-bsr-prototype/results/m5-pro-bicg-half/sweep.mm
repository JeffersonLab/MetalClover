// One full-system solve per width, through the public library. Native Chroma
// later verifies the unmodified FP64 output using independently loaded links.
#include "include/metalclover/metalclover.h"
#include "mapped_field.hpp"
#include "production_bridge.hpp"
#import <Metal/Metal.h>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

using namespace MetalCloverEnv;
namespace {
  constexpr uint32_t seed = 20261107;
  using Z = chroma_bridge::Complex;
  void check(int status) {
    if (status)
      throw std::runtime_error(metalclover_last_error());
  }
  void run(const std::string &path, const std::string &prefix, unsigned w) {
    std::ifstream in(path, std::ios::binary);
    auto h = production::read_header(in);
    unsigned L = h.shape[0];
    if (h.shape != LatticeShape{L, L, L, 256} ||
        (L != 20 && L != 24 && L != 32) || !w ||
        w > (L == 20   ? 16u
             : L == 24 ? 8u
                       : 4u))
      throw std::runtime_error("unexpected field or width");
    const size_t n = size_t(h.volume()) * 12, bytes = n * sizeof(Z);
    const char *mode = std::getenv("METALCLOVER_BICGSTAB_MODE");
    if (!mode || std::filesystem::exists(prefix + ".tile.csv"))
      throw std::runtime_error("expected explicit mode and a new prefix");
    metalclover_options o;
    metalclover_default_options(&o);
    std::copy(h.shape.begin(), h.shape.end(), o.shape);
    o.method = METALCLOVER_BICGSTAB;
    o.mass = h.mass;
    o.nu = h.nu;
    o.xi0 = h.xi0;
    o.clover_r = h.clover_r;
    o.clover_t = h.clover_t;
    o.apply_temporal_antiperiodic = 1;
    metalclover_context *raw = nullptr;
    {
      MappedField bridge(path);
      auto offset = size_t(in.tellg());
      if (bridge.bytes != offset + bytes * 4)
        throw std::runtime_error("bridge size");
      check(metalclover_create(
          &o, static_cast<const char *>(bridge.data) + offset, &raw));
    }
    std::unique_ptr<metalclover_context, decltype(&metalclover_destroy)> owner(
        raw, metalclover_destroy);
    check(metalclover_set_rhs_batch(raw, w));
    std::vector<std::unique_ptr<MappedField>> sources, solutions;
    std::vector<const void *> b(w);
    std::vector<void *> x(w);
    std::vector<metalclover_solve_info> info(w);
    const double scale = 1 / std::sqrt(double(n));
    for (unsigned r = 0; r < w; ++r) {
      auto f = std::make_unique<MappedField>(prefix + ".source", bytes, true);
      if (unlink(f->path.c_str()))
        throw std::runtime_error("source scratch");
      auto *p = static_cast<Z *>(f->data);
      for (size_t q = 0; q < n; ++q) {
        auto z = chroma_bridge::source(q, seed + r);
        p[q] = {z.re * scale, z.im * scale};
      }
      f->drop(0, 0, true);
      b[r] = f->data;
      sources.push_back(std::move(f));
      auto name = prefix + ".metal-bicgstab.rhs" + std::to_string(r) + ".bin";
      solutions.push_back(std::make_unique<MappedField>(name, bytes, true));
      x[r] = solutions.back()->data;
    }
    auto dev = MTLCreateSystemDefaultDevice();
    std::cout << std::setprecision(12) << "START L=" << L << " mode=" << mode
              << " width=" << w << " device=" << [dev.name UTF8String]
              << " setup_s=" << metalclover_setup_seconds(raw)
              << " epoch=" << time(nullptr) << std::endl;
    size_t failed = 0;
    auto t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    int rc =
        metalclover_solve_full_array(raw, w, b.data(), x.data(), 1.e-12, 20000,
                                     nullptr, nullptr, info.data(), &failed);
    auto awake = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1.e-9;
    std::string error = rc ? metalclover_last_error() : "";
    metalclover_batch_info t{};
    check(metalclover_get_batch_info(raw, &t));
    if (rc) {
      for (unsigned r = 0; r < w; ++r)
        std::cout << "INCOMPLETE rhs=" << r
                  << " outer=" << info[r].outer_iterations
                  << " iters=" << info[r].krylov_iterations
                  << " rel=" << info[r].relative_residual << std::endl;
      throw std::runtime_error(error);
    }
    if (failed != SIZE_MAX || t.tiles != 1 || t.maximum_resident_rhs != w ||
        t.rhs_count != w || !(t.seconds > 0) || t.fine_schur_dispatches % 2)
      throw std::runtime_error("unexpected batch");
    uint64_t total = 0, fine = 0, active = 0;
    int outer = 0;
    std::ofstream cols(prefix + ".columns.csv");
    cols.exceptions(std::ios::badbit | std::ios::failbit);
    cols << std::setprecision(17)
         << "L,mode,width,rhs,tag,outer,krylov,relative\n";
    for (unsigned r = 0; r < w; ++r) {
      const auto &v = info[r];
      if (!v.converged || !(v.relative_residual <= 1.e-12) || v.coarse_flops ||
          v.transfer_flops)
        throw std::runtime_error("full FP64 residual or coarse work");
      total += v.nominal_operator_flops;
      fine += v.fine_flops;
      outer = std::max(outer, v.outer_iterations);
      active += 2 * v.krylov_iterations + v.outer_iterations;
      cols << L << ',' << mode << ',' << w << ',' << r << ',' << seed + r << ','
           << v.outer_iterations << ',' << v.krylov_iterations << ','
           << v.relative_residual << '\n';
    }
    const uint64_t sites = uint64_t(h.volume() / 2);
    if (total != t.nominal_operator_flops ||
        fine != sites * w * (11808 * t.fine_schur_dispatches + 11760 * outer) ||
        total != sites * w * 11808 * (t.fine_schur_dispatches + outer) ||
        total < sites * 11808 * active)
      throw std::runtime_error("operator work mismatch");
    std::ofstream csv(prefix + ".tile.csv");
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << std::setprecision(17)
        << "L,mode,width,setup_s,workspace_s,solve_s,awake_s,residual_s,"
           "seconds_per_rhs,nominal_flops,operator_gflops,active_flops,schur,"
           "outer,metal_GiB\n"
        << L << ',' << mode << ',' << w << ',' << metalclover_setup_seconds(raw)
        << ',' << t.workspace_seconds << ',' << t.seconds << ',' << awake << ','
        << t.residual_seconds << ',' << t.seconds / w << ',' << total << ','
        << t.nominal_operator_gflops << ',' << sites * 11808 * active << ','
        << t.fine_schur_dispatches << ',' << outer << ','
        << dev.currentAllocatedSize / 1073741824. << std::endl;
    std::cout << "RESULT L=" << L << " mode=" << mode << " width=" << w
              << " s/RHS=" << t.seconds / w
              << " GFLOP/s=" << t.nominal_operator_gflops
              << " awake_s=" << awake << " epoch=" << time(nullptr)
              << std::endl;
    for (auto &f : solutions)
      f->drop(0, 0, true);
  }
} // namespace
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 4)
        throw std::runtime_error("usage: sweep BRIDGE NEW_PREFIX WIDTH");
      run(argv[1], argv[2], std::stoul(argv[3]));
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }
}
