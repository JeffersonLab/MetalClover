// A second measurement through the public installed-library ABI.
// Usage: public BRIDGE PREFIX WIDTH [WIDTH ...] (repeated widths reuse state).
#ifdef MC_FIXED32
#include "metalclover_api.mm"
#endif
#include "include/metalclover/metalclover.h"
#include "mapped_field.hpp"
#include "production_bridge.hpp"
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

using namespace MetalCloverEnv;
namespace {
  using Z = chroma_bridge::Complex;
  void check(int status) {
    if (status)
      throw std::runtime_error(metalclover_last_error());
  }
  void run(const std::string &path, const std::string &prefix,
           const std::vector<unsigned> &widths) {
    std::ifstream in(path, std::ios::binary);
    auto h = production::read_header(in);
    unsigned L = h.shape[0];
    if (h.shape != LatticeShape{L, L, L, 256} ||
        (L != 20 && L != 24 && L != 32))
      throw std::runtime_error("unexpected field");
    const size_t n = size_t(h.volume()) * 12, bytes = n * sizeof(Z);
    metalclover_options o;
    metalclover_default_options(&o);
    std::copy(h.shape.begin(), h.shape.end(), o.shape);
    o.method = METALCLOVER_MG;
    o.mass = h.mass;
    o.nu = h.nu;
    o.xi0 = h.xi0;
    o.clover_r = h.clover_r;
    o.clover_t = h.clover_t;
    if (L != 32) {
      LatticeShape block =
          L == 20 ? LatticeShape{5, 5, 5, 2} : LatticeShape{3, 3, 3, 8};
      std::copy(block.begin(), block.end(), o.blocks);
      o.restart = o.null_restart = 12;
      o.null_batch = 0;
      o.second_filter = 16;
      o.bottom_iterations = 4;
    }
    if (const char *s = std::getenv("HALF_TEST_RESTART")) {
      auto m = std::stoul(s);
      if (m < 2 || m > 12)
        throw std::runtime_error("unsupported restart");
      o.restart = unsigned(m);
    }
    std::cout << "PUBLIC L=" << L << " restart=" << o.restart
              << " null_restart=" << o.null_restart << std::endl;
    metalclover_context *raw = nullptr;
    {
      MappedField bridge(path);
      size_t offset = size_t(in.tellg());
      if (bridge.bytes != offset + bytes * 4)
        throw std::runtime_error("bridge size");
      check(metalclover_create(
          &o, static_cast<const char *>(bridge.data) + offset, &raw));
    }
    std::unique_ptr<metalclover_context, decltype(&metalclover_destroy)> owner(
        raw, metalclover_destroy);
#ifdef MC_FIXED32
    // Internal experiment only. This context is never used for scalar solves.
    // Retain the shared operators and transfers, as in the matched screen.
    auto &ctx = *raw;
    if (L != 32 || !ctx.half_amg || o.restart != 8 ||
        widths != std::vector<unsigned>{2, 4})
      throw std::runtime_error("expected mixed L32 widths 2 and 4");
    ctx.mg_correction.reset();
    ctx.mg.reset();
    ctx.coarse.reset();
    ctx.pre->product = {};
    ctx.op->temp = ctx.op->inverted = nil;
    for (auto *p : {ctx.pre.get(), ctx.pre1.get()})
      p->residual = p->work = p->smooth = p->b = p->x = nil;
#endif
    std::ofstream csv(prefix + ".csv");
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv << std::setprecision(17)
        << "L,call,width,setup_s,workspace_s,solve_s,seconds_per_rhs,residual_"
           "s,nominal_flops,gflops,schur,mean_iterations,max_relative,restart"
        << std::endl;
    std::vector<std::unique_ptr<MappedField>> source;
    const double scale = 1 / std::sqrt(double(n));
    unsigned call = 0;
    for (auto w : widths) {
      ++call;
      while (source.size() < w) {
        auto f = std::make_unique<MappedField>(prefix + ".source", bytes, true);
        if (unlink(f->path.c_str()))
          throw std::runtime_error("source scratch");
        auto *p = static_cast<Z *>(f->data);
        for (size_t q = 0; q < n; ++q) {
          auto z = chroma_bridge::source(q, 20261107 + source.size());
          p[q] = {z.re * scale, z.im * scale};
        }
        f->drop(0, 0, true);
        source.push_back(std::move(f));
      }
      check(metalclover_set_rhs_batch(raw, w));
#ifdef MC_FIXED32
      // Rebuild the width-dependent vectors, leaving all setup options fixed.
      ctx.batch.reset();
      ctx.options.restart = o.restart = (w == 4 ? 3 : 8);
      if (ctx.batch_width(w) != w)
        throw std::runtime_error("insufficient space for a single tile");
      std::cout << "FIXED restart=" << o.restart << " shared_Metal_GiB="
                << double(ctx.metal->device.currentAllocatedSize) / (1u << 30)
                << std::endl;
#endif
      std::vector<const void *> b(w);
      std::vector<void *> x(w);
      std::vector<std::unique_ptr<MappedField>> solutions;
      std::vector<metalclover_solve_info> info(w);
      for (unsigned i = 0; i < w; ++i) {
        auto name = prefix + "-c" + std::to_string(call) + ".metal-mg.rhs" +
                    std::to_string(i) + ".bin";
        solutions.push_back(std::make_unique<MappedField>(name, bytes, true));
        b[i] = source[i]->data;
        x[i] = solutions.back()->data;
      }
      std::cout << "PUBLIC start call=" << call << " width=" << w << std::endl;
      size_t failed = 0;
      check(metalclover_solve_full_array(raw, w, b.data(), x.data(), 1.e-12,
                                         20000, nullptr, nullptr, info.data(),
                                         &failed));
      metalclover_batch_info t{};
      check(metalclover_get_batch_info(raw, &t));
      if (failed != SIZE_MAX || t.tiles != 1 || t.maximum_resident_rhs != w ||
          t.rhs_count != w || !(t.seconds > 0))
        throw std::runtime_error("unexpected batch size");
      uint64_t f = 0, fine = 0;
      int outer = 0, iters = 0;
      double rel = 0;
      for (auto &v : info) {
        if (!v.converged || !(v.relative_residual <= 1.e-12))
          throw std::runtime_error("FP64 residual");
        f += v.nominal_operator_flops;
        fine += v.fine_flops;
        outer = std::max(outer, v.outer_iterations);
        iters += v.krylov_iterations;
        rel = std::max(rel, v.relative_residual);
      }
      if (f != t.nominal_operator_flops ||
          fine != uint64_t(h.volume() / 2) * w *
                      (11808 * t.fine_schur_dispatches + 11760 * outer))
        throw std::runtime_error("work count");
      csv << L << ',' << call << ',' << w << ','
          << metalclover_setup_seconds(raw) << ',' << t.workspace_seconds << ','
          << t.seconds << ',' << t.seconds / w << ',' << t.residual_seconds
          << ',' << f << ',' << t.nominal_operator_gflops << ','
          << t.fine_schur_dispatches << ',' << double(iters) / w << ',' << rel
          << ',' << o.restart << std::endl;
      std::cout << std::setprecision(12) << "PUBLIC result call=" << call
                << " width=" << w << " s/RHS=" << t.seconds / w
                << " GFLOP/s=" << t.nominal_operator_gflops << " rel=" << rel
                << std::endl;
#ifdef MC_FIXED32
      std::cout << "FIXED resident_Metal_GiB="
                << double(ctx.metal->device.currentAllocatedSize) / (1u << 30)
                << std::endl;
#endif
      for (auto &f : solutions)
        f->drop(0, 0, true);
    }
  }
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc < 4 || std::filesystem::exists(std::string(argv[2]) + ".csv"))
      throw std::runtime_error("usage: public BRIDGE NEW_PREFIX WIDTH ...");
    std::vector<unsigned> widths;
    for (int i = 3; i < argc; ++i) {
      auto w = std::stoul(argv[i]);
      if (w == 0 || w > 16)
        throw std::runtime_error("experimental width");
      widths.push_back(w);
    }
    run(argv[1], argv[2], widths);
  } catch (const std::exception &ex) {
    std::cerr << "FAIL " << ex.what() << std::endl;
    return 1;
  }
  return 0;
}
