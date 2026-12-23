// Matched precision variants at one RHS per API call.
#include "metalclover_api.mm"
#include <atomic>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using namespace MetalCloverEnv;
namespace {
  constexpr double tolerance = 1e-12;
  constexpr uint32_t tag = 20261107;
  constexpr double GiB = 1073741824.;

  void check(int status) {
    if (status)
      throw std::runtime_error(metalclover_last_error());
  }
  double allocated(Context &ctx) {
    return double(ctx.metal->device.currentAllocatedSize) / GiB;
  }
#include "modes.hpp"
  void run(const std::string &path, const std::string &prefix, unsigned total) {
    if (use_half_amg())
      throw std::runtime_error("this experiment needs a stock input hierarchy");
    std::cout << std::setprecision(17);
    std::ifstream in(path, std::ios::binary);
    production::Header h = production::read_header(in);
    const auto L = h.shape[0];
    if (h.shape != LatticeShape{L, L, L, 256} ||
        (L != 20 && L != 24 && L != 32))
      throw std::runtime_error("unexpected field");
    const size_t n = size_t(h.volume()) * 12, bytes = n * sizeof(D);
    if (total != 2)
      throw std::runtime_error("expected two independent sources");
    if (std::filesystem::exists(prefix + ".csv"))
      throw std::runtime_error("choose a fresh prefix");
    auto started = Clock::now();
    Kernels storage(false), arithmetic(true);
    std::cout << "BUILD seconds=" << seconds(started) << std::endl;
    metalclover_options o;
    metalclover_default_options(&o);
    std::copy(h.shape.begin(), h.shape.end(), o.shape);
    o.mass = h.mass;
    o.xi0 = h.xi0;
    o.nu = h.nu;
    o.clover_r = h.clover_r;
    o.clover_t = h.clover_t;
    o.method = METALCLOVER_MG;
    if (L != 32) {
      LatticeShape blocks =
          L == 20 ? LatticeShape{5, 5, 5, 2} : LatticeShape{3, 3, 3, 8};
      std::copy(blocks.begin(), blocks.end(), o.blocks);
      o.restart = o.null_restart = 12;
      o.null_batch = 0;
      o.second_filter = 16;
      o.bottom_iterations = 4;
    }
    std::cout << "BEGIN L=" << L << " mass=" << o.mass << " rhs=" << total
              << " restart=" << o.restart << " null_batch=" << o.null_batch
              << std::endl;
    Context *raw = nullptr;
    {
      MappedField bridge(path);
      size_t offset = size_t(in.tellg());
      if (bridge.bytes != offset + bytes * 4)
        throw std::runtime_error("bridge size");
      check(metalclover_create(
          &o, static_cast<const char *>(bridge.data) + offset, &raw));
    }
    std::unique_ptr<Context, decltype(&metalclover_destroy)> owner(
        raw, metalclover_destroy);
    auto &ctx = *raw;
    if (!ctx.metal->block_ldl || ctx.op->gauge12)
      throw std::runtime_error("requires block LDL and stock input links");
    std::cout << "READY device=" << [ctx.metal->device.name UTF8String]
              << " setup_s=" << metalclover_setup_seconds(raw)
              << " GPU_GiB=" << allocated(ctx) << " recommended_GiB="
              << double(ctx.metal->device.recommendedMaxWorkingSetSize) / GiB
              << std::endl;
    started = Clock::now();
    Packed half_coefficients(ctx);
    const double packing = seconds(started);
    Mode base("fp32", ctx), packed("store16", ctx, half_coefficients, storage),
        mixed("math16", ctx, half_coefficients, arithmetic);
    Mode compressed("gauge12", ctx);
    started = Clock::now();
    compressed.compress_gauge();
    const double compression = seconds(started);
    std::cout << "GAUGE12 seconds=" << compression
              << " original_bytes=" << base.fine.links.length
              << " compressed_bytes=" << compressed.fine.links.length
              << " effective_ap=" << compressed.fine.gauge_ap << std::endl;
    std::array<Mode *, 4> modes = {&base, &compressed, &packed, &mixed};
    std::cout << "PACKED seconds=" << packing
              << " bytes=" << half_coefficients.bytes
              << " total_GPU_GiB=" << allocated(ctx) << std::endl;
    std::ofstream csv(prefix + ".csv");
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << std::setprecision(17)
        << "L,mode,rhs,tag,setup_s,pack_s,packed_bytes,solve_s,residual_s,"
           "relative,"
           "outer,fine_iters,coarse_iters,bottom_calls,bottom_iters,bottom_"
           "slots,"
           "bottom_worst,schur_products,pre_schur_products,level1_products,"
           "level2_products,fine_flops,coarse_flops,transfer_flops,local_flops,"
           "nominal_flops,operator_gflops"
        << std::endl;
    const double scale = 1 / std::sqrt(double(n));
    std::vector<std::unique_ptr<MappedField>> src;
    for (unsigned i = 0; i < total; ++i) {
      auto a = std::make_unique<MappedField>(
          prefix + ".src" + std::to_string(i), bytes, true);
      if (unlink(a->path.c_str()))
        throw std::runtime_error("unlink scratch source");
      D *p = static_cast<D *>(a->data);
      chunks(uint32_t(n), o.workers, [&](int, uint32_t begin, uint32_t end) {
        for (size_t k = begin; k < end; ++k) {
          auto z = chroma_bridge::source(k, tag + i);
          p[k] = {scale * z.re, scale * z.im};
        }
      });
      a->drop(0, 0, true);
      src.push_back(std::move(a));
    }
    for (unsigned i = 0; i < total; ++i) {
      if (i)
        std::reverse(modes.begin(), modes.end());
      for (auto *mode : modes) {
        @autoreleasepool {
          mode->activate(ctx, base);
          MappedField out(prefix + "-" + mode->name + ".metal-mg.rhs" +
                              std::to_string(i) + ".bin",
                          bytes, true);
          const void *b = src[i]->data;
          void *x = out.data;
          metalclover_solve_info v{};
          size_t failed = 0;
          std::cout << "START L=" << L << " mode=" << mode->name << " rhs=" << i
                    << std::endl;
          check(metalclover_solve_full_array(raw, 1, &b, &x, tolerance, 20000,
                                             nullptr, nullptr, &v, &failed));
          metalclover_batch_info t{};
          check(metalclover_get_batch_info(raw, &t));
          if (failed != SIZE_MAX || t.tiles != 1 ||
              t.maximum_resident_rhs != 1 || t.rhs_count != 1 ||
              !(t.seconds > 0) || !v.converged ||
              !(v.relative_residual <= tolerance))
            throw std::runtime_error(
                "unexpected tile or excessive true residual");
          auto &bot = *ctx.bottom;
          uint64_t schur = t.fine_schur_dispatches + mode->fine.applications;
          if (v.fine_flops + v.coarse_flops + v.transfer_flops +
                      v.local_vector_flops !=
                  t.nominal_operator_flops ||
              ctx.pre->calls != uint64_t(v.krylov_iterations) ||
              ctx.pre1->calls != bot.calls ||
              mode->fine.applications != 2 * ctx.pre->calls || !bot.calls ||
              !v.transfer_flops ||
              bot.padded_iterations != bot.calls * o.bottom_iterations)
            throw std::runtime_error("unexpected work counts");
          csv << L << ',' << mode->name << ',' << i << ',' << tag + i << ','
              << metalclover_setup_seconds(raw) << ',' << packing << ','
              << half_coefficients.bytes << ',' << t.seconds << ','
              << t.residual_seconds << ',' << v.relative_residual << ','
              << v.outer_iterations << ',' << v.krylov_iterations << ','
              << ctx.pre1->calls << ',' << bot.calls << ',' << bot.iterations
              << ',' << bot.padded_iterations << ',' << bot.worst_true << ','
              << schur << ',' << mode->fine.applications << ','
              << ctx.matrix1->applications << ',' << bot.applications << ','
              << v.fine_flops << ',' << v.coarse_flops << ','
              << v.transfer_flops << ',' << v.local_vector_flops << ','
              << t.nominal_operator_flops << ',' << t.nominal_operator_gflops
              << std::endl;
          std::cout << "SOLVE mode=" << mode->name << " rhs=" << i
                    << " seconds=" << t.seconds
                    << " GFLOPs=" << t.nominal_operator_gflops
                    << " outer=" << v.outer_iterations
                    << " fine=" << v.krylov_iterations
                    << " coarse=" << ctx.pre1->calls
                    << " bottom=" << bot.iterations
                    << " rel=" << v.relative_residual << std::endl;
          out.drop(0, 0, true);
        }
      }
    }
    std::cout << "FINISHED L=" << L << std::endl;
  }
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 2 && std::string(argv[1]) == "--compile") {
        Kernels storage(false), arithmetic(true);
        return 0;
      }
      if (argc != 3)
        throw std::runtime_error("usage: precision BRIDGE OUT_PREFIX");
      run(argv[1], argv[2], 2);
    } catch (const std::exception &e) {
      std::cerr << "ERROR " << e.what() << std::endl;
      return 1;
    }
  }
}
