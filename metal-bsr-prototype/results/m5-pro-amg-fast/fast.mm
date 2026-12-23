// Fixed-width AMG experiments using the production full-system API.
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
  void retire_scalar(Context &ctx) {
    // Subsequent calls always use exact widths >= 2. BatchWorkspace retains
    // the fine operator data, sparse matrices and inter-level transfers.
    ctx.mg_correction.reset();
    ctx.mg.reset();
    ctx.coarse.reset();
    ctx.op->temp = nil;
    ctx.op->inverted = nil;
    for (auto *p : {ctx.pre.get(), ctx.pre1.get()})
      p->residual = p->work = p->smooth = p->b = p->x = nil;
  }
#include "variants.hpp"
  void run(const std::string &path, const std::string &prefix, unsigned total,
           const std::vector<std::string> &names) {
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
    if (!total || (total & (total - 1)) ||
        total > (L == 20   ? 8u
                 : L == 24 ? 4u
                           : 2u))
      throw std::runtime_error("unsupported cohort");
    if (total < 2 || names.empty() || use_gauge12())
      throw std::runtime_error("bad width, modes or initial gauge");
    ShaderSet sp(false, total), hp(true, total);
    if (std::filesystem::exists(prefix + ".tiles.csv"))
      throw std::runtime_error("choose a fresh prefix");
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
    if (!ctx.metal->block_ldl)
      throw std::runtime_error("requires block LDL");
    std::cout << "READY device=" << [ctx.metal->device.name UTF8String]
              << " setup_s=" << metalclover_setup_seconds(raw)
              << " GPU_GiB=" << allocated(ctx) << " recommended_GiB="
              << double(ctx.metal->device.recommendedMaxWorkingSetSize) / GiB
              << std::endl;
    std::ofstream tiles(prefix + ".tiles.csv"), cols(prefix + ".columns.csv");
    tiles.exceptions(std::ios::badbit | std::ios::failbit);
    cols.exceptions(std::ios::badbit | std::ios::failbit);
    tiles << std::setprecision(17)
          << "L,width,mode,prepare_s,metal_GiB,solve_s,residual_s,flops,gflops,"
             "fine,coarse,transfer,local,"
             "schur,fg_steps,level1_steps,bottom_slots,outer,rank"
          << std::endl;
    cols << std::setprecision(17)
         << "L,width,mode,rhs,tag,outer,krylov,relative" << std::endl;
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
    retire_scalar(ctx);
    check(metalclover_set_rhs_batch(raw, total));
    int rank = 0;
    for (auto &mode : names) {
      @autoreleasepool {
        Options opts(mode);
        Workspace cfg(ctx, total, opts, sp, hp);
        std::vector<std::unique_ptr<MappedField>> out;
        std::vector<const void *> b(total);
        std::vector<void *> x(total);
        std::vector<metalclover_solve_info> info(total);
        for (unsigned j = 0; j < total; ++j) {
          b[j] = src[j]->data;
          auto name = prefix + "-" + mode + ".metal-mg.rhs" +
                      std::to_string(j) + ".bin";
          if (std::filesystem::exists(name))
            throw std::runtime_error("existing solution");
          out.push_back(std::make_unique<MappedField>(name, bytes, true));
          x[j] = out.back()->data;
        }
        std::cout << "START mode=" << mode << " width=" << total
                  << " GPU_GiB=" << allocated(ctx) << std::endl;
        size_t failed = 0;
        check(metalclover_solve_full_array(raw, total, b.data(), x.data(),
                                           tolerance, 20000, nullptr, nullptr,
                                           info.data(), &failed));
        metalclover_batch_info t{};
        check(metalclover_get_batch_info(raw, &t));
        if (failed != SIZE_MAX || t.maximum_resident_rhs != total ||
            t.tiles != 1 || t.rhs_count != total || !(t.seconds > 0))
          throw std::runtime_error("unexpected residency");
        unsigned outer = 0;
        uint64_t fine = 0, coarse = 0, transfer = 0, local = 0;
        for (unsigned j = 0; j < total; ++j) {
          auto &v = info[j];
          if (!v.converged || !(v.relative_residual <= tolerance))
            throw std::runtime_error("residual");
          outer = std::max(outer, unsigned(v.outer_iterations));
          fine += v.fine_flops;
          coarse += v.coarse_flops;
          transfer += v.transfer_flops;
          local += v.local_vector_flops;
          cols << L << ',' << total << ',' << mode << ',' << j << ',' << tag + j
               << ',' << v.outer_iterations << ',' << v.krylov_iterations << ','
               << v.relative_residual << std::endl;
        }
        auto &g = *ctx.batch;
        auto schur =
            t.fine_schur_dispatches + (cfg.fine ? cfg.fine->applications : 0);
        auto expected =
            uint64_t(h.volume() / 2) * total * (11808 * schur + 11760 * outer);
        auto steps = g.pre->calls;
        if (fine != expected || !coarse || !transfer ||
            fine + coarse + transfer + local != t.nominal_operator_flops ||
            (cfg.fine && cfg.fine->applications != 2 * steps) ||
            g.pre1->calls != g.bottom->calls ||
            g.bottom->padded_iterations !=
                g.bottom->calls * o.bottom_iterations)
          throw std::runtime_error("work counts");
        tiles << L << ',' << total << ',' << mode << ',' << cfg.prepare << ','
              << allocated(ctx) << ',' << t.seconds << ',' << t.residual_seconds
              << ',' << t.nominal_operator_flops << ','
              << t.nominal_operator_gflops << ',' << fine << ',' << coarse
              << ',' << transfer << ',' << local << ',' << schur << ',' << steps
              << ',' << g.pre1->calls << ',' << g.bottom->padded_iterations
              << ',' << outer << ',' << ++rank << std::endl;
        std::cout << "RESULT L=" << L << " mode=" << mode << " width=" << total
                  << " s/RHS=" << t.seconds / total
                  << " GFLOPs=" << t.nominal_operator_gflops
                  << " fine=" << steps << " level1=" << g.pre1->calls
                  << " outer=" << outer << std::endl;
        for (auto &a : out)
          a->drop(0, 0, true);
        ctx.batch.reset();
      }
    }
  }
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 2 && std::string(argv[1]) == "--compile") {
        for (bool math : {false, true}) {
          ShaderSet set(math, 4);
          for (auto name : {@"fk_reduce", @"fk_norm_reduce", @"hk_dots",
                            @"fast12", @"fast18", @"fast32", @"fast_sc_apply"})
            set(name);
        }
        std::cout << "PASS pipeline builds" << std::endl;
        return 0;
      }
      if (argc < 5)
        throw std::runtime_error("usage: fast bridge prefix width mode ...");
      run(argv[1], argv[2], std::stoul(argv[3]),
          std::vector<std::string>(argv + 4, argv + argc));
    } catch (const std::exception &ex) {
      std::cerr << "ERROR " << ex.what() << std::endl;
      return 1;
    }
  }
}
