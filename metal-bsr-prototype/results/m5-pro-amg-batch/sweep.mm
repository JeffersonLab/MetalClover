// Fixed-work AMG sweep. Include the same implementation as the M5 dylib so
// this benchmark can retire unused scalar storage without changing the ABI.
#include "metalclover_api.mm"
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
  void run(const std::string &path, const std::string &prefix, unsigned total) {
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
          << "L,width,offset,resident,tiles,seconds,workspace_seconds,residual_"
             "seconds,nominal_flops,operator_gflops,fine_schur_dispatches,fine_"
             "flops,coarse_flops,transfer_flops,local_vector_flops,metal_GiB,"
             "peak_RSS_GiB\n";
    cols << std::setprecision(17) << "L,width,rhs,tag,outer,krylov,relative\n";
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
    for (unsigned w = 1; w <= total; w *= 2) {
      if (w == 2) {
        retire_scalar(ctx);
        std::cout << "RETIRED_SCALAR GPU_GiB=" << allocated(ctx) << std::endl;
      }
      check(metalclover_set_rhs_batch(raw, w));
      double elapsed = 0, workspace = 0;
      uint64_t flops = 0;
      for (unsigned start = 0; start < total; start += w) {
        if (ctx.batch_width(w) != w)
          throw std::runtime_error("insufficient Metal budget");
        std::vector<std::unique_ptr<MappedField>> out;
        std::vector<const void *> b(w);
        std::vector<void *> x(w);
        std::vector<metalclover_solve_info> info(w);
        for (unsigned i = 0; i < w; ++i) {
          unsigned j = start + i;
          b[i] = src[j]->data;
          // New, zero-filled output mappings. Flush after the API timer stops.
          out.push_back(std::make_unique<MappedField>(
              prefix + "-w" + std::to_string(w) + ".metal-mg.rhs" +
                  std::to_string(j) + ".bin",
              bytes, true));
          x[i] = out.back()->data;
        }
        std::cout << "START width=" << w << " first=" << start << std::endl;
        size_t failed = 0;
        check(metalclover_solve_full_array(raw, w, b.data(), x.data(),
                                           tolerance, 20000, nullptr, nullptr,
                                           info.data(), &failed));
        metalclover_batch_info t{};
        check(metalclover_get_batch_info(raw, &t));
        if (failed != SIZE_MAX || t.tiles != 1 || t.maximum_resident_rhs != w ||
            t.rhs_count != w || !(t.seconds > 0))
          throw std::runtime_error("unexpected tile");
        int outer = 0;
        uint64_t fine = 0, coarse = 0, transfer = 0, local = 0;
        for (unsigned i = 0; i < w; ++i) {
          const auto &v = info[i];
          if (!v.converged || !(v.relative_residual <= tolerance))
            throw std::runtime_error("full FP64 residual");
          outer = std::max(outer, v.outer_iterations);
          fine += v.fine_flops;
          coarse += v.coarse_flops;
          transfer += v.transfer_flops;
          local += v.local_vector_flops;
          cols << L << ',' << w << ',' << start + i << ',' << tag + start + i
               << ',' << v.outer_iterations << ',' << v.krylov_iterations << ','
               << v.relative_residual << '\n';
        }
        uint64_t expected = uint64_t(h.volume() / 2) * w *
                            (11808 * t.fine_schur_dispatches + 11760 * outer);
        if (fine != expected ||
            fine + coarse + transfer + local != t.nominal_operator_flops)
          throw std::runtime_error("nominal work check");
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        tiles << L << ',' << w << ',' << start << ',' << t.maximum_resident_rhs
              << ',' << t.tiles << ',' << t.seconds << ','
              << t.workspace_seconds << ',' << t.residual_seconds << ','
              << t.nominal_operator_flops << ',' << t.nominal_operator_gflops
              << ',' << t.fine_schur_dispatches << ',' << fine << ',' << coarse
              << ',' << transfer << ',' << local << ',' << allocated(ctx) << ','
              << usage.ru_maxrss / GiB << std::endl;
        cols.flush();
        elapsed += t.seconds;
        workspace += t.workspace_seconds;
        flops += t.nominal_operator_flops;
        std::cout << "TILE width=" << w << " first=" << start
                  << " s_per_rhs=" << t.seconds / w
                  << " GFLOPs=" << t.nominal_operator_gflops
                  << " GPU_GiB=" << allocated(ctx) << std::endl;
        for (auto &a : out)
          a->drop(0, 0, true);
      }
      std::cout << "RESULT L=" << L << " width=" << w << " rhs=" << total
                << " s_per_rhs=" << elapsed / total
                << " nominal_GFLOPs=" << double(flops) / elapsed / 1e9
                << " workspace_s=" << workspace << std::endl;
    }
  }
} // namespace
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 4)
        throw std::runtime_error("usage: sweep BRIDGE OUT_PREFIX RHS");
      run(argv[1], argv[2], std::stoul(argv[3]));
    } catch (const std::exception &e) {
      std::cerr << "ERROR " << e.what() << std::endl;
      return 1;
    }
  }
}
