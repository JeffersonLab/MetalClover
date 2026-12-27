// Experimental bottom replacement. The library defaults stay unchanged.
#include "metalclover_api.mm"

#include "stability.hpp"
#include <ctime>
#include <iomanip>
#include <iostream>

using namespace MetalCloverEnv;
namespace {
  using Z = chroma_bridge::Complex;
  constexpr uint32_t seed = 20261107;
  void check(int rc) {
    if (rc)
      throw std::runtime_error(metalclover_last_error());
  }
  std::ofstream table(const std::string &path, const char *header) {
    if (std::filesystem::exists(path))
      throw std::runtime_error("existing output");
    std::ofstream stream(path);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << std::setprecision(17) << header << std::endl;
    return stream;
  }

  void retire_scalar(Context &ctx) {
    // Only used for 32^3 once all scalar calls have completed. Retain all
    // operators and transfers. No subsequent batch may tile to width one.
    ctx.mg_correction.reset();
    ctx.mg.reset();
    ctx.coarse.reset();
    ctx.pre->product = {};
    ctx.pre->two_hop = {};
    ctx.op->temp = ctx.op->inverted = nil;
    for (auto *p : {ctx.pre.get(), ctx.pre1.get()})
      p->residual = p->work = p->smooth = p->b = p->x = nil;
  }

  using Collect =
      std::function<void(unsigned, unsigned, unsigned, MappedField &)>;
  void run(const std::string &path, const std::string &prefix, NSString *shader,
           const int *times, const void *links = nullptr,
           const double *params = nullptr, Collect collect = {},
           bool balanced = false) {
    std::ifstream in;
    production::Header h;
    if (links) {
      if (!params || !collect || !times)
        throw std::runtime_error("invalid in-memory run");
      h.shape = {32, 32, 32, 256};
      h.mass = params[0];
      h.xi0 = params[1];
      h.nu = params[2];
      h.clover_r = params[3];
      h.clover_t = params[4];
      h.time_count = 1;
      h.validate();
    } else {
      in.open(path, std::ios::binary);
      h = production::read_header(in);
    }
    unsigned L = h.shape[0];
    if (h.shape != LatticeShape{L, L, L, 256} ||
        (L != 20 && L != 24 && L != 32))
      throw std::runtime_error("unexpected field");
    const bool physical = times && times[0] >= 0;
    if (times &&
        (L != 32 || times[0] < -1 || times[0] >= 256 || times[1] < -1 ||
         times[1] >= 256 || physical != (times[1] >= 0) ||
         (physical && times[0] == times[1])))
      throw std::runtime_error("invalid 32^3 replay times");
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
    o.apply_temporal_antiperiodic = 1;
    if (L != 32) {
      LatticeShape block =
          L == 20 ? LatticeShape{5, 5, 5, 2} : LatticeShape{3, 3, 3, 8};
      std::copy(block.begin(), block.end(), o.blocks);
      o.restart = o.null_restart = 12;
      o.null_batch = 0;
      o.second_filter = 16;
      o.bottom_iterations = 4;
    }
    std::cout << "SETUP L=" << L << " restart=" << o.restart
              << " epoch=" << time(nullptr) << std::endl;
    metalclover_context *raw = nullptr;
    if (links)
      check(metalclover_create(&o, links, &raw));
    else {
      MappedField bridge(path);
      auto offset = size_t(in.tellg());
      if (bridge.bytes != offset + 4 * bytes)
        throw std::runtime_error("bridge size");
      check(metalclover_create(
          &o, static_cast<const char *>(bridge.data) + offset, &raw));
    }
    std::unique_ptr<metalclover_context, decltype(&metalclover_destroy)> owner(
        raw, metalclover_destroy);
    auto &ctx = *raw;

    if (!ctx.half_amg || ctx.op->gauge12 || ctx.mg_mode != AMGMode::one ||
        ctx.smoother != (L == 20 ? AMGSmoother::both : AMGSmoother::simple))
      throw std::runtime_error("unexpected AMG settings");
    std::cout << std::setprecision(12) << "READY L=" << L
              << " device=" << [ctx.metal->device.name UTF8String]
              << " setup_s=" << ctx.setup_seconds << std::endl;
    direct::Factors factors(ctx, 256 / (2 * o.blocks[3]), shader);
    std::cout << "FACTORED L=" << L << " slices=" << factors.T
              << " slice_dofs=" << factors.s << " entries=" << factors.entries
              << " fp32_s=" << factors.elapsed - factors.packing
              << " pack_s=" << factors.packing << std::endl;
    auto csv = table(
        prefix + ".csv",
        "L,call,width,mode,gram,setup_s,factor_s,pack_s,slices,slice_dofs,"
        "entries,prepare_s,solve_s,awake_s,residual_s,seconds_per_rhs,nominal_"
        "flops,gflops,schur,fine_steps,coarse_steps,outer,max_relative,metal_"
        "GiB,bottom_last_rel,bottom_blocks,bottom_limit,bottom_flops");
    auto columns =
        table(prefix + ".columns.csv", "call,rhs,tag,outer,krylov,relative");
    auto probe =
        table(prefix + ".bottom.csv", "width,trial,mode,gpu_ms,relative,flops");
    std::vector<unsigned> widths = {1u, L == 20 ? 8u : L == 24 ? 6u : 2u};
    if (times)
      widths = {2};
    std::vector<std::unique_ptr<MappedField>> sources;
    unsigned call = 0, previous = 0;
    const double scale = 1 / std::sqrt(double(n));
    for (auto w : widths) {
      if (w <= previous || w > (L == 20 ? 16u : L == 24 ? 8u : 4u))
        throw std::runtime_error("increasing widths required");
      if (w > 1 && previous <= 1 && L == 32)
        retire_scalar(ctx);
      previous = w;
      while (sources.size() < w) {
        if (physical) {
          auto f = std::make_unique<MappedField>(
              prefix + ".source.rhs" + std::to_string(sources.size()) + ".bin");
          if (f->bytes != bytes)
            throw std::runtime_error("bad RHS length");
          sources.push_back(std::move(f));
          continue;
        }
        auto f = std::make_unique<MappedField>(
            collect ? "" : prefix + ".source", bytes, true);
        if (!collect && unlink(f->path.c_str()))
          throw std::runtime_error("source scratch");
        auto *p = static_cast<Z *>(f->data);
        for (size_t j = 0; j < n; ++j) {
          auto z = chroma_bridge::source(j, seed + sources.size());
          p[j] = {z.re * scale, z.im * scale};
        }
        if (!collect)
          f->drop(0, 0, true);
        sources.push_back(std::move(f));
      }
      check(metalclover_set_rhs_batch(raw, w));
      ctx.batch.reset();
      if (ctx.batch_width(w) != w)
        throw std::runtime_error(
            "insufficient memory for requested single tile");
      auto prepare = Clock::now();
      if (w > 1) {
        @autoreleasepool {
          ctx.batch = std::make_unique<Context::BatchWorkspace>(ctx, w);
        }
      }

      auto &pre = w == 1 ? *ctx.pre : *ctx.batch->pre;
      auto &mid = w == 1 ? *ctx.pre1 : *ctx.batch->pre1;
      auto &bot = w == 1 ? *ctx.bottom : *ctx.batch->bottom;
      direct::Apply apply(factors, w);
      const auto original = mid.coarse;
      const auto original_check = mid.check;
      const auto prep = seconds(prepare);
      const std::string names[] = {"bicg", "cr32", "cr16"};
      auto choose = [&](unsigned mode) {
        if (!mode) {
          mid.coarse = original;
          mid.check = original_check;
        } else {
          mid.check = {};
          mid.coarse = [&apply, mode](id<MTLComputeCommandEncoder> e,
                                      id<MTLBuffer> b, id<MTLBuffer> x) {
            apply.encode(e, b, x, mode == 2);
          };
        }
      };
      auto *rhs = static_cast<Cx<float> *>(mid.b.contents);
      for (uint32_t i = 0; i < ctx.a2->n; ++i)
        for (uint32_t r = 0; r < w; ++r) {
          auto t = chroma_bridge::source(i, seed + 100 + r);
          auto alpha = 1 / std::sqrt(double(ctx.a2->n));
          rhs[i * w + r] = {float(t.re * alpha), float(t.im * alpha)};
        }
      // Identical, nonzero bottom inputs for all variants. Check in FP64
      // against the packed operator. Exclude all probes from full timings.
      for (unsigned trial = 0; trial <= 6; ++trial)
        for (unsigned q = 0; q < 3; ++q) {
          @autoreleasepool {
            auto mode = (trial + q) % 3;
            choose(mode);
            constexpr int repeats = 4;
            auto before = ctx.metal->work;
            auto cmd = [ctx.metal->queue commandBuffer];
            auto e = [cmd computeCommandEncoder];
            for (int j = 0; j < repeats; ++j)
              mid.coarse(e, mid.b, mid.x);
            mid.finish(cmd, e);
            mid.check_coarse();
            auto rel = direct::residual(bot, mid.b, mid.x);
            auto ms = 1000 * ([cmd GPUEndTime] - [cmd GPUStartTime]) / repeats;
            if (trial == 0)
              std::cout << "PROBE width=" << w << " mode=" << names[mode]
                        << " rel=" << rel << std::endl;
            if (mode && !(rel < (mode == 1 ? 1.e-4 : .01)))
              throw std::runtime_error("direct bottom residual too large");
            if (trial)
              probe << w << ',' << trial << ',' << names[mode] << ',' << ms
                    << ',' << rel << ','
                    << (ctx.metal->work - before).total() / repeats
                    << std::endl;
          }
        }
      // Default is two passes in opposite order, plus optional Gram replay.
      // The balanced trial warms once, rotates three triplets, then makes
      // three separate calls to retain complete solutions for native checks.
      const unsigned rotation[] = {2, 0, 1, 2, 1, 2, 0, 2, 0, 1, 0, 1, 2};
      const unsigned count = balanced ? 13u : times ? 7u : 6u;
      for (unsigned j = 0; j < count; ++j) {
        @autoreleasepool {
          bool diagnostic = times && j + 1 == count;
          auto id_mode = balanced ? rotation[j]
                         : diagnostic
                             ? 2u
                             : ((j < 3 ? j : 5 - j) + (w == 1 ? 0 : 2)) % 3;
          const auto &mode = names[id_mode];
          choose(id_mode);
          ++call;
          std::unique_ptr<direct::Stability> stability;
          if (diagnostic)
            stability =
                std::make_unique<direct::Stability>(prefix, call, *ctx.batch);
          std::vector<const void *> b(w);
          std::vector<void *> x(w);
          std::vector<metalclover_solve_info> info(w);
          std::vector<std::unique_ptr<MappedField>> solutions;
          for (unsigned i = 0; i < w; ++i) {
            auto name = prefix + "-c" + std::to_string(call) + ".metal-mg.rhs" +
                        std::to_string(i) + ".bin";
            solutions.push_back(std::make_unique<MappedField>(
                collect ? "" : name, bytes, true));
            b[i] = sources[i]->data;
            x[i] = solutions.back()->data;
          }

          auto f0 = pre.calls, c0 = mid.calls, b0 = bot.calls, d0 = apply.calls;
          std::cout << "BEGIN call=" << call << " width=" << w
                    << " mode=" << mode << " gram=" << diagnostic
                    << " epoch=" << time(nullptr) << std::endl;
          size_t failed = 0;
          auto t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
          int rc = metalclover_solve_full_array(raw, w, b.data(), x.data(),
                                                1.e-12, 20000, nullptr, nullptr,
                                                info.data(), &failed);
          auto awake = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1.e-9;
          check(rc);
          metalclover_batch_info t{};
          check(metalclover_get_batch_info(raw, &t));
          if (failed != SIZE_MAX || t.tiles != 1 ||
              t.maximum_resident_rhs != w || t.rhs_count != w ||
              !(t.seconds > 0) || t.workspace_seconds != 0)
            throw std::runtime_error("unexpected tile");
          uint64_t total = 0, fine = 0, coarse = 0, transfer = 0, local = 0;
          int outer = 0;
          double rel = 0;
          for (unsigned i = 0; i < w; ++i) {
            auto &v = info[i];
            if (!v.converged || !(v.relative_residual <= 1.e-12))
              throw std::runtime_error("FP64 residual");
            total += v.nominal_operator_flops;
            fine += v.fine_flops;
            coarse += v.coarse_flops;
            transfer += v.transfer_flops;
            local += v.local_vector_flops;
            outer = std::max(outer, v.outer_iterations);
            rel = std::max(rel, v.relative_residual);
            columns << call << ',' << i << ','
                    << (physical ? uint32_t(times[i]) : seed + i) << ','
                    << v.outer_iterations << ',' << v.krylov_iterations << ','
                    << v.relative_residual << '\n';
          }

          uint64_t c = mid.calls - c0, f = pre.calls - f0;
          if (total != fine + coarse + transfer + local ||
              total != t.nominal_operator_flops ||
              apply.calls - d0 != (id_mode ? c : 0) ||
              bot.calls - b0 != (id_mode ? 0 : c) || !c || !f)
            throw std::runtime_error("work or bottom call mismatch");
          uint64_t bottom_flops =
              c * w *
              (id_mode
                   ? 8 * factors.entries + 2ull * (factors.T - 2) * factors.s
                   : (2 * o.bottom_iterations +
                      1) * (2048ull * ctx.a2->col.size() + 128ull * ctx.a2->n) +
                         2ull * ctx.a2->n);
          if (stability)
            stability->finish(*ctx.batch, c);
          double last = direct::residual(bot, mid.b, mid.x);
          columns.flush();
          csv << L << ',' << call << ',' << w << ',' << mode << ','
              << diagnostic << ',' << ctx.setup_seconds << ','
              << factors.elapsed - factors.packing << ',' << factors.packing
              << ',' << factors.T << ',' << factors.s << ',' << factors.entries
              << ',' << prep << ',' << t.seconds << ',' << awake << ','
              << t.residual_seconds << ',' << t.seconds / w << ',' << total
              << ',' << t.nominal_operator_gflops << ','
              << t.fine_schur_dispatches << ',' << f << ',' << c << ',' << outer
              << ',' << rel << ','
              << ctx.metal->device.currentAllocatedSize / 1073741824. << ','
              << last << ',' << ctx.a2->col.size() << ',' << o.bottom_iterations
              << ',' << bottom_flops << std::endl;
          std::cout << "RESULT call=" << call << " width=" << w
                    << " mode=" << mode << " s/RHS=" << t.seconds / w
                    << " fine=" << f << " coarse=" << c << " max_rel=" << rel
                    << " epoch=" << time(nullptr) << std::endl;
          for (unsigned i = 0; i < w; ++i) {
            if (collect)
              collect(call, id_mode, i, *solutions[i]);
            else
              solutions[i]->drop(0, 0, true);
          }
        }
      }
      mid.coarse = original;
      mid.check = original_check;
    }
  }
} // namespace
#ifndef METALCLOVER_IN_MEMORY_TEST
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 4 && argc != 6)
        throw std::runtime_error("usage: direct BRIDGE PREFIX SHADER [T0 T1]");
      int times[2]{};
      if (argc == 6) {
        times[0] = std::stoi(argv[4]);
        times[1] = std::stoi(argv[5]);
      }
      run(argv[1], argv[2], [NSString stringWithUTF8String:argv[3]],
          argc == 6 ? times : nullptr);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }
}
#endif
