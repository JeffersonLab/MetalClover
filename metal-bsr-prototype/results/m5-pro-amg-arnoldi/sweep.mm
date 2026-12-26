// Internal access is for reusing a single hierarchy, specializing scratch
// outside the timer, and observing Arnoldi. Solve through the full array API.
#include "gram.hpp"
#include "metalclover_api.mm"
#include <ctime>
#include <iomanip>
#include <iostream>

using namespace MetalCloverEnv;
namespace {
  using Z = chroma_bridge::Complex;
  constexpr uint32_t seed = 20261107;
  struct Restart {
    unsigned cycle, rhs, used;
    double predicted, refreshed;
  };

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

  // Isolate the L1 stages after all solutions at this width are complete.
  // Freeze the last Arnoldi input and bottom correction, bypassing BiCGStab.
  // Include restriction/prolongation. The sweep times never include these
  // calls.
  void time_level1(std::ostream &out, TunedGPUCycle &pre, id<MTLBuffer> r,
                   id<MTLBuffer> z) {
    constexpr int repeats = 4;
    for (int pair = 0; pair <= 8; ++pair) {
      for (int order = 0; order < 2; ++order) {
        @autoreleasepool {
          pre.simplified = (pair + order) % 2;
          auto before = pre.m.work;
          auto cmd = [pre.m.queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          for (int j = 0; j < repeats; ++j) {
            pre.before(enc, r, z);
            pre.after(enc, r, z);
          }
          pre.finish(cmd, enc);
          // Pair zero warms both variants.
          if (pair)
            out << pre.rhs << ',' << pair << ',' << order << ','
                << (pre.simplified ? "both" : "simple") << ',' << repeats << ','
                << ([cmd GPUEndTime] - [cmd GPUStartTime]) << ','
                << (pre.m.work - before).total() << std::endl;
        }
      }
    }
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

  void run(const std::string &path, const std::string &prefix,
           const std::vector<unsigned> &widths, bool smoother,
           bool coarse_study) {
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
    {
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
    if (!ctx.half_amg || ctx.op->gauge12 ||
        ctx.mg_mode != (smoother ? AMGMode::one : AMGMode::baseline) ||
        ctx.smoother != (coarse_study ? AMGSmoother::both
                         : smoother   ? AMGSmoother::simple
                                      : AMGSmoother::standard))
      throw std::runtime_error("unexpected AMG settings at creation");
    std::cout << std::setprecision(12) << "READY L=" << L
              << " device=" << [ctx.metal->device.name UTF8String]
              << " setup_s=" << ctx.setup_seconds << std::endl;
    auto csv =
        table(prefix + ".csv",
              "L,call,width,mode,gram,restart,setup_s,prepare_s,solve_s,awake_"
              "s,residual_s,seconds_per_rhs,nominal_flops,gflops,schur,fine_"
              "steps,coarse_steps,cycles,outer,max_relative,metal_GiB");
    auto columns =
        table(prefix + ".columns.csv", "call,rhs,tag,outer,krylov,relative");
    auto trace =
        table(prefix + ".restart.csv", "call,cycle,rhs,used,qr,refreshed");
    auto gram = table(prefix + ".gram.csv", gram_header);
    std::ofstream counters, coarse_gram, coarse_trace, coarse_timer;
    if (smoother) {
      std::string header =
          "call,schur,two_hop,fine,coarse,transfer,local,n1,n2,level1_products";
      if (coarse_study) {
        header += ",off_diagonal,blocks1,blocks2,bottom_limit";
        coarse_timer =
            table(prefix + ".level1.gpu.csv",
                  "width,pair,order,mode,repeats,gpu_s,nominal_flops");
        coarse_gram = table(prefix + ".level1.gram.csv", gram_header);
        coarse_trace = table(prefix + ".level1.restart.csv",
                             "call,cycle,rhs,used,qr,refreshed");
      }
      counters = table(prefix + ".work.csv", header.c_str());
    }
    std::vector<std::unique_ptr<MappedField>> sources;
    unsigned call = 0, previous = 0, order = 0;
    const double scale = 1 / std::sqrt(double(n));
    for (auto w : widths) {
      if (w <= previous || w > (L == 20 ? 16u : L == 24 ? 8u : 4u))
        throw std::runtime_error("increasing widths required");
      if (w > 1 && previous <= 1 && L == 32)
        retire_scalar(ctx);
      previous = w;
      while (sources.size() < w) {
        auto f = std::make_unique<MappedField>(prefix + ".source", bytes, true);
        if (unlink(f->path.c_str()))
          throw std::runtime_error("source scratch");
        auto *p = static_cast<Z *>(f->data);
        for (size_t j = 0; j < n; ++j) {
          auto z = chroma_bridge::source(j, seed + sources.size());
          p[j] = {z.re * scale, z.im * scale};
        }
        f->drop(0, 0, true);
        sources.push_back(std::move(f));
      }
      check(metalclover_set_rhs_batch(raw, w));
      ctx.batch.reset();
      ctx.mg_mode = smoother ? AMGMode::one : AMGMode::baseline;
      ctx.options.restart = L == 32 && w == 4 ? 3 : o.restart;
      if (ctx.batch_width(w) != w)
        throw std::runtime_error(
            "insufficient memory for requested single tile");
      auto prepare = Clock::now();
      if (w > 1) {
        @autoreleasepool {
          ctx.batch = std::make_unique<Context::BatchWorkspace>(ctx, w);
        }
      }
      auto &fg = w == 1 ? *ctx.mg : *ctx.batch->mg;
      auto &pre = w == 1 ? *ctx.pre : *ctx.batch->pre;
      auto &pre1 = w == 1 ? *ctx.pre1 : *ctx.batch->pre1;
      auto &matrix1 = w == 1 ? *ctx.matrix1 : *ctx.batch->matrix1;
      auto &level1 = w == 1 ? *ctx.coarse : *ctx.batch->coarse;
      if (coarse_study &&
          (!pre1.simplified || !pre1.coarse_residual || !matrix1.pipes[10]))
        throw std::runtime_error("missing simplified coarse smoother");
      if (smoother && (!pre.simplified || !pre.two_hop || !pre.pipes[6]))
        throw std::runtime_error("missing simple smoother");
      fg.set_fine_arnoldi(true,
                          smoother); // compile the tiled pipeline before timing
      auto prepare_s = seconds(prepare);
      const std::string control = coarse_study ? "simple" : "one";
      const std::string variant = coarse_study ? "both"
                                  : smoother   ? "simple"
                                               : "two";
      std::vector<std::string> modes;
      if (smoother) {
        // Two paired timings in opposite order. Rotate the first mode too.
        modes = {control, variant};
        if (order++ % 2)
          std::swap(modes[0], modes[1]);
        modes.push_back(modes[1]);
        modes.push_back(modes[0]);
      } else {
        modes = {"baseline", "two", "one"};
        std::rotate(modes.begin(), modes.begin() + order++ % 3, modes.end());
      }
      const size_t timings = modes.size();
      // Repeat both tuned variants separately with full Gram products. No
      // diagnostic time is included in throughput. Check all 236 MeV widths.
      if (w == 1 || L == 32) {
        modes.push_back(control);
        modes.push_back(variant);
      }
      for (size_t j = 0; j < modes.size(); ++j) {
        @autoreleasepool {
          ++call;
          bool diagnostic = j >= timings;
          const auto &mode = modes[j];
          ctx.mg_mode = mode == "baseline" ? AMGMode::baseline
                        : mode == "two"    ? AMGMode::two
                                           : AMGMode::one;
          fg.set_fine_arnoldi(mode != "baseline", ctx.mg_mode == AMGMode::one);
          pre.simplified = mode == "simple" || mode == "both";
          pre1.simplified = mode == "both";
          auto skipped_before = matrix1.off_diagonal_products;
          auto level1_before = matrix1.applications,
               products_before = pre.products;
          std::vector<const void *> b(w);
          std::vector<void *> x(w);
          std::vector<metalclover_solve_info> info(w);
          std::vector<std::unique_ptr<MappedField>> solutions;
          for (unsigned i = 0; i < w; ++i) {
            auto name = prefix + "-c" + std::to_string(call) + ".metal-mg.rhs" +
                        std::to_string(i) + ".bin";
            solutions.push_back(
                std::make_unique<MappedField>(name, bytes, true));
            b[i] = sources[i]->data;
            x[i] = solutions.back()->data;
          }
          std::vector<Restart> restarts;
          restarts.reserve(128 * w);
          unsigned cycle = 0;
          fg.observe_basis = [&](uint32_t k) {
            ++cycle;
            if (diagnostic)
              record_gram(gram, call, cycle, k, w, fg.params.components,
                          fg.V.contents);
          };
          fg.observe_residual = [&](uint32_t r, uint32_t used, double qr,
                                    double refreshed) {
            restarts.push_back({cycle, r, used, qr, refreshed});
          };
          unsigned level1_cycle = 0;
          if (coarse_study && diagnostic) {
            level1.observe_basis = [&](uint32_t k) {
              record_gram<float>(coarse_gram, call, ++level1_cycle, k, w,
                                 level1.params.components, level1.V.contents);
            };
            level1.observe_residual = [&](uint32_t r, uint32_t used, double qr,
                                          double refreshed) {
              coarse_trace << call << ',' << level1_cycle << ',' << r << ','
                           << used << ',' << qr << ',' << refreshed << '\n';
            };
          }
          auto fine_before = pre.calls, coarse_before = pre1.calls;
          std::cout << "BEGIN call=" << call << " width=" << w
                    << " mode=" << mode << " gram=" << diagnostic
                    << " epoch=" << time(nullptr) << std::endl;
          size_t failed = 0;
          auto t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
          int rc = metalclover_solve_full_array(raw, w, b.data(), x.data(),
                                                1.e-12, 20000, nullptr, nullptr,
                                                info.data(), &failed);
          auto awake = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1.e-9;
          if (coarse_study && diagnostic) {
            level1.observe_basis = {};
            level1.observe_residual = {};
            coarse_gram.flush();
            coarse_trace.flush();
          }
          fg.observe_basis = {};
          fg.observe_residual = {};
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
            columns << call << ',' << i << ',' << seed + i << ','
                    << v.outer_iterations << ',' << v.krylov_iterations << ','
                    << v.relative_residual << '\n';
          }
          auto products = pre.products - products_before;
          auto two_hop = pre.simplified ? products : 0;
          if (smoother) {
            counters << call << ',' << t.fine_schur_dispatches << ',' << two_hop
                     << ',' << fine << ',' << coarse << ',' << transfer << ','
                     << local << ',' << ctx.a1->n << ',' << ctx.a2->n << ','
                     << matrix1.applications - level1_before;
            if (coarse_study) {
              auto skipped = matrix1.off_diagonal_products - skipped_before;
              if (skipped !=
                  (pre1.simplified ? 2 * (pre1.calls - coarse_before) : 0))
                throw std::runtime_error(
                    "mismatched coarse smoothing products");
              counters << ',' << skipped << ',' << ctx.a1->col.size() << ','
                       << ctx.a2->col.size() << ',' << o.bottom_iterations;
            }
            counters << std::endl;
          }
          if (products != 2 * (pre.calls - fine_before) ||
              total != fine + coarse + transfer + local ||
              total != t.nominal_operator_flops ||
              fine != uint64_t(h.volume() / 2) * w *
                          (11808 * t.fine_schur_dispatches + 11256 * two_hop +
                           11760 * outer))
            throw std::runtime_error("work count");
          for (auto r : restarts)
            trace << call << ',' << r.cycle << ',' << r.rhs << ',' << r.used
                  << ',' << r.predicted << ',' << r.refreshed << '\n';
          trace.flush();
          columns.flush();
          gram.flush();
          csv << L << ',' << call << ',' << w << ',' << mode << ','
              << diagnostic << ',' << fg.restart << ',' << ctx.setup_seconds
              << ',' << prepare_s << ',' << t.seconds << ',' << awake << ','
              << t.residual_seconds << ',' << t.seconds / w << ',' << total
              << ',' << t.nominal_operator_gflops << ','
              << t.fine_schur_dispatches << ',' << pre.calls - fine_before
              << ',' << pre1.calls - coarse_before << ',' << cycle << ','
              << outer << ',' << rel << ','
              << ctx.metal->device.currentAllocatedSize / 1073741824.
              << std::endl;
          std::cout << "RESULT call=" << call << " width=" << w
                    << " mode=" << mode << " gram=" << diagnostic
                    << " s/RHS=" << t.seconds / w
                    << " GFLOP/s=" << t.nominal_operator_gflops
                    << " steps=" << pre.calls - fine_before
                    << " max_rel=" << rel << " epoch=" << time(nullptr)
                    << std::endl;
          for (auto &f : solutions)
            f->drop(0, 0, true);
        }
      }
      if (coarse_study)
        time_level1(coarse_timer, pre1, level1.vcur, level1.zcur);
    }
  }
} // namespace
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      bool coarse_study = argc > 1 && std::string(argv[1]) == "--coarse";
      bool smoother =
          coarse_study || (argc > 1 && std::string(argv[1]) == "--smoother");
      if (smoother) {
        --argc;
        ++argv;
      }
      if (argc < 4)
        throw std::runtime_error(
            "usage: sweep [--smoother|--coarse] BRIDGE NEW_PREFIX WIDTH ...");
      std::vector<unsigned> widths;
      for (int i = 3; i < argc; ++i)
        widths.push_back(std::stoul(argv[i]));
      run(argv[1], argv[2], widths, smoother, coarse_study);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }
}
