// Synchronized, matched FP32 Schur products on the original anisotropic fields.
// Usage: schur cfg1000.bridge output.csv
#include "metalclover_api.mm"
#include <array>
#include <iomanip>
#include <iostream>

using namespace MetalCloverEnv;
namespace {
  constexpr int workers = 8, repeats = 6, products = 4;
  constexpr uint32_t first_tag = 20261107;
  using Samples = std::array<double, repeats>;
  using Complex = Cx<float>;

  double median(Samples s) {
    std::sort(s.begin(), s.end());
    return .5 * (s[repeats / 2 - 1] + s[repeats / 2]);
  }

  // One Schur application per command buffer, including both hops and both
  // local clover operations. Use the same immutable input for every product.
  double apply(GPUCompactSchur &op, id<MTLBuffer> x, id<MTLBuffer> y) {
    @autoreleasepool {
      auto cmd = [op.m.queue commandBuffer];
      auto enc = [cmd computeCommandEncoder];
      op.encode(enc, x, y);
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("Metal Schur command failed");
      const double gpu = [cmd GPUEndTime] - [cmd GPUStartTime];
      if (!(gpu > 0))
        throw std::runtime_error("missing Metal GPU timestamps");
      return gpu;
    }
  }

  struct Error {
    double global, worst;
  };

  Error compare(id<MTLBuffer> full, id<MTLBuffer> packed, uint32_t n,
                uint32_t width) {
    const auto *a = static_cast<const Complex *>([full contents]);
    const auto *b = static_cast<const Complex *>([packed contents]);
    struct Partial {
      double norm = 0, delta = 0;
    };
    std::vector<Partial> sums(workers * width);
    chunks(n, workers, [&](int worker, uint32_t begin, uint32_t end) {
      auto *local = sums.data() + worker * width;
      for (size_t i = begin; i < end; ++i)
        for (uint32_t r = 0; r < width; ++r) {
          size_t q = i * width + r;
          double re = a[q].re, im = a[q].im;
          double dr = re - b[q].re, di = im - b[q].im;
          local[r].norm += re * re + im * im;
          local[r].delta += dr * dr + di * di;
        }
    });
    double norm = 0, delta = 0, worst = 0;
    for (uint32_t r = 0; r < width; ++r) {
      Partial col;
      for (int k = 0; k < workers; ++k) {
        col.norm += sums[k * width + r].norm;
        col.delta += sums[k * width + r].delta;
      }
      double rel = std::sqrt(col.delta / col.norm);
      if (!(col.norm > 0 && rel < 1.e-6))
        throw std::runtime_error("Schur output mismatch for RHS " +
                                 std::to_string(r));
      worst = std::max(worst, rel);
      norm += col.norm;
      delta += col.delta;
    }
    return {std::sqrt(delta / norm), worst};
  }

  void measure(const production::Header &h, uint32_t width,
               GPUCompactSchur &full, GPUCompactSchur &packed,
               std::ostream &csv) {
    auto &m = full.m;
    const uint32_t n = (h.volume() / 2) * 12;
    const size_t elements = size_t(n) * width;
    const uint64_t work = uint64_t(h.volume() / 2) * 11808;
    GPUCompactSchur *ops[] = {&full, &packed};
    for (int v = 0; v < 2; ++v) {
      auto &op = *ops[v];
      size_t expected_links = size_t(h.volume()) * 4 * (v ? 12 : 18);
      if (op.rhs != width || op.gauge12 != bool(v) || !op.gauge_ap ||
          op.eo.outputs != elements || op.oe.outputs != elements ||
          op.links.length != expected_links * sizeof(float))
        throw std::runtime_error("unexpected width, boundary or link layout");
    }
    auto allocate = [&]() {
      auto buffer = [m.device newBufferWithLength:elements * sizeof(Complex)
                                          options:MTLResourceStorageModeShared];
      if (!buffer)
        throw std::runtime_error("Schur spinor allocation");
      return buffer;
    };
    auto x = allocate();
    id<MTLBuffer> y[] = {allocate(), allocate()};
    auto *input = static_cast<Complex *>([x contents]);
    const float scale = 1. / std::sqrt(double(n));
    chunks(n, workers, [&](int, uint32_t begin, uint32_t end) {
      for (size_t i = begin; i < end; ++i)
        for (uint32_t r = 0; r < width; ++r) {
          auto z = chroma_bridge::source(i, first_tag + r);
          input[i * width + r] = {float(scale * z.re), float(scale * z.im)};
        }
    });
    // Warm the pipelines and touch every workspace page before measuring.
    for (int v : {0, 1, 1, 0})
      apply(*ops[v], x, y[v]);
    Samples wall[2]{}, gpu[2]{};
    for (int i = 0; i < repeats; ++i) {
      for (int position = 0; position < 2; ++position) {
        int v = position ^ (i % 2);
        auto &op = *ops[v];
        auto before = m.work;
        uint64_t initial = op.applications;
        auto start = Clock::now();
        for (int j = 0; j < products; ++j)
          gpu[v][i] += apply(op, x, y[v]);
        wall[v][i] = seconds(start);
        auto counts = m.work - before;
        if (op.applications - initial != products ||
            counts.fine != work * width * products ||
            counts.total() != counts.fine || !(wall[v][i] > 0))
          throw std::runtime_error("unexpected Schur work or time");
      }
    }
    auto error = compare(y[0], y[1], n, width);
    for (int v = 0; v < 2; ++v) {
      double t = median(wall[v]) / (width * products);
      double gpu_t = median(gpu[v]) / (width * products);
      double rate = double(work) / (1.e9 * t);
      csv << h.shape[0] << ',' << width << ',' << (v ? 12 : 18) << ','
          << ops[v]->links.length << ',' << error.global << ',' << error.worst
          << ',' << repeats << ',' << products << ',' << work << ',' << t << ','
          << rate << ',' << gpu_t;
      for (double value : wall[v])
        csv << ',' << value;
      for (double value : gpu[v])
        csv << ',' << value;
      csv << std::endl;
      std::cout << "SCHUR L=" << h.shape[0] << " width=" << width
                << " reals=" << (v ? 12 : 18)
                << " link_bytes=" << ops[v]->links.length
                << " max_rhs_relative_l2=" << error.worst << " s_per_rhs=" << t
                << " GFLOPs=" << rate << " gpu_s_per_rhs=" << gpu_t
                << std::endl;
    }
  }

  void run(const std::string &path, const std::string &output) {
    if (std::filesystem::exists(output))
      throw std::runtime_error("choose a fresh CSV path");
    std::ifstream in(path, std::ios::binary);
    auto h = production::read_header(in);
    const auto L = h.shape[0];
    const size_t offset = size_t(in.tellg());
    MappedField bridge(path);
    // Each site has four FP64 gauge matrices plus a Chroma probe spinor.
    if (h.shape != LatticeShape{L, L, L, 256} ||
        (L != 20 && L != 24 && L != 32) ||
        bridge.bytes !=
            offset + size_t(h.volume()) * (4 * sizeof(M3) + 12 * sizeof(D)))
      throw std::runtime_error("unexpected field geometry or bridge size");
    MetalRun m(metalclover_shader);
    if (!m.block_ldl)
      throw std::runtime_error("requires block LDL");
    std::cout << std::setprecision(17)
              << "BEGIN device=" << [m.device.name UTF8String] << " L=" << L
              << " mass=" << h.mass << " spatial_weight=" << h.nu / h.xi0
              << " BC=1,1,1,-1" << std::endl;
    // These Chroma exports contain unphased links and use temporal AP.
    LowMemoryClover c(bridge, h, offset, workers, true, false);
    GPUCompactSchur full(m, c, false), packed(m, c, true);
    release_storage(c.links32);
    release_storage(c.inverseEven32);
    release_storage(c.oddA32);
    c.drop_coefficients();
    std::ofstream csv(output);
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << std::setprecision(17)
        << "L,width,reals,link_bytes,relative_l2,max_rhs_relative_l2,repeats,"
           "products_per_repeat,nominal_flops_per_rhs,seconds_per_rhs,"
           "operator_gflops,gpu_seconds_per_rhs";
    for (const char *key : {"wall_s_", "gpu_s_"})
      for (int i = 1; i <= repeats; ++i)
        csv << ',' << key << i;
    csv << std::endl;
    @autoreleasepool {
      measure(h, 1, full, packed, csv);
    }
    full.temp = full.inverted = packed.temp = packed.inverted = nil;
    uint32_t width = L == 20 ? 16 : L == 24 ? 8 : 4;
    GPUCompactSchur wide_full(full, width), wide_packed(packed, width);
    measure(h, width, wide_full, wide_packed, csv);
    std::cout << "PASS matched Schur products L=" << L << std::endl;
  }
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 3)
        throw std::runtime_error("usage: schur BRIDGE OUTPUT_CSV");
      run(argv[1], argv[2]);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }
}
