// Fine-grid gauge reconstruction regression. Build with the same embedded
// Metal library and flags as the benchmark. No field files are required.
#include "metalclover_api.mm"

using namespace MetalCloverEnv;
namespace {
  using Spinor = std::vector<Cx<float>>;
  constexpr LatticeShape shape{4, 4, 4, 8};

  void test_rejections(WilsonSystem w) {
    Spinor packed(size_t(w.a.p.rows) * 24);
    auto reject = [&](const char *label) {
      try {
        pack_gauge12(w, packed.data(), 1);
      } catch (const std::runtime_error &) {
        std::cout << "REJECTED " << label << std::endl;
        return;
      }
      throw std::runtime_error(std::string("unexpectedly accepted ") + label);
    };
    // Start with a uniformly prephased, otherwise valid gauge.
    w.antiperiodic = true;
    reject("double temporal sign");
    w.antiperiodic = false;
    auto flip = [](M3 &u) {
      for (auto &z : u)
        z = -z;
    };
    flip(w.links.back());
    reject("nonuniform temporal seam");
    flip(w.links.back());
    flip(w.links[4 * (shape[0] - 1)]);
    reject("spatial sign");
    flip(w.links[4 * (shape[0] - 1)]);
    w.links[0][8] += .1;
    reject("non-SU(3) link");
  }

  // Keep the uncompressed and compressed gauge objects alive while constructing
  // the shared batched views. Width one uses the original scalar pipeline.
  struct Pair {
    CompactClover &c;
    GPUCompactSchur full, packed;
    std::unique_ptr<GPUCompactSchur> wide_full, wide_packed;
    Pair(MetalRun &m, CompactClover &field)
        : c(field), full(m, c, false), packed(m, c, true) {}
    void width(uint32_t w) {
      c.rhs(w, false);
      if (w > 1) {
        wide_full = std::make_unique<GPUCompactSchur>(full, w);
        wide_packed = std::make_unique<GPUCompactSchur>(packed, w);
      }
    }
    GPUCompactSchur &get(bool compressed) {
      auto &op = c.w.a.p.rhs == 1 ? (compressed ? packed : full)
                                  : (compressed ? *wide_packed : *wide_full);
      if (op.gauge12 != compressed || op.rhs != c.w.a.p.rhs)
        throw std::runtime_error("unexpected gauge representation or width");
      return op;
    }
  };

  Spinor hop(GPUCompactSchur &op, bool odd, const Spinor &source) {
    auto &part = odd ? op.oe : op.eo;
    if (source.size() != part.outputs)
      throw std::runtime_error("wrong checkerboard size");
    const size_t bytes = source.size() * sizeof(Cx<float>);
    auto in = [op.m.device newBufferWithBytes:source.data()
                                       length:bytes
                                      options:MTLResourceStorageModeShared];
    auto out = [op.m.device newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    if (!in || !out)
      throw std::runtime_error("Metal buffer allocation failed");
    auto cmd = [op.m.queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    op.hop(enc, part, in, out);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error("Metal hopping command failed");
    Spinor values(source.size());
    std::memcpy(values.data(), [out contents], bytes);
    return values;
  }

  struct Error {
    double sum = 0, norm = 0, peak = 0;
    template <class T> void add(Cx<float> z, Cx<T> ref, double sign = 1.) {
      CD expected(sign * ref.re, sign * ref.im);
      const double delta = std::abs(CD(z.re, z.im) - expected);
      if (!std::isfinite(delta))
        throw std::runtime_error("nonfinite result");
      sum += delta * delta;
      norm += std::norm(expected);
      peak = std::max(peak, delta);
    }
    double relative() const {
      if (!(norm > 0))
        throw std::runtime_error("empty test region");
      return std::sqrt(sum / norm);
    }
  };

  void test(Pair &periodic, Pair &ap, Pair &phased, bool odd, int direction) {
    auto &c = periodic.c;
    auto &src = odd ? c.parity.even : c.parity.odd;
    auto &dst = odd ? c.parity.odd : c.parity.even;
    uint32_t w = c.w.a.p.rhs;
    // A single source plane isolates one wrapping term at the opposite face.
    // A dense probe additionally covers all couplings and bulk sites.
    const bool dense = direction < 0, forward = direction % 2 == 0;
    const uint32_t mu = dense ? 3 : direction / 2;
    auto coord = [&](uint32_t site) {
      return site / c.w.stride(mu) % shape[mu];
    };
    const uint32_t in_face = forward ? 0 : shape[mu] - 1;
    const uint32_t out_face = forward ? shape[mu] - 1 : 0;
    std::vector<D> x(src.size() * 12 * w), expected(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      if (!dense && coord(src[i / (12 * w)]) != in_face)
        continue;
      auto z = chroma_bridge::source(i / w, 20261107 + i % w);
      x[i] = {z.re, z.im};
    }
    const auto input = block_cast<float>(x);
    Error cpu, compression, equivalence, sign;
    Spinor p, a;
    for (auto *pair : {&periodic, &ap, &phased}) {
      pair->c.apply(x.data(), expected.data(), 1, odd ? 1 : 0, false);
      auto y18 = hop(pair->get(false), odd, input);
      auto y12 = hop(pair->get(true), odd, input);
      for (size_t i = 0; i < y12.size(); ++i) {
        cpu.add(y18[i], expected[i]);
        cpu.add(y12[i], expected[i]);
        compression.add(y12[i], y18[i]);
        uint32_t site = dst[i / (12 * w)];
        if (pair == &ap) {
          if (!dense && coord(site) == out_face)
            sign.add(y12[i], p[i], mu == 3 ? -1 : 1);
          if (dense && coord(site) > 0 && coord(site) + 1 < shape[3])
            sign.add(y12[i], p[i]);
        }
        if (pair == &phased)
          equivalence.add(y12[i], a[i]);
      }
      if (pair == &periodic)
        p = std::move(y12);
      if (pair == &ap)
        a = std::move(y12);
    }
    double peak =
        std::max({cpu.peak, compression.peak, equivalence.peak, sign.peak});
    std::cout << "width=" << w << " dst=" << (odd ? "odd" : "even")
              << " probe=" << (dense ? "bulk" : (forward ? "+" : "-"))
              << (dense ? "" : std::string(1, "xyzt"[mu]))
              << " rel_cpu64=" << cpu.relative()
              << " rel_12vs18=" << compression.relative()
              << " rel_raw_vs_phased_AP=" << equivalence.relative()
              << " rel_expected_sign=" << sign.relative() << " max_abs=" << peak
              << std::endl;
    if (std::max({cpu.relative(), compression.relative(),
                  equivalence.relative(), sign.relative()}) > 5e-7 ||
        peak > 3e-6)
      throw std::runtime_error("boundary or reconstruction mismatch");
  }
} // namespace

int main() {
  @autoreleasepool {
    try {
      // CompactClover generates a deterministic SU(3) field using seeded
      // complex plane rotations and a unit-determinant diagonal phase.
      auto field = [](std::vector<M3> links) {
        return CompactClover(shape, -.084, 1, .2, std::move(links), 4.3, 1.265,
                             1.58932722549812, .902783591772098);
      };
      auto ap = field({});
      auto periodic = field(ap.w.links);
      auto baked = ap.w.links;
      for (size_t i = (shape[3] - 1) * ap.w.stride(3); i < ap.w.a.p.rows; ++i)
        for (auto &z : baked[i * 4 + 3])
          z = -z;
      auto phased = field(std::move(baked));
      periodic.w.antiperiodic = phased.w.antiperiodic = false;
      test_rejections(phased.w);
      MetalRun m(metalclover_shader);
      Pair p(m, periodic), a(m, ap), b(m, phased);
      for (uint32_t w : {1u, 3u}) {
        for (auto *pair : {&p, &a, &b})
          pair->width(w);
        for (bool odd : {false, true})
          for (int d = -1; d < 8; ++d)
            @autoreleasepool {
              test(p, a, b, odd, d);
            }
      }
      std::cout << "PASS 36 hopping probes, each with periodic, raw AP and "
                   "prephased AP links"
                << std::endl;
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }
}
