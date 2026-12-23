// Time the FP64 host operator independently of GPU availability and setup.
#include "low_memory_clover.hpp"

using namespace MetalCloverEnv;

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 2 || argc > 4)
        throw std::runtime_error(
            "Usage: fp64_bench BRIDGE [workers] [repeats]");
      int workers = argc >= 3 ? std::stoi(argv[2]) : 8;
      int repeats = argc >= 4 ? std::stoi(argv[3]) : 11;
      if (workers < 1 || workers > 64 || repeats < 1 || repeats > 1000)
        throw std::runtime_error("invalid worker or sample count");
      std::ifstream input(argv[1], std::ios::binary);
      auto h = production::read_header(input);
      size_t offset = size_t(input.tellg()), n = size_t(h.volume()) * 12;
      MappedField bridge(argv[1]);
      if (bridge.bytes != offset + 4 * n * sizeof(D))
        throw std::runtime_error("expected gauge and full Chroma probe");
      LowMemoryClover c(bridge, h, offset, workers, true, m5_build);
      const D *reference =
          reinterpret_cast<const D *>(static_cast<const char *>(bridge.data) +
                                      offset) +
          3 * n;
      std::vector<D> x(n), out(n);
      for (size_t i = 0; i < n; ++i) {
        auto z = chroma_bridge::source(i, chroma_bridge::probe_rhs);
        x[i] = {z.re, z.im};
      }
      std::vector<double> times;
      for (int i = -1; i < repeats; ++i) {
        auto start = Clock::now();
        c.apply_full(x.data(), out.data());
        if (i >= 0)
          times.push_back(seconds(start));
      }
      double error = 0, norm = 0;
      for (size_t i = 0; i < n; ++i) {
        auto d = minus_z(reference[i], out[i]);
        error += d.re * d.re + d.im * d.im;
        norm += reference[i].re * reference[i].re +
                reference[i].im * reference[i].im;
      }
      double rel = std::sqrt(error / norm);
      // Exercise b - Mx with a nonzero residual. Homogeneity gives 3b/4.
      for (auto &z : x) {
        z.re *= .25;
        z.im *= .25;
      }
      double residual = c.full_residual(x.data(), reference, out.data());
      double diff = 0;
      for (size_t i = 0; i < n; ++i) {
        double re = out[i].re - .75 * reference[i].re;
        double im = out[i].im - .75 * reference[i].im;
        diff += re * re + im * im;
      }
      double rel_r = std::sqrt(diff / norm);
      if (!(rel <= 1e-13 && rel_r <= 1e-13 &&
            std::abs(residual / std::sqrt(norm) - .75) <= 1e-12))
        throw std::runtime_error("FP64 Chroma product or residual mismatch");
      std::sort(times.begin(), times.end());
      double t = .5 * (times[(repeats - 1) / 2] + times[repeats / 2]);
      std::cout << std::setprecision(10)
                << "PASS cpu=" << (m5_build ? "m5" : "m1")
                << " L=" << h.shape[0] << " T=" << h.shape[3]
                << " mass=" << h.mass << " workers=" << workers
                << " repeats=" << repeats << " cache_MiB="
                << double(c.onsite_cache.size() * sizeof(double)) / (1 << 20)
                << " median_ms=" << t * 1e3
                << " effective_GFLOPs=" << 1848. * h.volume() / (t * 1e9)
                << " Chroma_relative=" << rel
                << " residual_difference=" << rel_r << std::endl;
    } catch (const std::exception &e) {
      std::cerr << "fp64_bench: " << e.what() << std::endl;
      return 1;
    }
  }
}
