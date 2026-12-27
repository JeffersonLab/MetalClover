#include "metalclover_api.mm"

#include "factors.hpp"
#include <map>
using namespace MetalCloverEnv;
using V = std::complex<float>;
void test(unsigned T, unsigned sites, unsigned bs, int workers) {
  unsigned s = sites * bs, n = T * s;
  BlockMatrix a(bs, T * sites, workers);
  std::vector<std::vector<uint32_t>> graph(a.rows);
  for (unsigned i = 0; i < a.rows; i++)
    for (unsigned j = 0; j < a.rows; j++) {
      unsigned t = i / sites, u = j / sites;
      if (t == u || (t + 1) % T == u || (u + 1) % T == t)
        graph[i].push_back(j);
    }
  a.pattern(graph);
  std::vector<_Float16> packed(2 * a.col.size() * bs * bs);
  std::vector<V> A(size_t(n) * n);
  std::mt19937 rng(T + sites + bs);
  std::uniform_real_distribution<float> uni(-0.2, 0.2);
  for (unsigned i = 0; i < a.rows; i++)
    for (unsigned e = a.row[i]; e < a.row[i + 1]; e++) {
      unsigned j = a.col[e];
      for (unsigned q = 0; q < bs; q++)
        for (unsigned v = 0; v < bs; v++) {
          size_t k = 2 * ((e * bs + q) * bs + v);
          packed[k] = uni(rng) + (i == j && q == v ? 4 : 0);
          packed[k + 1] = uni(rng);
          A[(i * bs + q) * n + j * bs + v] = V(packed[k], packed[k + 1]);
        }
    }
  std::map<unsigned, std::vector<V>> W, b;
  for (unsigned i = 0; i < n; i++)
    b[T].push_back({uni(rng), uni(rng)});
  direct::factor(a, packed.data(), T, workers, [&](unsigned t, const auto &w) {
    W[t] = w;
    if (t == 2)
      return;
    for (unsigned i = 0; i < t / 2; i++)
      for (unsigned r = 0; r < s; r++) {
        V y = b[t][2 * i * s + r];
        for (unsigned k = 0; k < 2; k++)
          for (unsigned c = 0; c < s; c++)
            y += w[((5 * i + k) * s + r) * s + c] *
                 b[t][((2 * i + t + 2 * k - 1) % t) * s + c];
        b[t / 2].push_back(y);
      }
  });
  std::vector<V> x(2 * s);
  for (unsigned i = 0; i < 2 * s; i++)
    for (unsigned j = 0; j < 2 * s; j++)
      x[i] += W[2][i * 2 * s + j] * b[2][j];
  for (unsigned t = 4; t <= T; t *= 2) {
    auto z = x;
    x.assign(t * s, V{});
    for (unsigned i = 0; i < t / 2; i++)
      for (unsigned r = 0; r < s; r++) {
        x[2 * i * s + r] = z[i * s + r];
        for (unsigned c = 0; c < s; c++) {
          auto q = [&](unsigned k) {
            return W[t][((5 * i + k) * s + r) * s + c];
          };
          x[(2 * i + 1) * s + r] += q(2) * b[t][(2 * i + 1) * s + c] +
                                    q(3) * z[i * s + c] +
                                    q(4) * z[((i + 1) % (t / 2)) * s + c];
        }
      }
  }
  double err = 0, norm = 0;
  for (unsigned i = 0; i < n; i++) {
    std::complex<double> y = -b[T][i];
    for (unsigned j = 0; j < n; j++)
      y += std::complex<double>(A[i * n + j]) * std::complex<double>(x[j]);
    err += std::norm(y);
    norm += std::norm(b[T][i]);
  }
  std::cout << "T " << T << " s " << s << " relative " << std::sqrt(err / norm)
            << std::endl;
  if (!(std::sqrt(err / norm) < 2e-6))
    throw std::runtime_error("residual");
  auto reject = [&](const char *expected) {
    bool fail = false;
    try {
      direct::factor(a, packed.data(), T, workers,
                     [](unsigned, const auto &) {});
    } catch (const std::exception &e) {
      fail = std::string(e.what()).find(expected) != std::string::npos;
      std::cout << e.what() << std::endl;
    }
    if (!fail)
      throw std::runtime_error(std::string("expected rejection for ") +
                               expected);
  };
  if (T >= 4) {
    std::fill(packed.begin(), packed.end(), 0);
    reject("cgetrf");
    packed[0] = NAN;
    reject("nonfinite");
    packed[0] = 0;
    a.col[a.row[1] - sites] = 2 * sites;
    reject("non-neighboring");
  }
}
int main() {
  test(2, 1, 3, 1);
  test(4, 3, 2, 4);
  test(8, 3, 2, 1);
  test(16, 1, 16, 4);
  test(32, 2, 16, 8);
  test(64, 2, 16, 8);
}
