#pragma once
#include "three_level.hpp"
#include <exception>

namespace direct {
  using namespace MetalCloverEnv;

  namespace cr {
    using C = std::complex<float>;
    static_assert(sizeof(C) == sizeof(__LAPACK_float_complex));

    // Propagate errors on the caller's thread, never through dispatch_apply.
    template <class F> void parallel(unsigned count, int workers, F f) {
      workers = std::min(int(count), workers);
      std::vector<std::exception_ptr> errors(workers);
      chunks(count, workers, [&](int worker, unsigned begin, unsigned end) {
        try {
          for (unsigned i = begin; i < end; ++i)
            f(i);
        } catch (...) {
          errors[worker] = std::current_exception();
        }
      });
      for (auto &error : errors)
        if (error)
          std::rethrow_exception(error);
    }

    inline void finite(const C *a, size_t count, unsigned t, unsigned slice) {
      for (size_t j = 0; j < count; ++j)
        if (!std::isfinite(a[j].real()) || !std::isfinite(a[j].imag()))
          throw std::runtime_error(
              "nonfinite cyclic factor at t=" + std::to_string(t) +
              " slice=" + std::to_string(slice));
    }

    inline void inverse(C *a, __LAPACK_int n, unsigned t, unsigned slice) {
      // The row-major matrix appears transposed to LAPACK. Its inverse is
      // also transposed, hence the result is already in row-major order.
      auto *p = reinterpret_cast<__LAPACK_float_complex *>(a);
      std::vector<__LAPACK_int> piv(n);
      __LAPACK_int info = 0, lwork = -1;
      auto check = [&](const char *name) {
        if (info)
          throw std::runtime_error(
              std::string(name) + " info=" + std::to_string(info) +
              " t=" + std::to_string(t) + " slice=" + std::to_string(slice));
      };
      cgetrf_(&n, &n, p, &n, piv.data(), &info);
      check("cgetrf");
      __LAPACK_float_complex query{};
      cgetri_(&n, p, &n, piv.data(), &query, &lwork, &info);
      check("cgetri workspace");
      lwork = std::max(n, __LAPACK_int(std::ceil(C(query).real())));
      std::vector<__LAPACK_float_complex> work(lwork);
      cgetri_(&n, p, &n, piv.data(), work.data(), &lwork, &info);
      check("cgetri");
      finite(a, size_t(n) * n, t, slice);
    }

    inline void multiply(int n, const C *a, const C *b, C *out, float alpha,
                         float beta = 0) {
      auto ptr = [](const C *x) {
        return reinterpret_cast<const __LAPACK_float_complex *>(x);
      };
      C scale(alpha), add(beta);
      cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                  ptr(&scale), ptr(a), n, ptr(b), n, ptr(&add),
                  reinterpret_cast<__LAPACK_float_complex *>(out), n);
    }
  } // namespace cr

  // Factor the actual packed L2 matrix. Spatial blocks are contiguous in
  // each time slice. The corner couplings already carry the boundary sign.
  template <class Emit>
  void factor(const BlockMatrix &a, const _Float16 *packed, unsigned T,
              int workers, Emit emit) {
    using cr::C;
    if (!packed || workers < 1 || T < 2 || (T & (T - 1)) || !a.bs || !a.rows ||
        a.rows % T || size_t(a.rows) * a.bs != a.n ||
        a.row.size() != size_t(a.rows) + 1 || a.row.front() ||
        a.row.back() != a.col.size())
      throw std::runtime_error("invalid cyclic reduction geometry");
    const unsigned sites = a.rows / T, s = a.n / T;
    const size_t block = size_t(s) * s;
    if (block > std::vector<C>().max_size() / T / 3)
      throw std::runtime_error("cyclic reduction matrix too large");

    // At each level store the left, self and right dense blocks of each
    // time row. When T=2 a single BSR edge already contains both paths.
    std::vector<C> bands(3 * T * block);
    auto band = [&](unsigned i, unsigned k) {
      return bands.data() + (3 * size_t(i) + k) * block;
    };
    cr::parallel(T, workers, [&](unsigned i) {
      for (unsigned q = 0; q < sites; ++q) {
        const unsigned row = i * sites + q;
        bool diagonal = false;
        if (a.row[row] > a.row[row + 1] || a.row[row + 1] > a.col.size())
          throw std::runtime_error("invalid L2 row offsets");
        for (unsigned e = a.row[row]; e < a.row[row + 1]; ++e) {
          const unsigned col = a.col[e], j = col / sites;
          if (col >= a.rows || (e > a.row[row] && col <= a.col[e - 1]))
            throw std::runtime_error("invalid or unsorted L2 column");
          diagonal |= col == row;
          unsigned k = j == i                 ? 1
                       : j == (i + 1) % T     ? 2
                       : j == (i + T - 1) % T ? 0
                                              : 3;
          if (k == 3)
            throw std::runtime_error("non-neighboring L2 time slices");
          auto *dst = band(i, k) + size_t(q) * a.bs * s + (col % sites) * a.bs;
          auto *src = packed + 2 * size_t(e) * a.bs * a.bs;
          for (unsigned r = 0; r < a.bs; ++r)
            for (unsigned c = 0; c < a.bs; ++c, src += 2)
              dst[size_t(r) * s + c] = C(float(src[0]), float(src[1]));
        }
        if (!diagonal)
          throw std::runtime_error("missing L2 diagonal");
      }
      cr::finite(band(i, 0), 3 * block, T, i);
    });

    for (unsigned t = T; t > 2; t /= 2) {
      const unsigned m = t / 2;
      std::vector<C> weights(5 * m * block), next(3 * m * block);
      auto w = [&](unsigned i, unsigned k) {
        return weights.data() + (5 * size_t(i) + k) * block;
      };
      // Eliminate each odd time slice o=2i+1. Slots 2..4 are its inverse
      // B and interpolation blocks -B A[o,o±1] used in back substitution.
      cr::parallel(m, workers, [&](unsigned i) {
        const unsigned o = 2 * i + 1;
        std::copy_n(band(o, 1), block, w(i, 2));
        cr::inverse(w(i, 2), s, t, o);
        cr::multiply(s, w(i, 2), band(o, 0), w(i, 3), -1);
        cr::multiply(s, w(i, 2), band(o, 2), w(i, 4), -1);
        cr::finite(w(i, 3), 2 * block, t, o);
      });
      // The retained even row sees odds at i-1 and i. Form its RHS
      // restriction -A[e,o] B in slots 0..1 and the reduced three bands.
      cr::parallel(m, workers, [&](unsigned i) {
        const unsigned e = 2 * i, prev = (i + m - 1) % m;
        auto *left = band(e, 0), *right = band(e, 2);
        cr::multiply(s, left, w(prev, 2), w(i, 0), -1);
        cr::multiply(s, right, w(i, 2), w(i, 1), -1);
        cr::finite(w(i, 0), 2 * block, t, e);
        auto *p = next.data() + 3 * size_t(i) * block;
        cr::multiply(s, left, w(prev, 3), p, 1);
        std::copy_n(band(e, 1), block, p + block);
        cr::multiply(s, left, w(prev, 4), p + block, 1, 1);
        cr::multiply(s, right, w(i, 3), p + block, 1, 1);
        cr::multiply(s, right, w(i, 4), p + 2 * block, 1);
        cr::finite(p, 3 * block, m, i);
      });
      bands.swap(next);
      std::vector<C>().swap(next);
      emit(t, weights);
    }

    // At t=2 left and right are distinct paths to the same neighbor.
    std::vector<C> final(4 * block);
    for (unsigned i = 0; i < 2; ++i)
      for (unsigned r = 0; r < s; ++r) {
        C *dst = final.data() + (size_t(i) * s + r) * 2 * s;
        for (unsigned c = 0; c < s; ++c) {
          const size_t j = size_t(r) * s + c;
          dst[i * s + c] = band(i, 1)[j];
          dst[(1 - i) * s + c] = band(i, 0)[j] + band(i, 2)[j];
        }
      }
    cr::finite(final.data(), final.size(), 2, 0);
    cr::inverse(final.data(), 2 * s, 2, 0);
    emit(2, final);
  }
} // namespace direct
