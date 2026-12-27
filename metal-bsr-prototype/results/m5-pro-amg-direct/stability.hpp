#pragma once
#include "../m5-pro-amg-arnoldi/gram.hpp"
#include "device.hpp"

namespace direct {
  // Outside performance timings, replay the half-stored method with all
  // Arnoldi columns and every actual bottom correction checked on the host.
  class Stability {
    std::ofstream gram, gram1, trace, bottom;
    unsigned cycles[2]{}, checks = 0;

    template <class S, class FG> void attach(FG &fg, int level, int call) {
      fg.observe_basis = [&, call, level](uint32_t k) {
        record_gram<S>(level ? gram1 : gram, call, ++cycles[level], k, fg.rhs,
                       fg.params.components, fg.V.contents);
      };
      fg.observe_residual = [&, level](uint32_t r, uint32_t used, double qr,
                                       double refreshed) {
        trace << level << ',' << cycles[level] << ',' << r << ',' << used << ','
              << qr << ',' << refreshed << '\n';
      };
    }

  public:
    Stability(const std::string &prefix, int call, Context::BatchWorkspace &a)
        : gram(prefix + ".gram.csv"), gram1(prefix + ".level1.gram.csv"),
          trace(prefix + ".restart.csv"), bottom(prefix + ".actual.csv") {
      for (auto *s : {&gram, &gram1, &trace, &bottom}) {
        s->exceptions(std::ios::failbit | std::ios::badbit);
        s->precision(17);
      }
      gram << gram_header << '\n';
      gram1 << gram_header << '\n';
      trace << "level,cycle,rhs,used,qr,refreshed\n";
      bottom << "application,max_relative\n";
      attach<_Float16>(*a.mg, 0, call);
      attach<float>(*a.coarse, 1, call);
      a.pre1->check = [&] {
        const double rel = residual(*a.bottom, a.pre1->b, a.pre1->x, 8);
        bottom << ++checks << ',' << rel << '\n';
      };
    }

    void finish(Context::BatchWorkspace &a, uint64_t count) {
      a.mg->observe_basis = {};
      a.mg->observe_residual = {};
      a.coarse->observe_basis = {};
      a.coarse->observe_residual = {};
      a.pre1->check = {};
      if (checks != count || !cycles[0] || !cycles[1])
        throw std::runtime_error("incomplete stability replay");
      for (auto *s : {&gram, &gram1, &trace, &bottom})
        s->close();
    }
  };
} // namespace direct
