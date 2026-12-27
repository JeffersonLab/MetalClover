// Independent native Chroma check for arbitrary full sources. Each file is
// one x-fastest [site][color][spin] field of interleaved complex doubles.
#include "actions/ferm/fermstates/periodic_fermstate.h"
#include "actions/ferm/linop/unprec_clover_linop_w.h"
#include "chromabase.h"
#include "production_bridge.hpp"

#include <filesystem>
#include <iomanip>
#include <memory>
#include <sys/resource.h>

using namespace MetalCloverEnv;

static_assert(BASE_PRECISION == 64, "Native outer operator must be FP64");
namespace {
  using namespace QDP;
  using namespace Chroma;
  using Z = chroma_bridge::Complex;
  using Gauge = multi1d<LatticeColorMatrixD>;
  using Sites = std::vector<int>;

  std::ifstream spinor(const std::string &path, const Sites &local) {
    if (std::filesystem::file_size(path) != local.size() * 12 * sizeof(Z))
      throw std::runtime_error("wrong spinor size " + path);
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open " + path);
    return in;
  }

  // A null input selects the deterministic reference probe in the bridge.
  void load(LatticeFermionD &x, const Sites &local,
            std::istream *in = nullptr) {
    std::array<Z, 12> row;
    for (size_t q = 0; q < local.size(); ++q) {
      if (in)
        chroma_bridge::read(*in, row.data(), row.size());
      for (int c = 0; c < 3; ++c)
        for (int s = 0; s < 4; ++s) {
          int j = 4 * c + s;
          Z z =
              in ? row[j]
                 : chroma_bridge::source(q * 12 + j, chroma_bridge::probe_rhs);
          auto &v = x.elem(local[q]).elem(s).elem(c);
          v.real() = z.re;
          v.imag() = z.im;
        }
    }
  }

  // Stream the source against the native product. This avoids allocating
  // full QDP source and residual fields and checks all sink times.
  double relative(std::istream &in, const LatticeFermionD &ax,
                  const Sites &local) {
    double error = 0, norm = 0;
    std::array<Z, 12> row;
    for (int site : local) {
      chroma_bridge::read(in, row.data(), row.size());
      for (int c = 0; c < 3; ++c)
        for (int s = 0; s < 4; ++s) {
          auto v = ax.elem(site).elem(s).elem(c);
          Z z = row[4 * c + s];
          double re = v.real() - z.re, im = v.imag() - z.im;
          error += re * re + im * im;
          norm += z.re * z.re + z.im * z.im;
        }
    }
    if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(error))
      throw std::runtime_error("invalid source or residual norm");
    return std::sqrt(error / norm);
  }

  void verify(const std::string &xml, const std::string &cfg,
              const std::string &prefix, int count,
              const std::string &csvpath) {
    if (count < 1 || Layout::numNodes() != 1)
      throw std::runtime_error("expected positive RHS count on one node");
    XMLReader metadata(xml);
    multi1d<int> dims, boundary;
    read(metadata, "/DBMetaData/lattSize", dims);
    read(metadata,
         "/DBMetaData/Params/Propagator/FermionAction/FermState/FermionBC/"
         "boundary",
         boundary);
    CloverFermActParams params(metadata,
                               "/DBMetaData/Params/Propagator/FermionAction");
    std::ifstream input(cfg + ".bridge", std::ios::binary);
    auto h = production::read_header(input);
    if (dims.size() != 4 || boundary.size() != 4)
      throw std::runtime_error("expected 4D lattice");
    for (int mu = 0; mu < 4; ++mu)
      if (dims[mu] != int(h.shape[mu]) ||
          (boundary[mu] != 1 && boundary[mu] != -1))
        throw std::runtime_error("shape or boundary mismatch");
    if (toDouble(params.Mass) != h.mass ||
        toDouble(params.anisoParam.xi_0) != h.xi0 ||
        toDouble(params.anisoParam.nu) != h.nu ||
        toDouble(params.clovCoeffR) != h.clover_r ||
        toDouble(params.clovCoeffT) != h.clover_t)
      throw std::runtime_error("action mismatch");
    Layout::setLattSize(dims);
    Layout::create();
    Sites local(h.volume());
    Gauge links(4);
    multi1d<int> coord(4);
    std::array<Z, 36> row;
    for (uint32_t site = 0; site < h.volume(); ++site) {
      uint32_t q = site;
      for (int mu = 0; mu < 4; ++mu) {
        coord[mu] = q % h.shape[mu];
        q /= h.shape[mu];
      }
      local[site] = Layout::linearSiteIndex(coord);
      chroma_bridge::read(input, row.data(), row.size());
      for (int mu = 0; mu < 4; ++mu) {
        int sign = coord[mu] == dims[mu] - 1 ? boundary[mu] : 1;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            auto z = row[mu * 9 + i * 3 + j];
            auto &v = links[mu].elem(local[site]).elem().elem(i, j);
            v.real() = sign * z.re;
            v.imag() = sign * z.im;
          }
      }
    }
    std::unique_ptr<UnprecCloverLinOp> op;
    {
      Handle<FermState<LatticeFermionD, Gauge, Gauge>> state(
          new PeriodicFermState<LatticeFermionD, Gauge, Gauge>(links));
      // PeriodicFermState owns a copy. Release the original before setup.
      links.resize(0);
      op = std::make_unique<UnprecCloverLinOp>(state, params);
    }
    LatticeFermionD x, ax;
    load(x, local);
    (*op)(ax, x, PLUS);
    double match = relative(input, ax, local);
    std::cout << std::setprecision(17)
              << "NATIVE original_UnprecCloverLinOp probe_relative=" << match
              << std::endl;
    if (!std::isfinite(match) || match > 1e-13)
      throw std::runtime_error("original native probe mismatch");
    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(csvpath);
    csv << std::setprecision(17) << "rhs,method,full_relative\n";
    for (int rhs = 0; rhs < count; ++rhs) {
      auto suffix = ".rhs" + std::to_string(rhs) + ".bin";
      auto solution = spinor(prefix + ".metal-mg" + suffix, local);
      auto source = spinor(prefix + ".source" + suffix, local);
      load(x, local, &solution);
      (*op)(ax, x, PLUS);
      double rho = relative(source, ax, local);
      std::cout << "CHECK rhs=" << rhs << " method=metal-mg"
                << " original_full_FP64_relative=" << rho << std::endl;
      if (!std::isfinite(rho) || rho > 1e-12)
        throw std::runtime_error("original Chroma full FP64 residual failed");
      csv << rhs << ",metal-mg," << rho << std::endl;
    }
    csv.close();
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    std::cout << "PASS original Chroma FP64 verification peak_RSS_GiB="
              << double(u.ru_maxrss) / (1ull << 30) << std::endl;
  }
} // namespace

int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "Usage: verify ACTION_XML CFG_PREFIX PREFIX NRHS CSV\n";
    return 2;
  }
  std::string xml = argv[1], cfg = argv[2], prefix = argv[3], count = argv[4],
              csv = argv[5];
  int qargc = 1;
  QDP_initialize(&qargc, &argv);
  int status = 0;
  try {
    size_t end;
    int n = std::stoi(count, &end);
    if (end != count.size())
      throw std::runtime_error("invalid RHS count");
    verify(xml, cfg, prefix, n, csv);
  } catch (const std::exception &e) {
    std::cerr << "ERROR " << e.what() << std::endl;
    status = 1;
  }
  QDP_finalize();
  return status;
}
