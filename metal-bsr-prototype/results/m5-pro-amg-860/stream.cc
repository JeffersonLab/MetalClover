// In-memory 32^3 x 256 experiment. Neither gauge bridges nor full solutions
// need to be staged on disk. The native reference uses Chroma's own BC.
#include "actions/ferm/fermstates/simple_fermstate.h"
#include "actions/ferm/linop/unprec_clover_linop_w.h"
#include "chromabase.h"
#include "production_bridge.hpp"
#include "util/gauge/reunit.h"
#include "util/gauge/stout_utils.h"
#include <sys/mman.h>

#include <filesystem>
#include <iomanip>
#include <memory>
#include <sys/resource.h>

using namespace MetalCloverEnv;

static_assert(BASE_PRECISION == 64, "Native outer operator must be FP64");
extern "C" int run860(const void *links, const char *prefix, const char *shader,
                      int t0, int t1, void **outputs, const double *params);
namespace {
  using namespace QDP;
  using namespace Chroma;
  using Z = chroma_bridge::Complex;
  using Gauge = multi1d<LatticeColorMatrixD>;
  using Sites = std::vector<int>;

  constexpr size_t volume = 32u * 32 * 32 * 256;
  constexpr size_t field_bytes = volume * 12 * sizeof(Z);

  struct Solutions {
    void *data[6]{};
    void release(int i) {
      if (data[i] && data[i] != MAP_FAILED)
        munmap(data[i], field_bytes);
      data[i] = nullptr;
    }
    ~Solutions() {
      for (int i = 0; i < 6; ++i)
        release(i);
    }
  };

  void load(LatticeFermionD &x, const Sites &local, const Z *data) {
    if (!data || data == MAP_FAILED)
      throw std::runtime_error("missing solution");
    for (size_t q = 0; q < local.size(); ++q)
      for (int c = 0; c < 3; ++c)
        for (int s = 0; s < 4; ++s) {
          auto z = data[12 * q + 4 * c + s];
          auto &v = x.elem(local[q]).elem(s).elem(c);
          v.real() = z.re;
          v.imag() = z.im;
        }
  }

  // Compare all timeslices without allocating a QDP source or residual.
  double relative(const std::string &prefix, int rhs, int t,
                  const LatticeFermionD &ax, const Sites &local) {
    std::ifstream input;
    if (t >= 0) {
      auto path = prefix + ".source.rhs" + std::to_string(rhs) + ".bin";
      if (std::filesystem::file_size(path) != field_bytes)
        throw std::runtime_error("wrong spinor size " + path);
      input.open(path, std::ios::binary);
      if (!input)
        throw std::runtime_error("cannot open " + path);
    }
    double scale = 1 / std::sqrt(double(volume) * 12);
    double norm = 0, error = 0;
    std::array<Z, 12> row;
    for (size_t q = 0; q < local.size(); ++q) {
      if (t >= 0)
        chroma_bridge::read(input, row.data(), row.size());
      for (int c = 0; c < 3; ++c)
        for (int s = 0; s < 4; ++s) {
          int j = 4 * c + s;
          Z z;
          if (t >= 0) {
            z = row[j];
            if ((s != 0 || q / (volume / 256) != size_t(t)) &&
                (z.re != 0 || z.im != 0))
              throw std::runtime_error("unexpected source spin or time");
          } else {
            z = chroma_bridge::source(12 * q + j, 20261107 + rhs);
            z.re *= scale;
            z.im *= scale;
          }
          auto v = ax.elem(local[q]).elem(s).elem(c);
          double re = v.real() - z.re, im = v.imag() - z.im;
          error += re * re + im * im;
          norm += z.re * z.re + z.im * z.im;
        }
    }
    if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(error))
      throw std::runtime_error("invalid source or residual norm");
    return std::sqrt(error / norm);
  }

  void stream(const std::string &xml_path, const std::string &gauge_path,
              const std::string &prefix, const std::string &shader, int t0,
              int t1) {
    if (!(t0 == -1 && t1 == -1) &&
        !(t0 >= 0 && t0 < 256 && t1 >= 0 && t1 < 256))
      throw std::runtime_error("expected two source times or -1 -1");
    XMLReader metadata(xml_path);
    multi1d<int> nrow;
    read(metadata, "/DBMetaData/lattSize", nrow);
    if (nrow.size() != 4 || Layout::numNodes() != 1)
      throw std::runtime_error("expected single-rank 4D field");
    CloverFermActParams params(metadata,
                               "/DBMetaData/Params/Propagator/FermionAction");
    production::Header h;
    for (int mu = 0; mu < 4; ++mu)
      h.shape[mu] = nrow[mu];
    h.mass = toDouble(params.Mass);
    h.xi0 = toDouble(params.anisoParam.xi_0);
    h.nu = toDouble(params.anisoParam.nu);
    h.clover_r = toDouble(params.clovCoeffR);
    h.clover_t = toDouble(params.clovCoeffT);

    if (h.shape != LatticeShape{32, 32, 32, 256})
      throw std::runtime_error("expected 32^3 x 256");
    h.time_count = 1;
    h.validate();
    const std::string action = "/DBMetaData/Params/Propagator/FermionAction/";
    std::string fermact;
    read(metadata, action + "FermAct", fermact);
    if (fermact != "CLOVER" || toDouble(params.u0) != 1)
      throw std::runtime_error("expected CLOVER action with u0=1");
    multi1d<int> boundary;
    read(metadata, action + "FermState/FermionBC/boundary", boundary);
    if (boundary.size() != 4 || boundary[0] != 1 || boundary[1] != 1 ||
        boundary[2] != 1 || boundary[3] != -1 || !params.anisoParam.anisoP ||
        params.anisoParam.t_dir != 3)
      throw std::runtime_error("expected the production spatial-periodic "
                               "temporal-antiperiodic action");
    Real rho;
    int steps, orthogonal;
    std::string state_name;
    read(metadata, action + "FermState/rho", rho);
    read(metadata, action + "FermState/n_smear", steps);
    read(metadata, action + "FermState/orthog_dir", orthogonal);
    read(metadata, action + "FermState/Name", state_name);
    if (orthogonal != 3 || steps != 2 || state_name != "STOUT_FERM_STATE")
      throw std::runtime_error("unsupported stout state");
    Layout::setLattSize(nrow);
    Layout::create();
    std::vector<int> local(h.volume());
    multi1d<int> coord(4);
    for (uint32_t site = 0; site < h.volume(); ++site) {
      uint32_t q = site;
      for (int mu = 0; mu < 4; ++mu) {
        coord[mu] = q % h.shape[mu];
        q /= h.shape[mu];
      }
      local[site] = Layout::linearSiteIndex(coord);
    }
    std::cout << std::setprecision(17) << "ACTION mass=" << h.mass
              << " xi0=" << h.xi0 << " nu=" << h.nu << " cR=" << h.clover_r
              << " cT=" << h.clover_t << " rho=" << toDouble(rho)
              << " steps=" << steps << std::endl;
    std::unique_ptr<Z[]> packed;
    {
      Gauge links(4);
      XMLReader file_xml, record_xml;
      QDPFileReader reader(file_xml, gauge_path, QDPIO_SERIAL);
      read(reader, record_xml, links);
      if (reader.bad())
        throw std::runtime_error("LIME/QIO read or checksum failed");
      reader.close();
      std::cout << "LIME gauge read and QIO checksum checked" << std::endl;
      // Match gaugeStartup: promote the disk field to FP64, then project
      // every link to SU(3) before the fermion state's stout smearing.
      for (int mu = 0; mu < 4; ++mu)
        reunit(links[mu]);
      std::cout << "Chroma gaugeStartup FP64 reunitarization complete"
                << std::endl;
      multi1d<bool> smear(4);
      smear = true;
      smear[3] = false;
      multi2d<Real> weights(4, 4);
      weights = rho;
      for (int mu = 0; mu < 4; ++mu) {
        weights(mu, mu) = 0;
        weights(3, mu) = weights(mu, 3) = 0;
      }
      for (int step = 0; step < steps; ++step) {
        multi1d<LatticeColorMatrix> next(4);
        Stouting::smear_links(links, next, smear, weights);
        links = next;
        std::cout << "STOUT step=" << step + 1 << " complete" << std::endl;
      }
      packed.reset(new Z[volume * 36]);
      for (uint32_t site = 0; site < h.volume(); ++site) {
        for (int mu = 0; mu < 4; ++mu)
          for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col) {
              const auto &z = links[mu].elem(local[site]).elem().elem(row, col);
              packed[site * 36 + mu * 9 + row * 3 + col] = {z.real(), z.imag()};
            }
      }
    } // Destroy all QDP links before entering the Metal driver.
    const double action_params[] = {h.mass, h.xi0, h.nu, h.clover_r,
                                    h.clover_t};
    Solutions solutions;
    if (run860(packed.get(), prefix.c_str(), shader.c_str(), t0, t1,
               solutions.data, action_params))
      throw std::runtime_error("Metal driver failed");
    std::unique_ptr<UnprecCloverLinOp> op;
    {
      Gauge links(4);
      for (size_t q = 0; q < volume; ++q)
        for (int mu = 0; mu < 4; ++mu)
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
              auto z = packed[q * 36 + mu * 9 + i * 3 + j];
              auto &v = links[mu].elem(local[q]).elem().elem(i, j);
              v.real() = z.re;
              v.imag() = z.im;
            }
      packed.reset();
      Handle<FermState<LatticeFermionD, Gauge, Gauge>> state(
          new SimpleFermState<LatticeFermionD, Gauge, Gauge>(boundary, links));
      links.resize(0);
      op = std::make_unique<UnprecCloverLinOp>(state, params);
    }

    LatticeFermionD x, ax;
    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(prefix + ".native.csv");
    csv << std::setprecision(17) << "mode,rhs,method,full_relative\n";
    const char *modes[] = {"bicg", "cr32", "cr16"};
    bool pass = true;
    for (int mode = 0; mode < 3; ++mode)
      for (int rhs = 0; rhs < 2; ++rhs) {
        int k = 2 * mode + rhs;
        load(x, local, static_cast<const Z *>(solutions.data[k]));
        solutions.release(k);
        (*op)(ax, x, PLUS);
        double rel = relative(prefix, rhs, rhs ? t1 : t0, ax, local);
        const char *method = "metal-mg";
        std::cout << "CHECK mode=" << modes[mode] << " rhs=" << rhs
                  << " method=" << method
                  << " original_full_FP64_relative=" << rel << std::endl;
        csv << modes[mode] << ',' << rhs << ',' << method << ',' << rel
            << std::endl;
        if (!std::isfinite(rel) || rel > 1e-12)
          pass = false;
      }
    csv.close();
    if (!pass)
      throw std::runtime_error("original Chroma full FP64 residual failed");
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    std::cout << "PASS original Chroma FP64 verification peak_RSS_GiB="
              << double(u.ru_maxrss) / (1ull << 30) << std::endl;
  }
} // namespace

int source_time(const std::string &value) {
  size_t end;
  int t = std::stoi(value, &end);
  if (end != value.size())
    throw std::runtime_error("invalid source time");
  return t;
}
int main(int argc, char **argv) {
  if (argc != 7) {
    std::cerr << "Usage: stream ACTION_XML GAUGE_LIME PREFIX SHADER T0 T1\n";
    return 2;
  }
  std::string xml = argv[1], gauge = argv[2], prefix = argv[3],
              shader = argv[4], t0 = argv[5], t1 = argv[6];
  int qargc = 1;
  QDP_initialize(&qargc, &argv);
  int status = 0;
  try {
    stream(xml, gauge, prefix, shader, source_time(t0), source_time(t1));
  } catch (const std::exception &e) {
    std::cerr << "ERROR " << e.what() << std::endl;
    status = 1;
  }
  QDP_finalize();
  return status;
}
