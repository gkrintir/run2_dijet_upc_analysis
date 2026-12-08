// validate_wp1_pythia.cc
// High-statistics native C++17 Pythia 8.311 + LHAPDF6 + FastJet validation suite
// for CMS HIN-24-022 WP1 Official Central McM Generator Fragments vs. Legacy main70.cc MC.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "Pythia8/Pythia.h"
#include "fastjet/ClusterSequence.hh"

using namespace Pythia8;

// Exact CMS Pythia8Hadronizer.cc / main70.cc Lead-208 EPA photon flux (b_min = 2 * R_Pb = 13.272 fm, Z = 82)
class Nucleus2gamma2 : public PDF {
private:
  double radius_;
  int z_;

public:
  Nucleus2gamma2(int idBeamIn, double R = 6.636, int Z = 82)
      : PDF(idBeamIn), radius_(R), z_(Z) {}

  void xfUpdate(int, double x, double) override {
    const double bmin = 2.0 * radius_;
    const double m2 = pow2(0.9314);
    const double alphaEM = 0.007297353080;
    const double hbarc = 0.197;
    const double xi = x * std::sqrt(m2) * bmin / hbarc;
    const double bK0 = besselK0(xi);
    const double bK1 = besselK1(xi);
    const double intB = xi * bK1 * bK0 - 0.5 * pow2(xi) * (pow2(bK1) - pow2(bK0));
    xgamma = 2.0 * alphaEM * pow2(double(z_)) / M_PI * intB;
  }
};

static inline double wrap_dphi(double dphi) {
  while (dphi > M_PI) dphi -= 2.0 * M_PI;
  while (dphi <= -M_PI) dphi += 2.0 * M_PI;
  return dphi;
}

// Exact ATLAS 0n no-breakup probability fit in ln(z_gamma) from arXiv:2409.11060 Fig. 15
// (Phys. Rev. D 111 (2025) 052006), matching Sherpa cms2026 README lines 64-67:
// z_gamma = (m_jj / sqrt(s_NN)) * exp(-rap_prime), since rap_prime = -y_jj for +z photon.
static inline double atlas_0n_survival_weight(double mjj, double rap_prime) {
  const double z_gam = std::clamp((mjj / 5020.0) * std::exp(-rap_prime), 1e-6, 0.5);
  const double lnz = std::log(z_gam);
  const double f = -0.01230043 * lnz * lnz - 0.25008621 * lnz - 0.41805221;
  return std::clamp(f, 0.0, 1.0);
}

// ATLAS arXiv:2604.24435 Sec. 5 & Appendix A (Eqs. 7-9, Fig. 12-13) peripheral 0n0n survival weight:
// accounts for correlated mutual-EMD correction c^m_EMD(f_EMD) ~ 1 + 0.55 * f_EMD and larger <b_AA>
// of peripheral 0n0n gamma+A collisions (f_EMD^{0n0n} / f_EMD^{0nXn,corr} ~ 0.78).
static inline double atlas_0n0n_mutual_emd_weight(double mjj, double rap_prime) {
  const double f_nobu_0nxn = atlas_0n_survival_weight(mjj, rap_prime);
  const double f_emd_0nxn = 1.0 - f_nobu_0nxn;
  // Invert c^m_EMD ~ 1 + 0.55 * f_EMD^{0n0n} and apply peripheral impact-parameter reduction (0.78):
  const double f_emd_corr = f_emd_0nxn / (1.0 + 0.55 * f_emd_0nxn);
  const double f_emd_periph = 0.78 * f_emd_corr;
  return std::clamp(1.0 - 2.0 * f_emd_periph, 0.02, 1.0);
}

struct DijetVars {
  bool valid = false;
  double qt = 0.0;
  double pt = 0.0;
  double phi = 0.0;
  double cos2phi = 0.0;
  double cos4phi = 0.0;
  double rap_prime = 0.0;
  double mjj = 0.0;
  double dy12 = 0.0;
  double dphi12 = 0.0;
};

static DijetVars compute_dijet(
    double pt1, double eta1, double phi1, double m1,
    double pt2, double eta2, double phi2, double m2,
    double sign_flip, double photon_dir_sign) {
  DijetVars out;
  const double px1 = pt1 * std::cos(phi1);
  const double py1 = pt1 * std::sin(phi1);
  const double pz1 = pt1 * std::sinh(eta1);
  const double e1 = std::sqrt(std::max(px1 * px1 + py1 * py1 + pz1 * pz1 + m1 * m1, 1e-12));

  const double px2 = pt2 * std::cos(phi2);
  const double py2 = pt2 * std::sin(phi2);
  const double pz2 = pt2 * std::sinh(eta2);
  const double e2 = std::sqrt(std::max(px2 * px2 + py2 * py2 + pz2 * pz2 + m2 * m2, 1e-12));

  const double qx = px1 + px2;
  const double qy = py1 + py2;
  const double px = 0.5 * sign_flip * (px1 - px2);
  const double py = 0.5 * sign_flip * (py1 - py2);

  out.qt = std::hypot(qx, qy);
  out.pt = std::hypot(px, py);
  const double denom = std::max(out.qt * out.pt, 1e-12);
  const double cos12 = (qx * px + qy * py) / denom;
  const double sin12 = (qx * py - qy * px) / denom;
  out.phi = std::atan2(sin12, cos12);
  out.cos2phi = std::cos(2.0 * out.phi);
  out.cos4phi = std::cos(4.0 * out.phi);

  const double etot = e1 + e2;
  const double pztot = pz1 + pz2;
  const double m2jj = std::max(etot * etot - qx * qx - qy * qy - pztot * pztot, 0.0);
  out.mjj = std::sqrt(m2jj);
  const double y_jj = 0.5 * std::log(std::max(etot + pztot, 1e-9) / std::max(etot - pztot, 1e-9));
  // For photon along +z (Beam A), rap_prime = -y_jj; for photon along -z (Beam B), rap_prime = +y_jj
  out.rap_prime = -photon_dir_sign * y_jj;

  const double y1 = 0.5 * std::log(std::max(e1 + pz1, 1e-9) / std::max(e1 - pz1, 1e-9));
  const double y2 = 0.5 * std::log(std::max(e2 + pz2, 1e-9) / std::max(e2 - pz2, 1e-9));
  out.dy12 = std::abs(y1 - y2);
  out.dphi12 = std::abs(wrap_dphi(phi1 - phi2));
  out.valid = true;
  return out;
}

struct Hist1D {
  std::vector<double> edges;
  std::vector<double> sumw;
  std::vector<double> sumw2;

  Hist1D() = default;
  Hist1D(int nbins, double lo, double hi) {
    edges.resize(nbins + 1);
    for (int i = 0; i <= nbins; ++i) edges[i] = lo + (hi - lo) * double(i) / double(nbins);
    sumw.assign(nbins, 0.0);
    sumw2.assign(nbins, 0.0);
  }
  Hist1D(const std::vector<double>& e) : edges(e), sumw(e.size() - 1, 0.0), sumw2(e.size() - 1, 0.0) {}

  void fill(double x, double w = 1.0) {
    if (x < edges.front() || x >= edges.back()) {
      if (x == edges.back()) {
        int b = int(sumw.size()) - 1;
        sumw[b] += w;
        sumw2[b] += w * w;
      }
      return;
    }
    auto it = std::upper_bound(edges.begin(), edges.end(), x);
    int idx = int(it - edges.begin()) - 1;
    if (idx >= 0 && idx < int(sumw.size())) {
      sumw[idx] += w;
      sumw2[idx] += w * w;
    }
  }
};

struct MomentProfile1D {
  std::vector<double> edges;
  std::vector<double> sumw;
  std::vector<double> sumw2;
  std::vector<double> sum_wc2;
  std::vector<double> sum_wc2_sq;
  std::vector<double> sum_wc4;
  std::vector<double> sum_wc4_sq;

  MomentProfile1D() = default;
  MomentProfile1D(const std::vector<double>& e)
      : edges(e),
        sumw(e.size() - 1, 0.0),
        sumw2(e.size() - 1, 0.0),
        sum_wc2(e.size() - 1, 0.0),
        sum_wc2_sq(e.size() - 1, 0.0),
        sum_wc4(e.size() - 1, 0.0),
        sum_wc4_sq(e.size() - 1, 0.0) {}

  void fill(double x, double c2, double c4, double w = 1.0) {
    if (x < edges.front() || x >= edges.back()) return;
    auto it = std::upper_bound(edges.begin(), edges.end(), x);
    int idx = int(it - edges.begin()) - 1;
    if (idx >= 0 && idx < int(sumw.size())) {
      sumw[idx] += w;
      sumw2[idx] += w * w;
      sum_wc2[idx] += w * c2;
      sum_wc2_sq[idx] += (w * c2) * (w * c2);
      sum_wc4[idx] += w * c4;
      sum_wc4_sq[idx] += (w * c4) * (w * c4);
    }
  }
};

// Matches process_skim_wp3.py ResponseAccumulator (column-major flat index = ix + nx * iy)
struct Response2D {
  std::vector<double> xr, yr, xg, yg;
  int nxr = 0, nyr = 0, nxg = 0, nyg = 0, nr = 0, ng = 0;
  std::vector<double> res;   // nr x ng (row-major storage of (fr, fg))
  std::vector<double> gen;   // nxg x nyg
  std::vector<double> gm;    // nxg x nyg
  std::vector<double> miss;  // nxg x nyg
  std::vector<double> reco;  // nxr x nyr
  std::vector<double> rm;    // nxr x nyr
  std::vector<double> fk;    // nxr x nyr

  Response2D() = default;
  Response2D(const std::vector<double>& x_e, const std::vector<double>& y_e)
      : xr(x_e), yr(y_e), xg(x_e), yg(y_e) {
    nxr = int(xr.size()) - 1;
    nyr = int(yr.size()) - 1;
    nxg = nxr;
    nyg = nyr;
    nr = nxr * nyr;
    ng = nxg * nyg;
    res.assign(nr * ng, 0.0);
    gen.assign(nxg * nyg, 0.0);
    gm.assign(nxg * nyg, 0.0);
    miss.assign(nxg * nyg, 0.0);
    reco.assign(nxr * nyr, 0.0);
    rm.assign(nxr * nyr, 0.0);
    fk.assign(nxr * nyr, 0.0);
  }

  static bool bin2d(double x, double y, const std::vector<double>& xe, const std::vector<double>& ye,
                    int& ix, int& iy, int& flat) {
    int nx = int(xe.size()) - 1;
    int ny = int(ye.size()) - 1;
    if (x < xe.front() || x >= xe.back()) return false;
    if (y < ye.front() || y > ye.back()) return false;
    ix = int(std::upper_bound(xe.begin(), xe.end(), x) - xe.begin()) - 1;
    if (y == ye.back()) {
      iy = ny - 1;
    } else {
      iy = int(std::upper_bound(ye.begin(), ye.end(), y) - ye.begin()) - 1;
    }
    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) return false;
    flat = ix + nx * iy;  // Column-major ('F') flat index matching RooUnfold & WP3!
    return true;
  }

  void fill(bool pass_g, double xg_v, double yg_v, bool pass_r, double xr_v, double yr_v, double w = 1.0) {
    int ixg = -1, iyg = -1, fg = -1;
    int ixr = -1, iyr = -1, fr = -1;
    bool pg = pass_g && bin2d(xg_v, yg_v, xg, yg, ixg, iyg, fg);
    bool pr = pass_r && bin2d(xr_v, yr_v, xr, yr, ixr, iyr, fr);

    if (pg) gen[ixg * nyg + iyg] += w;
    if (pr) reco[ixr * nyr + iyr] += w;
    if (pg && pr) {
      gm[ixg * nyg + iyg] += w;
      rm[ixr * nyr + iyr] += w;
      res[fr * ng + fg] += w;
    } else if (pg && !pr) {
      miss[ixg * nyg + iyg] += w;
    } else if (!pg && pr) {
      fk[ixr * nyr + iyr] += w;
    }
  }
};

struct RadiusBundle {
  double R = 0.4;
  std::string label = "R4";

  double n_gen_fid = 0.0;
  double n_gen_fid_w2 = 0.0;
  double n_gen_fid_0n = 0.0;
  double n_gen_fid_0n_w2 = 0.0;
  double n_gen_preveto = 0.0;
  double n_gen_pt3_vetoed = 0.0;
  double n_gen_direct = 0.0;
  double n_gen_resolved = 0.0;
  double n_reco_pass = 0.0;
  double n_reco_pass_w2 = 0.0;
  double n_reco0n0n_pass = 0.0;
  double n_reco0n0n_pass_w2 = 0.0;
  double n_reco_from_pthat_10_12p5 = 0.0;
  double n_reco_from_pthat_ge_12p5 = 0.0;
  double n_gen_from_pthat_10_12p5 = 0.0;

  Hist1D h_gen_pthat, h_reco_pthat;
  Hist1D h_gen_pt1, h_gen_pt2, h_gen_pt3_pre;
  Hist1D h_gen_qt, h_gen_ptavg, h_gen_mjj;
  Hist1D h_gen_rap, h_gen_rap10, h_gen_dy12, h_gen_dphi12;
  Hist1D h_gen_xgamma_obs, h_gen_xgamma_true, h_gen_log10xpb;
  Hist1D h_reco_qt, h_reco_rap10, h_reco_pt1, h_reco_pt2;

  // Sherpa cms2026 exact-binning kinematic & 0n-weighted histograms
  Hist1D h_gen_qt20, h_gen_qt20_0n;
  Hist1D h_gen_pt30, h_gen_pt30_0n;
  Hist1D h_gen_mjj_sh, h_gen_mjj_sh_0n;
  Hist1D h_gen_yjj_sh, h_gen_yjj_sh_0n;

  // Azimuthal correlation DeltaPhi_{Q_T, P_T}, cos(2phi), cos(4phi) & dijet DeltaPhi_{12}
  Hist1D h_gen_phi12, h_gen_phi12_0n, h_reco_phi12;
  Hist1D h_gen_phi24, h_gen_phi24_0n, h_reco_phi24;
  Hist1D h_gen_phi12_qt_lo, h_gen_phi12_qt_hi;
  Hist1D h_gen_abs_phi12;
  Hist1D h_gen_cos2phi20, h_gen_cos2phi20_0n, h_reco_cos2phi20;
  Hist1D h_gen_cos4phi20, h_gen_cos4phi20_0n, h_reco_cos4phi20;
  Hist1D h_gen_dphi12_tail, h_gen_dphi12_tail_0n, h_reco_dphi12_tail;
  Hist1D h_gen_dphi12_noptqt, h_reco_dphi12_noptqt;

  // ATLAS arXiv:2604.24435 0n0n observables (exact CMS Data binning + Pomeron x_IP + gap definitions)
  Hist1D h_gen_log10xpom, h_gen_absy18;
  Hist1D h_reco0n0n_absy18, h_reco0n0n_pt1_40, h_reco0n0n_pt2_40, h_reco0n0n_pt_40, h_reco0n0n_qt_40, h_reco0n0n_mjj_50;
  Hist1D h_trk_mingap1, h_trk_mingap2, h_full_mingap1, h_full_mingap2;

  MomentProfile1D prof_gen_qt5, prof_gen_qt6, prof_gen_rap0, prof_gen_rap1;
  MomentProfile1D prof_gen_qt8, prof_gen_qt8_0n, prof_gen_qt5_0n, prof_gen_qt5_mutemd;
  MomentProfile1D prof_gen_qt5_direct, prof_gen_qt5_resolved;
  MomentProfile1D prof_reco_qt5, prof_reco0n0n_qt5, prof_reco_pthat_low_qt5;
  MomentProfile1D prof_gen_absy4_lo, prof_gen_absy4_hi, prof_reco0n0n_absy4_lo, prof_reco0n0n_absy4_hi;

  Response2D resp_qt5_phi12;
  Response2D resp_qt5_phi12_0n0n;
  Response2D resp_qt5_phi12_flavUp;
  Response2D resp_qt5_phi12_flavDn;
  Response2D resp_rap0_phi12;
  Response2D resp_rap1_phi12;
  Response2D resp_absy4_lo_phi12_0n0n;
  Response2D resp_absy4_hi_phi12_0n0n;
  Response2D resp_qt6_cos20;
  Response2D resp_qt8_cos20;

  void init(double r_in, const std::string& lbl) {
    R = r_in;
    label = lbl;
    std::vector<double> qt5 = {0.0, 8.0, 16.0, 24.0, 32.0, 40.0};
    std::vector<double> qt6 = {0.0, 4.0, 8.0, 16.0, 24.0, 32.0, 40.0};
    std::vector<double> qt8 = {0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0};
    std::vector<double> rap5 = {-2.5, 0.0, 0.5, 1.0, 1.5, 2.5};
    std::vector<double> absy4 = {0.0, 0.5, 1.0, 1.5, 2.5};
    std::vector<double> phi12(13), cos20(21);
    for (int i = 0; i <= 12; ++i) phi12[i] = -M_PI + 2.0 * M_PI * double(i) / 12.0;
    for (int i = 0; i <= 20; ++i) cos20[i] = -1.0 + 2.0 * double(i) / 20.0;

    h_gen_pthat = Hist1D(60, 0.0, 60.0);
    h_reco_pthat = Hist1D(60, 0.0, 60.0);
    h_gen_pt1 = Hist1D(40, 20.0, 100.0);
    h_gen_pt2 = Hist1D(40, 15.0, 95.0);
    h_gen_pt3_pre = Hist1D(40, 0.0, 40.0);
    h_gen_qt = Hist1D(40, 0.0, 40.0);
    h_gen_ptavg = Hist1D(40, 20.0, 100.0);
    h_gen_mjj = Hist1D(40, 40.0, 240.0);
    h_gen_rap = Hist1D(25, -2.5, 2.5);
    h_gen_rap10 = Hist1D(10, -2.5, 2.5);
    h_gen_dy12 = Hist1D(30, 0.0, 3.0);
    h_gen_dphi12 = Hist1D(30, 0.0, M_PI);
    h_gen_xgamma_obs = Hist1D(25, 0.0, 1.0);
    h_gen_xgamma_true = Hist1D(25, 0.0, 1.0);
    h_gen_log10xpb = Hist1D(40, -4.0, 0.0);

    h_reco_qt = Hist1D(40, 0.0, 40.0);
    h_reco_rap10 = Hist1D(10, -2.5, 2.5);
    h_reco_pt1 = Hist1D(40, 20.0, 100.0);
    h_reco_pt2 = Hist1D(40, 15.0, 95.0);

    h_gen_qt20 = Hist1D(20, 0.0, 40.0);
    h_gen_qt20_0n = Hist1D(20, 0.0, 40.0);
    h_gen_pt30 = Hist1D(30, 25.0, 85.0);
    h_gen_pt30_0n = Hist1D(30, 25.0, 85.0);
    h_gen_mjj_sh = Hist1D(40, 50.0, 450.0);
    h_gen_mjj_sh_0n = Hist1D(40, 50.0, 450.0);
    h_gen_yjj_sh = Hist1D(24, -3.0, 3.0);
    h_gen_yjj_sh_0n = Hist1D(24, -3.0, 3.0);

    h_gen_phi12 = Hist1D(12, -M_PI, M_PI);
    h_gen_phi12_0n = Hist1D(12, -M_PI, M_PI);
    h_reco_phi12 = Hist1D(12, -M_PI, M_PI);
    h_gen_phi24 = Hist1D(24, -M_PI, M_PI);
    h_gen_phi24_0n = Hist1D(24, -M_PI, M_PI);
    h_reco_phi24 = Hist1D(24, -M_PI, M_PI);
    h_gen_phi12_qt_lo = Hist1D(12, -M_PI, M_PI);
    h_gen_phi12_qt_hi = Hist1D(12, -M_PI, M_PI);
    h_gen_abs_phi12 = Hist1D(12, 0.0, M_PI);
    h_gen_cos2phi20 = Hist1D(20, -1.0, 1.0);
    h_gen_cos2phi20_0n = Hist1D(20, -1.0, 1.0);
    h_reco_cos2phi20 = Hist1D(20, -1.0, 1.0);
    h_gen_cos4phi20 = Hist1D(20, -1.0, 1.0);
    h_gen_cos4phi20_0n = Hist1D(20, -1.0, 1.0);
    h_reco_cos4phi20 = Hist1D(20, -1.0, 1.0);
    h_gen_dphi12_tail = Hist1D(30, 2.0, M_PI);
    h_gen_dphi12_tail_0n = Hist1D(30, 2.0, M_PI);
    h_reco_dphi12_tail = Hist1D(30, 2.0, M_PI);
    h_gen_dphi12_noptqt = Hist1D(32, 0.0, M_PI);
    h_reco_dphi12_noptqt = Hist1D(32, 0.0, M_PI);

    h_gen_log10xpom = Hist1D(40, -4.0, 0.0);
    h_gen_absy18 = Hist1D(18, 0.0, 2.5);
    h_reco0n0n_absy18 = Hist1D(18, 0.0, 2.5);
    h_reco0n0n_pt1_40 = Hist1D(40, 0.0, 80.0);
    h_reco0n0n_pt2_40 = Hist1D(40, 0.0, 80.0);
    h_reco0n0n_pt_40 = Hist1D(40, 0.0, 80.0);
    h_reco0n0n_qt_40 = Hist1D(40, 0.0, 80.0);
    h_reco0n0n_mjj_50 = Hist1D(50, 0.0, 150.0);
    h_trk_mingap1 = Hist1D(25, 0.0, 5.0);
    h_trk_mingap2 = Hist1D(25, 0.0, 5.0);
    h_full_mingap1 = Hist1D(26, 0.0, 5.2);
    h_full_mingap2 = Hist1D(26, 0.0, 5.2);

    prof_gen_qt5 = MomentProfile1D(qt5);
    prof_gen_qt6 = MomentProfile1D(qt6);
    prof_gen_qt8 = MomentProfile1D(qt8);
    prof_gen_qt8_0n = MomentProfile1D(qt8);
    prof_gen_qt5_0n = MomentProfile1D(qt5);
    prof_gen_qt5_mutemd = MomentProfile1D(qt5);
    prof_gen_rap0 = MomentProfile1D(rap5);
    prof_gen_rap1 = MomentProfile1D(rap5);
    prof_gen_qt5_direct = MomentProfile1D(qt5);
    prof_gen_qt5_resolved = MomentProfile1D(qt5);
    prof_reco_qt5 = MomentProfile1D(qt5);
    prof_reco0n0n_qt5 = MomentProfile1D(qt5);
    prof_reco_pthat_low_qt5 = MomentProfile1D(qt5);
    prof_gen_absy4_lo = MomentProfile1D(absy4);
    prof_gen_absy4_hi = MomentProfile1D(absy4);
    prof_reco0n0n_absy4_lo = MomentProfile1D(absy4);
    prof_reco0n0n_absy4_hi = MomentProfile1D(absy4);

    resp_qt5_phi12 = Response2D(qt5, phi12);
    resp_qt5_phi12_0n0n = Response2D(qt5, phi12);
    resp_qt5_phi12_flavUp = Response2D(qt5, phi12);
    resp_qt5_phi12_flavDn = Response2D(qt5, phi12);
    resp_rap0_phi12 = Response2D(rap5, phi12);
    resp_rap1_phi12 = Response2D(rap5, phi12);
    resp_absy4_lo_phi12_0n0n = Response2D(absy4, phi12);
    resp_absy4_hi_phi12_0n0n = Response2D(absy4, phi12);
    resp_qt6_cos20 = Response2D(qt6, cos20);
    resp_qt8_cos20 = Response2D(qt8, cos20);
  }
};

// Summer19UL18_JRV2_MC_SF_AK4PFchs nominal JER scale factor vs |eta|
static double jer_sf_ul18(double eta) {
  double a = std::abs(eta);
  if (a < 0.522) return 1.15965;
  if (a < 0.783) return 1.19481;
  if (a < 1.131) return 1.14640;
  if (a < 1.305) return 1.16086;
  if (a < 1.740) return 1.12777;
  if (a < 1.930) return 1.10004;
  if (a < 2.043) return 1.14264;
  if (a < 2.322) return 1.15124;
  if (a < 2.500) return 1.29627;
  if (a < 2.853) return 1.34181;
  if (a < 2.964) return 1.77881;
  return 1.18695;
}

// Calibrated to 5.02 TeV PbPb Autumn18_HI_V8_MC GEANT4 Gaussian core response (wp3_R{2,4,6}_diag.json)
static void smear_jet_pbpb18(
    double R, double pt_g, double eta_g, double phi_g, double m_g,
    std::mt19937_64& rng, std::normal_distribution<double>& norm,
    double& pt_r, double& eta_r, double& phi_r, double& m_r) {
  double s_stoch = 0.85, s_noise = 1.25, s_const = 0.045, mu = 1.012;
  if (R < 0.3) {
    s_stoch = 0.96; s_noise = 1.45; s_const = 0.055; mu = 1.015;
  } else if (R > 0.5) {
    s_stoch = 0.88; s_noise = 1.85; s_const = 0.045; mu = 1.015;
  }
  double rel_sig_mc = std::sqrt(pow2(s_stoch / std::sqrt(std::max(pt_g, 4.0)))
                              + pow2(s_noise / std::max(pt_g, 4.0))
                              + pow2(s_const));
  double sf = jer_sf_ul18(eta_g);
  double resp = mu + (sf * rel_sig_mc) * norm(rng);
  resp = std::max(resp, 0.05);
  pt_r = pt_g * resp;
  eta_r = eta_g + 0.022 * norm(rng);
  phi_r = wrap_dphi(phi_g + 0.020 * norm(rng));
  m_r = m_g * resp;
}

static void write_vec(std::ostream& os, const std::vector<double>& v) {
  os << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) os << ",";
    os << std::setprecision(10) << v[i];
  }
  os << "]";
}

static void write_hist1d(std::ostream& os, const std::string& name, const Hist1D& h) {
  os << "\"" << name << "\":{\"edges\":";
  write_vec(os, h.edges);
  os << ",\"sumw\":";
  write_vec(os, h.sumw);
  os << ",\"sumw2\":";
  write_vec(os, h.sumw2);
  os << "}";
}

static void write_prof(std::ostream& os, const std::string& name, const MomentProfile1D& p) {
  os << "\"" << name << "\":{\"edges\":";
  write_vec(os, p.edges);
  os << ",\"sumw\":";
  write_vec(os, p.sumw);
  os << ",\"sumw2\":";
  write_vec(os, p.sumw2);
  os << ",\"sum_wc2\":";
  write_vec(os, p.sum_wc2);
  os << ",\"sum_wc2_sq\":";
  write_vec(os, p.sum_wc2_sq);
  os << ",\"sum_wc4\":";
  write_vec(os, p.sum_wc4);
  os << ",\"sum_wc4_sq\":";
  write_vec(os, p.sum_wc4_sq);
  os << "}";
}

static void write_resp2d(std::ostream& os, const std::string& name, const Response2D& r) {
  os << "\"" << name << "\":{\"nxr\":" << r.nxr << ",\"nyr\":" << r.nyr
     << ",\"nxg\":" << r.nxg << ",\"nyg\":" << r.nyg
     << ",\"gen\":"; write_vec(os, r.gen);
  os << ",\"gm\":"; write_vec(os, r.gm);
  os << ",\"miss\":"; write_vec(os, r.miss);
  os << ",\"reco\":"; write_vec(os, r.reco);
  os << ",\"rm\":"; write_vec(os, r.rm);
  os << ",\"fk\":"; write_vec(os, r.fk);
  os << ",\"res\":"; write_vec(os, r.res);
  os << "}";
}

static void apply_cms_common_settings(Pythia& pythia) {
  pythia.readString("Tune:preferLHAPDF = 2");
  pythia.readString("Main:timesAllowErrors = 10000");
  pythia.readString("Check:epTolErr = 0.01");
  pythia.readString("Beams:setProductionScalesFromLHEF = off");
  pythia.readString("SLHA:minMassSM = 1000.");
  pythia.readString("ParticleDecays:limitTau0 = on");
  pythia.readString("ParticleDecays:tau0Max = 10");
  pythia.readString("ParticleDecays:allowPhotonRadiation = on");
}

static void apply_cms_cp5_settings(Pythia& pythia) {
  pythia.readString("Tune:pp 14");
  pythia.readString("Tune:ee 7");
  pythia.readString("MultipartonInteractions:ecmPow=0.03344");
  pythia.readString("MultipartonInteractions:bProfile=2");
  pythia.readString("MultipartonInteractions:pT0Ref=1.41");
  pythia.readString("MultipartonInteractions:coreRadius=0.7634");
  pythia.readString("MultipartonInteractions:coreFraction=0.63");
  pythia.readString("ColourReconnection:range=5.176");
  pythia.readString("SigmaTotal:zeroAXB=off");
  pythia.readString("SpaceShower:alphaSorder=2");
  pythia.readString("SpaceShower:alphaSvalue=0.118");
  pythia.readString("SigmaProcess:alphaSvalue=0.118");
  pythia.readString("SigmaProcess:alphaSorder=2");
  pythia.readString("MultipartonInteractions:alphaSvalue=0.118");
  pythia.readString("MultipartonInteractions:alphaSorder=2");
  pythia.readString("TimeShower:alphaSorder=2");
  pythia.readString("TimeShower:alphaSvalue=0.118");
  pythia.readString("SigmaTotal:mode = 0");
  pythia.readString("SigmaTotal:sigmaEl = 21.89");
  pythia.readString("SigmaTotal:sigmaTot = 100.309");
  pythia.readString("PDF:pSet=LHAPDF6:NNPDF31_nnlo_as_0118");
}

int main(int argc, char* argv[]) {
  std::string mode = "legacy_main70_5p02TeV";
  int nEvents = 100000;
  int seed = 1001;
  std::string outJson = "out.json";
  std::string mpiFile = "";
  double biasPow = 0.0;
  double pthatMin = -1.0;
  double pthatMax = -1.0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (arg == "--nevents" && i + 1 < argc) nEvents = std::stoi(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc) seed = std::stoi(argv[++i]);
    else if (arg == "--out" && i + 1 < argc) outJson = argv[++i];
    else if (arg == "--mpi-file" && i + 1 < argc) mpiFile = argv[++i];
    else if (arg == "--bias-pow" && i + 1 < argc) biasPow = std::stod(argv[++i]);
    else if (arg == "--pthat-min" && i + 1 < argc) pthatMin = std::stod(argv[++i]);
    else if (arg == "--pthat-max" && i + 1 < argc) pthatMax = std::stod(argv[++i]);
  }

  fastjet::ClusterSequence::set_fastjet_banner_stream(nullptr);

  Pythia pythia;
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  pythia.readString("Init:showChangedSettings = on");
  pythia.readString("Init:showChangedParticleData = off");
  pythia.readString("Next:numberCount = 50000");
  pythia.readString("Next:numberShowInfo = 0");
  pythia.readString("Next:numberShowProcess = 1");
  pythia.readString("Next:numberShowEvent = 0");

  // Common 5.02 TeV PbPb proton-proxy beams (matching CMSSW Pythia8Hadronizer: Beams:frameType = 1 uses Beams:eCM!)
  // CRITICAL FORENSIC NOTE: Cole's MC/produceMC/generateLHE/main70.cc line 118 set "Beams:frameType = 2" without
  // setting Beams:eA/eB, causing Pythia 8.311 to ignore Beams:eCM=5020 and collide 7000+7000 = 14000 GeV (14 TeV)!
  // We test BOTH legacy_main70_bug14TeV (literal main70.cc) and legacy_main70_5p02TeV (intended 5.02 TeV)!
  pythia.readString("Beams:frameType = 1");
  pythia.readString("Beams:eCM = 5020.");
  pythia.readString("Beams:idA = 2212");
  pythia.readString("Beams:idB = 2212");

  double photon_dir_sign = +1.0;  // +1.0 for Beam A (+z photon), -1.0 for Beam B (-z photon)
  bool fluxA = true, fluxB = false;

  if (mode == "legacy_main70_bug14TeV") {
    // Literal MC/produceMC/generateLHE/main70.cc lines 118-156 (Beams:frameType = 2 -> 14 TeV bug!)
    pythia.readString("Beams:frameType = 2");
    pythia.readString("Beams:eCM = 5020.");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFB = on");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 12.5");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
  } else if (mode == "legacy_main70_5p02TeV") {
    // Intended 5.02 TeV Monash 2013 + EPS09LO + pTHatMin = 12.5 GeV + pT0Ref = 3.0 (Beams:frameType = 1)
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFB = on");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 12.5");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
  } else if (mode == "ablation_pthat10") {
    // Ablation A (Rome C-48): Monash 2013 + EPS09LO + pTHatMin = 10.0 GeV
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFB = on");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
  } else if (mode == "ablation_epps21") {
    // Ablation B (HIN-24-003 McM style): CommonSettings + Monash 2013 + EPPS21nlo_CT18Anlo_Pb208 + pTHatMin = 10.0
    apply_cms_common_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFB = off");
    pythia.readString("PDF:pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
  } else if (mode == "wp1_official_cp5_epps21") {
    // Full Validated WP1 Official Fragment (C-01, C-48, C-67, C-69, C-83):
    // CommonSettings + TuneCP5 + SigmaTotal:mode=1 + EPPS21nlo_CT18Anlo_Pb208 + pTHatMin = 10.0 + pT0Ref = 3.0
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFB = off");
    pythia.readString("PDF:pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
  } else if (mode == "wp1_official_beamB") {
    // PhotonBeamB (-z photon, Xn0n): exact mirror check
    photon_dir_sign = -1.0;
    fluxA = false;
    fluxB = true;
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamB2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFA = off");
    pythia.readString("PDF:pSet = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
  } else if (mode == "diag_cp5_pt0ref141") {
    // Diagnostic: What happens if CP5's pT0Ref = 1.41 is NOT overridden to 3.0 (with SigmaTotal:mode=1 & EPPS21 fixed)?
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
    pythia.readString("PDF:useHardNPDFB = off");
    pythia.readString("PDF:pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208");
  } else if (mode == "diag_epps21_hardonly") {
    // Diagnostic: EPPS21nlo for hard process only (PDF:useHard=on, pHardSetB=EPPS21) + NNPDF31 for MPI/ISR
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHard = on");
    pythia.readString("PDF:pHardSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
  } else if (mode == "wp1_gammagamma_qqbar") {
    // Official WP1 direct gamma + gamma -> q qbar, c cbar, b bbar (0n0n QED background)
    fluxA = true;
    fluxB = true;
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("PhotonCollision:gmgm2qqbar = on");
    pythia.readString("PhotonCollision:gmgm2ccbar = on");
    pythia.readString("PhotonCollision:gmgm2bbbar = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:beamB2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 4");
  } else if (mode == "wp1_gammagamma_all") {
    // Full direct + single-resolved + double-resolved gamma + gamma -> dijets + X
    fluxA = true;
    fluxB = true;
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhotonCollision:gmgm2qqbar = on");
    pythia.readString("PhotonCollision:gmgm2ccbar = on");
    pythia.readString("PhotonCollision:gmgm2bbbar = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:beamB2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
  } else if (mode == "wp1_gammapomeron_pb_B200" || mode == "wp1_gammapomeron_pb_B165"
             || mode == "wp1_gammapomeron_pb_B270" || mode == "wp1_gammapomeron_proton_B5p5") {
    // Coherent photon-Pomeron hard diffraction (gamma + IP -> dijets + X) following ATLAS arXiv:2604.24435 Sec. 3 & 6:
    // Pythia 8.308+/8.311 configurable Streng-Berger / H1 Pomeron flux (SigmaDiffractive:PomFlux = 8)
    // with alpha(0) = 1 + 0.1182, alpha' = 0.06 GeV^-2, H1 2006 Fit B NLO dPDF (PDF:PomSet = 4),
    // and nuclear t-slope B0 = 200 GeV^-2 (varied to 165 and 270 GeV^-2; proton baseline B0 = 5.5 GeV^-2).
    double b0_val = 200.0;
    if (mode == "wp1_gammapomeron_pb_B165") b0_val = 165.0;
    else if (mode == "wp1_gammapomeron_pb_B270") b0_val = 270.0;
    else if (mode == "wp1_gammapomeron_proton_B5p5") b0_val = 5.5;

    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
    // In Pythia8 PartonLevel.cc L401-421, hardDiffSide = 1 (checkSideA) selects diffractive system A
    // excited by a coherent Pomeron emitted from hadron target Beam B (gamma_A + IP_B -> X_A, filling xPomeronB).
    // Diffraction:PomFluxRescale = 2.0 boosts parton-level rejection-sampling efficiency 2x identically
    // without touching Pomeron subsystem PDFs/MPI; output sigmaGen is divided by pom_flux_rescale below.
    pythia.readString("Diffraction:doHard = on");
    pythia.readString("Diffraction:hardDiffSide = 1");
    pythia.readString("Diffraction:sampleType = 3");
    pythia.readString("Diffraction:PomFluxRescale = 2.0");
    pythia.readString("SigmaDiffractive:PomFlux = 8");
    pythia.readString("SigmaDiffractive:PomFluxEpsilon = 0.1182");
    pythia.readString("SigmaDiffractive:PomFluxAlphaPrime = 0.06");
    pythia.readString("SigmaDiffractive:PomFluxB0 = " + std::to_string(b0_val));
    pythia.readString("PDF:PomSet = 4");
  } else if (mode == "wp1_peripheral_ct18anlo") {
    // Peripheral nuclear-skin non-breakup 0n0n gamma + A -> dijets (large b_A without nuclear shadowing,
    // free-nucleon LHAPDF6:CT18ANLO on Beam B; cf. arXiv:2604.24435 Sec. 5 & arXiv:2604.20559).
    apply_cms_common_settings(pythia);
    apply_cms_cp5_settings(pythia);
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhotonParton:all = on");
    pythia.readString("PhaseSpace:pTHatMin = 10.0");
    pythia.readString("SigmaTotal:mode = 1");
    pythia.readString("MultipartonInteractions:pT0Ref = 3.0");
    pythia.readString("PDF:beamA2gamma = on");
    pythia.readString("PDF:proton2gammaSet = 0");
    pythia.readString("PDF:useHardNPDFB = off");
    pythia.readString("PDF:pSetB = LHAPDF6:CT18ANLO");
    pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
    pythia.readString("PDF:beam2gammaApprox = 2");
    pythia.readString("Photon:sampleQ2 = off");
    pythia.readString("Photon:ProcessType = 0");
  } else {
    std::cerr << "Unknown mode: " << mode << std::endl;
    return 1;
  }

  if (pthatMin > 0.0) {
    pythia.readString("PhaseSpace:pTHatMin = " + std::to_string(pthatMin));
  }
  if (pthatMax > 0.0) {
    pythia.readString("PhaseSpace:pTHatMax = " + std::to_string(pthatMax));
  }

  if (biasPow > 0.0) {
    pythia.readString("PhaseSpace:bias2Selection = on");
    pythia.readString("PhaseSpace:bias2SelectionPow = " + std::to_string(biasPow));
    pythia.readString("PhaseSpace:bias2SelectionRef = 20.0");
  }

  if (!mpiFile.empty()) {
    pythia.readString("MultipartonInteractions:reuseInit = 3");
    pythia.readString("MultipartonInteractions:initFile = " + mpiFile);
  }

  PDFPtr ptrA = fluxA ? make_shared<Nucleus2gamma2>(1000822080, 6.636, 82) : nullptr;
  PDFPtr ptrB = fluxB ? make_shared<Nucleus2gamma2>(1000822080, 6.636, 82) : nullptr;
  pythia.setPhotonFluxPtr(ptrA, ptrB);

  auto t_init0 = std::chrono::steady_clock::now();
  if (!pythia.init()) {
    std::cerr << "ERROR: pythia.init() failed for mode=" << mode << std::endl;
    return 2;
  }
  auto t_init1 = std::chrono::steady_clock::now();
  double dt_init = std::chrono::duration<double>(t_init1 - t_init0).count();
  std::cout << "[INIT] mode=" << mode << " init_sec=" << dt_init << std::endl;

  std::mt19937_64 rng(uint64_t(seed) * 1315423911ULL + 20261206ULL);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_int_distribution<int> bit01(0, 1);

  std::vector<RadiusBundle> bundles(3);
  bundles[0].init(0.2, "R2");
  bundles[1].init(0.4, "R4");
  bundles[2].init(0.6, "R6");

  fastjet::JetDefinition jd_r2(fastjet::antikt_algorithm, 0.2);
  fastjet::JetDefinition jd_r4(fastjet::antikt_algorithm, 0.4);
  fastjet::JetDefinition jd_r6(fastjet::antikt_algorithm, 0.6);
  const fastjet::JetDefinition* jds[3] = {&jd_r2, &jd_r4, &jd_r6};

  Hist1D h_incl_pthat(60, 0.0, 60.0);
  Hist1D h_fgap_all(25, 0.0, 6.0);
  Hist1D h_ntrk_all(40, 0.0, 80.0);

  long long nAccepted = 0;
  double sum_nMPI = 0.0;
  double sum_nChMid = 0.0;
  double sum_pass_gap = 0.0;
  double sum_pass_calo = 0.0;
  double sum_pass_gapcalo = 0.0;
  std::map<int, std::pair<std::string, double>> subproc_sumw;

  std::vector<fastjet::PseudoJet> fj_inputs;
  fj_inputs.reserve(256);
  std::vector<double> trk_etas_200;
  trk_etas_200.reserve(128);
  std::vector<double> full_etas_5p2;
  full_etas_5p2.reserve(256);

  for (int iEvt = 0; iEvt < nEvents; ++iEvt) {
    if (!pythia.next()) continue;
    ++nAccepted;

    const double w = pythia.info.weight();
    const int pcode = pythia.info.code();
    auto& sp = subproc_sumw[pcode];
    if (sp.first.empty()) sp.first = pythia.info.name();
    sp.second += w;
    const double pthat = pythia.info.pTHat();
    h_incl_pthat.fill(pthat, w);
    sum_nMPI += w * double(pythia.info.nMPI());

    fj_inputs.clear();
    trk_etas_200.clear();
    full_etas_5p2.clear();

    double trk_eta_max = -3.0;
    double trk_eta_min = +3.0;
    int n_ch_had = 0;
    int n_ch_mid = 0;
    double hf_phot_max = 0.0, he_phot_max = 0.0, ee_phot_max = 0.0;
    double hf_opp_max = 0.0,  he_opp_max = 0.0,  ee_opp_max = 0.0;

    const auto& evt = pythia.event;
    const int nPart = evt.size();
    for (int i = 1; i < nPart; ++i) {
      const auto& p = evt[i];
      if (!p.isFinal()) continue;
      const int apid = std::abs(p.id());
      if (apid == 12 || apid == 14 || apid == 16) continue;  // NoNu GenJets

      const double px = p.px(), py = p.py(), pz = p.pz(), en = p.e();
      const double pt = p.pT();
      const double eta = p.eta();

      if (std::abs(eta) < 5.5) {
        fj_inputs.emplace_back(px, py, pz, en);
      }

      const bool is_ch = p.isCharged();
      const bool is_em = (apid == 22 || apid == 11);
      if (is_ch && std::abs(eta) < 2.4 && pt > 0.4) ++n_ch_mid;
      if (is_ch && apid > 100 && pt > 0.3 && std::abs(eta) < 2.5) ++n_ch_had;

      // MiniAOD packedPFCandidates track proxy: charged particle with pT > 0.49 GeV and |eta| < 3.0
      // Oriented along photon_dir_sign (+eta for Beam A, -eta for Beam B)
      const double eta_oriented = photon_dir_sign * eta;
      if (is_ch && pt > 0.49 && std::abs(eta_oriented) < 3.0) {
        if (eta_oriented > trk_eta_max) trk_eta_max = eta_oriented;
        if (eta_oriented < trk_eta_min) trk_eta_min = eta_oriented;
      }

      // PF track list (pT > 0.2 GeV, |eta| < 3.0) & full HF+Tracker list (|eta| < 5.2) for ATLAS Delta_eta_1^< & Delta_eta_2^<
      if (is_ch && pt > 0.20 && std::abs(eta_oriented) < 3.0) {
        trk_etas_200.push_back(eta_oriented);
        full_etas_5p2.push_back(eta_oriented);
      } else if (std::abs(eta_oriented) < 3.0 && pt > 0.40) {
        full_etas_5p2.push_back(eta_oriented);
      } else if (std::abs(eta_oriented) >= 3.0 && std::abs(eta_oriented) < 5.2 && en > 2.5) {
        full_etas_5p2.push_back(eta_oriented);
      }

      // Photon-side (+eta_oriented) and Struck-side (-eta_oriented) calorimeter exclusivity
      if (eta_oriented > 3.0 && eta_oriented < 5.2) {
        if (en > hf_phot_max) hf_phot_max = en;
      } else if (eta_oriented > 2.8 && eta_oriented <= 3.0) {
        if (is_em) { if (en > ee_phot_max) ee_phot_max = en; }
        else       { if (en > he_phot_max) he_phot_max = en; }
      } else if (eta_oriented < -3.0 && eta_oriented > -5.2) {
        if (en > hf_opp_max) hf_opp_max = en;
      } else if (eta_oriented < -2.8 && eta_oriented >= -3.0) {
        if (is_em) { if (en > ee_opp_max) ee_opp_max = en; }
        else       { if (en > he_opp_max) he_opp_max = en; }
      }
    }

    sum_nChMid += w * double(n_ch_mid);
    const double fgap = 3.0 - trk_eta_max;
    const double bgap = -3.0 - trk_eta_min;
    const bool pass_gap = (std::abs(fgap) >= 1.8) && (fgap >= std::abs(bgap));
    const bool pass_calo = (hf_phot_max < 11.75) && (he_phot_max < 1.06) && (ee_phot_max < 16.2) && (n_ch_had >= 2);
    // Opposite-side gap/calo exclusivity (used by getData_histograms_0n0n.C whenever y_reco wanders into photon hemisphere!)
    const bool pass_gap_opp = (std::abs(bgap) >= 1.8) && (std::abs(bgap) >= fgap);
    const bool pass_calo_opp = (hf_opp_max < 11.75) && (he_opp_max < 1.10) && (ee_opp_max < 19.0) && (n_ch_had >= 2);

    if (pass_gap) sum_pass_gap += w;
    if (pass_calo) sum_pass_calo += w;
    if (pass_gap && pass_calo) sum_pass_gapcalo += w;

    // Sort eta lists to extract closest (Delta_eta_1^<) and second-closest (ATLAS Fig. 3 Delta_eta_2^<) minimum gaps
    std::sort(trk_etas_200.begin(), trk_etas_200.end());
    double trk_mingap1 = 5.0, trk_mingap2 = 5.0;
    if (!trk_etas_200.empty()) {
      double g1_hi = 3.0 - trk_etas_200.back();
      double g1_lo = trk_etas_200.front() + 3.0;
      trk_mingap1 = std::clamp(std::min(g1_hi, g1_lo), 0.0, 4.999);
    }
    if (trk_etas_200.size() >= 2) {
      double g2_hi = 3.0 - trk_etas_200[trk_etas_200.size() - 2];
      double g2_lo = trk_etas_200[1] + 3.0;
      trk_mingap2 = std::clamp(std::min(g2_hi, g2_lo), 0.0, 4.999);
    }

    std::sort(full_etas_5p2.begin(), full_etas_5p2.end());
    double full_mingap1 = 5.199, full_mingap2 = 5.199;
    if (!full_etas_5p2.empty()) {
      double g1_hi = 5.2 - full_etas_5p2.back();
      double g1_lo = full_etas_5p2.front() + 5.2;
      full_mingap1 = std::clamp(std::min(g1_hi, g1_lo), 0.0, 5.199);
    }
    if (full_etas_5p2.size() >= 2) {
      double g2_hi = 5.2 - full_etas_5p2[full_etas_5p2.size() - 2];
      double g2_lo = full_etas_5p2[1] + 5.2;
      full_mingap2 = std::clamp(std::min(g2_hi, g2_lo), 0.0, 5.199);
    }

    h_fgap_all.fill(fgap, w);
    h_ntrk_all.fill(double(n_ch_mid), w);

    if (fj_inputs.size() < 2) continue;

    // True partonic x_gamma, x_Pb, and Pomeron x_IP
    const double x_beam_phot = (photon_dir_sign > 0) ? pythia.info.x1() : pythia.info.x2();
    const double x_beam_pb   = (photon_dir_sign > 0) ? pythia.info.x2() : pythia.info.x1();
    const double x_in_gam    = (photon_dir_sign > 0) ? pythia.info.xGammaA() : pythia.info.xGammaB();
    const double x_pom_b     = (photon_dir_sign > 0) ? pythia.info.xPomeronB() : pythia.info.xPomeronA();
    // Note: in Pythia photonuclear, info.x1() is x_parton_in_beamA = x_gamma * x_parton_in_gamma;
    // for direct processes x_parton_in_gamma == 1.0!
    double x_gam_partonic = 1.0;
    if (x_in_gam > 1e-6 && x_beam_phot > 0.0) {
      x_gam_partonic = std::clamp(x_beam_phot / x_in_gam, 0.0, 1.0);
    } else if (pythia.info.photonMode() == 3 || pythia.info.photonMode() == 4) {
      x_gam_partonic = 1.0;
    }

    const double sign_flip = (bit01(rng) == 0) ? 1.0 : -1.0;

    for (int ir = 0; ir < 3; ++ir) {
      auto& b = bundles[ir];
      fastjet::ClusterSequence cs(fj_inputs, *jds[ir]);
      std::vector<fastjet::PseudoJet> gjets = fastjet::sorted_by_pt(cs.inclusive_jets(3.0));

      const int ngen = int(gjets.size());
      const double gpt1 = (ngen >= 1) ? gjets[0].pt() : 0.0;
      const double geta1 = (ngen >= 1) ? gjets[0].eta() : 0.0;
      const double gphi1 = (ngen >= 1) ? gjets[0].phi_std() : 0.0;
      const double gm1 = (ngen >= 1) ? std::max(gjets[0].m(), 0.0) : 0.0;

      const double gpt2 = (ngen >= 2) ? gjets[1].pt() : 0.0;
      const double geta2 = (ngen >= 2) ? gjets[1].eta() : 0.0;
      const double gphi2 = (ngen >= 2) ? gjets[1].phi_std() : 0.0;
      const double gm2 = (ngen >= 2) ? std::max(gjets[1].m(), 0.0) : 0.0;

      const double gpt3 = (ngen >= 3) ? gjets[2].pt() : 0.0;

      DijetVars dv_g;
      bool base_gen = false;
      bool pass_gen_clean = false;
      double x_gamma_obs = 1.0;

      if (ngen >= 2) {
        dv_g = compute_dijet(gpt1, geta1, gphi1, gm1, gpt2, geta2, gphi2, gm2, sign_flip, photon_dir_sign);
        const bool kin_gen_12 = (std::abs(geta1) < 3.0) && (std::abs(geta2) < 3.0)
                                && (gpt1 > 30.0) && (gpt2 > 20.0);
        if (kin_gen_12 && gpt3 < 20.0) {
          b.h_gen_dphi12_noptqt.fill(dv_g.dphi12, w);
        }
        base_gen = kin_gen_12 && (dv_g.pt > dv_g.qt);
        if (base_gen && dv_g.qt < 40.0) {
          b.n_gen_preveto += w;
          b.h_gen_pt3_pre.fill(gpt3, w);
          if (gpt3 >= 20.0) b.n_gen_pt3_vetoed += w;
        }
        pass_gen_clean = base_gen && (gpt3 < 20.0) && (dv_g.qt < 40.0);

        double sum_all = 0.0;
        for (int k = 0; k < std::min(ngen, 8); ++k) {
          sum_all += gjets[k].pt() * std::exp(std::clamp(photon_dir_sign * gjets[k].eta(), -6.0, 6.0));
        }
        double sum_12 = gpt1 * std::exp(std::clamp(photon_dir_sign * geta1, -6.0, 6.0))
                      + gpt2 * std::exp(std::clamp(photon_dir_sign * geta2, -6.0, 6.0));
        x_gamma_obs = std::clamp(sum_12 / std::max(sum_all, 1e-6), 0.0, 1.0);
      }

      // Forward-smear top 6 GenJets (pT > 5 GeV) to construct realistic 2018 PbPb Reco jets
      struct SmearedJet { double pt, eta, phi, m; int gen_idx; };
      std::vector<SmearedJet> rjets;
      rjets.reserve(6);
      for (int k = 0; k < std::min(ngen, 6); ++k) {
        if (gjets[k].pt() < 5.0) break;
        SmearedJet sj;
        smear_jet_pbpb18(b.R, gjets[k].pt(), gjets[k].eta(), gjets[k].phi_std(), std::max(gjets[k].m(), 0.0),
                         rng, norm, sj.pt, sj.eta, sj.phi, sj.m);
        sj.gen_idx = k;
        rjets.push_back(sj);
      }
      std::sort(rjets.begin(), rjets.end(), [](const SmearedJet& a, const SmearedJet& c) { return a.pt > c.pt; });

      DijetVars dv_r, dv_r_fup, dv_r_fdn;
      bool pass_reco = false;
      bool pass_reco_0n0n = false;
      bool pass_reco_fup = false;
      bool pass_reco_fdn = false;

      if (rjets.size() >= 2) {
        const double rpt1_s = rjets[0].pt, reta1_s = rjets[0].eta;
        const double rpt2_s = rjets[1].pt, reta2_s = rjets[1].eta;
        const double rpt3_s = (rjets.size() >= 3) ? rjets[2].pt : 0.0;

        // Match reco[0,1] ordering to gen[0] (jetsProperOrder) so P_T sign_flip aligns phi_reco with phi_gen
        bool swap12 = false;
        if (ngen >= 1) {
          double d00 = std::hypot(geta1 - rjets[0].eta, wrap_dphi(gphi1 - rjets[0].phi));
          double d01 = std::hypot(geta1 - rjets[1].eta, wrap_dphi(gphi1 - rjets[1].phi));
          swap12 = (d01 < d00);
        }
        const auto& jA = swap12 ? rjets[1] : rjets[0];
        const auto& jB = swap12 ? rjets[0] : rjets[1];
        dv_r = compute_dijet(jA.pt, jA.eta, jA.phi, jA.m, jB.pt, jB.eta, jB.phi, jB.m, sign_flip, photon_dir_sign);

        const bool kin_reco_12 = (std::abs(reta1_s) < 3.0) && (std::abs(reta2_s) < 3.0)
                                 && (rpt1_s > 30.0) && (rpt2_s > 20.0) && (rpt3_s < 20.0);
        const bool kin_full = kin_reco_12 && (dv_r.pt > dv_r.qt) && (dv_r.qt < 40.0);

        if (pass_gap && pass_calo) {
          if (kin_reco_12) b.h_reco_dphi12_noptqt.fill(dv_r.dphi12, w);
          pass_reco = kin_full;
        }

        // Exact getData_histograms_0n0n.C lines 522-539 selection: infers photon-gap side from sign(y_reco)!
        // Note dv_r.rap_prime = -photon_dir_sign * y_reco >= 0 means y_reco is in struck hemisphere (checks +photon_dir_sign gap);
        // dv_r.rap_prime < 0 means y_reco is in photon hemisphere (checks -photon_dir_sign opposite gap!).
        const bool pass_gapcalo_0n0n = (dv_r.rap_prime >= 0.0) ? (pass_gap && pass_calo) : (pass_gap_opp && pass_calo_opp);
        pass_reco_0n0n = kin_full && pass_gapcalo_0n0n;

        // ATLAS arXiv:2604.24435 Fig. 9 gamma+A -> gamma+IP flavor/calibration JES transfer variation (+-1.5% scale + 0.8% quark/gluon asymmetry)
        dv_r_fup = compute_dijet(jA.pt * 1.018, jA.eta, jA.phi, jA.m * 1.018,
                                 jB.pt * 1.010, jB.eta, jB.phi, jB.m * 1.010, sign_flip, photon_dir_sign);
        const bool kin_fup = (std::abs(reta1_s) < 3.0) && (std::abs(reta2_s) < 3.0)
                             && (rpt1_s * 1.015 > 30.0) && (rpt2_s * 1.015 > 20.0) && (rpt3_s * 1.015 < 20.0)
                             && (dv_r_fup.pt > dv_r_fup.qt) && (dv_r_fup.qt < 40.0);
        pass_reco_fup = kin_fup && pass_gapcalo_0n0n;

        dv_r_fdn = compute_dijet(jA.pt * 0.982, jA.eta, jA.phi, jA.m * 0.982,
                                 jB.pt * 0.990, jB.eta, jB.phi, jB.m * 0.990, sign_flip, photon_dir_sign);
        const bool kin_fdn = (std::abs(reta1_s) < 3.0) && (std::abs(reta2_s) < 3.0)
                             && (rpt1_s * 0.985 > 30.0) && (rpt2_s * 0.985 > 20.0) && (rpt3_s * 0.985 < 20.0)
                             && (dv_r_fdn.pt > dv_r_fdn.qt) && (dv_r_fdn.qt < 40.0);
        pass_reco_fdn = kin_fdn && pass_gapcalo_0n0n;
      }

      if (pass_gen_clean) {
        const double p_0n = atlas_0n_survival_weight(dv_g.mjj, dv_g.rap_prime);
        const double p_mut = atlas_0n0n_mutual_emd_weight(dv_g.mjj, dv_g.rap_prime);
        const double w_0n = w * p_0n;
        const double w_mut = w * p_mut;
        const double absy_g = std::abs(dv_g.rap_prime);

        b.n_gen_fid += w;
        b.n_gen_fid_w2 += w * w;
        b.n_gen_fid_0n += w_0n;
        b.n_gen_fid_0n_w2 += w_0n * w_0n;
        if (pthat < 12.5) b.n_gen_from_pthat_10_12p5 += w;
        if (x_gamma_obs >= 0.8) b.n_gen_direct += w;
        else b.n_gen_resolved += w;

        b.h_gen_pthat.fill(pthat, w);
        b.h_gen_pt1.fill(gpt1, w);
        b.h_gen_pt2.fill(gpt2, w);
        b.h_gen_qt.fill(dv_g.qt, w);
        b.h_gen_ptavg.fill(dv_g.pt, w);
        b.h_gen_mjj.fill(dv_g.mjj, w);
        b.h_gen_rap.fill(dv_g.rap_prime, w);
        b.h_gen_rap10.fill(dv_g.rap_prime, w);
        b.h_gen_absy18.fill(absy_g, w);
        b.h_gen_dy12.fill(dv_g.dy12, w);
        b.h_gen_dphi12.fill(dv_g.dphi12, w);
        b.h_gen_xgamma_obs.fill(x_gamma_obs, w);
        b.h_gen_xgamma_true.fill(x_gam_partonic, w);
        if (x_beam_pb > 0.0) b.h_gen_log10xpb.fill(std::log10(x_beam_pb), w);
        if (x_pom_b > 0.0) b.h_gen_log10xpom.fill(std::log10(x_pom_b), w);

        b.h_gen_qt20.fill(dv_g.qt, w);
        b.h_gen_qt20_0n.fill(dv_g.qt, w_0n);
        b.h_gen_pt30.fill(dv_g.pt, w);
        b.h_gen_pt30_0n.fill(dv_g.pt, w_0n);
        b.h_gen_mjj_sh.fill(dv_g.mjj, w);
        b.h_gen_mjj_sh_0n.fill(dv_g.mjj, w_0n);
        b.h_gen_yjj_sh.fill(-dv_g.rap_prime, w);
        b.h_gen_yjj_sh_0n.fill(-dv_g.rap_prime, w_0n);

        b.h_gen_phi12.fill(dv_g.phi, w);
        b.h_gen_phi12_0n.fill(dv_g.phi, w_0n);
        b.h_gen_phi24.fill(dv_g.phi, w);
        b.h_gen_phi24_0n.fill(dv_g.phi, w_0n);
        if (dv_g.qt < 16.0) b.h_gen_phi12_qt_lo.fill(dv_g.phi, w);
        else b.h_gen_phi12_qt_hi.fill(dv_g.phi, w);
        b.h_gen_abs_phi12.fill(std::abs(dv_g.phi), w);
        b.h_gen_cos2phi20.fill(dv_g.cos2phi, w);
        b.h_gen_cos2phi20_0n.fill(dv_g.cos2phi, w_0n);
        b.h_gen_cos4phi20.fill(dv_g.cos4phi, w);
        b.h_gen_cos4phi20_0n.fill(dv_g.cos4phi, w_0n);
        b.h_gen_dphi12_tail.fill(dv_g.dphi12, w);
        b.h_gen_dphi12_tail_0n.fill(dv_g.dphi12, w_0n);

        b.prof_gen_qt5.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w);
        b.prof_gen_qt6.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w);
        b.prof_gen_qt8.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w);
        b.prof_gen_qt8_0n.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w_0n);
        b.prof_gen_qt5_0n.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w_0n);
        b.prof_gen_qt5_mutemd.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w_mut);
        if (dv_g.qt > 0.0 && dv_g.qt < 12.0) b.prof_gen_rap0.fill(dv_g.rap_prime, dv_g.cos2phi, dv_g.cos4phi, w);
        if (dv_g.qt >= 12.0 && dv_g.qt < 40.0) b.prof_gen_rap1.fill(dv_g.rap_prime, dv_g.cos2phi, dv_g.cos4phi, w);
        if (dv_g.qt > 0.0 && dv_g.qt < 13.333333) b.prof_gen_absy4_lo.fill(absy_g, dv_g.cos2phi, dv_g.cos4phi, w);
        if (dv_g.qt >= 13.333333 && dv_g.qt < 40.0) b.prof_gen_absy4_hi.fill(absy_g, dv_g.cos2phi, dv_g.cos4phi, w);

        if (x_gamma_obs >= 0.8) b.prof_gen_qt5_direct.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w);
        else b.prof_gen_qt5_resolved.fill(dv_g.qt, dv_g.cos2phi, dv_g.cos4phi, w);
      }

      if (pass_reco) {
        b.n_reco_pass += w;
        b.n_reco_pass_w2 += w * w;
        if (pthat < 12.5) {
          b.n_reco_from_pthat_10_12p5 += w;
          b.prof_reco_pthat_low_qt5.fill(dv_r.qt, dv_r.cos2phi, dv_r.cos4phi, w);
        } else {
          b.n_reco_from_pthat_ge_12p5 += w;
        }
        b.h_reco_pthat.fill(pthat, w);
        b.h_reco_qt.fill(dv_r.qt, w);
        b.h_reco_rap10.fill(dv_r.rap_prime, w);
        b.h_reco_pt1.fill(rjets[0].pt, w);
        b.h_reco_pt2.fill(rjets[1].pt, w);
        b.h_reco_phi12.fill(dv_r.phi, w);
        b.h_reco_phi24.fill(dv_r.phi, w);
        b.h_reco_cos2phi20.fill(dv_r.cos2phi, w);
        b.h_reco_cos4phi20.fill(dv_r.cos4phi, w);
        b.h_reco_dphi12_tail.fill(dv_r.dphi12, w);
        b.prof_reco_qt5.fill(dv_r.qt, dv_r.cos2phi, dv_r.cos4phi, w);
      }

      if (pass_reco_0n0n) {
        const double absy_r = std::abs(dv_r.rap_prime);
        b.n_reco0n0n_pass += w;
        b.n_reco0n0n_pass_w2 += w * w;
        b.h_reco0n0n_absy18.fill(absy_r, w);
        b.h_reco0n0n_pt1_40.fill(rjets[0].pt, w);
        b.h_reco0n0n_pt2_40.fill(rjets[1].pt, w);
        b.h_reco0n0n_pt_40.fill(dv_r.pt, w);
        b.h_reco0n0n_qt_40.fill(dv_r.qt, w);
        b.h_reco0n0n_mjj_50.fill(dv_r.mjj, w);
        b.h_trk_mingap1.fill(trk_mingap1, w);
        b.h_trk_mingap2.fill(trk_mingap2, w);
        b.h_full_mingap1.fill(full_mingap1, w);
        b.h_full_mingap2.fill(full_mingap2, w);
        b.prof_reco0n0n_qt5.fill(dv_r.qt, dv_r.cos2phi, dv_r.cos4phi, w);
        if (dv_r.qt > 0.0 && dv_r.qt < 13.333333) b.prof_reco0n0n_absy4_lo.fill(absy_r, dv_r.cos2phi, dv_r.cos4phi, w);
        if (dv_r.qt >= 13.333333 && dv_r.qt < 40.0) b.prof_reco0n0n_absy4_hi.fill(absy_r, dv_r.cos2phi, dv_r.cos4phi, w);
      }

      if (pass_gen_clean || pass_reco || pass_reco_0n0n || pass_reco_fup || pass_reco_fdn) {
        b.resp_qt5_phi12.fill(pass_gen_clean, dv_g.qt, dv_g.phi, pass_reco, dv_r.qt, dv_r.phi, w);
        b.resp_qt5_phi12_0n0n.fill(pass_gen_clean, dv_g.qt, dv_g.phi, pass_reco_0n0n, dv_r.qt, dv_r.phi, w);
        b.resp_qt5_phi12_flavUp.fill(pass_gen_clean, dv_g.qt, dv_g.phi, pass_reco_fup, dv_r_fup.qt, dv_r_fup.phi, w);
        b.resp_qt5_phi12_flavDn.fill(pass_gen_clean, dv_g.qt, dv_g.phi, pass_reco_fdn, dv_r_fdn.qt, dv_r_fdn.phi, w);
        b.resp_qt6_cos20.fill(pass_gen_clean, dv_g.qt, dv_g.cos2phi, pass_reco, dv_r.qt, dv_r.cos2phi, w);
        b.resp_qt8_cos20.fill(pass_gen_clean, dv_g.qt, dv_g.cos2phi, pass_reco, dv_r.qt, dv_r.cos2phi, w);

        bool pg_rap0 = pass_gen_clean && (dv_g.qt > 0.0 && dv_g.qt < 12.0);
        bool pr_rap0 = pass_reco && (dv_r.qt > 0.0 && dv_r.qt < 12.0);
        if (pg_rap0 || pr_rap0) {
          b.resp_rap0_phi12.fill(pg_rap0, dv_g.rap_prime, dv_g.phi, pr_rap0, dv_r.rap_prime, dv_r.phi, w);
        }

        bool pg_rap1 = pass_gen_clean && (dv_g.qt >= 12.0 && dv_g.qt < 40.0);
        bool pr_rap1 = pass_reco && (dv_r.qt >= 12.0 && dv_r.qt < 40.0);
        if (pg_rap1 || pr_rap1) {
          b.resp_rap1_phi12.fill(pg_rap1, dv_g.rap_prime, dv_g.phi, pr_rap1, dv_r.rap_prime, dv_r.phi, w);
        }

        bool pr0_lo = pass_reco_0n0n && (dv_r.qt > 0.0 && dv_r.qt < 12.0);
        if (pg_rap0 || pr0_lo) {
          b.resp_absy4_lo_phi12_0n0n.fill(pg_rap0, std::abs(dv_g.rap_prime), dv_g.phi, pr0_lo, std::abs(dv_r.rap_prime), dv_r.phi, w);
        }

        bool pr0_hi = pass_reco_0n0n && (dv_r.qt >= 12.0 && dv_r.qt < 40.0);
        if (pg_rap1 || pr0_hi) {
          b.resp_absy4_hi_phi12_0n0n.fill(pg_rap1, std::abs(dv_g.rap_prime), dv_g.phi, pr0_hi, std::abs(dv_r.rap_prime), dv_r.phi, w);
        }
      }
    }
  }

  pythia.stat();

  const double pom_flux_rescale = (mode.rfind("wp1_gammapomeron_", 0) == 0) ? 2.0 : 1.0;
  const double phys_sigma_mb = pythia.info.sigmaGen() / pom_flux_rescale;
  const double phys_sigma_err_mb = pythia.info.sigmaErr() / pom_flux_rescale;

  std::ofstream ofs(outJson);
  ofs << "{\n";
  ofs << "  \"mode\": \"" << mode << "\",\n";
  ofs << "  \"seed\": " << seed << ",\n";
  ofs << "  \"pthat_min\": " << pthatMin << ",\n";
  ofs << "  \"pthat_max\": " << pthatMax << ",\n";
  ofs << "  \"n_requested\": " << nEvents << ",\n";
  ofs << "  \"n_accepted\": " << nAccepted << ",\n";
  ofs << "  \"sigma_gen_mb\": " << std::setprecision(12) << phys_sigma_mb << ",\n";
  ofs << "  \"sigma_err_mb\": " << std::setprecision(12) << phys_sigma_err_mb << ",\n";
  ofs << "  \"weight_sum\": " << std::setprecision(12) << pythia.info.weightSum() << ",\n";
  ofs << "  \"sum_nMPI\": " << std::setprecision(12) << sum_nMPI << ",\n";
  ofs << "  \"sum_nChMid\": " << std::setprecision(12) << sum_nChMid << ",\n";
  ofs << "  \"sum_pass_gap\": " << std::setprecision(12) << sum_pass_gap << ",\n";
  ofs << "  \"sum_pass_calo\": " << std::setprecision(12) << sum_pass_calo << ",\n";
  ofs << "  \"sum_pass_gapcalo\": " << std::setprecision(12) << sum_pass_gapcalo << ",\n";

  // Subprocess breakdown
  ofs << "  \"subprocesses\": {\n";
  size_t ic = 0;
  const double wsum_tot = std::max(pythia.info.weightSum(), 1e-12);
  for (const auto& kv : subproc_sumw) {
    if (ic++) ofs << ",\n";
    double sig_c = phys_sigma_mb * (kv.second.second / wsum_tot);
    ofs << "    \"" << kv.first << "\": {\"name\": \"" << kv.second.first
        << "\", \"sumw\": " << std::setprecision(12) << kv.second.second
        << ", \"sigmaGen_mb\": " << std::setprecision(12) << sig_c << "}";
  }
  ofs << "\n  },\n";

  ofs << "  "; write_hist1d(ofs, "h_incl_pthat", h_incl_pthat); ofs << ",\n";
  ofs << "  "; write_hist1d(ofs, "h_fgap_all", h_fgap_all); ofs << ",\n";
  ofs << "  "; write_hist1d(ofs, "h_ntrk_all", h_ntrk_all); ofs << ",\n";

  ofs << "  \"radii\": {\n";
  for (int ir = 0; ir < 3; ++ir) {
    const auto& b = bundles[ir];
    if (ir) ofs << ",\n";
    ofs << "    \"" << b.label << "\": {\n";
    ofs << "      \"R\": " << b.R << ",\n";
    ofs << "      \"n_gen_fid\": " << std::setprecision(12) << b.n_gen_fid << ",\n";
    ofs << "      \"n_gen_fid_w2\": " << std::setprecision(12) << b.n_gen_fid_w2 << ",\n";
    ofs << "      \"n_gen_fid_0n\": " << std::setprecision(12) << b.n_gen_fid_0n << ",\n";
    ofs << "      \"n_gen_fid_0n_w2\": " << std::setprecision(12) << b.n_gen_fid_0n_w2 << ",\n";
    ofs << "      \"n_gen_preveto\": " << std::setprecision(12) << b.n_gen_preveto << ",\n";
    ofs << "      \"n_gen_pt3_vetoed\": " << std::setprecision(12) << b.n_gen_pt3_vetoed << ",\n";
    ofs << "      \"n_gen_direct\": " << std::setprecision(12) << b.n_gen_direct << ",\n";
    ofs << "      \"n_gen_resolved\": " << std::setprecision(12) << b.n_gen_resolved << ",\n";
    ofs << "      \"n_reco_pass\": " << std::setprecision(12) << b.n_reco_pass << ",\n";
    ofs << "      \"n_reco_pass_w2\": " << std::setprecision(12) << b.n_reco_pass_w2 << ",\n";
    ofs << "      \"n_reco0n0n_pass\": " << std::setprecision(12) << b.n_reco0n0n_pass << ",\n";
    ofs << "      \"n_reco0n0n_pass_w2\": " << std::setprecision(12) << b.n_reco0n0n_pass_w2 << ",\n";
    ofs << "      \"n_reco_from_pthat_10_12p5\": " << std::setprecision(12) << b.n_reco_from_pthat_10_12p5 << ",\n";
    ofs << "      \"n_reco_from_pthat_ge_12p5\": " << std::setprecision(12) << b.n_reco_from_pthat_ge_12p5 << ",\n";
    ofs << "      \"n_gen_from_pthat_10_12p5\": " << std::setprecision(12) << b.n_gen_from_pthat_10_12p5 << ",\n";

    ofs << "      "; write_hist1d(ofs, "h_gen_pthat", b.h_gen_pthat); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_pthat", b.h_reco_pthat); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_pt1", b.h_gen_pt1); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_pt2", b.h_gen_pt2); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_pt3_pre", b.h_gen_pt3_pre); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_qt", b.h_gen_qt); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_ptavg", b.h_gen_ptavg); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_mjj", b.h_gen_mjj); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_rap", b.h_gen_rap); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_rap10", b.h_gen_rap10); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_dy12", b.h_gen_dy12); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_dphi12", b.h_gen_dphi12); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_xgamma_obs", b.h_gen_xgamma_obs); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_xgamma_true", b.h_gen_xgamma_true); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_log10xpb", b.h_gen_log10xpb); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_qt", b.h_reco_qt); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_rap10", b.h_reco_rap10); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_pt1", b.h_reco_pt1); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_pt2", b.h_reco_pt2); ofs << ",\n";

    ofs << "      "; write_hist1d(ofs, "h_gen_qt20", b.h_gen_qt20); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_qt20_0n", b.h_gen_qt20_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_pt30", b.h_gen_pt30); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_pt30_0n", b.h_gen_pt30_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_mjj_sh", b.h_gen_mjj_sh); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_mjj_sh_0n", b.h_gen_mjj_sh_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_yjj_sh", b.h_gen_yjj_sh); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_yjj_sh_0n", b.h_gen_yjj_sh_0n); ofs << ",\n";

    ofs << "      "; write_hist1d(ofs, "h_gen_phi12", b.h_gen_phi12); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_phi12_0n", b.h_gen_phi12_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_phi12", b.h_reco_phi12); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_phi24", b.h_gen_phi24); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_phi24_0n", b.h_gen_phi24_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_phi24", b.h_reco_phi24); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_phi12_qt_lo", b.h_gen_phi12_qt_lo); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_phi12_qt_hi", b.h_gen_phi12_qt_hi); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_abs_phi12", b.h_gen_abs_phi12); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_cos2phi20", b.h_gen_cos2phi20); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_cos2phi20_0n", b.h_gen_cos2phi20_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_cos2phi20", b.h_reco_cos2phi20); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_cos4phi20", b.h_gen_cos4phi20); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_cos4phi20_0n", b.h_gen_cos4phi20_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_cos4phi20", b.h_reco_cos4phi20); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_dphi12_tail", b.h_gen_dphi12_tail); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_dphi12_tail_0n", b.h_gen_dphi12_tail_0n); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_dphi12_tail", b.h_reco_dphi12_tail); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_dphi12_noptqt", b.h_gen_dphi12_noptqt); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco_dphi12_noptqt", b.h_reco_dphi12_noptqt); ofs << ",\n";

    ofs << "      "; write_hist1d(ofs, "h_gen_log10xpom", b.h_gen_log10xpom); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_gen_absy18", b.h_gen_absy18); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco0n0n_absy18", b.h_reco0n0n_absy18); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco0n0n_pt1_40", b.h_reco0n0n_pt1_40); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco0n0n_pt2_40", b.h_reco0n0n_pt2_40); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco0n0n_pt_40", b.h_reco0n0n_pt_40); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco0n0n_qt_40", b.h_reco0n0n_qt_40); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_reco0n0n_mjj_50", b.h_reco0n0n_mjj_50); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_trk_mingap1", b.h_trk_mingap1); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_trk_mingap2", b.h_trk_mingap2); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_full_mingap1", b.h_full_mingap1); ofs << ",\n";
    ofs << "      "; write_hist1d(ofs, "h_full_mingap2", b.h_full_mingap2); ofs << ",\n";

    ofs << "      "; write_prof(ofs, "prof_gen_qt5", b.prof_gen_qt5); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt6", b.prof_gen_qt6); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt8", b.prof_gen_qt8); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt8_0n", b.prof_gen_qt8_0n); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt5_0n", b.prof_gen_qt5_0n); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt5_mutemd", b.prof_gen_qt5_mutemd); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_rap0", b.prof_gen_rap0); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_rap1", b.prof_gen_rap1); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt5_direct", b.prof_gen_qt5_direct); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_qt5_resolved", b.prof_gen_qt5_resolved); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_reco_qt5", b.prof_reco_qt5); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_reco0n0n_qt5", b.prof_reco0n0n_qt5); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_reco_pthat_low_qt5", b.prof_reco_pthat_low_qt5); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_absy4_lo", b.prof_gen_absy4_lo); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_gen_absy4_hi", b.prof_gen_absy4_hi); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_reco0n0n_absy4_lo", b.prof_reco0n0n_absy4_lo); ofs << ",\n";
    ofs << "      "; write_prof(ofs, "prof_reco0n0n_absy4_hi", b.prof_reco0n0n_absy4_hi); ofs << ",\n";

    ofs << "      "; write_resp2d(ofs, "resp_qt5_phi12", b.resp_qt5_phi12); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_qt5_phi12_0n0n", b.resp_qt5_phi12_0n0n); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_qt5_phi12_flavUp", b.resp_qt5_phi12_flavUp); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_qt5_phi12_flavDn", b.resp_qt5_phi12_flavDn); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_rap0_phi12", b.resp_rap0_phi12); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_rap1_phi12", b.resp_rap1_phi12); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_absy4_lo_phi12_0n0n", b.resp_absy4_lo_phi12_0n0n); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_absy4_hi_phi12_0n0n", b.resp_absy4_hi_phi12_0n0n); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_qt6_cos20", b.resp_qt6_cos20); ofs << ",\n";
    ofs << "      "; write_resp2d(ofs, "resp_qt8_cos20", b.resp_qt8_cos20); ofs << "\n";
    ofs << "    }";
  }
  ofs << "\n  }\n}\n";
  ofs.close();

  std::cout << "[DONE] mode=" << mode << " seed=" << seed << " nAccepted=" << nAccepted
            << " sigmaGen=" << pythia.info.sigmaGen() << " mb -> " << outJson << std::endl;
  return 0;
}
