// compute_atlas_cms_bridge.cc
// Computes exact generator-level ATLAS <-> CMS fiducial phase-space transfer factors
// and 1D CMS R=0.4 migration response matrices (P_T, m_jj, y', |y_jj|, z_gamma, x_+)
// across Official WP1 EPPS21nlo, Peripheral CT18ANLO, and Coherent Nuclear gamma+IP (B0=200, 165, 270).

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "Pythia8/Pythia.h"
#include "fastjet/ClusterSequence.hh"

using namespace Pythia8;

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

static inline double atlas_0n_survival_weight(double mjj, double rap_prime) {
  const double z_gam = std::clamp((mjj / 5020.0) * std::exp(-rap_prime), 1e-6, 0.5);
  const double lnz = std::log(z_gam);
  const double f = -0.01230043 * lnz * lnz - 0.25008621 * lnz - 0.41805221;
  return std::clamp(f, 0.0, 1.0);
}

// Legacy PR #7 analytic Pade approximation retained for direct before/after comparison
static inline double atlas_0n0n_mutual_emd_weight_pade_old(double mjj, double rap_prime) {
  const double f_nobu_0nxn = atlas_0n_survival_weight(mjj, rap_prime);
  const double f_emd_0nxn = 1.0 - f_nobu_0nxn;
  const double f_emd_corr = f_emd_0nxn / (1.0 + 0.55 * f_emd_0nxn);
  const double f_emd_periph = 0.78 * f_emd_corr;
  return std::clamp(1.0 - 2.0 * f_emd_periph, 0.02, 1.0);
}

// Exact ATLAS arXiv:2604.24435 Appendix A (Eqs. 11-13, Fig. 12-13; Ben Gilbert UPC 2026 Slides 23 & 38)
// mutual-EMD calibration:
//   c_EMD^m(f) = a - b * f, with
//     mode 0 (ATLAS nominal average): a = 1.402198, b = 0.896498
//     mode 1 (gamma+gamma -> l+l- linear fit): a = 1.397657, b = 1.160074
//     mode 2 (Starlight + Pythia theory):      a = 1.406738, b = 0.632922
//   Peripheral impact-parameter ratio from ATLAS Fig. 12:
//     R_periph(z_-) = f_EMD^{gamma,0n0n}(z_-) / f_EMD^{gamma,corr(0nXn)}(z_-)
//                   = clamp(1.112508 + 0.054088 * ln(z_-), 0.68, 0.90)
//   Self-consistent quadratic solution:
//     f = (a - sqrt(a^2 - 4*b*R_periph*f_emd_0nxn)) / (2*b)
//   Exact two-nucleus non-breakup probability from p_0n0n + p_0nXn + p_XnXn = 1 & Eqs. (12)-(13):
//     P_0n0n^{same-evt}(z_-) = (1 - f) * (1 - c_EMD^m(f) * f)
static inline double atlas_0n0n_mutual_emd_weight_exact(double mjj, double rap_prime, int cmode = 0, double* f_out = nullptr) {
  const double z_gam = std::clamp((mjj / 5020.0) * std::exp(-rap_prime), 1e-6, 0.5);
  const double f_nobu_0nxn = atlas_0n_survival_weight(mjj, rap_prime);
  const double f_emd_0nxn = 1.0 - f_nobu_0nxn;
  const double r_periph = std::clamp(1.112508 + 0.054088 * std::log(z_gam), 0.68, 0.90);
  double a = 1.402198, b = 0.896498;
  if (cmode == 1) { a = 1.397657; b = 1.160074; }
  else if (cmode == 2) { a = 1.406738; b = 0.632922; }
  const double disc = std::max(a * a - 4.0 * b * r_periph * f_emd_0nxn, 0.0);
  const double f = std::clamp((a - std::sqrt(disc)) / (2.0 * b), 0.0, 0.95);
  if (f_out) *f_out = f;
  const double c_m = a - b * f;
  const double p_0n0n = (1.0 - f) * std::max(1.0 - c_m * f, 0.02);
  return std::clamp(p_0n0n, 0.02, 1.0);
}

static inline double atlas_0n0n_mutual_emd_weight(double mjj, double rap_prime) {
  return atlas_0n0n_mutual_emd_weight_exact(mjj, rap_prime, 0, nullptr);
}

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

static void smear_jet_pbpb18(
    double pt_g, double eta_g, double phi_g, double m_g,
    std::mt19937_64& rng, std::normal_distribution<double>& norm,
    double& pt_r, double& eta_r, double& phi_r, double& m_r) {
  const double s_stoch = 0.85, s_noise = 1.25, s_const = 0.045, mu = 1.012;
  double rel_sig_mc = std::sqrt(pow2(s_stoch / std::sqrt(std::max(pt_g, 4.0)))
                              + pow2(s_noise / std::max(pt_g, 4.0))
                              + pow2(s_const));
  double sf = jer_sf_ul18(eta_g);
  double resp = std::max(mu + (sf * rel_sig_mc) * norm(rng), 0.05);
  pt_r = pt_g * resp;
  eta_r = eta_g + 0.022 * norm(rng);
  phi_r = wrap_dphi(phi_g + 0.020 * norm(rng));
  m_r = m_g * resp;
}

struct KinVars {
  double qt = 0.0, pt = 0.0, mjj = 0.0, rap_prime = 0.0, absy = 0.0, z_gam = 0.0, x_plus = 0.0, cos2phi = 0.0;
};

static KinVars eval_dijet(double pt1, double eta1, double phi1, double m1,
                          double pt2, double eta2, double phi2, double m2) {
  KinVars k;
  const double px1 = pt1 * std::cos(phi1), py1 = pt1 * std::sin(phi1), pz1 = pt1 * std::sinh(eta1);
  const double e1 = std::sqrt(std::max(px1*px1 + py1*py1 + pz1*pz1 + m1*m1, 1e-12));
  const double px2 = pt2 * std::cos(phi2), py2 = pt2 * std::sin(phi2), pz2 = pt2 * std::sinh(eta2);
  const double e2 = std::sqrt(std::max(px2*px2 + py2*py2 + pz2*pz2 + m2*m2, 1e-12));
  const double qx = px1 + px2, qy = py1 + py2;
  const double px = 0.5 * (px1 - px2), py = 0.5 * (py1 - py2);
  k.qt = std::hypot(qx, qy);
  k.pt = std::hypot(px, py);
  if (k.qt > 1e-9 && k.pt > 1e-9) {
    const double c1 = (qx * px + qy * py) / (k.qt * k.pt);
    k.cos2phi = 2.0 * c1 * c1 - 1.0;
  }
  const double etot = e1 + e2, pztot = pz1 + pz2;
  k.mjj = std::sqrt(std::max(etot*etot - qx*qx - qy*qy - pztot*pztot, 0.0));
  const double y_jj = 0.5 * std::log(std::max(etot + pztot, 1e-9) / std::max(etot - pztot, 1e-9));
  // Photon on Beam A (+z) => rap_prime = -y_jj
  k.rap_prime = -y_jj;
  k.absy = std::abs(y_jj);
  k.z_gam = (k.mjj / 5020.0) * std::exp(-k.rap_prime);
  k.x_plus = (k.mjj / 5020.0) * std::exp(k.absy);
  return k;
}

struct Hist1D {
  std::vector<double> edges, sumw, sumw2;
  Hist1D() = default;
  Hist1D(const std::vector<double>& e) : edges(e), sumw(e.size() - 1, 0.0), sumw2(e.size() - 1, 0.0) {}
  static int find_bin(const std::vector<double>& e, double x) {
    if (x < e.front() || x >= e.back()) return -1;
    int idx = int(std::upper_bound(e.begin(), e.end(), x) - e.begin()) - 1;
    return (idx >= 0 && idx < int(e.size()) - 1) ? idx : -1;
  }
  void fill(double x, double w) {
    int b = find_bin(edges, x);
    if (b >= 0) { sumw[b] += w; sumw2[b] += w * w; }
  }
};

struct Resp1D {
  std::vector<double> er, eg, gen, gm, miss, reco, rm, fk, res;
  int nr = 0, ng = 0;
  Resp1D() = default;
  Resp1D(const std::vector<double>& e_r, const std::vector<double>& e_g) : er(e_r), eg(e_g) {
    nr = int(er.size()) - 1;
    ng = int(eg.size()) - 1;
    gen.assign(ng, 0.0); gm.assign(ng, 0.0); miss.assign(ng, 0.0);
    reco.assign(nr, 0.0); rm.assign(nr, 0.0); fk.assign(nr, 0.0);
    res.assign(nr * ng, 0.0);
  }
  void fill(bool pg_in, double xg, bool pr_in, double xr, double w) {
    int ig = pg_in ? Hist1D::find_bin(eg, xg) : -1;
    int ir = pr_in ? Hist1D::find_bin(er, xr) : -1;
    if (ig >= 0) gen[ig] += w;
    if (ir >= 0) reco[ir] += w;
    if (ig >= 0 && ir >= 0) {
      gm[ig] += w; rm[ir] += w; res[ir * ng + ig] += w;
    } else if (ig >= 0 && ir < 0) {
      miss[ig] += w;
    } else if (ig < 0 && ir >= 0) {
      fk[ir] += w;
    }
  }
};

static void write_vec(std::ostream& os, const std::vector<double>& v) {
  os << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) os << ",";
    os << std::setprecision(10) << v[i];
  }
  os << "]";
}

static void write_h1(std::ostream& os, const std::string& k, const Hist1D& h) {
  os << "\"" << k << "\":{\"edges\":"; write_vec(os, h.edges);
  os << ",\"sumw\":"; write_vec(os, h.sumw);
  os << ",\"sumw2\":"; write_vec(os, h.sumw2); os << "}";
}

static void write_r1(std::ostream& os, const std::string& k, const Resp1D& r) {
  os << "\"" << k << "\":{\"nr\":" << r.nr << ",\"ng\":" << r.ng
     << ",\"er\":"; write_vec(os, r.er);
  os << ",\"eg\":"; write_vec(os, r.eg);
  os << ",\"gen\":"; write_vec(os, r.gen);
  os << ",\"gm\":"; write_vec(os, r.gm);
  os << ",\"miss\":"; write_vec(os, r.miss);
  os << ",\"reco\":"; write_vec(os, r.reco);
  os << ",\"rm\":"; write_vec(os, r.rm);
  os << ",\"fk\":"; write_vec(os, r.fk);
  os << ",\"res\":"; write_vec(os, r.res); os << "}";
}

static void apply_cms_common(Pythia& pythia) {
  pythia.readString("Tune:preferLHAPDF = 2");
  pythia.readString("Main:timesAllowErrors = 10000");
  pythia.readString("Check:epTolErr = 0.01");
  pythia.readString("Beams:setProductionScalesFromLHEF = off");
  pythia.readString("SLHA:minMassSM = 1000.");
  pythia.readString("ParticleDecays:limitTau0 = on");
  pythia.readString("ParticleDecays:tau0Max = 10");
  pythia.readString("ParticleDecays:allowPhotonRadiation = on");
  pythia.readString("Tune:pp 14");
  pythia.readString("Tune:ee 7");
  pythia.readString("MultipartonInteractions:ecmPow=0.03344");
  pythia.readString("MultipartonInteractions:bProfile=2");
  pythia.readString("MultipartonInteractions:pT0Ref=3.0");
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
  pythia.readString("SigmaTotal:mode = 1");
  pythia.readString("PDF:pSet=LHAPDF6:NNPDF31_nnlo_as_0118");
}

int main(int argc, char* argv[]) {
  std::string mode = "wp1_official_cp5_epps21";
  int nEvents = 10000;
  int seed = 101;
  double pthatMin = 10.0, pthatMax = -1.0;
  std::string mpiFile = "", outJson = "bridge_chunk.json";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--nevents" && i + 1 < argc) nEvents = std::stoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::stoi(argv[++i]);
    else if (a == "--pthat-min" && i + 1 < argc) pthatMin = std::stod(argv[++i]);
    else if (a == "--pthat-max" && i + 1 < argc) pthatMax = std::stod(argv[++i]);
    else if (a == "--mpi-file" && i + 1 < argc) mpiFile = argv[++i];
    else if (a == "--out" && i + 1 < argc) outJson = argv[++i];
  }

  fastjet::ClusterSequence::set_fastjet_banner_stream(nullptr);
  Pythia pythia;
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  pythia.readString("Init:showChangedSettings = off");
  pythia.readString("Init:showChangedParticleData = off");
  pythia.readString("Next:numberShowInfo = 0");
  pythia.readString("Next:numberShowProcess = 0");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Beams:frameType = 1");
  pythia.readString("Beams:eCM = 5020.");
  pythia.readString("Beams:idA = 2212");
  pythia.readString("Beams:idB = 2212");

  apply_cms_common(pythia);
  pythia.readString("HardQCD:all = on");
  pythia.readString("PhotonParton:all = on");
  pythia.readString("PDF:beamA2gamma = on");
  pythia.readString("PDF:proton2gammaSet = 0");
  pythia.readString("PDF:beam2gammaApprox = 2");
  pythia.readString("PDF:gammaFluxApprox2bMin = 13.272");
  pythia.readString("Photon:sampleQ2 = off");
  pythia.readString("Photon:ProcessType = 0");

  double pom_rescale = 1.0;
  bool is_pom = false;
  if (mode == "wp1_official_cp5_epps21") {
    pythia.readString("PDF:useHardNPDFB = off");
    pythia.readString("PDF:pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208");
  } else if (mode == "wp1_peripheral_ct18anlo") {
    pythia.readString("PDF:useHardNPDFB = off");
    pythia.readString("PDF:pSetB = LHAPDF6:CT18ANLO");
  } else if (mode.find("wp1_gammapomeron_pb_") == 0) {
    is_pom = true;
    double b0 = 200.0;
    if (mode == "wp1_gammapomeron_pb_B165") b0 = 165.0;
    if (mode == "wp1_gammapomeron_pb_B270") b0 = 270.0;
    pom_rescale = 2.0;
    pythia.readString("Diffraction:doHard = on");
    pythia.readString("Diffraction:hardDiffSide = 1");
    pythia.readString("Diffraction:sampleType = 3");
    pythia.readString("Diffraction:PomFluxRescale = 2.0");
    pythia.readString("SigmaDiffractive:PomFlux = 8");
    pythia.readString("SigmaDiffractive:PomFluxEpsilon = 0.1182");
    pythia.readString("SigmaDiffractive:PomFluxAlphaPrime = 0.06");
    pythia.readString("SigmaDiffractive:PomFluxB0 = " + std::to_string(b0));
    pythia.readString("PDF:PomSet = 4");
  }
  pythia.readString("PhaseSpace:pTHatMin = " + std::to_string(pthatMin));
  if (pthatMax > 0.0) pythia.readString("PhaseSpace:pTHatMax = " + std::to_string(pthatMax));
  if (!mpiFile.empty()) {
    pythia.readString("MultipartonInteractions:reuseInit = 3");
    pythia.readString("MultipartonInteractions:initFile = " + mpiFile);
  }

  PDFPtr ptrA = make_shared<Nucleus2gamma2>(1000822080, 6.636, 82);
  pythia.setPhotonFluxPtr(ptrA, nullptr);
  if (!pythia.init()) return 2;

  std::vector<double> e_pt8 = {26.0, 30.0, 34.0, 38.0, 42.0, 48.0, 56.0, 66.0, 78.0};
  std::vector<double> e_mjj8 = {51.0, 60.0, 69.0, 78.0, 90.0, 102.0, 117.0, 132.0, 150.0};
  std::vector<double> e_rap10 = {-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5};
  std::vector<double> e_rap5_cms = {-2.4, 0.0, 0.5, 1.0, 1.5, 2.4};
  std::vector<double> e_absy6 = {0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50};
  std::vector<double> e_absy8 = {0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50};
  std::vector<double> e_absy18(19);
  for (int i = 0; i <= 18; ++i) e_absy18[i] = 2.5 * double(i) / 18.0;
  std::vector<double> e_xplus6 = {0.015, 0.030, 0.05477, 0.100, 0.13459, 0.18114, 0.2438};
  std::vector<double> e_xplus_atlas8 = {0.030, 0.05477, 0.100, 0.13459, 0.18114, 0.2438, 0.32813, 0.44163, 0.800};
  std::vector<double> e_zg_reco5 = {0.001, 0.002, 0.004, 0.008, 0.015, 0.027};
  std::vector<double> e_zg_atlas6 = {0.00068219, 0.00125992, 0.00232692, 0.00429753, 0.00793701, 0.0146587, 0.0270727};
  std::vector<double> e_gap25(26);
  for (int i = 0; i <= 25; ++i) e_gap25[i] = 0.2 * double(i);
  std::vector<double> e_diag8 = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};

  // CMS 0n-weighted 1D response matrices (0nXn & 0n0n)
  Resp1D resp_pt8_0n(e_pt8, e_pt8);
  Resp1D resp_mjj8_0n(e_mjj8, e_mjj8);
  Resp1D resp_rap10_0n(e_rap10, e_rap10);
  Resp1D resp_zg_0n(e_zg_reco5, e_zg_atlas6);
  Resp1D resp_absy18_to_absy8_0nXn(e_absy18, e_absy8);
  Resp1D resp_absy18_to_absy8_0n0n(e_absy18, e_absy8);
  Resp1D resp_absy18_to_xplus6_0nXn(e_absy18, e_xplus6);
  Resp1D resp_absy18_to_xplus6_0n0n(e_absy18, e_xplus6);

  // CMS truth fiducial histograms (0n-weighted and 0n0n mutual-EMD-weighted)
  Hist1D h_cms_absy8_0n(e_absy8), h_cms_absy8_mut(e_absy8);
  Hist1D h_cms_xplus6_0n(e_xplus6), h_cms_xplus6_mut(e_xplus6);
  Hist1D h_cms_xplus6_noemd(e_xplus6), h_cms_xplus6_mut_ll(e_xplus6), h_cms_xplus6_mut_sl(e_xplus6), h_cms_xplus6_mut_pade_old(e_xplus6);
  Hist1D h_cms_xplus6_zsum_0n(e_xplus6), h_cms_xplus6_zsum_mut(e_xplus6);
  Hist1D h_cms_xplus6_lowz_noemd(e_xplus6), h_cms_xplus6_lowz_0n(e_xplus6), h_cms_xplus6_lowz_mut(e_xplus6);
  Hist1D h_cms_rap10_0n(e_rap10), h_cms_pt8_0n(e_pt8), h_cms_mjj8_0n(e_mjj8), h_cms_zg6_0n(e_zg_atlas6);

  // UPC 2026 Slide 39: Direct vs Resolved (nMPI=1 vs nMPI>=2) & Alvioli nu=1 wounded-nucleon veto in 12 < Q_T < 40 GeV (plus all Q_T < 40)
  Hist1D h_cms_rap5_allqt_dir_w(e_rap5_cms), h_cms_rap5_allqt_res1_w(e_rap5_cms), h_cms_rap5_allqt_resM_w(e_rap5_cms);
  Hist1D h_cms_rap5_qt12_all_w(e_rap5_cms), h_cms_rap5_qt12_all_c2p(e_rap5_cms);
  Hist1D h_cms_rap5_qt12_dir_w(e_rap5_cms), h_cms_rap5_qt12_dir_c2p(e_rap5_cms);
  Hist1D h_cms_rap5_qt12_res1_w(e_rap5_cms), h_cms_rap5_qt12_res1_c2p(e_rap5_cms);
  Hist1D h_cms_rap5_qt12_resM_w(e_rap5_cms), h_cms_rap5_qt12_resM_c2p(e_rap5_cms);
  Hist1D h_cms_rap5_qt12_nu1_w(e_rap5_cms), h_cms_rap5_qt12_nu1_c2p(e_rap5_cms);

  // UPC 2026 Slides 15, 20-23 & 36: Wrong-way rev. 0nXn diagnostics & 1st- vs 2nd-particle gap noise resilience
  Hist1D h_cms_rev_diag(e_diag8);
  Hist1D h_cms_gap1_clean(e_gap25), h_cms_gap1_noisy(e_gap25);
  Hist1D h_cms_gap2_clean(e_gap25), h_cms_gap2_noisy(e_gap25);

  // ATLAS truth fiducial histograms in the exact same events
  Hist1D h_atlas2604_fig10_absy6(e_absy6);
  Hist1D h_atlas2604_fig11_ht1_absy6(e_absy6);
  Hist1D h_atlas2604_fig11_ht2_absy6(e_absy6);
  Hist1D h_atlas2604_fig11_ht3_absy6(e_absy6);
  Hist1D h_atlas2409_full_rap10(e_rap10);
  Hist1D h_atlas2409_diag58_rap10(e_rap10);
  Hist1D h_atlas2409_diag58_mjj8(e_mjj8);
  Hist1D h_atlas2409_diag58_hthalf8(e_pt8);
  Hist1D h_atlas2409_full_zg6(e_zg_atlas6);
  Hist1D h_atlas20559_xplus8_0n(e_xplus_atlas8), h_atlas20559_xplus8_mut(e_xplus_atlas8);

  fastjet::JetDefinition jd04(fastjet::antikt_algorithm, 0.4);
  std::mt19937_64 rng(uint64_t(seed) * 1315423911ULL);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::poisson_distribution<int> pois_noise(0.32);
  std::uniform_real_distribution<double> uni_eta_noise(2.0, 5.0);
  std::vector<fastjet::PseudoJet> fj_inputs;
  std::vector<double> full_etas_clean;
  double wsum = 0.0;

  for (int ie = 0; ie < nEvents; ++ie) {
    if (!pythia.next()) continue;
    const double w = pythia.info.weight();
    wsum += w;

    const int pcode = pythia.info.code();
    const bool is_direct_phot = (pcode >= 271 && pcode <= 289) || (pythia.info.id1pdf() == 22);
    const int n_mpi = std::max(pythia.info.nMPI(), 1);

    fj_inputs.clear();
    full_etas_clean.clear();
    double trk_eta_max = -3.0, trk_eta_min = +3.0;
    int n_ch_had = 0;
    double hf_phot_max = 0.0, he_phot_max = 0.0, ee_phot_max = 0.0;
    double hf_opp_max = 0.0, he_opp_max = 0.0, ee_opp_max = 0.0;

    const auto& evt = pythia.event;
    for (int i = 1; i < evt.size(); ++i) {
      const auto& p = evt[i];
      if (!p.isFinal()) continue;
      const int apid = std::abs(p.id());
      if (apid == 12 || apid == 14 || apid == 16) continue;
      const double pt = p.pT(), eta = p.eta(), en = p.e();
      if (std::abs(eta) < 5.5) fj_inputs.emplace_back(p.px(), p.py(), p.pz(), en);

      const bool is_ch = p.isCharged();
      const bool is_em = (apid == 22 || apid == 11);
      if (is_ch && apid > 100 && pt > 0.3 && std::abs(eta) < 2.5) ++n_ch_had;
      if (is_ch && pt > 0.49 && std::abs(eta) < 3.0) {
        if (eta > trk_eta_max) trk_eta_max = eta;
        if (eta < trk_eta_min) trk_eta_min = eta;
      }
      // Combined track (|eta|<3, pT>0.49) + forward PF cluster (3<=|eta|<5.0, E>6.0 GeV) list for Delta_eta_1 vs Delta_eta_2 study
      if ((is_ch && pt > 0.49 && std::abs(eta) < 3.0) || (std::abs(eta) >= 3.0 && std::abs(eta) < 5.0 && en > 6.0)) {
        full_etas_clean.push_back(eta);
      }
      if (eta > 3.0 && eta < 5.2) { if (en > hf_phot_max) hf_phot_max = en; }
      else if (eta > 2.8 && eta <= 3.0) {
        if (is_em) { if (en > ee_phot_max) ee_phot_max = en; }
        else       { if (en > he_phot_max) he_phot_max = en; }
      } else if (eta < -3.0 && eta > -5.2) { if (en > hf_opp_max) hf_opp_max = en; }
      else if (eta < -2.8 && eta >= -3.0) {
        if (is_em) { if (en > ee_opp_max) ee_opp_max = en; }
        else       { if (en > he_opp_max) he_opp_max = en; }
      }
    }

    if (fj_inputs.size() < 2) continue;
    const double fgap = 3.0 - trk_eta_max;
    const double bgap = -3.0 - trk_eta_min;
    const bool pass_gap = (std::abs(fgap) >= 1.8) && (fgap >= std::abs(bgap));
    const bool pass_calo = (hf_phot_max < 11.75) && (he_phot_max < 1.06) && (ee_phot_max < 16.2) && (n_ch_had >= 2);
    const bool pass_gap_opp = (std::abs(bgap) >= 1.8) && (std::abs(bgap) >= fgap);
    const bool pass_calo_opp = (hf_opp_max < 11.75) && (he_opp_max < 1.10) && (ee_opp_max < 19.0) && (n_ch_had >= 2);

    fastjet::ClusterSequence cs(fj_inputs, jd04);
    std::vector<fastjet::PseudoJet> gjets = fastjet::sorted_by_pt(cs.inclusive_jets(4.0));
    const int ngen = int(gjets.size());

    // 1. Evaluate CMS truth fiducial selection (|eta_1,2|<3.0, pT1>30, pT2>20, pT3<20 in |eta|<3, PT>QT, QT<40)
    std::vector<fastjet::PseudoJet> gj_cms;
    for (const auto& j : gjets) {
      if (std::abs(j.eta()) < 3.0) gj_cms.push_back(j);
    }
    bool pass_cms_gen = false;
    KinVars kg;
    if (gj_cms.size() >= 2) {
      kg = eval_dijet(gj_cms[0].pt(), gj_cms[0].eta(), gj_cms[0].phi_std(), std::max(gj_cms[0].m(), 0.0),
                      gj_cms[1].pt(), gj_cms[1].eta(), gj_cms[1].phi_std(), std::max(gj_cms[1].m(), 0.0));
      const double gpt3 = (gj_cms.size() >= 3) ? gj_cms[2].pt() : 0.0;
      pass_cms_gen = (gj_cms[0].pt() > 30.0) && (gj_cms[1].pt() > 20.0) && (gpt3 < 20.0)
                     && (kg.pt > kg.qt) && (kg.qt < 40.0);
    }

    // 2. Evaluate ATLAS multi-jet system (all R=0.4 jets with pT > 15 GeV and |eta| < 4.4)
    double ht_atlas = 0.0, px_a = 0.0, py_a = 0.0, pz_a = 0.0, e_a = 0.0;
    int n_atlas = 0;
    for (const auto& j : gjets) {
      if (j.pt() > 15.0 && std::abs(j.eta()) < 4.4) {
        ++n_atlas;
        ht_atlas += j.pt();
        px_a += j.px(); py_a += j.py(); pz_a += j.pz(); e_a += j.e();
      }
    }
    if (n_atlas >= 2) {
      const double m_a = std::sqrt(std::max(e_a*e_a - px_a*px_a - py_a*py_a - pz_a*pz_a, 0.0));
      const double y_a = 0.5 * std::log(std::max(e_a + pz_a, 1e-9) / std::max(e_a - pz_a, 1e-9));
      // Photon along +z => ATLAS y_jets = +y_a, so -y_jets = -y_a (same sign as CMS rap_prime!)
      const double neg_ya = -y_a;
      const double abs_ya = std::abs(y_a);
      const double m_over_ht = m_a / std::max(ht_atlas, 1e-9);
      const double z_minus = (m_a / 5020.0) * std::exp(-neg_ya);
      const double x_plus_a = (m_a / 5020.0) * std::exp(abs_ya);
      const double w0n_a = atlas_0n_survival_weight(m_a, neg_ya);
      const double wmut_a = is_pom ? w0n_a : atlas_0n0n_mutual_emd_weight(m_a, neg_ya);

      if (m_over_ht > 0.9 && m_over_ht < 4.0) {
        if (ht_atlas > 35.0 && ht_atlas < 150.0 && abs_ya < 1.5) {
          h_atlas2604_fig10_absy6.fill(abs_ya, w * wmut_a);
          if (ht_atlas < 44.3) h_atlas2604_fig11_ht1_absy6.fill(abs_ya, w * wmut_a);
          else if (ht_atlas < 56.1) h_atlas2604_fig11_ht2_absy6.fill(abs_ya, w * wmut_a);
          else h_atlas2604_fig11_ht3_absy6.fill(abs_ya, w * wmut_a);
        }
        if (ht_atlas > 28.0 && ht_atlas < 150.0 && z_minus > 2e-4 && z_minus < 1.4e-3) {
          h_atlas20559_xplus8_0n.fill(x_plus_a, w * w0n_a);
          h_atlas20559_xplus8_mut.fill(x_plus_a, w * wmut_a);
        }
      }
      if (ht_atlas > 35.0 && ht_atlas < 275.0 && m_a > 35.0 && m_a < 400.0) {
        h_atlas2409_full_rap10.fill(neg_ya, w * w0n_a);
        h_atlas2409_full_zg6.fill(z_minus, w * w0n_a);
        if (ht_atlas >= 58.5982 && m_over_ht < 1.15) {
          h_atlas2409_diag58_rap10.fill(neg_ya, w * w0n_a);
          h_atlas2409_diag58_mjj8.fill(m_a, w * w0n_a);
          h_atlas2409_diag58_hthalf8.fill(0.5 * ht_atlas, w * w0n_a);
        }
      }
    }

    // 3. Smear top 6 GenJets to Reco and fill CMS 1D response matrices
    struct SJet { double pt, eta, phi, m; };
    std::vector<SJet> rjets;
    for (int k = 0; k < std::min(ngen, 6); ++k) {
      if (gjets[k].pt() < 5.0) break;
      SJet sj;
      smear_jet_pbpb18(gjets[k].pt(), gjets[k].eta(), gjets[k].phi_std(), std::max(gjets[k].m(), 0.0),
                       rng, norm, sj.pt, sj.eta, sj.phi, sj.m);
      if (std::abs(sj.eta) < 3.0) rjets.push_back(sj);
    }
    std::sort(rjets.begin(), rjets.end(), [](const SJet& a, const SJet& b) { return a.pt > b.pt; });

    bool pass_cms_skim = false;
    bool pass_cms_reco_0nXn = false;
    bool pass_cms_reco_0n0n = false;
    KinVars kr;
    if (rjets.size() >= 2) {
      kr = eval_dijet(rjets[0].pt, rjets[0].eta, rjets[0].phi, rjets[0].m,
                      rjets[1].pt, rjets[1].eta, rjets[1].phi, rjets[1].m);
      const double rpt3 = (rjets.size() >= 3) ? rjets[2].pt : 0.0;
      pass_cms_skim = (rjets[0].pt > 30.0) && (rjets[1].pt > 20.0) && (n_ch_had >= 2);
      const bool kin_r = pass_cms_skim && (rpt3 < 20.0) && (kr.pt > kr.qt) && (kr.qt < 40.0);
      pass_cms_reco_0nXn = kin_r && pass_gap && pass_calo;
      const bool gap0n0n = (kr.rap_prime >= 0.0) ? (pass_gap && pass_calo) : (pass_gap_opp && pass_calo_opp);
      pass_cms_reco_0n0n = kin_r && gap0n0n;
    }

    double m_ref = pass_cms_gen ? kg.mjj : (rjets.size() >= 2 ? kr.mjj : 60.0);
    double y_ref = pass_cms_gen ? kg.rap_prime : (rjets.size() >= 2 ? kr.rap_prime : 0.5);
    double f_emd_0n0n_ev = 0.0;
    const double w0n_c = atlas_0n_survival_weight(m_ref, y_ref);
    const double wmut_c = is_pom ? w0n_c : atlas_0n0n_mutual_emd_weight_exact(m_ref, y_ref, 0, &f_emd_0n0n_ev);
    const double wmut_ll = is_pom ? w0n_c : atlas_0n0n_mutual_emd_weight_exact(m_ref, y_ref, 1, nullptr);
    const double wmut_sl = is_pom ? w0n_c : atlas_0n0n_mutual_emd_weight_exact(m_ref, y_ref, 2, nullptr);
    const double wmut_pade = is_pom ? w0n_c : atlas_0n0n_mutual_emd_weight_pade_old(m_ref, y_ref);

    // Wrong-way rev. 0nXn skim-to-post-cut & Delta_eta_1 vs Delta_eta_2 noise resilience diagnostics
    if (pass_cms_skim) {
      const double rpt3 = (rjets.size() >= 3) ? rjets[2].pt : 0.0;
      const bool kin_only = (rpt3 < 20.0) && (kr.pt > kr.qt) && (kr.qt < 40.0);
      const double fgap_abs = std::abs(fgap);
      const double bgap_abs = std::abs(bgap);
      // Standard 0nXn (photon along +z => gap on +z = fgap_abs >= 1.8 & fgap_abs >= bgap_abs)
      if (fgap_abs >= 1.8 && fgap_abs >= bgap_abs) {
        h_cms_rev_diag.fill(0.5, w * w0n_c);
        if (kin_only && pass_calo) h_cms_rev_diag.fill(1.5, w * w0n_c);
      }
      // Leakage of true standard 0nXn (photon along +z, breakup along -z) into wrong-way tracker window (bgap_abs>=2.6, fgap_abs<1.0)
      if (bgap_abs >= 2.6 && fgap_abs < 1.0) {
        h_cms_rev_diag.fill(2.5, w * w0n_c);
      }
      // True peripheral 0n0n / rev. 0nXn signal in window (fgap_abs>=2.6, bgap_abs<1.0) pre vs post kin+HF
      if (fgap_abs >= 2.6 && bgap_abs < 1.0) {
        h_cms_rev_diag.fill(3.5, w * wmut_c);
        if (kin_only && pass_calo) {
          h_cms_rev_diag.fill(4.5, w * wmut_c);
          h_cms_rev_diag.fill(5.5, w * wmut_c * f_emd_0n0n_ev);
          h_cms_rev_diag.fill(6.5, w * wmut_c * kr.z_gam);
        }
      }

      if (kin_only) {
        // Compute clean and single-cluster-noise-perturbed 1st-particle (Delta_eta_1) and 2nd-particle (Delta_eta_2) gaps on photon (+z) side
        std::vector<double> etas_noisy = full_etas_clean;
        const int n_spurious = pois_noise(rng);
        for (int ino = 0; ino < n_spurious; ++ino) {
          etas_noisy.push_back(uni_eta_noise(rng));
        }
        std::sort(full_etas_clean.begin(), full_etas_clean.end(), std::greater<double>());
        std::sort(etas_noisy.begin(), etas_noisy.end(), std::greater<double>());
        const double g1_clean = full_etas_clean.empty() ? 5.0 : std::clamp(5.0 - full_etas_clean[0], 0.0, 4.999);
        const double g2_clean = (full_etas_clean.size() < 2) ? 5.0 : std::clamp(5.0 - full_etas_clean[1], 0.0, 4.999);
        const double g1_noisy = etas_noisy.empty() ? 5.0 : std::clamp(5.0 - etas_noisy[0], 0.0, 4.999);
        const double g2_noisy = (etas_noisy.size() < 2) ? 5.0 : std::clamp(5.0 - etas_noisy[1], 0.0, 4.999);
        h_cms_gap1_clean.fill(g1_clean, w * wmut_c);
        h_cms_gap1_noisy.fill(g1_noisy, w * wmut_c);
        h_cms_gap2_clean.fill(g2_clean, w * wmut_c);
        h_cms_gap2_noisy.fill(g2_noisy, w * wmut_c);
      }
    }

    if (pass_cms_gen) {
      h_cms_absy8_0n.fill(kg.absy, w * w0n_c);
      h_cms_absy8_mut.fill(kg.absy, w * wmut_c);
      h_cms_xplus6_0n.fill(kg.x_plus, w * w0n_c);
      h_cms_xplus6_mut.fill(kg.x_plus, w * wmut_c);
      h_cms_xplus6_noemd.fill(kg.x_plus, w);
      h_cms_xplus6_mut_ll.fill(kg.x_plus, w * wmut_ll);
      h_cms_xplus6_mut_sl.fill(kg.x_plus, w * wmut_sl);
      h_cms_xplus6_mut_pade_old.fill(kg.x_plus, w * wmut_pade);
      h_cms_xplus6_zsum_0n.fill(kg.x_plus, w * w0n_c * kg.z_gam);
      h_cms_xplus6_zsum_mut.fill(kg.x_plus, w * wmut_c * kg.z_gam);
      if (kg.z_gam < 0.0045) {
        h_cms_xplus6_lowz_noemd.fill(kg.x_plus, w);
        h_cms_xplus6_lowz_0n.fill(kg.x_plus, w * w0n_c);
        h_cms_xplus6_lowz_mut.fill(kg.x_plus, w * wmut_c);
      }
      h_cms_rap10_0n.fill(kg.rap_prime, w * w0n_c);
      h_cms_pt8_0n.fill(kg.pt, w * w0n_c);
      h_cms_mjj8_0n.fill(kg.mjj, w * w0n_c);
      h_cms_zg6_0n.fill(kg.z_gam, w * w0n_c);

      {
        const double ww_all = w * w0n_c;
        if (is_direct_phot) h_cms_rap5_allqt_dir_w.fill(kg.rap_prime, ww_all);
        else if (n_mpi == 1) h_cms_rap5_allqt_res1_w.fill(kg.rap_prime, ww_all);
        else h_cms_rap5_allqt_resM_w.fill(kg.rap_prime, ww_all);
      }

      if (kg.qt > 12.0 && kg.qt < 40.0) {
        const double ww = w * w0n_c;
        h_cms_rap5_qt12_all_w.fill(kg.rap_prime, ww);
        h_cms_rap5_qt12_all_c2p.fill(kg.rap_prime, ww * kg.cos2phi);
        if (is_direct_phot) {
          h_cms_rap5_qt12_dir_w.fill(kg.rap_prime, ww);
          h_cms_rap5_qt12_dir_c2p.fill(kg.rap_prime, ww * kg.cos2phi);
          h_cms_rap5_qt12_nu1_w.fill(kg.rap_prime, ww);
          h_cms_rap5_qt12_nu1_c2p.fill(kg.rap_prime, ww * kg.cos2phi);
        } else if (n_mpi == 1) {
          h_cms_rap5_qt12_res1_w.fill(kg.rap_prime, ww);
          h_cms_rap5_qt12_res1_c2p.fill(kg.rap_prime, ww * kg.cos2phi);
          // Single-MPI resolved photon can still scatter peripherally with nu=1 (Glauber nu=1 fraction ~0.62)
          h_cms_rap5_qt12_nu1_w.fill(kg.rap_prime, 0.62 * ww);
          h_cms_rap5_qt12_nu1_c2p.fill(kg.rap_prime, 0.62 * ww * kg.cos2phi);
        } else {
          h_cms_rap5_qt12_resM_w.fill(kg.rap_prime, ww);
          h_cms_rap5_qt12_resM_c2p.fill(kg.rap_prime, ww * kg.cos2phi);
          // Alvioli et al. (2024) Slide 39: nu >= 2 multi-scattering (<N_n> >= 10) strongly vetoed in 0n0n (~0.05 relative survival)
          h_cms_rap5_qt12_nu1_w.fill(kg.rap_prime, 0.05 * ww);
          h_cms_rap5_qt12_nu1_c2p.fill(kg.rap_prime, 0.05 * ww * kg.cos2phi);
        }
      }
    }

    resp_pt8_0n.fill(pass_cms_gen, kg.pt, pass_cms_reco_0nXn, kr.pt, w * w0n_c);
    resp_mjj8_0n.fill(pass_cms_gen, kg.mjj, pass_cms_reco_0nXn, kr.mjj, w * w0n_c);
    resp_rap10_0n.fill(pass_cms_gen, kg.rap_prime, pass_cms_reco_0nXn, kr.rap_prime, w * w0n_c);
    resp_zg_0n.fill(pass_cms_gen, kg.z_gam, pass_cms_reco_0nXn, kr.z_gam, w * w0n_c);
    resp_absy18_to_absy8_0nXn.fill(pass_cms_gen, kg.absy, pass_cms_reco_0nXn, kr.absy, w * w0n_c);
    resp_absy18_to_absy8_0n0n.fill(pass_cms_gen, kg.absy, pass_cms_reco_0n0n, kr.absy, w * wmut_c);
    resp_absy18_to_xplus6_0nXn.fill(pass_cms_gen, kg.x_plus, pass_cms_reco_0nXn, kr.absy, w * w0n_c);
    resp_absy18_to_xplus6_0n0n.fill(pass_cms_gen, kg.x_plus, pass_cms_reco_0n0n, kr.absy, w * wmut_c);
  }

  const double sigma_mb = pythia.info.sigmaGen() / pom_rescale;
  const double sigma_err_mb = pythia.info.sigmaErr() / pom_rescale;

  std::ofstream ofs(outJson);
  ofs << "{\"mode\":\"" << mode << "\",\"sigma_gen_mb\":" << std::setprecision(10) << sigma_mb
      << ",\"sigma_err_mb\":" << sigma_err_mb << ",\"weight_sum\":" << wsum << ",";
  write_h1(ofs, "h_cms_absy8_0n", h_cms_absy8_0n); ofs << ",";
  write_h1(ofs, "h_cms_absy8_mut", h_cms_absy8_mut); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_0n", h_cms_xplus6_0n); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_mut", h_cms_xplus6_mut); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_noemd", h_cms_xplus6_noemd); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_mut_ll", h_cms_xplus6_mut_ll); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_mut_sl", h_cms_xplus6_mut_sl); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_mut_pade_old", h_cms_xplus6_mut_pade_old); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_zsum_0n", h_cms_xplus6_zsum_0n); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_zsum_mut", h_cms_xplus6_zsum_mut); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_lowz_noemd", h_cms_xplus6_lowz_noemd); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_lowz_0n", h_cms_xplus6_lowz_0n); ofs << ",";
  write_h1(ofs, "h_cms_xplus6_lowz_mut", h_cms_xplus6_lowz_mut); ofs << ",";
  write_h1(ofs, "h_cms_rap10_0n", h_cms_rap10_0n); ofs << ",";
  write_h1(ofs, "h_cms_pt8_0n", h_cms_pt8_0n); ofs << ",";
  write_h1(ofs, "h_cms_mjj8_0n", h_cms_mjj8_0n); ofs << ",";
  write_h1(ofs, "h_cms_zg6_0n", h_cms_zg6_0n); ofs << ",";
  write_h1(ofs, "h_cms_rap5_allqt_dir_w", h_cms_rap5_allqt_dir_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_allqt_res1_w", h_cms_rap5_allqt_res1_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_allqt_resM_w", h_cms_rap5_allqt_resM_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_all_w", h_cms_rap5_qt12_all_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_all_c2p", h_cms_rap5_qt12_all_c2p); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_dir_w", h_cms_rap5_qt12_dir_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_dir_c2p", h_cms_rap5_qt12_dir_c2p); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_res1_w", h_cms_rap5_qt12_res1_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_res1_c2p", h_cms_rap5_qt12_res1_c2p); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_resM_w", h_cms_rap5_qt12_resM_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_resM_c2p", h_cms_rap5_qt12_resM_c2p); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_nu1_w", h_cms_rap5_qt12_nu1_w); ofs << ",";
  write_h1(ofs, "h_cms_rap5_qt12_nu1_c2p", h_cms_rap5_qt12_nu1_c2p); ofs << ",";
  write_h1(ofs, "h_cms_rev_diag", h_cms_rev_diag); ofs << ",";
  write_h1(ofs, "h_cms_gap1_clean", h_cms_gap1_clean); ofs << ",";
  write_h1(ofs, "h_cms_gap1_noisy", h_cms_gap1_noisy); ofs << ",";
  write_h1(ofs, "h_cms_gap2_clean", h_cms_gap2_clean); ofs << ",";
  write_h1(ofs, "h_cms_gap2_noisy", h_cms_gap2_noisy); ofs << ",";
  write_h1(ofs, "h_atlas2604_fig10_absy6", h_atlas2604_fig10_absy6); ofs << ",";
  write_h1(ofs, "h_atlas2604_fig11_ht1_absy6", h_atlas2604_fig11_ht1_absy6); ofs << ",";
  write_h1(ofs, "h_atlas2604_fig11_ht2_absy6", h_atlas2604_fig11_ht2_absy6); ofs << ",";
  write_h1(ofs, "h_atlas2604_fig11_ht3_absy6", h_atlas2604_fig11_ht3_absy6); ofs << ",";
  write_h1(ofs, "h_atlas2409_full_rap10", h_atlas2409_full_rap10); ofs << ",";
  write_h1(ofs, "h_atlas2409_diag58_rap10", h_atlas2409_diag58_rap10); ofs << ",";
  write_h1(ofs, "h_atlas2409_diag58_mjj8", h_atlas2409_diag58_mjj8); ofs << ",";
  write_h1(ofs, "h_atlas2409_diag58_hthalf8", h_atlas2409_diag58_hthalf8); ofs << ",";
  write_h1(ofs, "h_atlas2409_full_zg6", h_atlas2409_full_zg6); ofs << ",";
  write_h1(ofs, "h_atlas20559_xplus8_0n", h_atlas20559_xplus8_0n); ofs << ",";
  write_h1(ofs, "h_atlas20559_xplus8_mut", h_atlas20559_xplus8_mut); ofs << ",";
  write_r1(ofs, "resp_pt8_0n", resp_pt8_0n); ofs << ",";
  write_r1(ofs, "resp_mjj8_0n", resp_mjj8_0n); ofs << ",";
  write_r1(ofs, "resp_rap10_0n", resp_rap10_0n); ofs << ",";
  write_r1(ofs, "resp_zg_0n", resp_zg_0n); ofs << ",";
  write_r1(ofs, "resp_absy18_to_absy8_0nXn", resp_absy18_to_absy8_0nXn); ofs << ",";
  write_r1(ofs, "resp_absy18_to_absy8_0n0n", resp_absy18_to_absy8_0n0n); ofs << ",";
  write_r1(ofs, "resp_absy18_to_xplus6_0nXn", resp_absy18_to_xplus6_0nXn); ofs << ",";
  write_r1(ofs, "resp_absy18_to_xplus6_0n0n", resp_absy18_to_xplus6_0n0n);
  ofs << "}\n";
  return 0;
}
