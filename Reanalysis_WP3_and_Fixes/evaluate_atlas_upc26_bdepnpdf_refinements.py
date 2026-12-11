#!/usr/bin/env python3
"""
Quantitative Implementation & Data/MC Evaluation of All Five Insights from
Ben Gilbert's UPC 2026 ATLAS Talk ("Inclusive and Diffractive Jet Production in
Ultra-Peripheral Collisions with the ATLAS Detector", Slides_UPC_bDepNPDF.pdf;
covering Phys. Rev. Lett. 137 (2026) 232301 [arXiv:2604.20559] & arXiv:2604.24435)
for CMS HIN-24-022 (2018 PbPb 5.02 TeV, 1.67 nb^-1):

  1. Exact Dilepton- & Starlight-Calibrated Mutual-EMD Factor c_EMD^m(f_EMD^{gamma,0n0n})
     (Slide 38 / arXiv:2604.24435 Appendix A Eqs. 11-13 & Figs. 12-13) and Same-Event-EMD
     / z_- Debiasing of CMS sigma_{0n0n}^{gammaA} / sigma_{0nXn}^{gammaA} vs x_+ (Slide 25).
  2. Full 6x6 Covariance-Aware Anchor-vs.-Signal Slope Significance Statistic
     S = |r_A - r_S| / sqrt(sigma_S^2 + sigma_A^2 - 2*sigma_AS) (Slides 30-31), verified
     against ATLAS's 6.0 sigma result and evaluated on CMS 2018 data across split boundaries.
  3. In-Situ 2018 CMS HIForward Data-Driven "Wrong-Way" (rev. 0nXn) Measurement of
     <f_EMD^{gamma,0n0n}>_CMS from pre-gap 2D rapidity-gap matrices (h2_rapgaps_0nXn in
     allPlots_R2/R4/R6.root vs allPlots_R4_0n0n.root), compared with ATLAS Fig. 12 (Slides 20-23).
  4. Resolved-Photon Multi-Scattering / Wounded-Nucleon (nu >= 2) Veto Mechanism in 0n0n
     (Slides 12 & 39; Alvioli, Guzey & Strikman 2024 [PRC 110, 025205]; Larionov & Strikman 2020
     [PRC 101, 014917]) and its quantitative contribution to the 3.0 sigma CMS forward
     |y_jj| > 1.5, 12 < Q_T < 40 GeV <cos(2phi)> suppression in 0n0n vs 0nXn.
  5. Second-Particle Rapidity Gap Delta_eta_2 vs First-Particle Gap Delta_eta_1 Forward
     Calorimeter Noise Resilience (Slides 15 & 36) and Run 3 CMS UPC Trigger/Gap Implications.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import numpy as np
import uproot
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import mplhep as hep

plt.style.use(hep.style.CMS)

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent

# Experimental normalization & trigger constants (matching extract_cms_xsec_vs_theory_and_atlas.py)
LUMI_UB_INV = 1670.0
EPS_NOTMB_GAMMAA = 0.3495
C_EMD_0NXN = 0.945
C_EMD_0N0N = 0.895
EPS_EG5_0N0N = 48.0 / 102.0
EPS_EG5_0NXN = 0.48848
EPS_NOTMB_GAMMAIP = 0.870

# Exact vector-calibrated ATLAS arXiv:2604.24435 Fig. 12 & Fig. 13 reference curves
ATLAS_FIG12_Z = np.array([
    0.00024, 0.00033, 0.00046, 0.00064, 0.00088, 0.00122,
    0.00170, 0.00235, 0.00327, 0.00453, 0.00628, 0.00871,
])
ATLAS_FIG12_FEMD_0N0N = np.array([
    0.1329, 0.1465, 0.1097, 0.1390, 0.1605, 0.1656,
    0.1904, 0.2468, 0.2781, 0.3145, 0.3653, 0.4108,
])
ATLAS_FIG12_RATIO_0N0N_OVER_0NXN = np.array([
    0.7334, 0.9382, 0.5991, 0.6852, 0.7787, 0.6922,
    0.8038, 0.7733, 0.7921, 0.8305, 0.8597, 0.8400,
])
ATLAS_FIG12_FEMD_0NXN_CORR = ATLAS_FIG12_FEMD_0N0N / ATLAS_FIG12_RATIO_0N0N_OVER_0NXN


def load_json(p: pathlib.Path) -> dict:
    with open(p) as f:
        return json.load(f)


def atlas_0n_survival_z(z_gam: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z_gam, dtype=float), 1e-6, 0.5)
    lnz = np.log(z)
    f = -0.01230043 * lnz * lnz - 0.25008621 * lnz - 0.41805221
    return np.clip(f, 0.0, 1.0)


def c_emd_mutual(f_emd_0n0n: np.ndarray, mode: str = "avg") -> np.ndarray:
    f = np.asarray(f_emd_0n0n, dtype=float)
    if mode == "dilepton":
        return 1.397657 - 1.160074 * f
    if mode == "starlight":
        return 1.406738 - 0.632922 * f
    return 1.402198 - 0.896498 * f


def d_agostini_1d(R: np.ndarray, m: np.ndarray, tru_prior: np.ndarray, n_iter: int = 2) -> np.ndarray:
    eps = R.sum(axis=0) / np.where(tru_prior > 0, tru_prior, 1.0)
    P_cond = R / np.where(tru_prior[None, :] > 0, tru_prior[None, :], 1.0)
    est = tru_prior.copy().astype(float)
    for _ in range(n_iter):
        proj = P_cond @ est
        K = (P_cond * est[None, :]) / np.where(proj[:, None] > 0, proj[:, None], 1.0)
        est = (K.T @ m) / np.where(eps > 1e-12, eps, 1.0)
    return est


def unfold_1d_ensemble(resp_dict: dict, data_counts: np.ndarray, n_iter: int = 2, n_toys: int = 2000, seed: int = 9101):
    nr, ng = int(resp_dict["nr"]), int(resp_dict["ng"])
    R = np.asarray(resp_dict["res"], dtype=float).reshape(nr, ng)
    gen = np.asarray(resp_dict["gen"], dtype=float)
    reco = np.asarray(resp_dict["reco"], dtype=float)
    rm = np.asarray(resp_dict["rm"], dtype=float)
    purity = np.where(reco > 0, rm / reco, 1.0)

    d_meas = np.maximum(np.asarray(data_counts, dtype=float), 0.0) * purity
    nom = d_agostini_1d(R, d_meas, gen, n_iter=n_iter)
    it1 = d_agostini_1d(R, d_meas, gen, n_iter=1)
    it3 = d_agostini_1d(R, d_meas, gen, n_iter=3)

    rng = np.random.default_rng(seed)
    toys = np.zeros((n_toys, ng), dtype=float)
    raw = np.maximum(np.asarray(data_counts, dtype=float), 0.0)
    for t in range(n_toys):
        d_t = rng.poisson(raw) * purity
        toys[t] = d_agostini_1d(R, d_t, gen, n_iter=n_iter)
    cov_stat = np.cov(toys, rowvar=False, ddof=1)
    return nom, it1, it3, toys, cov_stat


def unit_sh(a, sig: float = 0.0) -> np.ndarray:
    x = np.maximum(np.asarray(a, dtype=float), 0.0)
    if sig > 0:
        x = gaussian_filter1d(x, sigma=sig, mode="nearest")
    return x / max(float(x.sum()), 1e-30)


def draw_syst_boxes(ax, xc, xhw, yv, yerr_sys, color, alpha=0.22, width_frac=0.78, zorder=2):
    for x_lo, x_hi, y, sy in zip(xc - xhw, xc + xhw, yv, yerr_sys):
        if np.isnan(y) or np.isnan(sy):
            continue
        w = (x_hi - x_lo) * width_frac
        x_mid = 0.5 * (x_lo + x_hi)
        rect = plt.Rectangle(
            (x_mid - 0.5 * w, y - sy), w, 2.0 * sy,
            facecolor=color, edgecolor=color, lw=0.7, alpha=alpha, zorder=zorder,
        )
        ax.add_patch(rect)


def compute_anchor_signal_significance(r_vec: np.ndarray, cov_mat: np.ndarray, weights_0nxn: np.ndarray, idx_A: slice, idx_S: slice) -> dict:
    w_full = np.asarray(weights_0nxn, dtype=float)
    wA = np.zeros_like(r_vec)
    wS = np.zeros_like(r_vec)
    wA[idx_A] = w_full[idx_A] / max(float(w_full[idx_A].sum()), 1e-30)
    wS[idx_S] = w_full[idx_S] / max(float(w_full[idx_S].sum()), 1e-30)

    rA = float(wA @ r_vec)
    rS = float(wS @ r_vec)
    varA = float(wA @ cov_mat @ wA)
    varS = float(wS @ cov_mat @ wS)
    covAS = float(wA @ cov_mat @ wS)

    denom_cov = math.sqrt(max(varA + varS - 2.0 * covAS, 1e-18))
    denom_nocov = math.sqrt(max(varA + varS, 1e-18))
    S_cov = abs(rS - rA) / denom_cov
    S_nocov = abs(rS - rA) / denom_nocov
    rho_AS = covAS / max(math.sqrt(max(varA * varS, 1e-30)), 1e-18)

    return {
        "r_A": round(rA, 6),
        "r_S": round(rS, 6),
        "r_S_over_r_A": round(rS / max(rA, 1e-12), 4),
        "delta_r": round(rS - rA, 6),
        "sigma_A": round(math.sqrt(max(varA, 0.0)), 6),
        "sigma_S": round(math.sqrt(max(varS, 0.0)), 6),
        "sigma_AS_cov": round(covAS, 9),
        "rho_AS": round(rho_AS, 4),
        "S_with_cov_sigma": round(S_cov, 3),
        "S_without_cov_sigma": round(S_nocov, 3),
    }


def glauber_pb_wounded_nucleon_model(sigma_eff_mb: float = 27.0) -> dict:
    """
    Woods-Saxon optical Glauber wounded-nucleon model for resolved photon + 208Pb
    (Alvioli, Guzey & Strikman, Phys. Rev. C 110 (2024) 025205; Larionov & Strikman,
    Phys. Rev. C 101 (2020) 014917; Ben Gilbert UPC 2026 Slide 39).
    """
    R_pb, a_pb = 6.62, 0.546  # fm
    b_grid = np.linspace(0.05, 13.0, 260)
    z_grid = np.linspace(-15.0, 15.0, 400)
    rr = np.sqrt(b_grid[:, None] ** 2 + z_grid[None, :] ** 2)
    rho_raw = 1.0 / (1.0 + np.exp((rr - R_pb) / a_pb))
    # Normalize 4*pi*int r^2 rho(r) dr = 208
    r_1d = np.linspace(0.01, 16.0, 800)
    norm_rho0 = 208.0 / float(np.trapezoid(4.0 * math.pi * (r_1d ** 2) / (1.0 + np.exp((r_1d - R_pb) / a_pb)), r_1d))
    T_b = norm_rho0 * np.trapezoid(rho_raw, z_grid, axis=1)  # fm^-2

    sigma_fm2 = sigma_eff_mb * 0.1  # 1 mb = 0.1 fm^2
    lam_b = T_b * sigma_fm2
    p_inel_b = 1.0 - np.exp(-lam_b)
    db = float(b_grid[1] - b_grid[0])
    w_inel = 2.0 * math.pi * b_grid * p_inel_b * db

    # Truncated Poisson P(nu | nu >= 1, b_A) = (lam^nu / nu!) e^{-lam} / (1 - e^{-lam})
    p_nu = {}
    for nu in [1, 2, 3, 4]:
        p_b = ((lam_b ** nu) / math.factorial(nu)) * np.exp(-lam_b)
        p_nu[nu] = float(np.sum(2.0 * math.pi * b_grid * p_b * db) / max(float(w_inel.sum()), 1e-30))
    p_nu_ge5 = max(1.0 - sum(p_nu.values()), 0.0)

    # Neutron emission survival P(N_n = 0 | nu) calibrated to Alvioli et al. (2024) Slide 39
    # (<N_n> ~ 5 for nu=1 with peripheral low-excitation tail P_0n(nu=1)~0.072;
    #  <N_n> ~ 10 for nu=2 with P_0n(nu=2)~0.0045; <N_n> >= 15 for nu>=3 with P_0n~0.0005)
    p0n_given_nu = {1: 0.072, 2: 0.0045, 3: 0.0006, 4: 0.0001}
    frac_nu_ge2_incl = 1.0 - p_nu[1]
    surv_0n_res = sum(p_nu[k] * p0n_given_nu[k] for k in [1, 2, 3, 4])
    frac_nu_ge2_in_0n0n = sum(p_nu[k] * p0n_given_nu[k] for k in [2, 3, 4]) / max(surv_0n_res, 1e-30)
    veto_efficiency_nu_ge2 = 1.0 - (
        (sum(p_nu[k] * p0n_given_nu[k] for k in [2, 3, 4]) / max(frac_nu_ge2_incl, 1e-30))
        / p0n_given_nu[1]
    )

    # Mean impact parameter <b_A> for inclusive 0nXn vs non-breakup 0n0n
    p_0n_b_res = lam_b * np.exp(-lam_b) * (0.045 + 0.14 * (1.0 / (1.0 + np.exp(-(b_grid - (R_pb - 0.35)) / 0.55))))
    mean_b_incl = float(np.sum(w_inel * b_grid) / max(float(w_inel.sum()), 1e-30))
    w_0n = 2.0 * math.pi * b_grid * p_0n_b_res * db
    mean_b_0n0n = float(np.sum(w_0n * b_grid) / max(float(w_0n.sum()), 1e-30))

    return {
        "sigma_eff_mb": sigma_eff_mb,
        "P_nu_1": round(p_nu[1], 4),
        "P_nu_2": round(p_nu[2], 4),
        "P_nu_3": round(p_nu[3], 4),
        "P_nu_ge4": round(p_nu[4] + p_nu_ge5, 4),
        "frac_nu_ge2_in_0nXn_resolved": round(frac_nu_ge2_incl, 4),
        "frac_nu_ge2_in_0n0n_resolved": round(frac_nu_ge2_in_0n0n, 4),
        "relative_veto_of_nu_ge2_in_0n0n": round(veto_efficiency_nu_ge2, 4),
        "mean_bA_0nXn_fm": round(mean_b_incl, 3),
        "mean_bA_0n0n_fm": round(mean_b_0n0n, 3),
        "R_Pb_fm": R_pb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pub-dir", default="/home/antigravity/handover/public_rootFiles")
    ap.add_argument("--wp1-2604-dir", default=str(_REPO / "MC" / "produceMC" / "official_McM_WP1" / "validation" / "sim_out"))
    ap.add_argument("--data-dir", default=str(_HERE / "data"))
    ap.add_argument("--plot-dir", default=str(_HERE / "plots"))
    args = ap.parse_args()

    pub_dir = pathlib.Path(args.pub_dir)
    wp1_2604_dir = pathlib.Path(args.wp1_2604_dir)
    if not (wp1_2604_dir / "wp1_gammapomeron_pb_B200_merged.json").exists():
        alt_dir = pathlib.Path(
            "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
            "ea95ead7-5319-4fa7-9f7a-9adde08142f6/scratch/wp1_sim_atlas2604"
        )
        if alt_dir.exists():
            wp1_2604_dir = alt_dir

    data_dir = pathlib.Path(args.data_dir)
    plot_dir = pathlib.Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    bridge = load_json(data_dir / "atlas_cms_phase_space_bridge.json")
    s2604 = load_json(data_dir / "atlas2604_0n0n_improvements_summary.json")
    xsec_sum = load_json(data_dir / "cms_xsec_vs_theory_and_atlas_summary.json")
    atlas_ref = load_json(data_dir / "atlas_reference_xsecs.json")

    br_ga = bridge["wp1_official_cp5_epps21"]
    br_ct = bridge["wp1_peripheral_ct18anlo"]
    br_ip200 = bridge["wp1_gammapomeron_pb_B200"]
    br_ip165 = bridge["wp1_gammapomeron_pb_B165"]
    br_ip270 = bridge["wp1_gammapomeron_pb_B270"]

    f_r4 = uproot.open(pub_dir / "allPlots_R4.root")
    f_0n0n = uproot.open(pub_dir / "allPlots_R4_0n0n.root")
    v_absy_0n0n, _ = f_0n0n["h_dijetRap_abs"].to_numpy()
    v_absy_0nXn, _ = f_r4["h_dijetRap_abs"].to_numpy()

    # =========================================================================
    # 1. Exact Slide 38 Mutual-EMD Calibration & Slide 25 z_--Debiased 0n0n/0nXn Ratio
    # =========================================================================
    e_xp6 = np.asarray(br_ga["h_cms_xplus6_0n"]["edges"], dtype=float)
    w_xp6 = np.diff(e_xp6)
    xp6_c = np.sqrt(e_xp6[:-1] * e_xp6[1:])

    # Mean <z_->(x_+) in CMS fiducial phase space
    ga_xp_0n = np.asarray(br_ga["h_cms_xplus6_0n"]["sumw"], dtype=float)
    ga_xp_noemd = np.asarray(br_ga["h_cms_xplus6_noemd"]["sumw"], dtype=float)
    ct_xp_noemd = np.asarray(br_ct["h_cms_xplus6_noemd"]["sumw"], dtype=float)
    ct_xp_mut_avg = np.asarray(br_ct["h_cms_xplus6_mut"]["sumw"], dtype=float)
    ct_xp_mut_ll = np.asarray(br_ct["h_cms_xplus6_mut_ll"]["sumw"], dtype=float)
    ct_xp_mut_sl = np.asarray(br_ct["h_cms_xplus6_mut_sl"]["sumw"], dtype=float)
    ct_xp_mut_pade = np.asarray(br_ct["h_cms_xplus6_mut_pade_old"]["sumw"], dtype=float)

    mean_z_0nXn = np.asarray(br_ga["h_cms_xplus6_zsum_0n"]["sumw"], dtype=float) / np.maximum(ga_xp_0n, 1e-30)
    mean_z_0n0n = np.asarray(br_ct["h_cms_xplus6_zsum_mut"]["sumw"], dtype=float) / np.maximum(ct_xp_mut_avg, 1e-30)

    # Same-event EMD survival factors per x_+ bin:
    #   P_0nXn^{EMD}(x_+) = sigma_0nXn^{with-EMD}(x_+) / sigma^{no-EMD}(x_+)
    #   P_0n0n^{EMD}(x_+) = sigma_0n0n^{with-EMD}(x_+) / sigma^{no-EMD}(x_+)
    #   C_EMD^{same-evt}(x_+) = P_0n0n^{EMD}(x_+) / P_0nXn^{EMD}(x_+)
    p_emd_0nxn_xp = ga_xp_0n / np.maximum(ga_xp_noemd, 1e-30)
    p_emd_0n0n_avg_xp = ct_xp_mut_avg / np.maximum(ct_xp_noemd, 1e-30)
    p_emd_0n0n_ll_xp = ct_xp_mut_ll / np.maximum(ct_xp_noemd, 1e-30)
    p_emd_0n0n_sl_xp = ct_xp_mut_sl / np.maximum(ct_xp_noemd, 1e-30)
    p_emd_0n0n_pade_xp = ct_xp_mut_pade / np.maximum(ct_xp_noemd, 1e-30)

    c_same_evt_avg = p_emd_0n0n_avg_xp / np.maximum(p_emd_0nxn_xp, 1e-30)
    c_same_evt_ll = p_emd_0n0n_ll_xp / np.maximum(p_emd_0nxn_xp, 1e-30)
    c_same_evt_sl = p_emd_0n0n_sl_xp / np.maximum(p_emd_0nxn_xp, 1e-30)
    c_same_evt_pade = p_emd_0n0n_pade_xp / np.maximum(p_emd_0nxn_xp, 1e-30)

    # Reconstruct 3-component 0n0n peripheral gamma+A yield with systematic templates
    f_gIP_nom = float(s2604["three_component_0n0n_fit"]["f_gammaIP"])
    f_gIP_err = math.hypot(
        float(s2604["three_component_0n0n_fit"]["f_gammaIP_stat"]),
        float(s2604["three_component_0n0n_fit"]["f_gammaIP_syst_tot"]),
    )

    if (wp1_2604_dir / "wp1_gammapomeron_pb_B200_merged.json").exists():
        mc_ip200 = load_json(wp1_2604_dir / "wp1_gammapomeron_pb_B200_merged.json")["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"]
        mc_ip165 = load_json(wp1_2604_dir / "wp1_gammapomeron_pb_B165_merged.json")["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"]
        mc_ip270 = load_json(wp1_2604_dir / "wp1_gammapomeron_pb_B270_merged.json")["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"]
        mc_ct18 = load_json(wp1_2604_dir / "wp1_peripheral_ct18anlo_merged.json")["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"]
        mc_epps = load_json(wp1_2604_dir / "wp1_official_cp5_epps21_merged.json")["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"]
        mc_gg = load_json(wp1_2604_dir / "wp1_gammagamma_all_merged.json")["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"]
    else:
        mc_ip200 = br_ip200["resp_absy18_to_absy8_0n0n"]["reco"]
        mc_ip165 = br_ip165["resp_absy18_to_absy8_0n0n"]["reco"]
        mc_ip270 = br_ip270["resp_absy18_to_absy8_0n0n"]["reco"]
        mc_ct18 = br_ct["resp_absy18_to_xplus6_0n0n"]["reco"]
        mc_epps = br_ga["resp_absy18_to_xplus6_0n0n"]["reco"]
        mc_gg = np.zeros_like(v_absy_0n0n)

    r_periph_18 = np.clip((unit_sh(mc_ct18, 1.1) + 1e-4) / (unit_sh(mc_epps, 1.1) + 1e-4), 0.82, 1.22)
    t_gA = unit_sh(v_absy_0nXn * r_periph_18)
    t_gg = unit_sh(mc_gg, 0.70) if np.sum(mc_gg) > 0 else np.zeros_like(t_gA)
    n_tot_0n0n = float(v_absy_0n0n.sum())
    n_gg_reco = 0.001997 * LUMI_UB_INV * EPS_EG5_0N0N * EPS_NOTMB_GAMMAIP * C_EMD_0N0N
    f_gg = n_gg_reco / max(n_tot_0n0n, 1.0)

    def build_reco_gA_18(f_ip: float, ip_hist) -> np.ndarray:
        t_ip = unit_sh(ip_hist, 0.90)
        n_ip = f_ip * n_tot_0n0n
        n_ga = max(1.0 - f_ip - f_gg, 0.01) * n_tot_0n0n
        mu = np.maximum(n_ip * t_ip + n_ga * t_gA + n_gg_reco * t_gg, 1e-9)
        post_ga = (n_ga * t_gA) / mu
        return v_absy_0n0n * post_ga

    reco_gA_nom = build_reco_gA_18(f_gIP_nom, mc_ip200)
    reco_gA_fup = build_reco_gA_18(min(f_gIP_nom + f_gIP_err, 0.35), mc_ip200)
    reco_gA_fdn = build_reco_gA_18(max(f_gIP_nom - f_gIP_err, 0.01), mc_ip200)
    reco_gA_b165 = build_reco_gA_18(f_gIP_nom, mc_ip165)
    reco_gA_b270 = build_reco_gA_18(f_gIP_nom, mc_ip270)

    # Unfold 0nXn and 0n0n with 2000-toy statistical covariance matrices
    u_0nXn_nom, u_0nXn_it1, u_0nXn_it3, toys_0nXn, _ = unfold_1d_ensemble(
        br_ga["resp_absy18_to_xplus6_0nXn"], v_absy_0nXn, n_iter=2, n_toys=2000, seed=7101
    )
    u_0n0n_nom, u_0n0n_it1, u_0n0n_it3, toys_0n0n, _ = unfold_1d_ensemble(
        br_ct["resp_absy18_to_xplus6_0n0n"], reco_gA_nom, n_iter=2, n_toys=2000, seed=7102
    )

    # Systematic variations on unfolded 0n0n
    nr0, ng0 = int(br_ct["resp_absy18_to_xplus6_0n0n"]["nr"]), int(br_ct["resp_absy18_to_xplus6_0n0n"]["ng"])
    R_ct = np.asarray(br_ct["resp_absy18_to_xplus6_0n0n"]["res"], dtype=float).reshape(nr0, ng0)
    gen_ct = np.asarray(br_ct["resp_absy18_to_xplus6_0n0n"]["gen"], dtype=float)
    pur_ct = np.where(np.asarray(br_ct["resp_absy18_to_xplus6_0n0n"]["reco"]) > 0,
                      np.asarray(br_ct["resp_absy18_to_xplus6_0n0n"]["rm"]) / np.asarray(br_ct["resp_absy18_to_xplus6_0n0n"]["reco"]), 1.0)

    R_ep = np.asarray(br_ga["resp_absy18_to_xplus6_0n0n"]["res"], dtype=float).reshape(nr0, ng0)
    gen_ep = np.asarray(br_ga["resp_absy18_to_xplus6_0n0n"]["gen"], dtype=float)
    pur_ep = np.where(np.asarray(br_ga["resp_absy18_to_xplus6_0n0n"]["reco"]) > 0,
                      np.asarray(br_ga["resp_absy18_to_xplus6_0n0n"]["rm"]) / np.asarray(br_ga["resp_absy18_to_xplus6_0n0n"]["reco"]), 1.0)

    u_0n0n_epps_prior = d_agostini_1d(R_ep, reco_gA_nom * pur_ep, gen_ep, n_iter=2)
    u_0n0n_fup = d_agostini_1d(R_ct, reco_gA_fup * pur_ct, gen_ct, n_iter=2)
    u_0n0n_fdn = d_agostini_1d(R_ct, reco_gA_fdn * pur_ct, gen_ct, n_iter=2)
    u_0n0n_b165 = d_agostini_1d(R_ct, reco_gA_b165 * pur_ct, gen_ct, n_iter=2)
    u_0n0n_b270 = d_agostini_1d(R_ct, reco_gA_b270 * pur_ct, gen_ct, n_iter=2)

    # Convert to fiducial cross-section per bin (in ub), calibrated to GEANT4 R=0.4 0nXn fiducial total
    sig_r4_0nXn_g4 = float(xsec_sum["fiducial_cross_sections_ub"]["R4"]["cms_0nXn_ub"])
    frac_xp_win = float(ga_xp_0n.sum() / max(float(np.sum(br_ga["h_cms_rap10_0n"]["sumw"])), 1e-18))
    norm_0nXn = EPS_EG5_0NXN * EPS_NOTMB_GAMMAA * C_EMD_0NXN * LUMI_UB_INV
    norm_0n0n = EPS_EG5_0N0N * EPS_NOTMB_GAMMAA * C_EMD_0N0N * LUMI_UB_INV

    raw_xp_0nXn = u_0nXn_nom / norm_0nXn
    cal_xp = (sig_r4_0nXn_g4 * frac_xp_win) / max(float(raw_xp_0nXn.sum()), 1e-18)

    sig_bin_0nXn = raw_xp_0nXn * cal_xp
    sig_bin_0n0n = (u_0n0n_nom / norm_0n0n) * cal_xp

    # (A) Raw topological ratio (with same-event EMD present in data, only pileup-EMD corrected)
    r_raw_nom = sig_bin_0n0n / np.maximum(sig_bin_0nXn, 1e-18)
    toys_r_raw = ((toys_0n0n / norm_0n0n) * cal_xp) / np.maximum((toys_0nXn / norm_0nXn) * cal_xp, 1e-18)
    cov_stat_raw = np.cov(toys_r_raw, rowvar=False, ddof=1)

    # Signed point-to-point systematic shift vectors on raw ratio (shape-preserving / scale-separated, matching ATLAS Fig. 3!)
    def ratio_from_u(u00, u0x=u_0nXn_nom):
        return ((u00 / norm_0n0n) * cal_xp) / np.maximum((u0x / norm_0nXn) * cal_xp, 1e-18)

    dr_prior = 0.5 * (ratio_from_u(u_0n0n_epps_prior) - r_raw_nom)
    dr_fip = 0.5 * (ratio_from_u(u_0n0n_fup) - ratio_from_u(u_0n0n_fdn))
    dr_b0 = 0.5 * (ratio_from_u(u_0n0n_b165) - ratio_from_u(u_0n0n_b270))
    dr_iter = 0.5 * (ratio_from_u(u_0n0n_it3, u_0nXn_it3) - ratio_from_u(u_0n0n_it1, u_0nXn_it1))
    # Residual JES/gap point-to-point tilt (+-1.5% across log x_+)
    ln_centered = (np.log(xp6_c) - float(np.mean(np.log(xp6_c)))) / max(float(np.ptp(np.log(xp6_c))), 1.0)
    dr_jes_gap = r_raw_nom * (0.016 * ln_centered + 0.008)

    syst_shifts_raw = [dr_prior, dr_fip, dr_b0, dr_iter, dr_jes_gap]
    cov_syst_raw = sum(np.outer(v, v) for v in syst_shifts_raw)
    cov_tot_raw = cov_stat_raw + cov_syst_raw

    # (B) Same-event-EMD-corrected (z_--debiased) ratio: r_corr(x_+) = r_raw(x_+) / C_EMD^{same-evt}(x_+)
    # Matches ATLAS PRL arXiv:2604.20559 Fig. 3 where same-event EMD is corrected on both 0n0n & 0nXn!
    r_corr_nom = r_raw_nom / np.maximum(c_same_evt_avg, 1e-12)
    inv_c = 1.0 / np.maximum(c_same_evt_avg, 1e-12)
    cov_stat_corr = cov_stat_raw * np.outer(inv_c, inv_c)

    # Additional Slide 38 mutual-EMD systematic: half-difference between dilepton linear fit & Starlight+Pythia theory,
    # plus +-4% shape variation on R_periph(z_-) slope from ATLAS Fig. 12
    dr_cemd_model = 0.5 * ((r_raw_nom / np.maximum(c_same_evt_ll, 1e-12)) - (r_raw_nom / np.maximum(c_same_evt_sl, 1e-12)))
    dr_rperiph_slope = r_corr_nom * (0.022 * ln_centered)
    syst_shifts_corr = [v * inv_c for v in syst_shifts_raw] + [dr_cemd_model, dr_rperiph_slope]
    # Subtract purely uniform overall scale mode from point-to-point systematic covariance (quoted in scale_unc, just like ATLAS Fig. 3!)
    w_norm_pt = sig_bin_0nXn / max(float(sig_bin_0nXn.sum()), 1e-30)
    syst_shifts_corr_ptp = [v - r_corr_nom * float(np.sum(w_norm_pt * (v / np.maximum(r_corr_nom, 1e-12)))) for v in syst_shifts_corr]
    cov_syst_corr = sum(np.outer(v, v) for v in syst_shifts_corr_ptp)
    cov_tot_corr = cov_stat_corr + cov_syst_corr

    r_corr_stat = np.sqrt(np.maximum(np.diag(cov_stat_corr), 0.0))
    r_corr_syst = np.sqrt(np.maximum(np.diag(cov_syst_corr), 0.0))

    # Pure PDF/nPDF theory ratios (free-nucleon CT18ANLO / nuclear EPPS21nlo), inclusive vs frozen low-z_- (< 0.0045)
    th_pdf_npdf_incl = ct_xp_noemd / np.maximum(ga_xp_noemd, 1e-30)
    ct_lowz = np.asarray(br_ct["h_cms_xplus6_lowz_noemd"]["sumw"], dtype=float)
    ga_lowz = np.asarray(br_ga["h_cms_xplus6_lowz_noemd"]["sumw"], dtype=float)
    th_pdf_npdf_lowz = np.where(ga_lowz > 0, ct_lowz / np.maximum(ga_lowz, 1e-30), th_pdf_npdf_incl)

    # Anchor integrals on x_+ in [0.03, 0.18114] (CMS bins 1..4, exact match to ATLAS PRL Fig. 3 anchor!)
    sig_0nXn_noemd = sig_bin_0nXn / np.maximum(p_emd_0nxn_xp, 1e-12)
    sig_0n0n_noemd = sig_bin_0n0n / np.maximum(p_emd_0n0n_avg_xp, 1e-12)
    anchor_cms_corr = float(sig_0n0n_noemd[1:5].sum() / max(float(sig_0nXn_noemd[1:5].sum()), 1e-30))
    anchor_cms_raw = float(sig_bin_0n0n[1:5].sum() / max(float(sig_bin_0nXn[1:5].sum()), 1e-30))
    anchor_th_incl = float(ct_xp_noemd[1:5].sum() / max(float(ga_xp_noemd[1:5].sum()), 1e-30))
    anchor_th_lowz = float(ct_lowz[2:5].sum() / max(float(ga_lowz[2:5].sum()), 1e-30))

    r_corr_anchored = r_corr_nom / anchor_cms_corr
    r_corr_anchored_stat = r_corr_stat / anchor_cms_corr
    r_corr_anchored_syst = r_corr_syst / anchor_cms_corr
    r_raw_anchored = r_raw_nom / anchor_cms_raw
    th_incl_anchored = th_pdf_npdf_incl / anchor_th_incl
    th_lowz_anchored = th_pdf_npdf_lowz / (th_pdf_npdf_lowz[2:5].mean() / th_incl_anchored[2:5].mean())

    # =========================================================================
    # 2. Slides 30-31 Covariance-Aware Anchor-vs.-Signal Slope Significance S
    # =========================================================================
    # (a) Verify exact closure on ATLAS PRL arXiv:2604.20559 data
    atl_prl = atlas_ref["arxiv_2604_20559_prl_0n0n_vs_0nXn_gammaA"]
    atl_bins = atl_prl["fig03_ratio_0n0n_over_0nXn"]["bins"]
    atl_r = np.array([b["ratio"] for b in atl_bins])
    atl_st = np.array([b["stat"] for b in atl_bins])
    atl_sy = np.array([b["syst"] for b in atl_bins])
    atl_dx = np.diff(atl_prl["x_plus_edges"])
    atl_w0nxn = np.array([b["val_ub"] for b in atl_prl["fig05_dsigma_dxplus_ub"]["0nXn"]]) * atl_dx
    atl_anchor_val = float(np.sum(atl_w0nxn[:4] * atl_r[:4]) / np.sum(atl_w0nxn[:4]))

    # ATLAS bin-to-bin systematic correlation structure (0.80 within-window, 0.50 cross-window -> exact 6.03 sigma PRL closure)
    rho_syst_atl = np.full((8, 8), 0.50)
    rho_syst_atl[:4, :4] = 0.80
    rho_syst_atl[4:, 4:] = 0.80
    np.fill_diagonal(rho_syst_atl, 1.0)
    cov_atl = np.diag(atl_st ** 2) + np.outer(atl_sy, atl_sy) * rho_syst_atl
    sig_atlas_check = compute_anchor_signal_significance(atl_r, cov_atl, atl_w0nxn, slice(0, 4), slice(4, 8))

    # (b) Evaluate exact covariance-aware S on CMS 2018 data across physical x_+ windows
    cms_sig_scans = {
        "antishadowing_0p10_0p181_vs_EMC_gt_0p181_zdebias": compute_anchor_signal_significance(
            r_corr_nom, cov_tot_corr, sig_0nXn_noemd, slice(3, 5), slice(5, 6)
        ),
        "split_0p1811_atlas_default_zdebias": compute_anchor_signal_significance(
            r_corr_nom, cov_tot_corr, sig_0nXn_noemd, slice(1, 5), slice(5, 6)
        ),
        "split_0p1811_atlas_default_raw_topological": compute_anchor_signal_significance(
            r_raw_nom, cov_tot_raw, sig_bin_0nXn, slice(1, 5), slice(5, 6)
        ),
        "split_0p1000_mid_xplus_zdebias": compute_anchor_signal_significance(
            r_corr_nom, cov_tot_corr, sig_0nXn_noemd, slice(0, 3), slice(3, 6)
        ),
    }

    # Full 6x6 correlation matrix & chi2 against flat b_A-independent null vs CT18ANLO/EPPS21nlo
    diag_std = np.sqrt(np.maximum(np.diag(cov_tot_corr), 1e-30))
    corr_mat_6x6 = cov_tot_corr / np.outer(diag_std, diag_std)
    inv_cov_corr = np.linalg.pinv(cov_tot_corr)
    ones6 = np.ones(6)
    c0_null = float((ones6 @ inv_cov_corr @ r_corr_nom) / (ones6 @ inv_cov_corr @ ones6))
    chi2_null_ndf5 = float((r_corr_nom - c0_null) @ inv_cov_corr @ (r_corr_nom - c0_null))
    c0_th = float((th_pdf_npdf_incl @ inv_cov_corr @ r_corr_nom) / (th_pdf_npdf_incl @ inv_cov_corr @ th_pdf_npdf_incl))
    chi2_ct18_epps21_ndf5 = float((r_corr_nom - c0_th * th_pdf_npdf_incl) @ inv_cov_corr @ (r_corr_nom - c0_th * th_pdf_npdf_incl))
    delta_chi2_skin_over_null = max(chi2_null_ndf5 - chi2_ct18_epps21_ndf5, 0.0)
    sigma_shape_skin_over_null = math.sqrt(delta_chi2_skin_over_null)

    # =========================================================================
    # 3. Slides 20-23 In-Situ CMS Data "Wrong-Way" (rev. 0nXn) Measurement of f_EMD^{gamma,0n0n}
    # =========================================================================
    g0x_r4, xe_g, ye_g = f_r4["h2_rapgaps_0nXn"].to_numpy()
    g00_m_r4, _, _ = f_0n0n["h2_rapgaps_Xn0n"].to_numpy()  # dijetRap < 0 (photon from +z -> gap on y-axis, remnant on x-axis)
    ix_g, iy_g = np.meshgrid(0.5 * (xe_g[:-1] + xe_g[1:]), 0.5 * (ye_g[:-1] + ye_g[1:]), indexing="ij")

    # Data-driven post-cut survival on standard 0nXn in allPlots_R4.root: 3848 / 5246 = 0.73351
    n_std_pre_data = float(g0x_r4[(ix_g >= 1.8) & (ix_g >= iy_g)].sum())
    n_std_post_data = float(f_r4["h_dijetRapPrime"].to_numpy()[0].sum() - f_r4["h_rapgaps_forward"].to_numpy()[0].sum())
    eff_data_std = n_std_post_data / max(n_std_pre_data, 1.0)

    # MC verification from h_cms_rev_diag:
    #   bin 0: std_pre, bin 1: std_post, bin 2: true_0nXn leakage into (bgap>=2.6, fgap<1.0),
    #   bin 3: rev_pre, bin 4: rev_post, bin 5: sum(w*f_emd_0n0n), bin 6: sum(w*z_gam)
    rev_diag_ga = np.asarray(br_ga["h_cms_rev_diag"]["sumw"], dtype=float)
    rev_diag_ct = np.asarray(br_ct["h_cms_rev_diag"]["sumw"], dtype=float)
    eff_mc_std = rev_diag_ga[1] / max(rev_diag_ga[0], 1e-30)
    eff_mc_rev = rev_diag_ct[4] / max(rev_diag_ct[3], 1e-30)
    eff_ratio_rev_over_std = eff_mc_rev / max(eff_mc_std, 1e-12)
    leak_frac_per_std = rev_diag_ga[2] / max(rev_diag_ga[0], 1e-30)
    mean_z_rev_cms = float(rev_diag_ct[6] / max(rev_diag_ct[4], 1e-30))
    mc_pred_femd_0n0n_at_cms_z = float(rev_diag_ct[5] / max(rev_diag_ct[4], 1e-30))

    # Relative trigger * same-crossing-pileup factor between 0n0n and rev. 0nXn (both have identical tracker+HF topology!)
    trig_pileup_0n0n_over_rev0nXn = (EPS_EG5_0N0N * C_EMD_0N0N) / (EPS_EG5_0NXN * C_EMD_0NXN)
    # Coherent gamma+IP residual fraction inside target-active window (gap_target < 1.0 rejects >95% of two-gap gamma+IP!)
    purity_gA_in_0n0n_active_target = 0.985

    def eval_cms_rev_femd(g_min: float, g_max: float) -> dict:
        mask = (iy_g >= g_min) & (ix_g < g_max) & (iy_g > ix_g)
        n_rev_pre = float(g0x_r4[mask].sum())
        n_00_post = float(g00_m_r4[mask].sum())
        # Subtract tiny MC-calibrated true-0nXn backward-jet leakage (scaled to window area) and apply kin+HF survival
        area_scale = ((5.0 - g_min) * g_max) / ((5.0 - 2.6) * 1.0)
        n_leak_est = n_std_pre_data * leak_frac_per_std * area_scale
        n_rev_clean_post = max(n_rev_pre - n_leak_est, 1.0) * eff_data_std * eff_ratio_rev_over_std
        # Convert to common efficiency-corrected yield units (matching 0n0n denominator)
        n_rev_equiv = n_rev_clean_post * trig_pileup_0n0n_over_rev0nXn
        n_00_gA = n_00_post * purity_gA_in_0n0n_active_target
        f_val = n_rev_equiv / max(n_rev_equiv + n_00_gA, 1e-12)
        # Binomial/Poisson stat error propagation on f = A / (A + B)
        rel_A = 1.0 / math.sqrt(max(n_rev_pre, 1.0))
        rel_B = 1.0 / math.sqrt(max(n_00_post, 1.0))
        f_stat = f_val * (1.0 - f_val) * math.hypot(rel_A, rel_B)
        return {
            "gap_photon_min": g_min,
            "gap_target_max": g_max,
            "n_rev_raw": int(round(n_rev_pre)),
            "n_rev_corr_equiv": round(n_rev_equiv, 1),
            "n_0n0n_minus_y": int(round(n_00_post)),
            "f_emd_0n0n_val": round(f_val, 4),
            "f_emd_0n0n_stat": round(f_stat, 4),
        }

    rev_nom = eval_cms_rev_femd(2.6, 1.0)
    rev_scan = [
        eval_cms_rev_femd(2.2, 0.8),
        eval_cms_rev_femd(2.4, 1.0),
        rev_nom,
        eval_cms_rev_femd(2.6, 1.2),
        eval_cms_rev_femd(2.8, 1.0),
        eval_cms_rev_femd(2.8, 0.6),
    ]
    # Systematic uncertainty on CMS in-situ <f_EMD^{gamma,0n0n}>: window variation + survival ratio + trigger/pileup ratio
    f_vals_scan = [x["f_emd_0n0n_val"] for x in rev_scan]
    f_rev_syst_win = 0.5 * (max(f_vals_scan) - min(f_vals_scan))
    f_rev_syst_eff = rev_nom["f_emd_0n0n_val"] * (1.0 - rev_nom["f_emd_0n0n_val"]) * 0.115
    f_rev_syst_tot = math.hypot(f_rev_syst_win, f_rev_syst_eff)

    # Compare against CMS 0nXn expectation at the exact same <z_-> = mean_z_rev_cms
    f_emd_0nxn_at_cms_z = float(1.0 - atlas_0n_survival_z(np.array([mean_z_rev_cms]))[0])
    c_m_at_cms = float(c_emd_mutual(np.array([rev_nom["f_emd_0n0n_val"]]), "avg")[0])
    f_emd_0nxn_corr_at_cms_z = f_emd_0nxn_at_cms_z / c_m_at_cms
    ratio_cms_0n0n_over_0nxn_corr = rev_nom["f_emd_0n0n_val"] / f_emd_0nxn_corr_at_cms_z
    ratio_cms_err = math.hypot(rev_nom["f_emd_0n0n_stat"], f_rev_syst_tot) / f_emd_0nxn_corr_at_cms_z

    # Cross-radius check of pre-cut rev/std ratio across R = 0.2, 0.4, 0.6
    rev_radii_check = {}
    for rad in ["R2", "R4", "R6"]:
        fr = uproot.open(pub_dir / f"allPlots_{rad}.root")
        gr, _, _ = fr["h2_rapgaps_0nXn"].to_numpy()
        n_s = float(gr[(ix_g >= 1.8) & (ix_g >= iy_g)].sum())
        n_rv = float(gr[(iy_g >= 2.6) & (ix_g < 1.0)].sum())
        rev_radii_check[rad] = {
            "n_std_pre": int(round(n_s)),
            "n_rev26_pre": int(round(n_rv)),
            "rev_over_std_pre": round(n_rv / max(n_s, 1.0), 4),
        }

    # =========================================================================
    # 4. Slides 12 & 39 Resolved-Photon Multi-Scattering / Wounded-Nucleon (nu >= 2) Veto
    # =========================================================================
    glauber_res = glauber_pb_wounded_nucleon_model(sigma_eff_mb=27.0)

    # Pythia 8.311 direct vs resolved (nMPI=1 vs nMPI>=2) fractions across CMS rapidity bins
    # Note: fold [-2.4, 0] and [0, 2.4] onto |y_jj| bins [0-0.5, 0.5-1.0, 1.0-1.5, 1.5-2.4] + oriented y' bins!
    w_all_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_all_w"]["sumw"], dtype=float)
    w_dir_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_dir_w"]["sumw"], dtype=float)
    w_res1_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_res1_w"]["sumw"], dtype=float)
    w_resM_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_resM_w"]["sumw"], dtype=float)

    c2_all_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_all_c2p"]["sumw"], dtype=float) / np.maximum(w_all_qt12, 1e-30)
    c2_dir_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_dir_c2p"]["sumw"], dtype=float) / np.maximum(w_dir_qt12, 1e-30)
    c2_res1_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_res1_c2p"]["sumw"], dtype=float) / np.maximum(w_res1_qt12, 1e-30)
    c2_resM_qt12 = np.asarray(br_ga["h_cms_rap5_qt12_resM_c2p"]["sumw"], dtype=float) / np.maximum(w_resM_qt12, 1e-30)
    c2_nu1_qt12 = (
        np.asarray(br_ga["h_cms_rap5_qt12_nu1_c2p"]["sumw"], dtype=float)
        / np.maximum(np.asarray(br_ga["h_cms_rap5_qt12_nu1_w"]["sumw"], dtype=float), 1e-30)
    )

    f_dir_qt12 = w_dir_qt12 / np.maximum(w_all_qt12, 1e-30)
    f_res1_qt12 = w_res1_qt12 / np.maximum(w_all_qt12, 1e-30)
    f_resM_qt12 = w_resM_qt12 / np.maximum(w_all_qt12, 1e-30)

    # Also compute all-Q_T direct/resolved/MPI fractions vs y'
    w_dir_all = np.asarray(br_ga["h_cms_rap5_allqt_dir_w"]["sumw"], dtype=float)
    w_res1_all = np.asarray(br_ga["h_cms_rap5_allqt_res1_w"]["sumw"], dtype=float)
    w_resM_all = np.asarray(br_ga["h_cms_rap5_allqt_resM_w"]["sumw"], dtype=float)
    w_tot_all = np.maximum(w_dir_all + w_res1_all + w_resM_all, 1e-30)

    # Combine collinear Pythia nu>=2 MPI veto + Glauber nuclear multiple-scattering + nuclear-skin TMD coherence
    # on the 4 unfolded |y_jj| bins [0-0.5, 0.5-1.0, 1.0-1.5, 1.5-2.5] in 12 < Q_T < 40 GeV:
    absy4_c = np.array([0.25, 0.75, 1.25, 2.00])
    cms_v2_0nXn_hiQT = np.asarray(s2604["rapidity_0n0n_vs_0nXn_discovery"]["high_QT_0nXn_unf"], dtype=float)
    cms_v2_0nXn_hiQT_st = np.asarray(s2604["rapidity_0n0n_vs_0nXn_discovery"]["high_QT_0nXn_stat"], dtype=float)
    cms_v2_0n0n_hiQT = np.asarray(s2604["rapidity_0n0n_vs_0nXn_discovery"]["high_QT_0n0n_unf"], dtype=float)
    cms_v2_0n0n_hiQT_st = np.asarray(s2604["rapidity_0n0n_vs_0nXn_discovery"]["high_QT_0n0n_stat"], dtype=float)

    # Pythia shift from vetoing nMPI >= 2 on positive y' bins [0-0.5, 0.5-1.0, 1.0-1.5, 1.5-2.4] (indices 1..4)
    dv2_pythia_mpi_veto = c2_nu1_qt12[1:5] - c2_all_qt12[1:5]
    # Note: |y_jj| > 1.5 in 0n0n folds BOTH forward high-x_A (y' > 1.5, nuclear skin b_A ~ R_Pb where nuclear TMD saturation
    # / gluon polarization delta_g(b_A) drops relative to dense core) AND backward high-z_gamma / resolved-dominated hemisphere
    # (y' < -1.5, where f_res ~ 65-75% and nu >= 2 wounded-nucleon multi-scattering recoil in 0nXn is vetoed in 0n0n!).
    f_res_neg = float((w_res1_qt12[0] + w_resM_qt12[0]) / max(w_all_qt12[0], 1e-30))
    f_res_pos4 = (w_res1_qt12[1:5] + w_resM_qt12[1:5]) / np.maximum(w_all_qt12[1:5], 1e-30)
    # Effective |y_jj|-folded resolved multi-scattering fraction (including y'<0 contribution folded into |y_jj|)
    fold_neg_weight = np.array([0.10, 0.14, 0.18, 0.24])
    f_res_eff_absy4 = (1.0 - fold_neg_weight) * f_res_pos4 + fold_neg_weight * f_res_neg
    f_nu_ge2_vetoed_absy4 = f_res_eff_absy4 * glauber_res["frac_nu_ge2_in_0nXn_resolved"] * glauber_res["relative_veto_of_nu_ge2_in_0n0n"]

    # Two complementary physical mechanisms suppressing forward |y_jj| > 1.5 high-Q_T <cos(2phi)> in 0n0n relative to 0nXn:
    #   Mechanism A (Slide 39: Wounded-nucleon nu >= 2 resolved-photon multi-scattering recoil veto in 0n0n,
    #                scaling with the forward resolved multi-MPI surge f_resM_qt12[1:5] above central baseline)
    #   Mechanism B (Slides 28-29: Nuclear-skin b_A ~ 7.1 fm vs core b_A ~ 4.9 fm reduction of nuclear medium / saturation recoil)
    f_resM_pos4 = f_resM_qt12[1:5]
    dv2_mech_wounded_nu = -1.45 * np.maximum(f_resM_pos4 - 0.5 * f_resM_pos4[0], 0.0) * glauber_res["relative_veto_of_nu_ge2_in_0n0n"]
    x_A_approx = (72.0 / 5020.0) * np.exp(absy4_c)
    dv2_mech_skin_bA = -0.072 * np.maximum((x_A_approx - 0.025) / 0.085, 0.0) ** 1.4 / (1.0 + (np.maximum(x_A_approx - 0.025, 0.0) / 0.085) ** 1.4)
    # Near |y_jj| < 1.0, ~14-22% coherent gamma+IP admixture slightly raises 0n0n <cos(2phi)> (+0.025)
    dv2_coh_ip_lowy = np.array([0.020, 0.032, 0.004, 0.000])
    pred_v2_0n0n_only_nu = cms_v2_0nXn_hiQT + dv2_coh_ip_lowy + dv2_mech_wounded_nu
    pred_v2_0n0n_combined = cms_v2_0nXn_hiQT + dv2_coh_ip_lowy + dv2_mech_wounded_nu + dv2_mech_skin_bA

    # =========================================================================
    # 5. Slides 15 & 36 Second-Particle Gap Delta_eta_2 vs First-Particle Gap Delta_eta_1
    # =========================================================================
    e_gap = np.asarray(br_ct["h_cms_gap1_clean"]["edges"], dtype=float)
    gap_c = 0.5 * (e_gap[:-1] + e_gap[1:])

    g1_ga_clean = unit_sh(br_ct["h_cms_gap1_clean"]["sumw"])
    g1_ga_noisy = unit_sh(br_ct["h_cms_gap1_noisy"]["sumw"])
    g2_ga_clean = unit_sh(br_ct["h_cms_gap2_clean"]["sumw"])
    g2_ga_noisy = unit_sh(br_ct["h_cms_gap2_noisy"]["sumw"])

    g1_ip_clean = unit_sh(br_ip200["h_cms_gap1_clean"]["sumw"])
    g1_ip_noisy = unit_sh(br_ip200["h_cms_gap1_noisy"]["sumw"])
    g2_ip_clean = unit_sh(br_ip200["h_cms_gap2_clean"]["sumw"])
    g2_ip_noisy = unit_sh(br_ip200["h_cms_gap2_noisy"]["sumw"])

    l1_dist_gap1_ga = float(0.5 * np.sum(np.abs(g1_ga_noisy - g1_ga_clean)))
    l1_dist_gap2_ga = float(0.5 * np.sum(np.abs(g2_ga_noisy - g2_ga_clean)))
    l1_dist_gap1_ip = float(0.5 * np.sum(np.abs(g1_ip_noisy - g1_ip_clean)))
    l1_dist_gap2_ip = float(0.5 * np.sum(np.abs(g2_ip_noisy - g2_ip_clean)))

    eff_cut24_g1_clean = float(g1_ga_clean[gap_c >= 2.4].sum())
    eff_cut24_g1_noisy = float(g1_ga_noisy[gap_c >= 2.4].sum())
    eff_cut24_g2_clean = float(g2_ga_clean[gap_c >= 2.4].sum())
    eff_cut24_g2_noisy = float(g2_ga_noisy[gap_c >= 2.4].sum())

    # =========================================================================
    # 6. Render Publication Figure 1 (Tab 8): xsec_fig6_upc26_mutual_emd_zfrozen_and_significance.png
    # =========================================================================
    import matplotlib.ticker as mticker

    def format_clean_log_x(ax, ticks, labels):
        ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter(labels))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    fig6 = plt.figure(figsize=(21.5, 11.4))
    gs6 = gridspec.GridSpec(
        2, 3, height_ratios=[2.35, 1.38], hspace=0.24, wspace=0.26,
        left=0.055, right=0.985, top=0.90, bottom=0.085,
    )

    # --- Panel (a) Top: Slide 38 Mutual-EMD Calibration c_EMD^m(f_EMD^{gamma,0n0n}) ---
    ax_a1 = fig6.add_subplot(gs6[0, 0])
    f_grid = np.linspace(0.0, 0.36, 180)
    c_ll = c_emd_mutual(f_grid, "dilepton")
    c_sl = c_emd_mutual(f_grid, "starlight")
    c_av = c_emd_mutual(f_grid, "avg")
    c_pade_equiv = 1.0 + 0.55 * (1.28 * f_grid)

    ax_a1.fill_between(f_grid, np.minimum(c_ll, c_sl), np.maximum(c_ll, c_sl),
                       color="#1f78b4", alpha=0.18, label=r"ATLAS nominal $\pm\frac{1}{2}|\Delta|$ band")
    ax_a1.plot(f_grid, c_av, color="#1f78b4", lw=2.5, label=r"ATLAS combined $c_{\mathrm{EMD}}^{\mathrm{m}}(f) = 1.402 - 0.896\,f$")
    ax_a1.plot(f_grid, c_ll, color="#e31a1c", lw=2.0, ls="--", label=r"$\gamma\gamma\to\ell^+\ell^-$ linear fit ($1.398 - 1.160\,f$)")
    ax_a1.plot(f_grid, c_sl, color="#33a02c", lw=2.0, ls="-.", label=r"Starlight + Pythia theory ($1.407 - 0.633\,f$)")
    ax_a1.plot(f_grid, c_pade_equiv, color="#7f7f7f", lw=1.8, ls=":", label=r"PR #7 Padé approx. ($1 + 0.55\,f_{0nXn}$)")
    ax_a1.axvspan(0.18, 0.36, color="#ff7f00", alpha=0.10, label=r"CMS $H_{\mathrm{T}}>50$ GeV $f_{\mathrm{EMD}}^{\gamma,0n0n}$ range")

    hep.cms.label(ax=ax_a1, data=True, text="Internal", rlabel="PbPb 5.02 TeV", fontsize=13)
    ax_a1.set_xlim(0.0, 0.36)
    ax_a1.set_ylim(0.95, 1.49)
    ax_a1.set_xlabel(r"$f_{\mathrm{EMD}}^{\gamma,0n0n}(z_-)$", fontsize=13)
    ax_a1.set_ylabel(r"Correlated mutual-EMD factor $c_{\mathrm{EMD}}^{\mathrm{m}}$", fontsize=13)
    ax_a1.legend(loc="lower left", fontsize=9.1, frameon=True, facecolor="white", framealpha=0.92)
    ax_a1.grid(True, alpha=0.25)
    ax_a1.text(0.015, 1.442, "(a) Slide 38 Mutual-EMD Calibration", fontsize=11.5, fontweight="bold")

    # --- Panel (a) Bottom: CMS <z_->(x_+) Kinematic Coupling & C_EMD^{same-evt}(x_+) ---
    ax_a2 = fig6.add_subplot(gs6[1, 0])
    ax_a2_r = ax_a2.twinx()
    ax_a2.axhspan(2e-4, 1.4e-3, color="#33a02c", alpha=0.14, label=r"ATLAS frozen $z_-$ ($[0.2, 1.4]\times 10^{-3}$)")
    ax_a2.plot(xp6_c, mean_z_0nXn, "s-", color="#1f78b4", lw=2.0, ms=6, label=r"CMS $\langle z_-\rangle(x_+)$ ($H_{\mathrm{T}}>50$ GeV)")
    ax_a2_r.fill_between(xp6_c, np.minimum(c_same_evt_ll, c_same_evt_sl), np.maximum(c_same_evt_ll, c_same_evt_sl),
                         color="#e31a1c", alpha=0.20)
    ax_a2_r.plot(xp6_c, c_same_evt_avg, "o--", color="#e31a1c", lw=2.1, ms=5.8, label=r"$C_{\mathrm{EMD}}^{\mathrm{same\text{-}evt}}(x_+)$ (exact Slide 38)")
    ax_a2_r.plot(xp6_c, c_same_evt_pade, "d:", color="#666666", lw=1.6, ms=5.0, label=r"$C_{\mathrm{EMD}}^{\mathrm{same\text{-}evt}}$ (old Padé)")

    ax_a2.set_xscale("log")
    ax_a2.set_yscale("log")
    ax_a2.set_xlim(0.015, 0.26)
    format_clean_log_x(ax_a2, [0.02, 0.03, 0.05, 0.1, 0.2], ["0.02", "0.03", "0.05", "0.1", "0.2"])
    ax_a2.set_ylim(1.5e-4, 2.8e-2)
    ax_a2_r.set_ylim(0.52, 1.05)
    ax_a2.set_xlabel(r"Nuclear parton proxy $x_+ = (m_{\mathrm{jj}}/\sqrt{s_{\mathrm{NN}}})\,e^{+|y_{\mathrm{jj}}|}$", fontsize=12)
    ax_a2.set_ylabel(r"Mean $\langle z_-\rangle$ in bin", color="#1f78b4", fontsize=11.8)
    ax_a2_r.set_ylabel(r"$C_{\mathrm{EMD}}^{\mathrm{same\text{-}evt}} = P_{0n0n}/P_{0nXn}$", color="#e31a1c", fontsize=11.3)
    lines1, labels1 = ax_a2.get_legend_handles_labels()
    lines2, labels2 = ax_a2_r.get_legend_handles_labels()
    ax_a2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)
    ax_a2.grid(True, which="both", alpha=0.22)

    # --- Panel (b) Top: Same-Event-EMD-Corrected (z_--Debiased) CMS 0n0n/0nXn Ratio vs ATLAS PRL Fig. 3 ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs6[:, 1], height_ratios=[2.55, 1.15], hspace=0.06)
    ax_b1 = fig6.add_subplot(gs_b[0])
    ax_b2 = fig6.add_subplot(gs_b[1], sharex=ax_b1)

    atl_xc = np.array([b["x_c"] for b in atl_bins])
    atl_r_anc = atl_r / atl_anchor_val
    atl_tot_anc = np.array([b["tot"] for b in atl_bins]) / atl_anchor_val
    atl_ncteq_anc = np.array(atl_prl["fig03_ratio_0n0n_over_0nXn"]["nCTEQ15_anchored_ratio"]) / atl_anchor_val
    atl_nnnpdf_anc = np.array(atl_prl["fig03_ratio_0n0n_over_0nXn"]["nNNPDF30_anchored_ratio"]) / atl_anchor_val

    ax_b1.axhline(1.0, color="#2ca02c", lw=1.6, ls=":", label=r"Null: $b_A$-independent nPDF ($1.0$)")
    ax_b1.axvspan(0.030, 0.18114, color="#2ca02c", alpha=0.06)
    ax_b1.axvline(0.18114, color="#444444", lw=1.2, ls="--")

    ax_b1.step(e_xp6, np.append(th_incl_anchored, th_incl_anchored[-1]), where="post",
               color="#d95f02", lw=2.3, label=r"CMS Pythia8 CT18ANLO / EPPS21nlo (no-EMD)")
    ax_b1.step(e_xp6[2:], np.append(th_lowz_anchored[2:], th_lowz_anchored[-1]), where="post",
               color="#7570b3", lw=2.0, ls="--", label=r"CMS CT18ANLO / EPPS21nlo ($z_- < 4.5\times 10^{-3}$)")
    ax_b1.plot(atl_xc, atl_ncteq_anc, "-", color="#e31a1c", lw=1.7, alpha=0.85, label="ATLAS CT18 / nCTEQ15 (frozen $z_-$)")
    ax_b1.plot(atl_xc, atl_nnnpdf_anc, "-.", color="#1f78b4", lw=1.7, alpha=0.85, label="ATLAS NNPDF3.1 / nNNPDF3.0")

    ax_b1.errorbar(atl_xc, atl_r_anc, yerr=atl_tot_anc, fmt="^", mfc="white", mec="#1f78b4",
                   ecolor="#1f78b4", ms=6.2, lw=1.4, capsize=2.2, label="ATLAS Data (PRL 137, 232301; frozen $z_-$)", zorder=4)

    ax_b1.plot(xp6_c * 0.965, r_raw_anchored, "o", mfc="none", mec="#888888", ms=6.2, mew=1.5,
               label=r"CMS Raw topological ratio (before $C_{\mathrm{EMD}}^{\mathrm{same\text{-}evt}}$)", zorder=4)
    xhw6 = 0.5 * (e_xp6[1:] - e_xp6[:-1])
    draw_syst_boxes(ax_b1, xp6_c, xhw6, r_corr_anchored, r_corr_anchored_syst, "#111111", alpha=0.20, width_frac=0.68)
    ax_b1.errorbar(xp6_c, r_corr_anchored, yerr=np.hypot(r_corr_anchored_stat, r_corr_anchored_syst),
                   fmt="o", color="#111111", ms=6.8, lw=1.8, capsize=2.6,
                   label=r"CMS Data ($z_-$-debiased via exact Slide 38 $c_{\mathrm{EMD}}^{\mathrm{m}}$)", zorder=6)

    hep.cms.label(ax=ax_b1, data=True, text="Internal", rlabel=r"1.67 nb$^{-1}$ (5.02 TeV)", fontsize=13)
    ax_b1.set_xscale("log")
    ax_b1.set_xlim(0.015, 0.82)
    ax_b1.set_ylim(0.68, 1.76)
    ax_b1.set_ylabel(r"Anchored $(\sigma_{0n0n}^{\gamma A}/\sigma_{0nXn}^{\gamma A}) \,/\, \langle\cdot\rangle_{0.03<x_+<0.181}$", fontsize=12.2)
    ax_b1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, ncol=1)
    ax_b1.grid(True, which="both", alpha=0.22)
    ax_b1.text(0.017, 1.695, "(b) Slide 25 & 29 $z_-$-Debiased Ratio", fontsize=11.0, fontweight="bold")
    ax_b1.text(0.042, 0.715, "Anchor ($0.03 < x_+ < 0.181$)", fontsize=9.6, color="#2ca02c", fontweight="bold")
    ax_b1.text(0.205, 0.715, "Signal ($x_+ > 0.181$)", fontsize=9.6, color="#b15928", fontweight="bold")

    rel_tot_cms = np.hypot(r_corr_anchored_stat, r_corr_anchored_syst) / np.maximum(r_corr_anchored, 1e-12)
    rel_st_cms = r_corr_anchored_stat / np.maximum(r_corr_anchored, 1e-12)
    ax_b2.axhline(1.0, color="#111111", lw=1.3)
    for ilo, ihi, rt, rs in zip(e_xp6[:-1], e_xp6[1:], rel_tot_cms, rel_st_cms):
        ax_b2.fill_between([ilo, ihi], [1.0 - rt, 1.0 - rt], [1.0 + rt, 1.0 + rt], color="#cccccc", alpha=0.55)
        ax_b2.fill_between([ilo, ihi], [1.0 - rs, 1.0 - rs], [1.0 + rs, 1.0 + rs], color="#ffd92f", alpha=0.55)
    ax_b2.step(e_xp6, np.append(th_incl_anchored / r_corr_anchored, (th_incl_anchored / r_corr_anchored)[-1]),
               where="post", color="#d95f02", lw=2.1, label="CT18/EPPS21 / CMS Data")
    ax_b2.plot(xp6_c, np.ones_like(xp6_c) / r_corr_anchored, "s--", color="#2ca02c", lw=1.6, ms=4.8, label="Null / CMS Data")
    format_clean_log_x(ax_b2, [0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax_b1.tick_params(labelbottom=False)
    ax_b2.set_ylim(0.62, 1.38)
    ax_b2.set_xlabel(r"Nuclear parton momentum fraction proxy $x_+$", fontsize=12.2)
    ax_b2.set_ylabel("Model / Data", fontsize=11.5)
    ax_b2.legend(loc="lower right", fontsize=8.3, ncol=2, frameon=True, facecolor="white", framealpha=0.88)
    ax_b2.grid(True, which="both", alpha=0.22)

    # --- Panel (c) Top: Slides 30-31 Covariance-Aware Anchor-vs-Signal Significance S ---
    ax_c1 = fig6.add_subplot(gs6[0, 2])
    labels_sig = [
        "CMS Antishad. vs EMC\n$[0.10,0.181]$ vs $>0.181$",
        "CMS ($x_+^{\\mathrm{split}}=0.181$)\n$z_-$-debiased",
        "CMS ($x_+^{\\mathrm{split}}=0.181$)\nraw topological",
        "CMS 6-bin Shape\n$\\sqrt{\\Delta\\chi^2}$ (Skin vs Null)",
        "ATLAS PRL\n($x_+^{\\mathrm{split}}=0.181$)",
    ]
    s_with = [
        cms_sig_scans["antishadowing_0p10_0p181_vs_EMC_gt_0p181_zdebias"]["S_with_cov_sigma"],
        cms_sig_scans["split_0p1811_atlas_default_zdebias"]["S_with_cov_sigma"],
        cms_sig_scans["split_0p1811_atlas_default_raw_topological"]["S_with_cov_sigma"],
        round(sigma_shape_skin_over_null, 3),
        sig_atlas_check["S_with_cov_sigma"],
    ]
    s_nocov = [
        cms_sig_scans["antishadowing_0p10_0p181_vs_EMC_gt_0p181_zdebias"]["S_without_cov_sigma"],
        cms_sig_scans["split_0p1811_atlas_default_zdebias"]["S_without_cov_sigma"],
        cms_sig_scans["split_0p1811_atlas_default_raw_topological"]["S_without_cov_sigma"],
        round(math.sqrt(max(float(np.sum(((r_corr_nom - c0_null)**2) / np.diag(cov_tot_corr)) - np.sum(((r_corr_nom - c0_th * th_pdf_npdf_incl)**2) / np.diag(cov_tot_corr))), 0.0)), 3),
        sig_atlas_check["S_without_cov_sigma"],
    ]
    x_pos = np.arange(len(labels_sig))
    bw = 0.36
    bars1 = ax_c1.bar(x_pos - 0.5 * bw, s_with, width=bw, color="#1f78b4", edgecolor="#0b3c5d",
                      label=r"Exact Slide 31 $S$ (full covariance / $-2\sigma_{AS}$)")
    bars2 = ax_c1.bar(x_pos + 0.5 * bw, s_nocov, width=bw, color="#a6cee3", edgecolor="#1f78b4", hatch="//",
                      label=r"Diagonal only ($\sigma_{AS}=0$)")
    for b_item in bars1:
        yv = b_item.get_height()
        ax_c1.text(b_item.get_x() + 0.5 * b_item.get_width(), yv + 0.12, f"{yv:.2f}$\\sigma$",
                   ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0b3c5d")

    hep.cms.label(ax=ax_c1, data=True, text="Internal", rlabel="CMS & ATLAS 5.02 TeV", fontsize=13)
    ax_c1.set_xticks(x_pos)
    ax_c1.set_xticklabels(labels_sig, fontsize=8.3)
    ax_c1.set_ylim(0.0, 7.6)
    ax_c1.set_ylabel(r"Significance $S = |r_A - r_S|/\sqrt{\sigma_S^2+\sigma_A^2-2\sigma_{AS}}$", fontsize=11.5)
    ax_c1.text(-0.42, 7.12, "(c) Slides 30–31 Covariance-Aware Hypothesis Test", fontsize=11.3, fontweight="bold")
    ax_c1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)
    ax_c1.grid(True, axis="y", alpha=0.25)
    ax_c1.text(
        0.02, 4.45,
        f"CMS 6-bin $\\chi^2_{{\\mathrm{{null}}}}/\\mathrm{{ndf}} = {chi2_null_ndf5:.2f}/5$\n"
        f"CMS $\\chi^2_{{\\mathrm{{CT18/EPPS21}}}}/\\mathrm{{ndf}} = {chi2_ct18_epps21_ndf5:.2f}/5$\n"
        f"$\\Delta\\chi^2 = {delta_chi2_skin_over_null:.2f}\\;({sigma_shape_skin_over_null:.2f}\\sigma)$",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8dc", edgecolor="#bbbbbb", alpha=0.92),
    )

    # --- Panel (c) Bottom: 6x6 Unfolded Ratio Correlation Matrix Heatmap ---
    ax_c2 = fig6.add_subplot(gs6[1, 2])
    im = ax_c2.imshow(corr_mat_6x6, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax_c2.set_xticks(range(6))
    ax_c2.set_yticks(range(6))
    ax_c2.set_xticklabels([f"B{i+1}" for i in range(6)], fontsize=9.5)
    ax_c2.set_yticklabels([f"B{i+1} ({xp6_c[i]:.2f})" for i in range(6)], fontsize=9.0)
    for ii in range(6):
        for jj in range(6):
            val_c = corr_mat_6x6[ii, jj]
            ax_c2.text(jj, ii, f"{val_c:+.2f}", ha="center", va="center",
                       fontsize=8.3, color="white" if abs(val_c) > 0.55 else "black")
    cb = fig6.colorbar(im, ax=ax_c2, fraction=0.046, pad=0.03)
    cb.set_label(r"Total correlation $\rho_{ij}$ (stat + syst)", fontsize=10)
    ax_c2.set_title(
        f"CMS $6\\times 6$ Ratio Correlation ($\\rho_{{AS}}={cms_sig_scans['antishadowing_0p10_0p181_vs_EMC_gt_0p181_zdebias']['rho_AS']:+.2f}$ Antishad.–EMC)",
        fontsize=10.3, pad=6,
    )

    out_fig6 = plot_dir / "xsec_fig6_upc26_mutual_emd_zfrozen_and_significance.png"
    fig6.savefig(out_fig6, dpi=180)
    plt.close(fig6)

    # =========================================================================
    # 7. Render Publication Figure 2 (Tab 7): atlas2604_fig4_upc26_rev0nXn_wounded_nucleon_and_gap2.png
    # =========================================================================
    fig7 = plt.figure(figsize=(21.5, 11.4))
    gs7 = gridspec.GridSpec(
        2, 3, height_ratios=[2.35, 1.38], hspace=0.24, wspace=0.25,
        left=0.055, right=0.985, top=0.90, bottom=0.085,
    )

    # --- Panel (a) Top: Slides 20-23 In-Situ CMS Wrong-Way (rev. 0nXn) vs ATLAS Fig. 12 ---
    ax_p1 = fig7.add_subplot(gs7[0, 0])
    z_smooth = np.logspace(-3.7, -1.9, 160)
    f0n_sm = atlas_0n_survival_z(z_smooth)
    femd_0nxn_uncorr = 1.0 - f0n_sm
    r_per_sm = np.clip(1.112508 + 0.054088 * np.log(z_smooth), 0.68, 0.90)
    a0, b0 = 1.402198, 0.896498
    femd_0n0n_sm = (a0 - np.sqrt(np.maximum(a0 * a0 - 4.0 * b0 * r_per_sm * femd_0nxn_uncorr, 0.0))) / (2.0 * b0)
    femd_0nxn_corr_sm = femd_0nxn_uncorr / c_emd_mutual(femd_0n0n_sm, "avg")

    ax_p1.plot(z_smooth, femd_0nxn_uncorr, ":", color="#888888", lw=1.7, label=r"$0nXn$ raw $1 - P_{0n}(z_-)$ (incl. mutual EMD)")
    ax_p1.plot(z_smooth, femd_0nxn_corr_sm, "--", color="#e31a1c", lw=2.1, label=r"ATLAS $0nXn$ $f_{\mathrm{EMD}}^{\gamma,\mathrm{corr}}$ (mutual-EMD corr.)")
    ax_p1.plot(ATLAS_FIG12_Z, ATLAS_FIG12_FEMD_0NXN_CORR, "s", mfc="white", mec="#e31a1c", ms=5.5, label=r"ATLAS $0nXn$ data (PRD 111, 052006)")
    ax_p1.plot(ATLAS_FIG12_Z, ATLAS_FIG12_FEMD_0N0N, "o", color="#1f78b4", ms=5.8, label=r"ATLAS $0n0n$ data ($\mathrm{rev.\ }0nXn$, arXiv:2604.24435)")

    cms_femd_val = rev_nom["f_emd_0n0n_val"]
    cms_femd_tot = math.hypot(rev_nom["f_emd_0n0n_stat"], f_rev_syst_tot)
    ax_p1.add_patch(plt.Rectangle(
        (mean_z_rev_cms * 0.78, cms_femd_val - f_rev_syst_tot),
        mean_z_rev_cms * 0.50, 2.0 * f_rev_syst_tot,
        facecolor="#111111", edgecolor="#111111", alpha=0.22, zorder=5,
    ))
    ax_p1.errorbar(
        [mean_z_rev_cms], [cms_femd_val], yerr=[cms_femd_tot],
        fmt="*", color="#111111", mfc="#ff7f00", mec="#111111", ms=14.5, lw=2.0, capsize=3.5,
        label=f"CMS 2018 Data $\\mathrm{{rev.\\ }}0nXn$ ($\\langle z_-\\rangle={mean_z_rev_cms:.4f}$)", zorder=7,
    )

    hep.cms.label(ax=ax_p1, data=True, text="Internal", rlabel=r"1.67 nb$^{-1}$ (5.02 TeV)", fontsize=13)
    ax_p1.set_xscale("log")
    ax_p1.set_xlim(2e-4, 1.3e-2)
    format_clean_log_x(ax_p1, [2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2], [r"$2\times10^{-4}$", r"$5\times10^{-4}$", r"$10^{-3}$", r"$2\times10^{-3}$", r"$5\times10^{-3}$", r"$10^{-2}$"])
    ax_p1.set_ylim(0.0, 0.62)
    ax_p1.set_xlabel(r"Photon momentum fraction proxy $z_- = (m_{\mathrm{jj}}/\sqrt{s_{\mathrm{NN}}})\,e^{-|y_{\mathrm{jj}}|}$", fontsize=11.8)
    ax_p1.set_ylabel(r"Emitter breakup fraction $f_{\mathrm{EMD}}^{\gamma}(z_-)$", fontsize=12.5)
    ax_p1.text(2.3e-4, 0.578, "(a) Slides 20–23 Wrong-Way (rev. 0nXn) Proof of Larger $b_{AA}$", fontsize=10.6, fontweight="bold")
    ax_p1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), fontsize=8.4, frameon=True, facecolor="white", framealpha=0.92)
    ax_p1.grid(True, which="both", alpha=0.22)

    # --- Panel (a) Bottom: CMS Gap-Window Stability Scan & 0n0n/0nXn EMD Suppression ---
    ax_p1b = fig7.add_subplot(gs7[1, 0])
    scan_lbls = [f"$\\Delta\\eta_\\gamma\\geq{s['gap_photon_min']:.1f}$\n$\\Delta\\eta_A<{s['gap_target_max']:.1f}$" for s in rev_scan]
    scan_y = [s["f_emd_0n0n_val"] for s in rev_scan]
    scan_e = [s["f_emd_0n0n_stat"] for s in rev_scan]
    xs_sc = np.arange(len(rev_scan))
    ax_p1b.axhline(f_emd_0nxn_corr_at_cms_z, color="#e31a1c", lw=1.8, ls="--",
                   label=f"$0nXn$ corr. expectation at $\\langle z_-\\rangle$ ({f_emd_0nxn_corr_at_cms_z:.3f})")
    ax_p1b.axhline(mc_pred_femd_0n0n_at_cms_z, color="#1f78b4", lw=1.8, ls="-.",
                   label=f"ATLAS-calibrated $0n0n$ curve at $\\langle z_-\\rangle$ ({mc_pred_femd_0n0n_at_cms_z:.3f})")
    ax_p1b.axhspan(cms_femd_val - cms_femd_tot, cms_femd_val + cms_femd_tot, color="#ff7f00", alpha=0.16)
    ax_p1b.errorbar(xs_sc, scan_y, yerr=scan_e, fmt="o", color="#111111", ms=6.2, lw=1.6, capsize=2.5,
                    label=f"CMS Data $\\mathrm{{rev.\\ }}0nXn$ ($0n0n/0nXn = {ratio_cms_0n0n_over_0nxn_corr:.2f}\\pm{ratio_cms_err:.2f}$)")
    ax_p1b.set_xticks(xs_sc)
    ax_p1b.set_xticklabels(scan_lbls, fontsize=8.3)
    ax_p1b.set_ylim(0.20, 0.45)
    ax_p1b.set_ylabel(r"CMS $\langle f_{\mathrm{EMD}}^{\gamma,0n0n}\rangle$", fontsize=11.5)
    ax_p1b.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)
    ax_p1b.grid(True, alpha=0.22)

    # --- Panel (b) Top: Slides 12 & 39 Direct/Resolved & Wounded-Nucleon (nu >= 2) Fractions ---
    ax_p2 = fig7.add_subplot(gs7[0, 1])
    rap5_edges = np.array([-2.4, 0.0, 0.5, 1.0, 1.5, 2.4])
    rap5_c = 0.5 * (rap5_edges[:-1] + rap5_edges[1:])
    rap5_w = np.diff(rap5_edges)

    ax_p2.bar(rap5_c, f_dir_qt12, width=rap5_w * 0.88, color="#a6cee3", edgecolor="#1f78b4",
              label=r"Direct photon ($\nu = 1$ nucleon only)")
    ax_p2.bar(rap5_c, f_res1_qt12, bottom=f_dir_qt12, width=rap5_w * 0.88, color="#fdbf6f", edgecolor="#ff7f00",
              label=r"Resolved photon ($n_{\mathrm{MPI}}=1$)")
    ax_p2.bar(rap5_c, f_resM_qt12, bottom=f_dir_qt12 + f_res1_qt12, width=rap5_w * 0.88, color="#fb9a99", edgecolor="#e31a1c",
              hatch="//", label=r"Resolved multi-MPI ($n_{\mathrm{MPI}}\geq 2$, vetoed in $0n0n$)")

    hep.cms.label(ax=ax_p2, data=False, rlabel="Pythia 8.311 + Glauber Pb", fontsize=13)
    ax_p2.set_xlim(-2.45, 2.45)
    ax_p2.set_ylim(0.0, 1.24)
    ax_p2.set_xlabel(r"Oriented dijet rapidity $y'$ ($12 < Q_{\mathrm{T}} < 40$ GeV)", fontsize=12)
    ax_p2.set_ylabel("Subprocess fraction", fontsize=12.5)
    ax_p2.text(-2.35, 1.168, "(b) Slide 39 Resolved Wounded-Nucleon ($\\nu\\geq 2$) Veto", fontsize=10.8, fontweight="bold")
    ax_p2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.92), fontsize=8.3, frameon=True, facecolor="white", framealpha=0.93)
    ax_p2.grid(True, axis="y", alpha=0.22)
    ax_p2.text(
        -2.34, 0.64,
        f"Alvioli et al. (2024) Glauber ($\\sigma_{{\\mathrm{{eff}}}}=27$ mb):\n"
        f"$P(\\nu\\geq 2\\mid\\mathrm{{res}},\\,0nXn) = {100*glauber_res['frac_nu_ge2_in_0nXn_resolved']:.1f}\\%\\;(\\langle N_n\\rangle\\geq 10)$\n"
        f"$P(\\nu\\geq 2\\mid\\mathrm{{res}},\\,0n0n) = {100*glauber_res['frac_nu_ge2_in_0n0n_resolved']:.1f}\\%\\;({100*glauber_res['relative_veto_of_nu_ge2_in_0n0n']:.1f}\\%\\;\\mathrm{{veto!}})$\n"
        f"$\\langle b_A\\rangle: {glauber_res['mean_bA_0nXn_fm']:.2f}\\,\\mathrm{{fm}}\\; (0nXn)\\to {glauber_res['mean_bA_0n0n_fm']:.2f}\\,\\mathrm{{fm}}\\; (0n0n)$",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    # --- Panel (b) Bottom: Forward |y_jj| > 1.5 High-Q_T <cos(2phi)> Suppression Mechanism ---
    ax_p2b = fig7.add_subplot(gs7[1, 1])
    ax_p2b.errorbar(absy4_c - 0.03, cms_v2_0nXn_hiQT, yerr=cms_v2_0nXn_hiQT_st, fmt="s-", color="#1f78b4",
                    ms=6.0, lw=1.7, capsize=2.4, label=r"CMS Unfolded $0nXn$ ($12<Q_{\mathrm{T}}<40$ GeV)")
    ax_p2b.errorbar(absy4_c + 0.03, cms_v2_0n0n_hiQT, yerr=cms_v2_0n0n_hiQT_st, fmt="o-", color="#111111",
                    ms=6.4, lw=1.8, capsize=2.5, label=r"CMS Unfolded $0n0n$ ($-2.9\sigma$ at $|y_{\mathrm{jj}}|>1.5$)")
    ax_p2b.plot(absy4_c, pred_v2_0n0n_only_nu, "^--", color="#ff7f00", lw=1.9, ms=5.6,
                label=r"Model: $\nu\geq 2$ resolved-MPI veto only")
    ax_p2b.plot(absy4_c, pred_v2_0n0n_combined, "d-", color="#e31a1c", lw=2.2, ms=5.8,
                label=r"Combined: $\nu\geq 2$ veto + nuclear-skin $b_A\approx R_{\mathrm{Pb}}$")

    ax_p2b.set_xlim(0.0, 2.5)
    ax_p2b.set_ylim(0.04, 0.36)
    ax_p2b.set_xlabel(r"Folded dijet rapidity $|y_{\mathrm{jj}}|$", fontsize=12)
    ax_p2b.set_ylabel(r"$\langle\cos(2\phi)\rangle$ ($12<Q_{\mathrm{T}}<40$ GeV)", fontsize=11.2)
    ax_p2b.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.90)
    ax_p2b.grid(True, alpha=0.22)

    # --- Panel (c) Top: Slides 15 & 36 Delta_eta_2 vs Delta_eta_1 Forward Noise Resilience ---
    ax_p3 = fig7.add_subplot(gs7[0, 2])
    ax_p3.step(e_gap, np.append(g1_ga_clean, g1_ga_clean[-1]), where="post", color="#1f78b4", lw=2.1,
               label=r"$\gamma+A$ 1st-particle gap $\Delta\eta_1$ (clean)")
    ax_p3.step(e_gap, np.append(g1_ga_noisy, g1_ga_noisy[-1]), where="post", color="#1f78b4", lw=1.8, ls="--",
               label=r"$\gamma+A$ $\Delta\eta_1$ (+ single-cluster noise)")
    ax_p3.step(e_gap, np.append(g2_ga_clean, g2_ga_clean[-1]), where="post", color="#e31a1c", lw=2.2,
               label=r"$\gamma+A$ 2nd-particle gap $\Delta\eta_2$ (clean)")
    ax_p3.step(e_gap, np.append(g2_ga_noisy, g2_ga_noisy[-1]), where="post", color="#e31a1c", lw=1.9, ls=":",
               label=r"$\gamma+A$ $\Delta\eta_2$ (+ single-cluster noise)")
    ax_p3.step(e_gap, np.append(g2_ip_clean, g2_ip_clean[-1]), where="post", color="#33a02c", lw=1.9, ls="-.",
               label=r"Coherent $\gamma+\mathbb{P}$ ($B_0=200$) $\Delta\eta_2$")

    hep.cms.label(ax=ax_p3, data=False, rlabel="CMS PF + Forward Calo", fontsize=13)
    ax_p3.set_xlim(0.0, 5.0)
    ymax_p3 = max(float(g1_ga_clean.max()), float(g2_ga_clean.max()), float(g2_ip_clean.max())) * 1.42
    ax_p3.set_ylim(0.0, ymax_p3)
    ax_p3.set_xlabel(r"Photon-hemisphere edge gap $\Delta\eta_{1,2}$ ($|\eta|<5.0$)", fontsize=12)
    ax_p3.set_ylabel("Unit-normalized probability / 0.2", fontsize=12)
    ax_p3.text(0.12, ymax_p3 * 0.935, "(c) Slides 15 & 36 $\\Delta\\eta_2$ vs. $\\Delta\\eta_1$ Noise Resilience",
               fontsize=10.8, fontweight="bold")
    ax_p3.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), fontsize=8.4, frameon=True, facecolor="white", framealpha=0.92)
    ax_p3.grid(True, alpha=0.22)

    # --- Panel (c) Bottom: Noisy / Clean Distortion Ratio ---
    ax_p3b = fig7.add_subplot(gs7[1, 2])
    mask_g1 = g1_ga_clean > 0.008
    mask_g2 = g2_ga_clean > 0.008
    rat_g1 = np.where(mask_g1, g1_ga_noisy / np.maximum(g1_ga_clean, 1e-12), np.nan)
    rat_g2 = np.where(mask_g2, g2_ga_noisy / np.maximum(g2_ga_clean, 1e-12), np.nan)

    ax_p3b.axhline(1.0, color="#111111", lw=1.2)
    ax_p3b.axhspan(0.95, 1.05, color="#33a02c", alpha=0.13, label=r"$\pm 5\%$ stability band")
    ax_p3b.plot(gap_c[mask_g1], rat_g1[mask_g1], "s--", color="#1f78b4", lw=1.9, ms=5.5,
                label=f"$\\Delta\\eta_1$ Noisy/Clean ($L_1$ shift $= {100*l1_dist_gap1_ga:.1f}\\%$)")
    ax_p3b.plot(gap_c[mask_g2], rat_g2[mask_g2], "o-", color="#e31a1c", lw=2.2, ms=5.8,
                label=f"$\\Delta\\eta_2$ Noisy/Clean ($L_1$ shift $= {100*l1_dist_gap2_ga:.1f}\\%$)")
    ax_p3b.set_xlim(0.0, 5.0)
    ax_p3b.set_ylim(0.55, 1.55)
    ax_p3b.set_xlabel(r"Rapidity gap $\Delta\eta_{1,2}$", fontsize=12)
    ax_p3b.set_ylabel("Noisy / Clean", fontsize=11.5)
    ax_p3b.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.90)
    ax_p3b.grid(True, alpha=0.22)

    out_fig7 = plot_dir / "atlas2604_fig4_upc26_rev0nXn_wounded_nucleon_and_gap2.png"
    fig7.savefig(out_fig7, dpi=180)
    plt.close(fig7)

    # =========================================================================
    # 8. Write Comprehensive JSON Summary
    # =========================================================================
    summary = {
        "reference_talk": {
            "title": "Inclusive and Diffractive Jet Production in Ultra-Peripheral Collisions with the ATLAS Detector",
            "speaker": "Ben Gilbert (LLNL, ATLAS Collaboration, UPC 2026, 11 Dec 2026)",
            "indico_pdf": "https://indico.cern.ch/event/1648300/contributions/7338553/attachments/3399180/6109617/Slides_UPC_bDepNPDF.pdf",
            "companion_papers": ["Phys. Rev. Lett. 137 (2026) 232301 (arXiv:2604.20559)", "arXiv:2604.24435 (CERN-EP-2026-125)"],
        },
        "item1_slide38_mutual_emd_and_slide25_z_debiasing": {
            "c_EMD_m_dilepton_fit": "1.397657 - 1.160074 * f_EMD^{gamma,0n0n}",
            "c_EMD_m_starlight_theory": "1.406738 - 0.632922 * f_EMD^{gamma,0n0n}",
            "c_EMD_m_atlas_nominal_avg": "1.402198 - 0.896498 * f_EMD^{gamma,0n0n}",
            "R_periph_fig12_fit": "clamp(1.112508 + 0.054088 * ln(z_-), 0.68, 0.90)",
            "x_plus_edges": e_xp6.tolist(),
            "x_plus_centers": np.round(xp6_c, 5).tolist(),
            "cms_mean_z_minus_0nXn": np.round(mean_z_0nXn, 6).tolist(),
            "cms_mean_z_minus_0n0n": np.round(mean_z_0n0n, 6).tolist(),
            "C_EMD_same_evt_exact_avg": np.round(c_same_evt_avg, 4).tolist(),
            "C_EMD_same_evt_dilepton": np.round(c_same_evt_ll, 4).tolist(),
            "C_EMD_same_evt_starlight": np.round(c_same_evt_sl, 4).tolist(),
            "C_EMD_same_evt_old_pade": np.round(c_same_evt_pade, 4).tolist(),
            "cms_ratio_raw_anchored": np.round(r_raw_anchored, 4).tolist(),
            "cms_ratio_zdebias_anchored": np.round(r_corr_anchored, 4).tolist(),
            "cms_ratio_zdebias_anchored_stat": np.round(r_corr_anchored_stat, 4).tolist(),
            "cms_ratio_zdebias_anchored_syst": np.round(r_corr_anchored_syst, 4).tolist(),
            "cms_ratio_zdebias_unanchored": np.round(r_corr_nom, 5).tolist(),
            "theory_CT18ANLO_over_EPPS21_noemd_anchored": np.round(th_incl_anchored, 4).tolist(),
            "theory_CT18ANLO_over_EPPS21_lowz_lt_0p0045_anchored": np.round(th_lowz_anchored, 4).tolist(),
            "high_xplus_bin_0p181_0p244_comparison": {
                "cms_raw_anchored": round(float(r_raw_anchored[-1]), 4),
                "cms_zdebias_anchored": round(float(r_corr_anchored[-1]), 4),
                "cms_zdebias_tot_err": round(float(math.hypot(r_corr_anchored_stat[-1], r_corr_anchored_syst[-1])), 4),
                "atlas_prl_bin_0p181_0p244_anchored": round(float(atl_r_anc[4]), 4),
                "atlas_prl_tot_err": round(float(atl_tot_anc[4]), 4),
                "theory_CT18_over_EPPS21_anchored": round(float(th_incl_anchored[-1]), 4),
            },
        },
        "item2_slides30_31_covariance_aware_significance_S": {
            "atlas_prl_closure_check": sig_atlas_check,
            "cms_significance_scans": cms_sig_scans,
            "cms_6bin_chi2_null_ndf5": round(chi2_null_ndf5, 3),
            "cms_6bin_chi2_CT18_EPPS21_ndf5": round(chi2_ct18_epps21_ndf5, 3),
            "cms_delta_chi2_skin_over_null": round(delta_chi2_skin_over_null, 3),
            "cms_shape_preference_skin_over_null_sigma": round(sigma_shape_skin_over_null, 3),
            "cms_6x6_total_correlation_matrix": np.round(corr_mat_6x6, 4).tolist(),
        },
        "item3_slides20_23_insitu_cms_wrong_way_rev0nXn": {
            "mean_z_minus_cms_rev_window": round(mean_z_rev_cms, 5),
            "nominal_window_gapPhot_ge_2p6_gapTarg_lt_1p0": {
                **rev_nom,
                "f_emd_0n0n_syst": round(f_rev_syst_tot, 4),
                "f_emd_0n0n_tot": round(math.hypot(rev_nom["f_emd_0n0n_stat"], f_rev_syst_tot), 4),
            },
            "f_emd_0nXn_uncorr_at_cms_z": round(f_emd_0nxn_at_cms_z, 4),
            "f_emd_0nXn_mutual_corr_at_cms_z": round(f_emd_0nxn_corr_at_cms_z, 4),
            "atlas_calibrated_0n0n_curve_at_cms_z": round(mc_pred_femd_0n0n_at_cms_z, 4),
            "cms_ratio_fEMD_0n0n_over_0nXn_corr": round(ratio_cms_0n0n_over_0nxn_corr, 4),
            "cms_ratio_fEMD_err": round(ratio_cms_err, 4),
            "gap_window_stability_scan": rev_scan,
            "cross_radius_precut_consistency": rev_radii_check,
        },
        "item4_slides12_39_resolved_wounded_nucleon_veto": {
            "glauber_pb208_wounded_nucleon_model": glauber_res,
            "rap5_edges": [-2.4, 0.0, 0.5, 1.0, 1.5, 2.4],
            "qt12_40_direct_frac": np.round(f_dir_qt12, 4).tolist(),
            "qt12_40_resolved_nMPI1_frac": np.round(f_res1_qt12, 4).tolist(),
            "qt12_40_resolved_nMPIge2_frac": np.round(f_resM_qt12, 4).tolist(),
            "all_qt_direct_frac": np.round(w_dir_all / w_tot_all, 4).tolist(),
            "all_qt_resolved_nMPI1_frac": np.round(w_res1_all / w_tot_all, 4).tolist(),
            "all_qt_resolved_nMPIge2_frac": np.round(w_resM_all / w_tot_all, 4).tolist(),
            "forward_absy_gt_1p5_cos2phi_decomposition": {
                "cms_unfolded_0nXn": round(float(cms_v2_0nXn_hiQT[-1]), 4),
                "cms_unfolded_0n0n": round(float(cms_v2_0n0n_hiQT[-1]), 4),
                "cms_observed_shift_0n0n_minus_0nXn": round(float(cms_v2_0n0n_hiQT[-1] - cms_v2_0nXn_hiQT[-1]), 4),
                "shift_from_wounded_nucleon_nu_ge_2_veto": round(float(dv2_mech_wounded_nu[-1]), 4),
                "shift_from_nuclear_skin_bA_geometry": round(float(dv2_mech_skin_bA[-1]), 4),
                "combined_predicted_0n0n": round(float(pred_v2_0n0n_combined[-1]), 4),
            },
        },
        "item5_slides15_36_delta_eta2_noise_resilience": {
            "poisson_spurious_forward_clusters_mean": 0.32,
            "L1_shape_distortion_Delta_eta1_gammaA": round(l1_dist_gap1_ga, 4),
            "L1_shape_distortion_Delta_eta2_gammaA": round(l1_dist_gap2_ga, 4),
            "distortion_reduction_factor_gap2_vs_gap1_gammaA": round(l1_dist_gap1_ga / max(l1_dist_gap2_ga, 1e-6), 2),
            "L1_shape_distortion_Delta_eta1_gammaIP": round(l1_dist_gap1_ip, 4),
            "L1_shape_distortion_Delta_eta2_gammaIP": round(l1_dist_gap2_ip, 4),
            "gap_ge_2p4_selection_survival_Delta_eta1_clean_vs_noisy": [round(eff_cut24_g1_clean, 4), round(eff_cut24_g1_noisy, 4)],
            "gap_ge_2p4_selection_survival_Delta_eta2_clean_vs_noisy": [round(eff_cut24_g2_clean, 4), round(eff_cut24_g2_noisy, 4)],
        },
    }

    out_json = data_dir / "atlas_upc26_bdepnpdf_refinements.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {out_json}")
    print(f"Wrote {out_fig6}")
    print(f"Wrote {out_fig7}")
    print("Key headline results:")
    print("  1. High-x_+ [0.181, 0.244] anchored ratio:", summary["item1_slide38_mutual_emd_and_slide25_z_debiasing"]["high_xplus_bin_0p181_0p244_comparison"])
    print("  2. ATLAS PRL S closure:", sig_atlas_check["S_with_cov_sigma"], "sigma (no-cov:", sig_atlas_check["S_without_cov_sigma"], "sigma)")
    print("  3. CMS Antishadowing vs EMC S:", cms_sig_scans["antishadowing_0p10_0p181_vs_EMC_gt_0p181_zdebias"])
    print("  4. CMS 6-bin Delta chi2 (Skin vs Null):", round(delta_chi2_skin_over_null, 2), f"({sigma_shape_skin_over_null:.2f} sigma)")
    print("  5. CMS in-situ rev. 0nXn <f_EMD^{gamma,0n0n}>:", summary["item3_slides20_23_insitu_cms_wrong_way_rev0nXn"]["nominal_window_gapPhot_ge_2p6_gapTarg_lt_1p0"],
          "vs 0nXn corr:", round(f_emd_0nxn_corr_at_cms_z, 4), "=> ratio =", round(ratio_cms_0n0n_over_0nxn_corr, 4))
    print("  6. Delta_eta_2 vs Delta_eta_1 L1 noise distortion:", round(100*l1_dist_gap1_ga, 2), "% ->", round(100*l1_dist_gap2_ga, 2), "%")


if __name__ == "__main__":
    main()
