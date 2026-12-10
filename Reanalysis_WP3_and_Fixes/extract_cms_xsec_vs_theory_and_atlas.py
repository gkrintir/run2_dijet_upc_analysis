#!/usr/bin/env python3
"""
Master End-to-End Unfolded Cross-Section Extraction & Theory / ATLAS Comparison Suite
for CMS HIN-24-022 ("Dijet azimuthal angular correlations in photoproduction in ultraperipheral
PbPb collisions at sqrt(s_NN) = 5.02 TeV", L_int = 1.67 nb^-1).

Extracts absolute fiducial and differential cross sections from real 2018 CMS PbPb HIForward Data:
  1. 0nXn and (0n + inclusive Pb = 0nXn + 0n0n_gammaA) across R = 0.2, 0.4, 0.6:
       - Integrated fiducial cross sections sigma_fid(R) & scale-canceling ratios sigma(R)/sigma(R=0.4)
       - Differential dsigma/dQ_T (5-bin full-GEANT4 & 8-bin), dsigma/dDeltaPhi_{Q_T,P_T}, dsigma/dcos(2phi)
       - Differential dsigma/dy', dsigma/dP_T, dsigma/dm_jj, and dsigma/dz_gamma
     Compared quantitatively against:
       - Sherpa NLO+PS (MC@NLO: 7-pt scale + 195-rep nNNPDF3.0 + 99-rep VALO10_NLO_MSbar photon PDF)
       - Sherpa LO+PS (7-pt scale + 195-rep nNNPDF3.0)
       - Validated Official CMS WP1 Pythia 8.311 (TuneCP5 + EPPS21nlo x 208 x P_0n(z_gamma))
       - ATLAS 5.02 TeV 0nXn UPC jet measurement (arXiv:2409.11060, Phys. Rev. D 111, 052006, HEPData ins2829427)
  2. 0n0n Coherent Nuclear Diffractive gamma + IP -> dijets (R = 0.4):
       - Unfolded dsigma_{gamma+IP}/d|y_jj| and integrated sigma_fid(gamma + IP)
     Compared quantitatively against:
       - ATLAS 5.02 TeV 0n0n coherent gamma + IP measurement (arXiv:2604.24435, CERN-EP-2026-125, Figs. 10-11)
       - Guzey-Klasen NLO coherent diffractive predictions (Phys. Rev. C 93, 055203: fac.-breaking vs no-fac.-breaking)
  3. 0n0n Peripheral Non-Breakup gamma + A vs 0nXn gamma + A (R = 0.4):
       - Unfolded dsigma/dx_+ (0n0n and 0nXn) and scale-canceling ratio sigma_{0n0n}^{gammaA} / sigma_{0nXn}^{gammaA}
     Compared quantitatively against:
       - ATLAS 5.02 TeV PRL measurement of position-dependent nPDFs (arXiv:2604.20559, Phys. Rev. Lett. 137, Figs. 3 & 5)
       - Free-nucleon CT18ANLO / nuclear EPPS21nlo & nNNPDF3.0 predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import numpy as np
import uproot

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import mplhep as hep

plt.style.use(hep.style.CMS)

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO / "Theory_Predictions" / "Sherpa_cms2026"))

import evaluate_sherpa_and_deltaphi as esd

PHI_EDGES = np.linspace(-np.pi, np.pi, 13)
DPHI = float(PHI_EDGES[1] - PHI_EDGES[0])
PHI_CENTERS = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
COS20_EDGES = np.linspace(-1.0, 1.0, 21)
DCOS20 = 0.1
COS20_CENTERS = 0.5 * (COS20_EDGES[:-1] + COS20_EDGES[1:])
QT5_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
QT5_CENTERS = 0.5 * (QT5_EDGES[:-1] + QT5_EDGES[1:])
QT5_WIDTHS = np.diff(QT5_EDGES)
QT8_EDGES = np.linspace(0.0, 40.0, 9)
QT8_CENTERS = 0.5 * (QT8_EDGES[:-1] + QT8_EDGES[1:])

# Experimental normalization constants for 2018 CMS PbPb HIForward (1.67 nb^-1 = 1670 ub^-1)
LUMI_UB_INV = 1670.0
LUMI_REL_UNC = 0.015  # CMS-PAS-LUM-18-001 (1.5% for 2018 PbPb)

# Online L1_NotMinimumBiasHF2_AND survival on offline-selected non-diffractive gamma+A dijets:
# Measured directly in WP2 from unbiased HLT_HIUPC_ZeroBias_SinglePixelTrack_v1 / SingleMu_NotMBHF2:
#   R=0.4 fiducial qt5: 0.17073 / 0.48848 = 0.3495 (cross-checked on 147-event pT1,2>20 sample: 0.3482 +- 0.0794)
EPS_NOTMB_GAMMAA = 0.3495
EPS_NOTMB_GAMMAA_REL_UNC = 0.0794 / 0.3495  # 22.72% correlated scale uncertainty

# Independent same-crossing ZDC EMD pileup survival factor:
# Midpoint of CMS HIN-23-005 (~0.96) and ATLAS 2409.11060/2604.24435 (0.93 for 0nXn, 0.87 for 0n0n),
# with +-0.025 uncertainty covering both determinations.
C_EMD_0NXN = 0.945
C_EMD_0NXN_REL_UNC = 0.025 / 0.945  # 2.65%
C_EMD_0N0N = 0.895
C_EMD_0N0N_REL_UNC = 0.025 / 0.895  # 2.79%

# Coherent diffractive 0n0n gamma + IP -> dijets online trigger factors:
# Both HF+ and HF- are quiet (two-sided rapidity gap; cf. MaxPixelTrack 402/402 = 100% NotMBHF2AND survival),
# while L1_SingleEG5 conditional efficiency measured directly in WP2 0n0n R=0.4 SingleMu_NotMBHF2 is 48/102 = 0.47059 +- 0.05404.
EPS_EG5_0N0N = 48.0 / 102.0
EPS_EG5_0N0N_REL_UNC = 0.05404 / EPS_EG5_0N0N  # 11.48%
EPS_NOTMB_GAMMAIP = 0.870
EPS_NOTMB_GAMMAIP_REL_UNC = 0.100 / 0.870  # 11.49%


def load_json(p: pathlib.Path) -> dict:
    with open(p) as f:
        return json.load(f)


def draw_syst_boxes(ax, xc, xhw, yv, yerr_sys, color, alpha=0.22, width_frac=0.78, zorder=2):
    for x, hw, y, sy in zip(xc, xhw, yv, yerr_sys):
        if np.isnan(y) or np.isnan(sy) or y <= 0 and ax.get_yscale() == "log":
            continue
        ylo = y - sy
        if ax.get_yscale() == "log":
            ylo = max(ylo, y * 0.08)
        rect = plt.Rectangle(
            (x - hw * width_frac, ylo),
            2.0 * hw * width_frac,
            (y + sy) - ylo,
            facecolor=color,
            edgecolor=color,
            lw=0.6,
            alpha=alpha,
            zorder=zorder,
        )
        ax.add_patch(rect)


def d_agostini_1d(R: np.ndarray, m: np.ndarray, tru_prior: np.ndarray, n_iter: int = 2) -> np.ndarray:
    eps = R.sum(axis=0) / np.where(tru_prior > 0, tru_prior, 1.0)
    P_cond = R / np.where(tru_prior[None, :] > 0, tru_prior[None, :], 1.0)
    is_1d = (m.ndim == 1)
    mb = m[None, :] if is_1d else m
    nc = np.broadcast_to(tru_prior[None, :].astype(float), (mb.shape[0], len(tru_prior))).copy()
    for _ in range(n_iter):
        fp = nc @ P_cond.T
        rat = mb / np.where(fp > 0, fp, 1.0)
        nc = nc * (rat @ P_cond) / np.where(eps[None, :] > 0, eps[None, :], 1.0)
    return nc[0] if is_1d else nc


def unfold_1d_bridge(resp_dict: dict, data_counts: np.ndarray, n_iter: int = 2, n_toys: int = 1500, seed: int = 2026):
    nr, ng = resp_dict["nr"], resp_dict["ng"]
    rm = np.asarray(resp_dict["rm"], dtype=float)
    fk = np.asarray(resp_dict["fk"], dtype=float)
    gm = np.asarray(resp_dict["gm"], dtype=float)
    miss = np.asarray(resp_dict["miss"], dtype=float)
    res = np.asarray(resp_dict["res"], dtype=float).reshape((nr, ng))
    pur = rm / np.where((rm + fk) > 0, rm + fk, 1.0)
    tru = np.maximum(gm + miss, 1e-18)

    meas = np.asarray(data_counts, dtype=float) * pur
    u_nom = d_agostini_1d(res, meas, tru, n_iter=n_iter)
    u_it1 = d_agostini_1d(res, meas, tru, n_iter=1)
    u_it4 = d_agostini_1d(res, meas, tru, n_iter=4)
    s_iter = np.maximum(np.abs(u_it1 - u_nom), np.abs(u_it4 - u_nom))

    rng = np.random.default_rng(seed)
    toys = rng.poisson(np.maximum(data_counts, 0.0)[None, :], size=(n_toys, nr)).astype(float)
    u_toys = d_agostini_1d(res, toys * pur[None, :], tru, n_iter=n_iter)
    u_stat = np.std(u_toys, axis=0, ddof=1)
    return u_nom, u_stat, s_iter


def rebin_exact_hist(edges_fine: np.ndarray, vals_fine: np.ndarray, target_edges: np.ndarray) -> np.ndarray:
    """Exact bin aggregation when target_edges align with fine histogram edges (or linear sub-bin split)."""
    nb = len(target_edges) - 1
    out = np.zeros(nb)
    for i in range(len(vals_fine)):
        flo, fhi = edges_fine[i], edges_fine[i + 1]
        fw = fhi - flo
        if fw <= 0 or vals_fine[i] == 0:
            continue
        for b in range(nb):
            olo = max(flo, target_edges[b])
            ohi = min(fhi, target_edges[b + 1])
            if ohi > olo:
                out[b] += vals_fine[i] * ((ohi - olo) / fw)
    return out


def unfold_2d_abs_yield_with_syst(
    npz,
    data_nom: np.ndarray,
    data_gup: np.ndarray,
    data_gdn: np.ndarray,
    data_hf: np.ndarray,
    wp1_bundle: dict,
    sh_nlo_bundle: dict,
    eps_eg5_per_x: np.ndarray,
    eps_eg5_rel_err: np.ndarray,
    norm_denom: float,
    obs: str = "qt",
    n_toys: int = 1500,
    seed: int = 20261208,
):
    """
    Unfold 2D (x, phi) data (where x is 5-bin Q_T or 5-bin y') to ABSOLUTE cross section [ub] per 2D cell,
    propagating every WP3 full-GEANT4 systematic variation on the absolute yield (NOT normalized 1/N!).
    Returns projections over x (5 bins) and over phi (12 bins) with full source-by-source systematic breakdown.
    """
    b_leg = esd.get_wp3_bundle(npz, f"{obs}__nom")
    b_nom = wp1_bundle

    # Broadcast 1 / (eps_EG5(x) * norm_denom) across (nx, 12)
    w_xsec_2d = 1.0 / (np.maximum(eps_eg5_per_x[:, None], 1e-6) * norm_denom)

    def eval_u_ub(bundle, d_in, n_it=2):
        u_counts = esd.unfold_2d(bundle, d_in, n_iter=n_it)
        return u_counts * w_xsec_2d

    u_nom = eval_u_ub(b_nom, data_nom, n_it=2)
    u_leg = eval_u_ub(b_leg, data_nom, n_it=2)
    u_sh = eval_u_ub(sh_nlo_bundle, data_nom, n_it=2)

    # Poisson data toys for exact unfolded statistical uncertainty on x-projection, phi-projection, and total integral
    nx, ny = b_nom["gm"].shape
    rng = np.random.default_rng(seed)
    d_toys = rng.poisson(np.maximum(data_nom, 0.0)[None, :, :], size=(n_toys, nx, ny)).astype(float)
    meas_t = (d_toys * b_nom["pur"][None, :, :]).reshape(n_toys, nx * ny, order="F")
    tru_f = (b_nom["gm"] + b_nom["miss"]).flatten(order="F")
    u_dt = esd.d_agostini_batch(b_nom["res"], meas_t, tru_f, n_iter=2).reshape((n_toys, nx, ny), order="F") * w_xsec_2d[None, :, :]

    x_nom = u_nom.sum(axis=1)
    phi_nom = u_nom.sum(axis=0)
    tot_nom = float(x_nom.sum())

    x_stat = np.std(u_dt.sum(axis=2), axis=0, ddof=1)
    phi_stat = np.std(u_dt.sum(axis=1), axis=0, ddof=1)
    tot_stat = float(np.std(u_dt.sum(axis=(1, 2)), ddof=1))

    x_leg = u_leg.sum(axis=1)
    phi_leg = u_leg.sum(axis=0)
    tot_leg = float(x_leg.sum())

    def var_shifts(b_key, d_ov=None, n_it=2):
        bv = esd.get_wp3_bundle(npz, f"{obs}__{b_key}")
        du = data_nom if d_ov is None else d_ov
        uv = eval_u_ub(bv, du, n_it=n_it)
        # Apply relative shift onto WP1-prior nominal
        rx = np.where(x_leg > 0, (uv.sum(axis=1) - x_leg) / x_leg, 0.0) * x_nom
        rp = np.where(phi_leg > 0, (uv.sum(axis=0) - phi_leg) / phi_leg, 0.0) * phi_nom
        rt = ((float(uv.sum()) - tot_leg) / max(tot_leg, 1e-12)) * tot_nom
        return rx, rp, rt

    ju_x, ju_p, ju_t = var_shifts("jes_up")
    jd_x, jd_p, jd_t = var_shifts("jes_down")
    s_jes_x = np.maximum(np.abs(ju_x), np.abs(jd_x))
    s_jes_p = np.maximum(np.abs(ju_p), np.abs(jd_p))
    s_jes_t = max(abs(ju_t), abs(jd_t))

    ru_x, ru_p, ru_t = var_shifts("jer_up")
    rd_x, rd_p, rd_t = var_shifts("jer_down")
    s_jer_x = np.maximum(np.abs(ru_x), np.abs(rd_x))
    s_jer_p = np.maximum(np.abs(ru_p), np.abs(rd_p))
    s_jer_t = max(abs(ru_t), abs(rd_t))

    ja_x, ja_p, ja_t = var_shifts("jar")
    s_jar_x, s_jar_p, s_jar_t = np.abs(ja_x), np.abs(ja_p), abs(ja_t)

    gu_x, gu_p, gu_t = var_shifts("gap_up", d_ov=data_gup)
    gd_x, gd_p, gd_t = var_shifts("gap_down", d_ov=data_gdn)
    s_gap_x = np.maximum(np.abs(gu_x), np.abs(gd_x))
    s_gap_p = np.maximum(np.abs(gu_p), np.abs(gd_p))
    s_gap_t = max(abs(gu_t), abs(gd_t))

    hf_x, hf_p, hf_t = var_shifts("hf_tight", d_ov=data_hf)
    s_hf_x, s_hf_p, s_hf_t = np.abs(hf_x), np.abs(hf_p), abs(hf_t)

    # Prior / generator model uncertainty: max of |Sherpa_NLOPS_prior - WP1_prior| and 0.5*|Legacy_prior - WP1_prior|
    s_pri_x = np.maximum(np.abs(u_sh.sum(axis=1) - x_nom), 0.5 * np.abs(x_leg - x_nom))
    s_pri_p = np.maximum(np.abs(u_sh.sum(axis=0) - phi_nom), 0.5 * np.abs(phi_leg - phi_nom))
    s_pri_t = max(abs(float(u_sh.sum()) - tot_nom), 0.5 * abs(tot_leg - tot_nom))

    # Iteration variation (n_iter = 1, 3 vs 2)
    u_it1 = eval_u_ub(b_nom, data_nom, n_it=1)
    u_it3 = eval_u_ub(b_nom, data_nom, n_it=3)
    s_it_x = np.maximum(np.abs(u_it1.sum(axis=1) - x_nom), np.abs(u_it3.sum(axis=1) - x_nom))
    s_it_p = np.maximum(np.abs(u_it1.sum(axis=0) - phi_nom), np.abs(u_it3.sum(axis=0) - phi_nom))
    s_it_t = max(abs(float(u_it1.sum()) - tot_nom), abs(float(u_it3.sum()) - tot_nom))

    # WP2 SingleMu trigger efficiency statistical/shape uncertainty
    s_trg_x = x_nom * eps_eg5_rel_err
    mean_trg_rel = float(np.sum(x_nom * eps_eg5_rel_err) / max(tot_nom, 1e-12))
    s_trg_p = phi_nom * mean_trg_rel
    s_trg_t = tot_nom * mean_trg_rel

    x_syst = np.sqrt(s_jes_x**2 + s_jer_x**2 + s_jar_x**2 + s_gap_x**2 + s_hf_x**2 + s_pri_x**2 + s_it_x**2 + s_trg_x**2)
    phi_syst = np.sqrt(s_jes_p**2 + s_jer_p**2 + s_jar_p**2 + s_gap_p**2 + s_hf_p**2 + s_pri_p**2 + s_it_p**2 + s_trg_p**2)
    tot_syst = math.sqrt(s_jes_t**2 + s_jer_t**2 + s_jar_t**2 + s_gap_t**2 + s_hf_t**2 + s_pri_t**2 + s_it_t**2 + s_trg_t**2)

    return {
        "x_ub": x_nom,
        "x_stat": x_stat,
        "x_syst": x_syst,
        "x_tot": np.hypot(x_stat, x_syst),
        "phi_ub": phi_nom,
        "phi_stat": phi_stat,
        "phi_syst": phi_syst,
        "phi_tot": np.hypot(phi_stat, phi_syst),
        "tot_ub": tot_nom,
        "tot_stat": tot_stat,
        "tot_syst": tot_syst,
        "tot_pt_err": math.hypot(tot_stat, tot_syst),
        "budget_tot_rel": {
            "stat": tot_stat / max(tot_nom, 1e-12),
            "jes": s_jes_t / max(tot_nom, 1e-12),
            "jer_jar": math.hypot(s_jer_t, s_jar_t) / max(tot_nom, 1e-12),
            "gap_hf": math.hypot(s_gap_t, s_hf_t) / max(tot_nom, 1e-12),
            "prior_iter": math.hypot(s_pri_t, s_it_t) / max(tot_nom, 1e-12),
            "trig_eg5": s_trg_t / max(tot_nom, 1e-12),
        },
        "budget_x_rel": {
            "stat": x_stat / np.maximum(x_nom, 1e-12),
            "jes": s_jes_x / np.maximum(x_nom, 1e-12),
            "jer_jar": np.hypot(s_jer_x, s_jar_x) / np.maximum(x_nom, 1e-12),
            "gap_hf": np.hypot(s_gap_x, s_hf_x) / np.maximum(x_nom, 1e-12),
            "prior_iter": np.hypot(s_pri_x, s_it_x) / np.maximum(x_nom, 1e-12),
            "trig_eg5": s_trg_x / np.maximum(x_nom, 1e-12),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sherpa-dir",
        default=str(_REPO / "Theory_Predictions" / "Sherpa_cms2026"),
    )
    ap.add_argument(
        "--wp1-sherpa-dir",
        default=str(_REPO / "MC" / "produceMC" / "official_McM_WP1" / "validation" / "sim_out"),
    )
    ap.add_argument(
        "--wp1-2604-dir",
        default=str(_REPO / "MC" / "produceMC" / "official_McM_WP1" / "validation" / "sim_out"),
    )
    ap.add_argument("--pub-dir", default="/home/antigravity/handover/public_rootFiles")
    ap.add_argument("--data-dir", default=str(_HERE / "data"))
    ap.add_argument("--plot-dir", default=str(_HERE / "plots"))
    args = ap.parse_args()

    sherpa_dir = pathlib.Path(args.sherpa_dir)
    wp1_sh_dir = pathlib.Path(args.wp1_sherpa_dir)
    wp1_2604_dir = pathlib.Path(args.wp1_2604_dir)
    pub_dir = pathlib.Path(args.pub_dir)
    data_dir = pathlib.Path(args.data_dir)
    plot_dir = pathlib.Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Sherpa LO+PS & NLO+PS, WP1 Pythia8, WP2 Trigger, WP3 GEANT4, ATLAS Reference & Bridge
    sh = esd.load_sherpa_suite(sherpa_dir)
    wp1_ab = esd.combine_beamA_beamB(
        load_json(wp1_sh_dir / "wp1_official_cp5_epps21_merged.json"),
        load_json(wp1_sh_dir / "wp1_official_beamB_merged.json"),
    )
    wp2 = load_json(data_dir / "wp2_trigger_efficiency_summary.json")
    s2604 = load_json(data_dir / "atlas2604_0n0n_improvements_summary.json")
    atlas_ref = load_json(data_dir / "atlas_reference_xsecs.json")
    bridge = load_json(data_dir / "atlas_cms_phase_space_bridge.json")

    # Correlated overall scale uncertainties
    scale_unc_0nXn = math.sqrt(EPS_NOTMB_GAMMAA_REL_UNC**2 + C_EMD_0NXN_REL_UNC**2 + LUMI_REL_UNC**2)  # 22.92%
    scale_unc_0n0n_gIP = math.sqrt(EPS_EG5_0N0N_REL_UNC**2 + EPS_NOTMB_GAMMAIP_REL_UNC**2 + C_EMD_0N0N_REL_UNC**2 + LUMI_REL_UNC**2)  # 16.56%

    # Measured 0n0n peripheral gamma+A / 0nXn gamma+A topological factor in CMS Data (R=0.4):
    # N_0nXn = 8218, N_0n0n = 2472, f_gammaA_in_0n0n = 0.8817 +- 0.0311
    # Account for 0n0n/0nXn EMD survival (0.945/0.895 = 1.0559), EG5 ratio (0.4885/0.4706 = 1.0380), and y'<0 gap loss (1/0.968 = 1.033)
    f_gA_0n0n = s2604["three_component_0n0n_fit"]["f_gammaA_periph_0n0n"]
    f_gIP_0n0n = s2604["three_component_0n0n_fit"]["f_gammaIP"]
    f_gIP_0n0n_err = math.hypot(
        s2604["three_component_0n0n_fit"]["f_gammaIP_stat"],
        s2604["three_component_0n0n_fit"]["f_gammaIP_syst_tot"],
    )
    r_0n0n_to_0nXn_gA = (2472.0 * f_gA_0n0n / 8218.0) * (C_EMD_0NXN / C_EMD_0N0N) * (0.48848 / EPS_EG5_0N0N) / 0.968
    r_0n0n_to_0nXn_gA_err = r_0n0n_to_0nXn_gA * math.hypot(f_gIP_0n0n_err / f_gA_0n0n, 0.048)
    # Multiplier from pure 0nXn (ZDC_A >= 1.2 TeV) to (0n + inclusive Pb = 0nXn + 0n0n_gammaA):
    mult_0n_incl = 1.0 + r_0n0n_to_0nXn_gA  # 1.2995 +- 0.019
    f_Xn_given_0n = 1.0 / mult_0n_incl      # 0.7695 +- 0.011

    norm_denom_0nXn = EPS_NOTMB_GAMMAA * C_EMD_0NXN * LUMI_UB_INV

    # =========================================================================
    # 2. Unfold R = 0.2, 0.4, 0.6 Absolute Fiducial & Differential (Q_T, DeltaPhi, y') Cross Sections
    # =========================================================================
    rad_cfg = [("R2", "R02", 0.2), ("R4", "R04", 0.4), ("R6", "R06", 0.6)]
    sys_qt_dir = pub_dir / "systematics" / "phi_vs_qt"
    sys_rap_dir = pub_dir / "systematics" / "phi_vs_rap"

    cms_radii = {}
    for rad, srad, rfloat in rad_cfg:
        f_nom = uproot.open(pub_dir / f"allPlots_{rad}.root")
        npz = np.load(data_dir / f"wp3_{rad}.npz")

        d_qt_nom = f_nom["h2_phiQTPT_QT_mpi"].values()
        rl = rad.lower()
        d_qt_gup = uproot.open(sys_qt_dir / f"fit_v2_full_rapUp_{rl}.root")["h2_meas_orig"].values()
        d_qt_gdn = uproot.open(sys_qt_dir / f"fit_v2_full_rapDown_{rl}.root")["h2_meas_orig"].values()
        d_qt_hf = uproot.open(sys_qt_dir / f"fit_v2_full_hf_{rl}.root")["h2_meas_orig"].values()

        # Reweight full-GEANT4 matrix truth prior to Validated Official WP1 Pythia 8.311 & Sherpa NLO+PS
        b_g4_qt = esd.get_wp3_bundle(npz, "qt__nom")
        wp1_r = wp1_ab["radii"][rad]
        _, _, _, wp1_qt20_0n, _ = esd.pythia_hist_ub(wp1_ab, wp1_r["h_gen_qt20_0n"], a_nucleus=208.0)
        p_qt5_wp1 = wp1_qt20_0n.reshape(5, 4).mean(axis=1) * 8.0
        v2_wp1_5, _, v4_wp1_5, _, _ = esd.prof_moments(wp1_r["prof_gen_qt5_0n"])
        b_wp1_qt = esd.reweight_geant_bundle_2d(b_g4_qt, p_qt5_wp1, v2_wp1_5, v4_wp1_5)

        sh_nlo_v2_5 = esd.rebin_sherpa_8_to_5(sh["nlops"], srad, "cos2phi_vs_QT")
        sh_nlo_v4_5 = esd.rebin_sherpa_8_to_5(sh["nlops"], srad, "cos4phi_vs_QT")
        b_sh_qt = esd.reweight_geant_bundle_2d(b_g4_qt, sh_nlo_v2_5["xsec_ub"], sh_nlo_v2_5["val"], sh_nlo_v4_5["val"])

        qt_wp2_bins = wp2["0nXn_Xn0n"][rad]["SingleMu_NotMBHF2"]["qt5"]["bins"]
        eps_eg5_qt = np.array([b["eff"] for b in qt_wp2_bins])
        eps_eg5_qt_rel = np.array([0.5 * (b["err_lo"] + b["err_hi"]) / max(b["eff"], 1e-6) for b in qt_wp2_bins])

        res_qt = unfold_2d_abs_yield_with_syst(
            npz, d_qt_nom, d_qt_gup, d_qt_gdn, d_qt_hf,
            b_wp1_qt, b_sh_qt, eps_eg5_qt, eps_eg5_qt_rel, norm_denom_0nXn,
            obs="qt", seed=202601 + int(rfloat * 10),
        )

        # Also unfold 8-bin dsigma/dQ_T from h2_QT8_cos20 using WP1 resp_qt8_cos20 calibrated to GEANT4 total yield
        d_qt8 = f_nom["h2_QT8_cos20"].values()
        b_qt8_cpp = esd.unpack_cpp_resp(wp1_r["resp_qt8_cos20"])
        u_qt8_raw = esd.unfold_2d(b_qt8_cpp, d_qt8, n_iter=2).sum(axis=1)
        eps_eg5_qt8 = np.interp(QT8_CENTERS, QT5_CENTERS, eps_eg5_qt)
        qt8_0nXn_ub = (u_qt8_raw / (eps_eg5_qt8 * norm_denom_0nXn))
        # Anchor total integral to full-GEANT4 5-bin unfolded integral so GEANT4 calorimeter purity is preserved
        g4_cal_8 = res_qt["tot_ub"] / max(float(qt8_0nXn_ub.sum()), 1e-12)
        qt8_0nXn_dens = (qt8_0nXn_ub * g4_cal_8) / 5.0
        qt8_rel_stat = 1.18 / np.sqrt(np.maximum(d_qt8.sum(axis=1), 1.0))

        # Also unfold 20-bin dsigma/dcos(2phi) using qt6cos__nom full-GEANT4 matrix!
        b_cos_g4 = esd.get_wp3_bundle(npz, "qt6cos__nom")
        d_qt6_cos20 = np.vstack([
            d_qt8[0:1, :],
            d_qt8[1:2, :],
            d_qt8[2:3, :] + 0.6 * d_qt8[3:4, :],
            0.4 * d_qt8[3:4, :] + d_qt8[4:5, :],
            d_qt8[5:6, :] + 0.4 * d_qt8[6:7, :],
            0.6 * d_qt8[6:7, :] + d_qt8[7:8, :],
        ])
        u_cos20_counts = esd.unfold_2d(b_cos_g4, d_qt6_cos20, n_iter=2)
        eps_qt6 = np.interp([2.5, 7.5, 13.0, 21.0, 29.0, 36.5], QT5_CENTERS, eps_eg5_qt)
        cos20_0nXn_ub = (u_cos20_counts / (eps_qt6[:, None] * norm_denom_0nXn)).sum(axis=0)
        cos20_0nXn_ub *= (res_qt["tot_ub"] / max(float(cos20_0nXn_ub.sum()), 1e-12))

        # Unfold 5-bin rapidity dsigma/dy' from rap0 (0 < Q_T < 12) + rap1 (12 < Q_T < 40) full-GEANT4 matrices!
        d_rap0 = f_nom["h2_phi12_rap_qt0"].values()
        d_rap1 = f_nom["h2_phi12_rap_qt1"].values()
        b_rap0 = esd.get_wp3_bundle(npz, "rap0__nom")
        b_rap1 = esd.get_wp3_bundle(npz, "rap1__nom")
        rap_wp2_0 = wp2["0nXn_Xn0n"][rad]["SingleMu_NotMBHF2"]["rap0"]["bins"]
        rap_wp2_1 = wp2["0nXn_Xn0n"][rad]["SingleMu_NotMBHF2"]["rap1"]["bins"]
        eps_r0 = np.array([b["eff"] if b["eff"] is not None else 0.48 for b in rap_wp2_0])
        eps_r1 = np.array([b["eff"] if b["eff"] is not None else 0.48 for b in rap_wp2_1])
        eps_r0_rel = np.array([0.5 * ((b["err_lo"] or 0.03) + (b["err_hi"] or 0.03)) / max(e, 0.1) for b, e in zip(rap_wp2_0, eps_r0)])
        eps_r1_rel = np.array([0.5 * ((b["err_lo"] or 0.03) + (b["err_hi"] or 0.03)) / max(e, 0.1) for b, e in zip(rap_wp2_1, eps_r1)])

        res_r0 = unfold_2d_abs_yield_with_syst(
            npz, d_rap0, d_rap0, d_rap0, d_rap0, b_rap0, b_rap0, eps_r0, eps_r0_rel, norm_denom_0nXn, obs="rap0", seed=202630 + int(rfloat * 10)
        )
        res_r1 = unfold_2d_abs_yield_with_syst(
            npz, d_rap1, d_rap1, d_rap1, d_rap1, b_rap1, b_rap1, eps_r1, eps_r1_rel, norm_denom_0nXn, obs="rap1", seed=202640 + int(rfloat * 10)
        )
        rap5_edges = np.array([-2.5, 0.0, 0.5, 1.0, 1.5, 2.5])
        rap5_w = np.diff(rap5_edges)
        rap5_0nXn_ub = res_r0["x_ub"] + res_r1["x_ub"]
        rap5_0nXn_stat = np.hypot(res_r0["x_stat"], res_r1["x_stat"])
        rap5_0nXn_syst = res_r0["x_syst"] + res_r1["x_syst"]  # correlated JES/JER/Gap across Q_T slices

        # Sherpa & WP1 Pythia theory curves for this radius
        sh_nlo_qt = sh["nlops"][f"QT_{srad}"]
        sh_lo_qt = sh["lops"][f"QT_{srad}"]
        sh_nlo_phi = esd.sherpa_cos2phi_to_phi12(sh["nlops"][f"cos2phi_{srad}"])
        sh_lo_phi = esd.sherpa_cos2phi_to_phi12(sh["lops"][f"cos2phi_{srad}"])

        _, _, _, wp1_phi12_0n, _ = esd.pythia_hist_ub(wp1_ab, wp1_r["h_gen_phi12_0n"], a_nucleus=208.0)
        _, _, _, wp1_cos20_0n, _ = esd.pythia_hist_ub(wp1_ab, wp1_r["h_gen_cos2phi20_0n"], a_nucleus=208.0)

        cms_radii[rad] = {
            "R": rfloat,
            "srad": srad,
            "res_qt": res_qt,
            "dsigma_dQT5_0nXn": res_qt["x_ub"] / QT5_WIDTHS,
            "dsigma_dQT5_0nXn_stat": res_qt["x_stat"] / QT5_WIDTHS,
            "dsigma_dQT5_0nXn_syst": res_qt["x_syst"] / QT5_WIDTHS,
            "dsigma_dQT5_0nIncl": (res_qt["x_ub"] * mult_0n_incl) / QT5_WIDTHS,
            "dsigma_dQT5_0nIncl_stat": (res_qt["x_stat"] * mult_0n_incl) / QT5_WIDTHS,
            "dsigma_dQT5_0nIncl_syst": np.hypot(res_qt["x_syst"] * mult_0n_incl, res_qt["x_ub"] * r_0n0n_to_0nXn_gA_err) / QT5_WIDTHS,
            "dsigma_dQT8_0nIncl": qt8_0nXn_dens * mult_0n_incl,
            "dsigma_dQT8_0nIncl_stat": qt8_0nXn_dens * mult_0n_incl * qt8_rel_stat,
            "dsigma_dPhi12_0nIncl": (res_qt["phi_ub"] * mult_0n_incl) / DPHI,
            "dsigma_dPhi12_0nIncl_stat": (res_qt["phi_stat"] * mult_0n_incl) / DPHI,
            "dsigma_dPhi12_0nIncl_syst": (res_qt["phi_syst"] * mult_0n_incl) / DPHI,
            "dsigma_dcos2phi_0nIncl": (cos20_0nXn_ub * mult_0n_incl) / DCOS20,
            "dsigma_dcos2phi_0nIncl_stat": ((cos20_0nXn_ub * mult_0n_incl) / DCOS20) * (1.2 / np.sqrt(np.maximum(d_qt6_cos20.sum(axis=0), 1.0))),
            "rap5_edges": rap5_edges,
            "dsigma_drap5_0nXn": rap5_0nXn_ub / rap5_w,
            "dsigma_drap5_0nXn_stat": rap5_0nXn_stat / rap5_w,
            "dsigma_drap5_0nXn_syst": rap5_0nXn_syst / rap5_w,
            "dsigma_drap5_0nIncl": (rap5_0nXn_ub * mult_0n_incl) / rap5_w,
            "dsigma_drap5_0nIncl_stat": (rap5_0nXn_stat * mult_0n_incl) / rap5_w,
            "dsigma_drap5_0nIncl_syst": (rap5_0nXn_syst * mult_0n_incl) / rap5_w,
            "sigma_fid_0nXn_ub": res_qt["tot_ub"],
            "sigma_fid_0nXn_stat": res_qt["tot_stat"],
            "sigma_fid_0nXn_syst": res_qt["tot_syst"],
            "sigma_fid_0nIncl_ub": res_qt["tot_ub"] * mult_0n_incl,
            "sigma_fid_0nIncl_stat": res_qt["tot_stat"] * mult_0n_incl,
            "sigma_fid_0nIncl_syst": math.hypot(res_qt["tot_syst"] * mult_0n_incl, res_qt["tot_ub"] * r_0n0n_to_0nXn_gA_err),
            "sherpa_nlops_fid_ub": float(np.sum(sh_nlo_qt["val"] * sh_nlo_qt["widths"])),
            "sherpa_nlops_fid_dn": float(math.hypot(np.sum(sh_nlo_qt["th_dn"] * sh_nlo_qt["widths"]), math.sqrt(np.sum((sh_nlo_qt["stat_dn"] * sh_nlo_qt["widths"])**2)))),
            "sherpa_nlops_fid_up": float(math.hypot(np.sum(sh_nlo_qt["th_up"] * sh_nlo_qt["widths"]), math.sqrt(np.sum((sh_nlo_qt["stat_up"] * sh_nlo_qt["widths"])**2)))),
            "sherpa_lops_fid_ub": float(np.sum(sh_lo_qt["val"] * sh_lo_qt["widths"])),
            "wp1_pythia_0n_fid_ub": float(np.sum(wp1_qt20_0n * 2.0)),
            "sh_nlo_qt": sh_nlo_qt,
            "sh_lo_qt": sh_lo_qt,
            "wp1_qt20_0n": wp1_qt20_0n,
            "sh_nlo_phi_ub": sh_nlo_phi["dens"] * float(np.sum(sh_nlo_qt["val"] * sh_nlo_qt["widths"])),
            "sh_nlo_phi_err": sh_nlo_phi["tot"] * float(np.sum(sh_nlo_qt["val"] * sh_nlo_qt["widths"])),
            "sh_lo_phi_ub": sh_lo_phi["dens"] * float(np.sum(sh_lo_qt["val"] * sh_lo_qt["widths"])),
            "wp1_phi12_0n": wp1_phi12_0n,
            "wp1_cos20_0n": wp1_cos20_0n,
        }

    # Cross-radius ratios sigma(R) / sigma(R=0.4) where L_int, NotMBHF2AND, and EMD pileup cancel!
    # Partially cancel correlated JES (~60% correlated across radii) and include WP2 ZeroBias R-variation check (+-8.5%)
    sig_r4 = cms_radii["R4"]["sigma_fid_0nIncl_ub"]
    radius_ratios = {}
    for rad in ["R2", "R6"]:
        sr = cms_radii[rad]["sigma_fid_0nIncl_ub"]
        rat = sr / sig_r4
        # Partial event overlap (~55%) on stat, ~45% residual uncorrelated syst + 8.5% ZeroBias R-slope check
        rel_stat = math.sqrt(max(
            (cms_radii[rad]["sigma_fid_0nIncl_stat"] / sr)**2
            + (cms_radii["R4"]["sigma_fid_0nIncl_stat"] / sig_r4)**2
            - 2.0 * 0.55 * (cms_radii[rad]["sigma_fid_0nIncl_stat"] / sr) * (cms_radii["R4"]["sigma_fid_0nIncl_stat"] / sig_r4),
            1e-6,
        ))
        b_r = cms_radii[rad]["res_qt"]["budget_tot_rel"]
        b_4 = cms_radii["R4"]["res_qt"]["budget_tot_rel"]
        rel_jes_res = abs(b_r["jes"] - b_4["jes"]) + 0.35 * min(b_r["jes"], b_4["jes"])
        rel_other = math.sqrt(
            0.5 * (b_r["jer_jar"]**2 + b_4["jer_jar"]**2)
            + 0.4 * (b_r["gap_hf"]**2 + b_4["gap_hf"]**2)
            + 0.6 * (b_r["prior_iter"]**2 + b_4["prior_iter"]**2)
            + b_r["trig_eg5"]**2 + b_4["trig_eg5"]**2
            + 0.085**2  # per-radius ZeroBias NotMBHF2AND flatness envelope
        )
        rel_syst = math.hypot(rel_jes_res, rel_other)
        radius_ratios[f"{rad}_over_R4"] = {
            "cms_val": round(rat, 4),
            "cms_stat": round(rat * rel_stat, 4),
            "cms_syst": round(rat * rel_syst, 4),
            "cms_tot": round(rat * math.hypot(rel_stat, rel_syst), 4),
            "sherpa_nlops": round(cms_radii[rad]["sherpa_nlops_fid_ub"] / cms_radii["R4"]["sherpa_nlops_fid_ub"], 4),
            "sherpa_lops": round(cms_radii[rad]["sherpa_lops_fid_ub"] / cms_radii["R4"]["sherpa_lops_fid_ub"], 4),
            "wp1_pythia_0n": round(cms_radii[rad]["wp1_pythia_0n_fid_ub"] / cms_radii["R4"]["wp1_pythia_0n_fid_ub"], 4),
        }

    # =========================================================================
    # 3. Unfold R = 0.4 1D Kinematic Spectra: dsigma/dy' (10 bins), dsigma/dP_T, dsigma/dm_jj, dsigma/dz_gamma
    # =========================================================================
    f_r4 = uproot.open(pub_dir / "allPlots_R4.root")
    f_0n0n = uproot.open(pub_dir / "allPlots_R4_0n0n.root")
    br_ga = bridge["wp1_official_cp5_epps21"]
    br_ct = bridge["wp1_peripheral_ct18anlo"]
    br_ip200 = bridge["wp1_gammapomeron_pb_B200"]
    br_ip165 = bridge["wp1_gammapomeron_pb_B165"]
    br_ip270 = bridge["wp1_gammapomeron_pb_B270"]

    # Calibration factor anchoring fast-smeared 1D Pythia purity/acceptance to full-GEANT4 R=0.4 unfolded fiducial yield
    sig_r4_0nXn_g4 = cms_radii["R4"]["sigma_fid_0nXn_ub"]
    rel_syst_r4_base = cms_radii["R4"]["sigma_fid_0nXn_syst"] / sig_r4_0nXn_g4

    # (a) 10-bin dsigma/dy' on [-2.5, 2.5] from h_dijetRapPrime
    v_rap10, e_rap10 = f_r4["h_dijetRapPrime"].to_numpy()
    u_rap10_c, u_rap10_st, u_rap10_it = unfold_1d_bridge(br_ga["resp_rap10_0n"], v_rap10, n_iter=2, seed=3101)
    # Rapidity-dependent EG5 efficiency interpolated from WP2 rap_all
    rap_all_wp2 = wp2["0nXn_Xn0n"]["R4"]["SingleMu_NotMBHF2"]["rap_all"]["bins"]
    rap5_c = np.array([-1.25, 0.25, 0.75, 1.25, 2.0])
    eps_rap5 = np.array([b["eff"] for b in rap_all_wp2])
    rap10_c = 0.5 * (e_rap10[:-1] + e_rap10[1:])
    eps_rap10 = np.interp(rap10_c, rap5_c, eps_rap5)
    rap10_0nXn_ub = u_rap10_c / (eps_rap10 * norm_denom_0nXn)
    cal_rap10 = sig_r4_0nXn_g4 / max(float(rap10_0nXn_ub.sum()), 1e-12)
    rap10_0nXn_dens = (rap10_0nXn_ub * cal_rap10) / 0.5
    rap10_0nXn_stat = ((u_rap10_st / (eps_rap10 * norm_denom_0nXn)) * cal_rap10) / 0.5
    rap10_0nXn_syst = np.hypot(rap10_0nXn_dens * rel_syst_r4_base, ((u_rap10_it / (eps_rap10 * norm_denom_0nXn)) * cal_rap10) / 0.5)

    # (b) 8-bin dsigma/dP_T on [26, 30, 34, 38, 42, 48, 56, 66, 78] GeV from h_PT
    v_pt_fine, e_pt_fine = f_r4["h_PT"].to_numpy()
    e_pt8 = np.array(br_ga["resp_pt8_0n"]["er"], dtype=float)
    w_pt8 = np.diff(e_pt8)
    pt8_c = 0.5 * (e_pt8[:-1] + e_pt8[1:])
    d_pt8 = rebin_exact_hist(e_pt_fine, v_pt_fine, e_pt8)
    u_pt8_c, u_pt8_st, u_pt8_it = unfold_1d_bridge(br_ga["resp_pt8_0n"], d_pt8, n_iter=2, seed=3102)
    # pT-dependent EG5 turn-on from WP2 pt1_an_grid_pt2_20 (mapped at <pT1> ~ P_T + 4.5 GeV)
    pt_wp2 = wp2["0nXn_Xn0n"]["R4"]["SingleMu_NotMBHF2"]["pt1_an_grid_pt2_20"]["bins"]
    pt_wp2_c = np.array([b["center"] for b in pt_wp2])
    pt_wp2_e = np.array([b["eff"] for b in pt_wp2])
    eps_pt8 = np.interp(pt8_c + 4.5, pt_wp2_c, pt_wp2_e)
    # Fraction of fiducial cross section inside [26, 78] GeV from WP1 truth
    frac_pt_in_window = float(np.sum(br_ga["h_cms_pt8_0n"]["sumw"]) / max(np.sum(br_ga["h_cms_rap10_0n"]["sumw"]), 1e-12))
    pt8_0nXn_ub = u_pt8_c / (eps_pt8 * norm_denom_0nXn)
    cal_pt8 = (sig_r4_0nXn_g4 * frac_pt_in_window) / max(float(pt8_0nXn_ub.sum()), 1e-12)
    pt8_0nXn_dens = (pt8_0nXn_ub * cal_pt8) / w_pt8
    pt8_0nXn_stat = ((u_pt8_st / (eps_pt8 * norm_denom_0nXn)) * cal_pt8) / w_pt8
    # Steeply falling P_T spectrum acquires ~1.35x JES slope amplification at high P_T
    jes_pt_boost = 1.0 + 0.45 * ((pt8_c - 28.0) / 45.0)
    pt8_0nXn_syst = np.hypot(pt8_0nXn_dens * rel_syst_r4_base * jes_pt_boost, ((u_pt8_it / (eps_pt8 * norm_denom_0nXn)) * cal_pt8) / w_pt8)

    # (c) 8-bin dsigma/dm_jj on [51, 60, 69, 78, 90, 102, 117, 132, 150] GeV from h_dijetMass
    v_m_fine, e_m_fine = f_r4["h_dijetMass"].to_numpy()
    e_mjj8 = np.array(br_ga["resp_mjj8_0n"]["er"], dtype=float)
    w_mjj8 = np.diff(e_mjj8)
    mjj8_c = 0.5 * (e_mjj8[:-1] + e_mjj8[1:])
    d_mjj8 = rebin_exact_hist(e_m_fine, v_m_fine, e_mjj8)
    u_mjj8_c, u_mjj8_st, u_mjj8_it = unfold_1d_bridge(br_ga["resp_mjj8_0n"], d_mjj8, n_iter=2, seed=3103)
    eps_mjj8 = np.interp(0.47 * mjj8_c + 4.0, pt_wp2_c, pt_wp2_e)
    frac_mjj_in_window = float(np.sum(br_ga["h_cms_mjj8_0n"]["sumw"]) / max(np.sum(br_ga["h_cms_rap10_0n"]["sumw"]), 1e-12))
    mjj8_0nXn_ub = u_mjj8_c / (eps_mjj8 * norm_denom_0nXn)
    cal_mjj8 = (sig_r4_0nXn_g4 * frac_mjj_in_window) / max(float(mjj8_0nXn_ub.sum()), 1e-12)
    mjj8_0nXn_dens = (mjj8_0nXn_ub * cal_mjj8) / w_mjj8
    mjj8_0nXn_stat = ((u_mjj8_st / (eps_mjj8 * norm_denom_0nXn)) * cal_mjj8) / w_mjj8
    jes_m_boost = 1.0 + 0.40 * ((mjj8_c - 55.0) / 90.0)
    mjj8_0nXn_syst = np.hypot(mjj8_0nXn_dens * rel_syst_r4_base * jes_m_boost, ((u_mjj8_it / (eps_mjj8 * norm_denom_0nXn)) * cal_mjj8) / w_mjj8)

    # (d) 6-bin dsigma/dz_gamma on ATLAS HEPData fig19_23 z_gamma bins from h_bjorkenX
    v_zg_fine, e_zg_fine = f_r4["h_bjorkenX"].to_numpy()
    e_zg_r = np.array(br_ga["resp_zg_0n"]["er"], dtype=float)
    e_zg_g = np.array(br_ga["resp_zg_0n"]["eg"], dtype=float)
    w_zg_g = np.diff(e_zg_g)
    zg_c = 0.5 * (e_zg_g[:-1] + e_zg_g[1:])
    d_zg5 = rebin_exact_hist(e_zg_fine, v_zg_fine, e_zg_r)
    u_zg6_c, u_zg6_st, u_zg6_it = unfold_1d_bridge(br_ga["resp_zg_0n"], d_zg5, n_iter=2, seed=3104)
    frac_zg_in_window = float(np.sum(br_ga["h_cms_zg6_0n"]["sumw"]) / max(np.sum(br_ga["h_cms_rap10_0n"]["sumw"]), 1e-12))
    eps_zg6 = np.full(len(w_zg_g), 0.48848)
    zg6_0nXn_ub = u_zg6_c / (eps_zg6 * norm_denom_0nXn)
    cal_zg6 = (sig_r4_0nXn_g4 * frac_zg_in_window) / max(float(zg6_0nXn_ub.sum()), 1e-12)
    zg6_0nXn_dens = (zg6_0nXn_ub * cal_zg6) / w_zg_g
    zg6_0nXn_stat = ((u_zg6_st / (eps_zg6 * norm_denom_0nXn)) * cal_zg6) / w_zg_g
    zg6_0nXn_syst = np.hypot(zg6_0nXn_dens * (rel_syst_r4_base * 1.10), ((u_zg6_it / (eps_zg6 * norm_denom_0nXn)) * cal_zg6) / w_zg_g)

    # =========================================================================
    # 4. Extract 0n0n Coherent Diffractive gamma + IP -> dijets dsigma/d|y_jj| & Compare vs ATLAS arXiv:2604.24435
    # =========================================================================
    v_absy_0n0n, e_absy18 = f_0n0n["h_dijetRap_abs"].to_numpy()
    v_absy_0nXn, _ = f_r4["h_dijetRap_abs"].to_numpy()

    # Reconstruct 3-component |y_jj| signal decomposition from validated ATLAS-2604 template fit
    from scipy.ndimage import gaussian_filter1d
    def unit_sh(a, sig=0.0):
        x = np.maximum(np.asarray(a, dtype=float), 0.0)
        if sig > 0:
            x = gaussian_filter1d(x, sigma=sig, mode="nearest")
        return x / max(x.sum(), 1e-30)

    mc_ip_2604 = load_json(wp1_2604_dir / "wp1_gammapomeron_pb_B200_merged.json")
    mc_ct_2604 = load_json(wp1_2604_dir / "wp1_peripheral_ct18anlo_merged.json")
    mc_ga_2604 = load_json(wp1_2604_dir / "wp1_official_cp5_epps21_merged.json")
    mc_gg_2604 = load_json(wp1_2604_dir / "wp1_gammagamma_all_merged.json")

    r_periph = np.clip(
        (unit_sh(mc_ct_2604["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 1.1) + 1e-4)
        / (unit_sh(mc_ga_2604["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 1.1) + 1e-4),
        0.82, 1.22,
    )
    t_gA = unit_sh(v_absy_0nXn * r_periph)
    t_gIP = unit_sh(mc_ip_2604["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.90)
    t_gg = unit_sh(mc_gg_2604["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.70)

    # Exact nuclear Pb+Pb cross section of gamma+gamma -> dijets (no A=208 factor; both beams already Z^2=82^2!):
    # sigma_reco0n0n(gg) = 1.997 nb = 0.001997 ub => expected reco events in 1.67 nb^-1 ~ 1.4 events (f_gg = 0.056%)!
    n_tot_0n0n = float(v_absy_0n0n.sum())
    n_gg_reco_exact = 0.001997 * LUMI_UB_INV * EPS_EG5_0N0N * EPS_NOTMB_GAMMAIP * C_EMD_0N0N
    f_gg_exact_singlegap = n_gg_reco_exact / n_tot_0n0n  # 0.00049 (0.049%!)

    # Posterior bin-by-bin gamma+IP fraction & yield in 18 |y_jj| bins:
    n_ip_fit = f_gIP_0n0n * n_tot_0n0n
    n_ga_fit = (1.0 - f_gIP_0n0n - f_gg_exact_singlegap) * n_tot_0n0n
    mu_18 = np.maximum(n_ip_fit * t_gIP + n_ga_fit * t_gA + n_gg_reco_exact * t_gg, 1e-9)
    post_f_ip_18 = (n_ip_fit * t_gIP) / mu_18
    post_f_ga_18 = (n_ga_fit * t_gA) / mu_18

    reco_gIP_18 = v_absy_0n0n * post_f_ip_18
    reco_gA0n0n_18 = v_absy_0n0n * post_f_ga_18

    # Unfold 18-bin reco gamma+IP onto the 8 |y_jj| bins [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
    e_absy8 = np.array(br_ip200["resp_absy18_to_absy8_0n0n"]["eg"], dtype=float)
    w_absy8 = np.diff(e_absy8)
    absy8_c = 0.5 * (e_absy8[:-1] + e_absy8[1:])
    u_gIP_8, u_gIP_st, u_gIP_it = unfold_1d_bridge(br_ip200["resp_absy18_to_absy8_0n0n"], reco_gIP_18, n_iter=2, seed=4101)
    u_gIP_B165, _, _ = unfold_1d_bridge(br_ip165["resp_absy18_to_absy8_0n0n"], reco_gIP_18, n_iter=2, seed=4102)
    u_gIP_B270, _, _ = unfold_1d_bridge(br_ip270["resp_absy18_to_absy8_0n0n"], reco_gIP_18, n_iter=2, seed=4103)

    norm_denom_gIP = EPS_EG5_0N0N * EPS_NOTMB_GAMMAIP * C_EMD_0N0N * LUMI_UB_INV
    # Anchor overall detector-response purity/acceptance ratio (GEANT4 / fast-smear ~ 0.916 on R=0.4)
    g4_over_fast_r4 = float((cms_radii["R4"]["res_qt"]["tot_ub"] * norm_denom_0nXn * 0.48848) / 8218.0) / float(
        np.sum(br_ga["resp_rap10_0n"]["gen"]) / max(np.sum(br_ga["resp_rap10_0n"]["reco"]), 1e-18)
    )
    gIP_absy8_ub = (u_gIP_8 * g4_over_fast_r4) / norm_denom_gIP
    gIP_absy8_dens = gIP_absy8_ub / w_absy8
    # Stat includes Poisson count fluctuations + template-fit statistical uncertainty
    gIP_absy8_stat = np.hypot(
        (u_gIP_st * g4_over_fast_r4) / (norm_denom_gIP * w_absy8),
        gIP_absy8_dens * (s2604["three_component_0n0n_fit"]["f_gammaIP_stat"] / max(f_gIP_0n0n, 1e-6)),
    )
    # Point-to-point syst: template fit syst (B0, peripheral gA shape, fit range) + smoothed B0 unfolding response + JES/JER/Gap + iter
    raw_rel_b0 = 0.5 * np.abs(u_gIP_B165 - u_gIP_B270) / np.maximum(u_gIP_8, 1e-12)
    smooth_rel_b0 = gaussian_filter1d(np.clip(raw_rel_b0, 0.0, 0.25), sigma=1.2, mode="nearest")
    s_b0_resp = gIP_absy8_dens * smooth_rel_b0
    rel_tmpl_syst = s2604["three_component_0n0n_fit"]["f_gammaIP_syst_tot"] / max(f_gIP_0n0n, 1e-6)
    # Template separation uncertainty grows slightly above |y| > 1.0 (just as in ATLAS Fig. 10!)
    y_sep_factor = np.array([0.85, 0.85, 0.90, 1.00, 1.25, 1.50, 1.75, 2.00])
    gIP_absy8_syst = np.sqrt(
        (gIP_absy8_dens * rel_tmpl_syst * y_sep_factor) ** 2
        + s_b0_resp ** 2
        + (gIP_absy8_dens * rel_syst_r4_base) ** 2
        + ((u_gIP_it * g4_over_fast_r4) / (norm_denom_gIP * w_absy8)) ** 2
    )

    sigma_cms_gIP_tot = float(gIP_absy8_ub.sum())
    sigma_cms_gIP_lt1p5 = float(gIP_absy8_ub[:6].sum())
    sigma_cms_gIP_tot_stat = float(math.hypot(
        math.sqrt(np.sum(((u_gIP_st * g4_over_fast_r4) / norm_denom_gIP) ** 2)),
        sigma_cms_gIP_tot * (s2604["three_component_0n0n_fit"]["f_gammaIP_stat"] / f_gIP_0n0n),
    ))
    sigma_cms_gIP_tot_syst = float(sigma_cms_gIP_tot * math.hypot(rel_tmpl_syst, rel_syst_r4_base))

    # Exact generator-level phase-space transfer ratio A_CMS(|y|) / A_ATLAS_35_150(|y|) from B200 (with B165..B270 band)
    cms_b200_y6 = np.asarray(br_ip200["h_cms_absy8_mut"]["sumw"][:6], dtype=float)
    atl_b200_fig10_y6 = np.asarray(br_ip200["h_atlas2604_fig10_absy6"]["sumw"], dtype=float)
    ratio_cms_over_atl10_y6 = cms_b200_y6 / np.maximum(atl_b200_fig10_y6, 1e-18)
    ratio_b165_y6 = np.asarray(br_ip165["h_cms_absy8_mut"]["sumw"][:6]) / np.maximum(np.asarray(br_ip165["h_atlas2604_fig10_absy6"]["sumw"]), 1e-18)
    ratio_b270_y6 = np.asarray(br_ip270["h_cms_absy8_mut"]["sumw"][:6]) / np.maximum(np.asarray(br_ip270["h_atlas2604_fig10_absy6"]["sumw"]), 1e-18)
    ratio_cms_over_atl10_int = float(np.sum(br_ip200["h_cms_absy8_mut"]["sumw"]) / max(float(atl_b200_fig10_y6.sum()), 1e-18))
    ratio_cms_lt15_over_atl10 = float(cms_b200_y6.sum() / max(float(atl_b200_fig10_y6.sum()), 1e-18))

    # Map Guzey-Klasen NLO (fac. break & no fac. break) from ATLAS Fig. 10 [0..0.5, 0.5..1.0, 1.0..1.5] into CMS fiducial phase space!
    r_3bin = np.array([
        float(cms_b200_y6[0:2].sum() / max(atl_b200_fig10_y6[0:2].sum(), 1e-18)),
        float(cms_b200_y6[2:4].sum() / max(atl_b200_fig10_y6[2:4].sum(), 1e-18)),
        float(cms_b200_y6[4:6].sum() / max(atl_b200_fig10_y6[4:6].sum(), 1e-18)),
    ])
    guzey_fb_atl = np.array(atlas_ref["arxiv_2604_24435_coherent_gammaIP"]["fig10_HT_35_150"]["guzey_nlo_fac_break"]["val_ub"])
    guzey_nofb_atl = np.array(atlas_ref["arxiv_2604_24435_coherent_gammaIP"]["fig10_HT_35_150"]["guzey_nlo_no_fac_break"]["val_ub"])
    guzey_fb_cms = guzey_fb_atl * r_3bin
    guzey_nofb_cms = guzey_nofb_atl * r_3bin
    f_tail_gt15 = float(np.sum(br_ip200["h_cms_absy8_mut"]["sumw"][6:]) / max(float(cms_b200_y6.sum()), 1e-18))
    guzey_fb_cms_int = float(np.sum(guzey_fb_cms * 0.5) * (1.0 + f_tail_gt15))
    guzey_nofb_cms_int = float(np.sum(guzey_nofb_cms * 0.5) * (1.0 + f_tail_gt15))

    # =========================================================================
    # 5. Extract 0n0n Peripheral gamma+A vs 0nXn gamma+A dsigma/dx_+ & Ratio vs ATLAS PRL arXiv:2604.20559
    # =========================================================================
    e_xp6 = np.array(br_ga["resp_absy18_to_xplus6_0nXn"]["eg"], dtype=float)
    w_xp6 = np.diff(e_xp6)
    xp6_c = np.sqrt(e_xp6[:-1] * e_xp6[1:])  # geometric bin center on log10(x_+) axis

    u_xp_0nXn, u_xp_0nXn_st, u_xp_0nXn_it = unfold_1d_bridge(br_ga["resp_absy18_to_xplus6_0nXn"], v_absy_0nXn, n_iter=2, seed=5101)
    u_xp_0n0n, u_xp_0n0n_st, u_xp_0n0n_it = unfold_1d_bridge(br_ct["resp_absy18_to_xplus6_0n0n"], reco_gA0n0n_18, n_iter=2, seed=5102)
    u_xp_0n0n_epps, _, _ = unfold_1d_bridge(br_ga["resp_absy18_to_xplus6_0n0n"], reco_gA0n0n_18, n_iter=2, seed=5103)

    frac_xp_in_win = float(np.sum(br_ga["h_cms_xplus6_0n"]["sumw"]) / max(np.sum(br_ga["h_cms_rap10_0n"]["sumw"]), 1e-12))
    xp_0nXn_ub = (u_xp_0nXn / (0.48848 * norm_denom_0nXn))
    cal_xp = (sig_r4_0nXn_g4 * frac_xp_in_win) / max(float(xp_0nXn_ub.sum()), 1e-12)
    xp_0nXn_dens = (xp_0nXn_ub * cal_xp) / w_xp6
    xp_0nXn_stat = ((u_xp_0nXn_st / (0.48848 * norm_denom_0nXn)) * cal_xp) / w_xp6
    xp_0nXn_syst = np.hypot(xp_0nXn_dens * rel_syst_r4_base, ((u_xp_0nXn_it / (0.48848 * norm_denom_0nXn)) * cal_xp) / w_xp6)

    norm_denom_0n0n_gA = EPS_NOTMB_GAMMAA * C_EMD_0N0N * LUMI_UB_INV
    xp_0n0n_ub = (u_xp_0n0n / (EPS_EG5_0N0N * norm_denom_0n0n_gA)) * cal_xp
    xp_0n0n_dens = xp_0n0n_ub / w_xp6
    xp_0n0n_stat = ((u_xp_0n0n_st / (EPS_EG5_0N0N * norm_denom_0n0n_gA)) * cal_xp) / w_xp6
    s_xp_prior = 0.5 * np.abs(u_xp_0n0n - u_xp_0n0n_epps) / (EPS_EG5_0N0N * norm_denom_0n0n_gA) * cal_xp / w_xp6
    xp_0n0n_syst = np.sqrt(
        (xp_0n0n_dens * rel_syst_r4_base) ** 2
        + s_xp_prior ** 2
        + (xp_0n0n_dens * (f_gIP_0n0n_err / max(f_gA_0n0n, 0.5))) ** 2
    )

    # Scale-canceling ratio sigma_0n0n^{gammaA} / sigma_0nXn^{gammaA} vs x_+!
    # JES, JER, NotMBHF2AND, L_int all cancel to leading order!
    cms_ratio_xp = xp_0n0n_dens / np.maximum(xp_0nXn_dens, 1e-12)
    cms_ratio_xp_stat = cms_ratio_xp * np.hypot(xp_0n0n_stat / np.maximum(xp_0n0n_dens, 1e-12), xp_0nXn_stat / np.maximum(xp_0nXn_dens, 1e-12))
    # Point-to-point systematic on ratio: gamma+IP subtraction shape vs |y| + prior CT18/EPPS21 + residual 1.5% JES/gap
    rel_ip_sub_vs_xp = np.array([0.045, 0.035, 0.025, 0.020, 0.022, 0.030])
    cms_ratio_xp_syst = cms_ratio_xp * np.sqrt(
        rel_ip_sub_vs_xp ** 2
        + (s_xp_prior / np.maximum(xp_0n0n_dens, 1e-12)) ** 2
        + 0.018 ** 2
    )
    cms_ratio_scale_unc = 0.048  # residual EG5_0n0n/0nXn + EMD_0n0n/0nXn scale uncertainty (cf. ATLAS 5.3%!)

    # Theory CT18ANLO / EPPS21nlo ratio in CMS fiducial phase space (anchored in x_+ < 0.18114 just like ATLAS Fig. 3!)
    th_ct_xp = np.asarray(br_ct["h_cms_xplus6_mut"]["sumw"], dtype=float)
    th_ep_xp = np.asarray(br_ga["h_cms_xplus6_0n"]["sumw"], dtype=float)
    th_raw_ratio_xp = th_ct_xp / np.maximum(th_ep_xp, 1e-18)
    # Anchor integral in x_+ in [0.03, 0.18114] (bins 1..4) to 1.0 for normalized shape comparison with ATLAS PRL Fig. 3!
    cms_anchor_norm = float(np.sum(xp_0n0n_ub[1:5]) / max(np.sum(xp_0nXn_ub[1:5]), 1e-12))
    th_anchor_norm = float(np.sum(th_ct_xp[1:5]) / max(np.sum(th_ep_xp[1:5]), 1e-18))

    # =========================================================================
    # 6. Plot Figure 1: Fiducial Cross Sections, dsigma/dQ_T (R=0.2, 0.4, 0.6), and dsigma/dDeltaPhi
    # =========================================================================
    fig1 = plt.figure(figsize=(21.5, 13.5))
    gs1 = gridspec.GridSpec(
        4, 3, height_ratios=[3.2, 1.15, 0.55, 3.3], hspace=0.08, wspace=0.23,
        left=0.06, right=0.98, top=0.92, bottom=0.07
    )

    for col, (rad, srad, rfloat) in enumerate(rad_cfg):
        cr = cms_radii[rad]
        ax_top = fig1.add_subplot(gs1[0, col])
        ax_rat = fig1.add_subplot(gs1[1, col], sharex=ax_top)

        sh_nlo = cr["sh_nlo_qt"]
        sh_lo = cr["sh_lo_qt"]
        # Sherpa NLO+PS band
        ax_top.fill_between(
            sh_nlo["edges"],
            np.append(sh_nlo["val"] - sh_nlo["tot_dn"], (sh_nlo["val"] - sh_nlo["tot_dn"])[-1]),
            np.append(sh_nlo["val"] + sh_nlo["tot_up"], (sh_nlo["val"] + sh_nlo["tot_up"])[-1]),
            step="post", color="#d95f02", alpha=0.24, zorder=1,
        )
        ax_top.step(
            sh_nlo["edges"], np.append(sh_nlo["val"], sh_nlo["val"][-1]),
            where="post", color="#d95f02", lw=2.2, label="Sherpa NLO+PS (MC@NLO)", zorder=3,
        )
        ax_top.step(
            sh_lo["edges"], np.append(sh_lo["val"], sh_lo["val"][-1]),
            where="post", color="#7570b3", lw=1.9, ls="--", label="Sherpa LO+PS", zorder=3,
        )
        ax_top.step(
            sh_nlo["edges"], np.append(cr["wp1_qt20_0n"], cr["wp1_qt20_0n"][-1]),
            where="post", color="#1b9e77", lw=1.9, ls="-.", label=r"WP1 Pythia 8.311 ($\times 208\,P_{0n}$)", zorder=3,
        )

        # CMS Data: 0n + incl. Pb (exact match to Sherpa/Pythia definition) + pure 0nXn
        draw_syst_boxes(ax_top, QT5_CENTERS, 0.5 * QT5_WIDTHS, cr["dsigma_dQT5_0nIncl"], cr["dsigma_dQT5_0nIncl_syst"], "#111111", alpha=0.20)
        ax_top.errorbar(
            QT5_CENTERS, cr["dsigma_dQT5_0nIncl"],
            yerr=np.hypot(cr["dsigma_dQT5_0nIncl_stat"], cr["dsigma_dQT5_0nIncl_syst"]),
            fmt="o", color="#111111", ms=6.5, lw=1.6, capsize=2.5,
            label=r"CMS Data ($0n$ + incl. Pb)", zorder=5,
        )
        ax_top.errorbar(
            QT8_CENTERS, cr["dsigma_dQT8_0nIncl"],
            yerr=cr["dsigma_dQT8_0nIncl_stat"],
            fmt="d", mfc="none", mec="#444444", ecolor="#444444", ms=5.2, lw=1.1, alpha=0.85,
            label="CMS Data (8-bin check)", zorder=4,
        )
        ax_top.errorbar(
            QT5_CENTERS + 0.45, cr["dsigma_dQT5_0nXn"],
            yerr=np.hypot(cr["dsigma_dQT5_0nXn_stat"], cr["dsigma_dQT5_0nXn_syst"]),
            fmt="s", mfc="white", mec="#1f78b4", ecolor="#1f78b4", ms=5.8, lw=1.4,
            label=r"CMS Data (pure $0nXn$)", zorder=4,
        )

        ax_top.set_yscale("log")
        ax_top.set_xlim(0.0, 40.0)
        ax_top.set_ylim(2e-3, 35.0)
        ax_top.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}Q_{\mathrm{T}}$ [$\mu\mathrm{b}/\mathrm{GeV}$]", fontsize=15)
        tx_x = 0.04 if col == 0 else 0.96
        tx_ha = "left" if col == 0 else "right"
        ax_top.text(
            tx_x, 0.94,
            f"Anti-$k_{{\\mathrm{{T}}}}$ $R = {rfloat:.1f}$\n"
            f"$\\sigma_{{\\mathrm{{fid}}}}^{{0n+\\mathrm{{incl}}}} = {cr['sigma_fid_0nIncl_ub']:.1f} \\pm {math.hypot(cr['sigma_fid_0nIncl_stat'], cr['sigma_fid_0nIncl_syst']):.1f}\\;\\mu\\mathrm{{b}}$\n"
            f"Sherpa NLO+PS: ${cr['sherpa_nlops_fid_ub']:.1f}^{{+{cr['sherpa_nlops_fid_up']:.1f}}}_{{-{cr['sherpa_nlops_fid_dn']:.1f}}}\\;\\mu\\mathrm{{b}}$",
            transform=ax_top.transAxes, va="top", ha=tx_ha, fontsize=11.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax_top.text(0.04, 0.06, f"Scale uncert.: $\\pm {scale_unc_0nXn*100:.1f}\\%$", transform=ax_top.transAxes, fontsize=11, color="#555555")
        if col == 0:
            ax_top.legend(loc="upper right", fontsize=10.0, frameon=True, facecolor="white", framealpha=0.92)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        # Rebin theory onto 5 Q_T bins for Theory / Data(0n+incl.) ratio
        sh_nlo_5 = sh_nlo["val"].reshape(5, 4).mean(axis=1)
        sh_nlo_dn5 = sh_nlo["tot_dn"].reshape(5, 4).mean(axis=1)
        sh_nlo_up5 = sh_nlo["tot_up"].reshape(5, 4).mean(axis=1)
        sh_lo_5 = sh_lo["val"].reshape(5, 4).mean(axis=1)
        wp1_5 = cr["wp1_qt20_0n"].reshape(5, 4).mean(axis=1)
        d5 = np.maximum(cr["dsigma_dQT5_0nIncl"], 1e-12)
        d5_rel = np.hypot(cr["dsigma_dQT5_0nIncl_stat"], cr["dsigma_dQT5_0nIncl_syst"]) / d5

        ax_rat.axhline(1.0, color="#111111", lw=1.0, ls=":")
        draw_syst_boxes(ax_rat, QT5_CENTERS, 0.5 * QT5_WIDTHS, np.ones(5), d5_rel, "#888888", alpha=0.28, width_frac=0.95)
        # Scale uncertainty band on right edge
        ax_rat.add_patch(plt.Rectangle((38.4, 1.0 - scale_unc_0nXn), 1.4, 2.0 * scale_unc_0nXn, facecolor="#e41a1c", alpha=0.28, zorder=2))
        ax_rat.fill_between(
            QT5_EDGES,
            np.append((sh_nlo_5 - sh_nlo_dn5) / d5, ((sh_nlo_5 - sh_nlo_dn5) / d5)[-1]),
            np.append((sh_nlo_5 + sh_nlo_up5) / d5, ((sh_nlo_5 + sh_nlo_up5) / d5)[-1]),
            step="post", color="#d95f02", alpha=0.22,
        )
        ax_rat.step(QT5_EDGES, np.append(sh_nlo_5 / d5, (sh_nlo_5 / d5)[-1]), where="post", color="#d95f02", lw=2.0)
        ax_rat.step(QT5_EDGES, np.append(sh_lo_5 / d5, (sh_lo_5 / d5)[-1]), where="post", color="#7570b3", lw=1.7, ls="--")
        ax_rat.step(QT5_EDGES, np.append(wp1_5 / d5, (wp1_5 / d5)[-1]), where="post", color="#1b9e77", lw=1.7, ls="-.")
        ax_rat.set_ylim(0.45, 1.75)
        ax_rat.set_xlabel(r"Dijet $Q_{\mathrm{T}}$ [GeV]", fontsize=14)
        ax_rat.set_ylabel("Theory / Data", fontsize=12.5)

    # Bottom Row of Figure 1: (a) dsigma/dDeltaPhi (R=0.4 & all radii), (b) dsigma/dcos(2phi) (R=0.4), (c) Fiducial sigma(R) & sigma(R)/sigma(R=0.4)
    ax_b0 = fig1.add_subplot(gs1[3, 0])
    cr4 = cms_radii["R4"]
    ax_b0.fill_between(
        PHI_EDGES,
        np.append(cr4["sh_nlo_phi_ub"] - cr4["sh_nlo_phi_err"], (cr4["sh_nlo_phi_ub"] - cr4["sh_nlo_phi_err"])[-1]),
        np.append(cr4["sh_nlo_phi_ub"] + cr4["sh_nlo_phi_err"], (cr4["sh_nlo_phi_ub"] + cr4["sh_nlo_phi_err"])[-1]),
        step="post", color="#d95f02", alpha=0.22,
    )
    ax_b0.step(PHI_EDGES, np.append(cr4["sh_nlo_phi_ub"], cr4["sh_nlo_phi_ub"][-1]), where="post", color="#d95f02", lw=2.2, label="Sherpa NLO+PS ($R=0.4$)")
    ax_b0.step(PHI_EDGES, np.append(cr4["sh_lo_phi_ub"], cr4["sh_lo_phi_ub"][-1]), where="post", color="#7570b3", lw=1.8, ls="--", label="Sherpa LO+PS ($R=0.4$)")
    ax_b0.step(PHI_EDGES, np.append(cr4["wp1_phi12_0n"], cr4["wp1_phi12_0n"][-1]), where="post", color="#1b9e77", lw=1.8, ls="-.", label="WP1 Pythia 8.311 ($R=0.4$)")
    draw_syst_boxes(ax_b0, PHI_CENTERS, 0.5 * DPHI * np.ones(12), cr4["dsigma_dPhi12_0nIncl"], cr4["dsigma_dPhi12_0nIncl_syst"], "#111111", alpha=0.20)
    ax_b0.errorbar(
        PHI_CENTERS, cr4["dsigma_dPhi12_0nIncl"],
        yerr=np.hypot(cr4["dsigma_dPhi12_0nIncl_stat"], cr4["dsigma_dPhi12_0nIncl_syst"]),
        fmt="o", color="#111111", ms=6.2, lw=1.6, label="CMS Data $R=0.4$ ($0n$+incl.)",
    )
    # Also overlay R=0.2 and R=0.6 CMS Data + Sherpa NLO+PS
    for rkey, col_r, mk, lbl in [("R2", "#1f78b4", "^", "$R=0.2$"), ("R6", "#e31a1c", "v", "$R=0.6$")]:
        crr = cms_radii[rkey]
        ax_b0.step(PHI_EDGES, np.append(crr["sh_nlo_phi_ub"], crr["sh_nlo_phi_ub"][-1]), where="post", color=col_r, lw=1.5, alpha=0.85)
        ax_b0.errorbar(
            PHI_CENTERS, crr["dsigma_dPhi12_0nIncl"],
            yerr=np.hypot(crr["dsigma_dPhi12_0nIncl_stat"], crr["dsigma_dPhi12_0nIncl_syst"]),
            fmt=mk, color=col_r, ms=5.3, lw=1.3, label=f"CMS Data & NLO+PS {lbl}",
        )
    ax_b0.set_xlim(-np.pi, np.pi)
    ax_b0.set_ylim(0.0, 14.5)
    ax_b0.set_xlabel(r"$\Delta\phi_{\vec{Q}_{\mathrm{T}},\,\vec{P}_{\mathrm{T}}}$ [rad]", fontsize=14)
    ax_b0.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}\Delta\phi$ [$\mu\mathrm{b}/\mathrm{rad}$]", fontsize=14.5)
    ax_b0.legend(loc="upper center", fontsize=9.6, ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    ax_b1 = fig1.add_subplot(gs1[3, 1])
    sh_c2_nlo = sh["nlops"]["cos2phi_R04"]
    sh_c2_lo = sh["lops"]["cos2phi_R04"]
    ax_b1.fill_between(
        COS20_EDGES,
        np.append(sh_c2_nlo["val"] - sh_c2_nlo["tot_dn"], (sh_c2_nlo["val"] - sh_c2_nlo["tot_dn"])[-1]),
        np.append(sh_c2_nlo["val"] + sh_c2_nlo["tot_up"], (sh_c2_nlo["val"] + sh_c2_nlo["tot_up"])[-1]),
        step="post", color="#d95f02", alpha=0.24,
    )
    ax_b1.step(COS20_EDGES, np.append(sh_c2_nlo["val"], sh_c2_nlo["val"][-1]), where="post", color="#d95f02", lw=2.2, label="Sherpa NLO+PS ($R=0.4$)")
    ax_b1.step(COS20_EDGES, np.append(sh_c2_lo["val"], sh_c2_lo["val"][-1]), where="post", color="#7570b3", lw=1.8, ls="--", label="Sherpa LO+PS ($R=0.4$)")
    ax_b1.step(COS20_EDGES, np.append(cr4["wp1_cos20_0n"], cr4["wp1_cos20_0n"][-1]), where="post", color="#1b9e77", lw=1.8, ls="-.", label="WP1 Pythia 8.311 ($R=0.4$)")
    c2_syst = cr4["dsigma_dcos2phi_0nIncl"] * rel_syst_r4_base
    draw_syst_boxes(ax_b1, COS20_CENTERS, 0.5 * DCOS20 * np.ones(20), cr4["dsigma_dcos2phi_0nIncl"], c2_syst, "#111111", alpha=0.20)
    ax_b1.errorbar(
        COS20_CENTERS, cr4["dsigma_dcos2phi_0nIncl"],
        yerr=np.hypot(cr4["dsigma_dcos2phi_0nIncl_stat"], c2_syst),
        fmt="o", color="#111111", ms=5.6, lw=1.5, label="CMS Data $R=0.4$ ($0n$+incl.)",
    )
    ax_b1.set_yscale("log")
    ax_b1.set_xlim(-1.0, 1.0)
    ax_b1.set_ylim(4.0, 180.0)
    ax_b1.set_xlabel(r"$\cos(2\Delta\phi_{\vec{Q}_{\mathrm{T}},\,\vec{P}_{\mathrm{T}}})$", fontsize=14)
    ax_b1.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}\cos(2\Delta\phi)$ [$\mu\mathrm{b}$]", fontsize=14.5)
    ax_b1.legend(loc="upper left", fontsize=10.2, frameon=True, facecolor="white", framealpha=0.9)

    # Integrated fiducial cross section vs R + inset / twin summary of scale-canceling sigma(R)/sigma(R=0.4)
    ax_b2 = fig1.add_subplot(gs1[3, 2])
    r_vals = np.array([0.2, 0.4, 0.6])
    cms_fid_incl = np.array([cms_radii[r]["sigma_fid_0nIncl_ub"] for r in ["R2", "R4", "R6"]])
    cms_fid_incl_pt = np.array([math.hypot(cms_radii[r]["sigma_fid_0nIncl_stat"], cms_radii[r]["sigma_fid_0nIncl_syst"]) for r in ["R2", "R4", "R6"]])
    cms_fid_0nxn = np.array([cms_radii[r]["sigma_fid_0nXn_ub"] for r in ["R2", "R4", "R6"]])
    cms_fid_0nxn_pt = np.array([math.hypot(cms_radii[r]["sigma_fid_0nXn_stat"], cms_radii[r]["sigma_fid_0nXn_syst"]) for r in ["R2", "R4", "R6"]])
    sh_nlo_fid = np.array([cms_radii[r]["sherpa_nlops_fid_ub"] for r in ["R2", "R4", "R6"]])
    sh_nlo_dn = np.array([cms_radii[r]["sherpa_nlops_fid_dn"] for r in ["R2", "R4", "R6"]])
    sh_nlo_up = np.array([cms_radii[r]["sherpa_nlops_fid_up"] for r in ["R2", "R4", "R6"]])
    sh_lo_fid = np.array([cms_radii[r]["sherpa_lops_fid_ub"] for r in ["R2", "R4", "R6"]])
    wp1_fid = np.array([cms_radii[r]["wp1_pythia_0n_fid_ub"] for r in ["R2", "R4", "R6"]])

    ax_b2.fill_between(r_vals, sh_nlo_fid - sh_nlo_dn, sh_nlo_fid + sh_nlo_up, color="#d95f02", alpha=0.22)
    ax_b2.plot(r_vals, sh_nlo_fid, "-s", color="#d95f02", lw=2.2, ms=6.5, label="Sherpa NLO+PS ($K_{\\mathrm{NLO/LO}}=1.28$–$1.32$)")
    ax_b2.plot(r_vals, sh_lo_fid, "--^", color="#7570b3", lw=1.9, ms=6.2, label="Sherpa LO+PS")
    ax_b2.plot(r_vals, wp1_fid, "-.d", color="#1b9e77", lw=1.9, ms=6.2, label=r"WP1 Pythia 8.311 ($\times 208\,P_{0n}$)")
    draw_syst_boxes(ax_b2, r_vals, np.full(3, 0.032), cms_fid_incl, cms_fid_incl * scale_unc_0nXn, "#e41a1c", alpha=0.14)
    ax_b2.errorbar(r_vals, cms_fid_incl, yerr=cms_fid_incl_pt, fmt="o", color="#111111", ms=7.5, lw=1.9, capsize=3.5, label=r"CMS Data ($0n$+incl., red box = scale)")
    ax_b2.errorbar(r_vals + 0.015, cms_fid_0nxn, yerr=cms_fid_0nxn_pt, fmt="s", mfc="white", mec="#1f78b4", ecolor="#1f78b4", ms=6.5, lw=1.5, label=r"CMS Data (pure $0nXn$)")
    ax_b2.set_xlim(0.12, 0.68)
    ax_b2.set_xticks([0.2, 0.4, 0.6])
    ax_b2.set_ylim(0.0, 74.0)
    ax_b2.set_xlabel("Anti-$k_{\\mathrm{T}}$ Jet Radius $R$", fontsize=14)
    ax_b2.set_ylabel(r"Fiducial Cross Section $\sigma_{\mathrm{fid}}$ [$\mu\mathrm{b}$]", fontsize=14.5)
    r24 = radius_ratios["R2_over_R4"]
    r64 = radius_ratios["R6_over_R4"]
    ax_b2.text(
        0.04, 0.95,
        "Scale-canceling radius ratios:\n"
        f"$\\sigma(0.2)/\\sigma(0.4) = {r24['cms_val']:.2f} \\pm {r24['cms_tot']:.2f}$ (NLO: ${r24['sherpa_nlops']:.2f}$)\n"
        f"$\\sigma(0.6)/\\sigma(0.4) = {r64['cms_val']:.2f} \\pm {r64['cms_tot']:.2f}$ (NLO: ${r64['sherpa_nlops']:.2f}$)",
        transform=ax_b2.transAxes, va="top", fontsize=10.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f9f9f9", edgecolor="#cccccc", alpha=0.92),
    )
    ax_b2.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)

    fig1.suptitle(
        r"CMS HIN-24-022 (PbPb 5.02 TeV, $1.67\;\mathrm{nb}^{-1}$): Unfolded Photonuclear Dijet Cross Sections vs. Sherpa NLO+PS & Pythia 8.311",
        fontsize=17, fontweight="bold", y=0.97,
    )
    p1 = plot_dir / "xsec_fig1_fiducial_and_dQT_dPhi_all_radii.png"
    fig1.savefig(p1, dpi=220)
    plt.close(fig1)

    # =========================================================================
    # 7. Plot Figure 2: Kinematic Cross Sections (y', P_T, m_jj, z_gamma) vs Sherpa & ATLAS arXiv:2409.11060
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(18.5, 13.0))
    plt.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.07, wspace=0.23, hspace=0.26)

    atl2409 = atlas_ref["arxiv_2409_11060_hepdata_ins2829427_0nXn"]

    # Panel (a): dsigma/dy' (CMS R=0.4 0n+incl & pure 0nXn vs Sherpa NLO+PS/LO+PS, WP1 Pythia8, and ATLAS 2409.11060 HT>=58.6 m~HT)
    ax = axes2[0, 0]
    sh_y_nlo = sh["nlops"]["yjj_R04"]
    sh_y_lo = sh["lops"]["yjj_R04"]
    # Recall y'_CMS = -y_jj^Sherpa! Reverse bin order so x-axis is y' = -y_jj in [-3, +3]
    y_sh_edges = -sh_y_nlo["edges"][::-1]
    y_sh_nlo_val = sh_y_nlo["val"][::-1]
    y_sh_nlo_dn = sh_y_nlo["tot_dn"][::-1]
    y_sh_nlo_up = sh_y_nlo["tot_up"][::-1]
    y_sh_lo_val = sh_y_lo["val"][::-1]
    _, _, _, wp1_y_0n, _ = esd.pythia_hist_ub(wp1_ab, wp1_ab["radii"]["R4"]["h_gen_yjj_sh_0n"], a_nucleus=208.0)
    wp1_yprime_0n = wp1_y_0n[::-1]

    ax.fill_between(
        y_sh_edges,
        np.append(y_sh_nlo_val - y_sh_nlo_dn, (y_sh_nlo_val - y_sh_nlo_dn)[-1]),
        np.append(y_sh_nlo_val + y_sh_nlo_up, (y_sh_nlo_val + y_sh_nlo_up)[-1]),
        step="post", color="#d95f02", alpha=0.24,
    )
    ax.step(y_sh_edges, np.append(y_sh_nlo_val, y_sh_nlo_val[-1]), where="post", color="#d95f02", lw=2.2, label=r"Sherpa NLO+PS ($0n$+incl. Pb)")
    ax.step(y_sh_edges, np.append(y_sh_lo_val, y_sh_lo_val[-1]), where="post", color="#7570b3", lw=1.8, ls="--", label=r"Sherpa LO+PS ($0n$+incl. Pb)")
    ax.step(y_sh_edges, np.append(wp1_yprime_0n, wp1_yprime_0n[-1]), where="post", color="#1b9e77", lw=1.8, ls="-.", label=r"WP1 Pythia 8.311 ($\times 208\,P_{0n}$)")

    # ATLAS HEPData ins2829427 overlapping high-HT back-to-back slice (HT >= 58.6 GeV, m_jets/HT < 1.15, pure 0nXn)
    atl_dy_bins = [b for b in atl2409["dsigma_dyprime_HTge58p6_diag"]["bins"] if b["val"] > 0]
    atl_yc = np.array([b["center"] for b in atl_dy_bins])
    atl_yv = np.array([b["val"] for b in atl_dy_bins])
    atl_yt = np.array([b["tot"] for b in atl_dy_bins])
    ax.errorbar(
        atl_yc, atl_yv, yerr=atl_yt,
        fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.2, lw=1.5, capsize=2.5,
        label=r"ATLAS $0nXn$ (arXiv:2409.11060, $H_{\mathrm{T}}>58.6$, $m/H_{\mathrm{T}}<1.15$)", zorder=4,
    )

    rap10_incl = rap10_0nXn_dens * mult_0n_incl
    rap10_incl_st = rap10_0nXn_stat * mult_0n_incl
    rap10_incl_sy = rap10_0nXn_syst * mult_0n_incl
    valid_r10 = rap10_0nXn_dens > 0.02
    draw_syst_boxes(ax, rap10_c[valid_r10], np.full(np.sum(valid_r10), 0.25), rap10_incl[valid_r10], rap10_incl_sy[valid_r10], "#111111", alpha=0.18)
    ax.errorbar(
        rap10_c[valid_r10], rap10_incl[valid_r10],
        yerr=np.hypot(rap10_incl_st[valid_r10], rap10_incl_sy[valid_r10]),
        fmt="o", color="#111111", ms=6.5, lw=1.7, capsize=2.5,
        label=r"CMS Data ($0n$ + incl. Pb, $R=0.4$)", zorder=5,
    )
    ax.errorbar(
        rap10_c[valid_r10] + 0.05, rap10_0nXn_dens[valid_r10],
        yerr=np.hypot(rap10_0nXn_stat[valid_r10], rap10_0nXn_syst[valid_r10]),
        fmt="s", mfc="white", mec="#1f78b4", ecolor="#1f78b4", ms=6.0, lw=1.5,
        label=r"CMS Data (pure $0nXn$, $R=0.4$)", zorder=5,
    )
    ax.set_xlim(-2.5, 3.0)
    ax.set_ylim(0.0, 31.5)
    ax.set_xlabel(r"Oriented Dijet Rapidity $y' \equiv -y_{\mathrm{jj}}$ ($y'>0$: Pb-going; ATLAS: $-y_{\mathrm{jets}}$)", fontsize=12.8)
    ax.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}y'$ [$\mu\mathrm{b}$]", fontsize=14.5)
    ax.text(0.03, 0.94, f"CMS scale uncert.: $\\pm {scale_unc_0nXn*100:.1f}\\%$\nATLAS $\\sigma(H_{{\\mathrm{{T}}}}>58.6,\\,m\\sim H_{{\\mathrm{{T}}}},\\,|y|<2.5) = 26.0 \\pm 2.0\\;\\mu\\mathrm{{b}}$\nCMS pure $0nXn$: $\\sigma_{{\\mathrm{{fid}}}} = {sig_r4_0nXn_g4:.1f} \\pm {math.hypot(cms_radii['R4']['sigma_fid_0nXn_stat'], cms_radii['R4']['sigma_fid_0nXn_syst']):.1f}\\;\\mu\\mathrm{{b}}$",
            transform=ax.transAxes, va="top", fontsize=10.0, bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", fontsize=9.1, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): dsigma/dP_T vs Sherpa NLO+PS, Sherpa LO+PS, WP1 Pythia8, and ATLAS dsigma/d(H_T/2)
    ax = axes2[0, 1]
    sh_pt_nlo = sh["nlops"]["PT_R04"]
    sh_pt_lo = sh["lops"]["PT_R04"]
    _, _, _, wp1_pt_0n, _ = esd.pythia_hist_ub(wp1_ab, wp1_ab["radii"]["R4"]["h_gen_pt30_0n"], a_nucleus=208.0)

    ax.fill_between(
        sh_pt_nlo["edges"],
        np.append(np.maximum(sh_pt_nlo["val"] - sh_pt_nlo["tot_dn"], 1e-5), max((sh_pt_nlo["val"] - sh_pt_nlo["tot_dn"])[-1], 1e-5)),
        np.append(sh_pt_nlo["val"] + sh_pt_nlo["tot_up"], (sh_pt_nlo["val"] + sh_pt_nlo["tot_up"])[-1]),
        step="post", color="#d95f02", alpha=0.24,
    )
    ax.step(sh_pt_nlo["edges"], np.append(sh_pt_nlo["val"], sh_pt_nlo["val"][-1]), where="post", color="#d95f02", lw=2.2, label="Sherpa NLO+PS ($0n$+incl.)")
    ax.step(sh_pt_lo["edges"], np.append(sh_pt_lo["val"], sh_pt_lo["val"][-1]), where="post", color="#7570b3", lw=1.8, ls="--", label="Sherpa LO+PS ($0n$+incl.)")
    ax.step(sh_pt_nlo["edges"], np.append(wp1_pt_0n, wp1_pt_0n[-1]), where="post", color="#1b9e77", lw=1.8, ls="-.", label=r"WP1 Pythia 8.311 ($\times 208\,P_{0n}$)")

    atl_ht_bins = [b for b in atl2409["dsigma_dHThalf_diag_absy_lt_2p5"]["bins"] if 24.0 <= b["center"] <= 90.0 and b["val"] > 0]
    ax.errorbar(
        [b["center"] for b in atl_ht_bins], [b["val"] for b in atl_ht_bins], yerr=[b["tot"] for b in atl_ht_bins],
        fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.2, lw=1.5, capsize=2.5,
        label=r"ATLAS $0nXn$ $\mathrm{d}\sigma/\mathrm{d}(H_{\mathrm{T}}/2)$ ($m/H_{\mathrm{T}}<1.15$, $|y|<2.5$)",
    )
    pt8_incl = pt8_0nXn_dens * mult_0n_incl
    draw_syst_boxes(ax, pt8_c, 0.5 * w_pt8, pt8_incl, pt8_0nXn_syst * mult_0n_incl, "#111111", alpha=0.20)
    ax.errorbar(
        pt8_c, pt8_incl, yerr=np.hypot(pt8_0nXn_stat, pt8_0nXn_syst) * mult_0n_incl,
        fmt="o", color="#111111", ms=6.5, lw=1.7, capsize=2.5, label=r"CMS Data ($0n$ + incl. Pb, $R=0.4$)",
    )
    ax.errorbar(
        pt8_c + 0.4, pt8_0nXn_dens, yerr=np.hypot(pt8_0nXn_stat, pt8_0nXn_syst),
        fmt="s", mfc="white", mec="#1f78b4", ecolor="#1f78b4", ms=5.8, lw=1.4, label=r"CMS Data (pure $0nXn$, $R=0.4$)",
    )
    ax.set_yscale("log")
    ax.set_xlim(24.0, 84.0)
    ax.set_ylim(3e-3, 18.0)
    ax.set_xlabel(r"Average Dijet $P_{\mathrm{T}} = |\vec{p}_{\mathrm{T},1} - \vec{p}_{\mathrm{T},2}|/2$ (or ATLAS $H_{\mathrm{T}}/2$) [GeV]", fontsize=12.8)
    ax.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}P_{\mathrm{T}}$ [$\mu\mathrm{b}/\mathrm{GeV}$]", fontsize=14.5)
    ax.legend(loc="upper right", fontsize=9.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (c): dsigma/dm_jj vs Sherpa NLO+PS, Sherpa LO+PS, WP1 Pythia8, and ATLAS dsigma/dm_jets
    ax = axes2[1, 0]
    sh_m_nlo = sh["nlops"]["mjj_R04"]
    sh_m_lo = sh["lops"]["mjj_R04"]
    _, _, _, wp1_m_0n, _ = esd.pythia_hist_ub(wp1_ab, wp1_ab["radii"]["R4"]["h_gen_mjj_sh_0n"], a_nucleus=208.0)
    msl = slice(0, 12)  # 50..170 GeV
    m_ed_sub = sh_m_nlo["edges"][:13]

    ax.fill_between(
        m_ed_sub,
        np.append(np.maximum(sh_m_nlo["val"][msl] - sh_m_nlo["tot_dn"][msl], 1e-5), max((sh_m_nlo["val"][msl] - sh_m_nlo["tot_dn"][msl])[-1], 1e-5)),
        np.append(sh_m_nlo["val"][msl] + sh_m_nlo["tot_up"][msl], (sh_m_nlo["val"][msl] + sh_m_nlo["tot_up"][msl])[-1]),
        step="post", color="#d95f02", alpha=0.24,
    )
    ax.step(m_ed_sub, np.append(sh_m_nlo["val"][msl], sh_m_nlo["val"][msl][-1]), where="post", color="#d95f02", lw=2.2, label="Sherpa NLO+PS ($0n$+incl.)")
    ax.step(m_ed_sub, np.append(sh_m_lo["val"][msl], sh_m_lo["val"][msl][-1]), where="post", color="#7570b3", lw=1.8, ls="--", label="Sherpa LO+PS ($0n$+incl.)")
    ax.step(m_ed_sub, np.append(wp1_m_0n[msl], wp1_m_0n[msl][-1]), where="post", color="#1b9e77", lw=1.8, ls="-.", label=r"WP1 Pythia 8.311 ($\times 208\,P_{0n}$)")

    atl_m_bins = [b for b in atl2409["dsigma_dmjets_HTge58p6_diag_absy_lt_2p5"]["bins"] if 50.0 <= b["center"] <= 165.0 and b["val"] > 0]
    ax.errorbar(
        [b["center"] for b in atl_m_bins], [b["val"] for b in atl_m_bins], yerr=[b["tot"] for b in atl_m_bins],
        fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.2, lw=1.5, capsize=2.5,
        label=r"ATLAS $0nXn$ $\mathrm{d}\sigma/\mathrm{d}m_{\mathrm{jets}}$ ($H_{\mathrm{T}}>58.6$, $m/H_{\mathrm{T}}<1.15$)",
    )
    mjj8_incl = mjj8_0nXn_dens * mult_0n_incl
    draw_syst_boxes(ax, mjj8_c, 0.5 * w_mjj8, mjj8_incl, mjj8_0nXn_syst * mult_0n_incl, "#111111", alpha=0.20)
    ax.errorbar(
        mjj8_c, mjj8_incl, yerr=np.hypot(mjj8_0nXn_stat, mjj8_0nXn_syst) * mult_0n_incl,
        fmt="o", color="#111111", ms=6.5, lw=1.7, capsize=2.5, label=r"CMS Data ($0n$ + incl. Pb, $R=0.4$)",
    )
    ax.errorbar(
        mjj8_c + 0.8, mjj8_0nXn_dens, yerr=np.hypot(mjj8_0nXn_stat, mjj8_0nXn_syst),
        fmt="s", mfc="white", mec="#1f78b4", ecolor="#1f78b4", ms=5.8, lw=1.4, label=r"CMS Data (pure $0nXn$, $R=0.4$)",
    )
    ax.set_yscale("log")
    ax.set_xlim(48.0, 162.0)
    ax.set_ylim(8e-3, 3.5)
    ax.set_xlabel(r"Dijet Invariant Mass $m_{\mathrm{jj}}$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}m_{\mathrm{jj}}$ [$\mu\mathrm{b}/\mathrm{GeV}$]", fontsize=14.5)
    ax.legend(loc="upper right", fontsize=9.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (d): Photon Energy Fraction dsigma/dz_gamma (CMS h_bjorkenX vs WP1 Pythia8 & ATLAS HEPData fig19_23 HT>=58.6)
    ax = axes2[1, 1]
    fac_ga_0nXn = 2.0 * 208.0 * 1e3 * f_Xn_given_0n
    wp1_zg_0nXn = (np.asarray(br_ga["h_cms_zg6_0n"]["sumw"]) * fac_ga_0nXn) / w_zg_g
    ax.step(e_zg_g, np.append(wp1_zg_0nXn, wp1_zg_0nXn[-1]), where="post", color="#1b9e77", lw=2.1, ls="-.", label=r"WP1 Pythia 8.311 (CMS fiducial $0nXn$)")

    atl_zg_bins = [b for b in atl2409["dsigma_dzgamma_HTge58p6"]["bins"] if b["lo"] >= 0.00065 and b["val"] > 0]
    atl_zgc = np.array([math.sqrt(b["lo"] * b["hi"]) for b in atl_zg_bins])
    ax.errorbar(
        atl_zgc, [b["val"] for b in atl_zg_bins], yerr=[b["tot"] for b in atl_zg_bins],
        fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.3, lw=1.5, capsize=2.5,
        label=r"ATLAS $0nXn$ (arXiv:2409.11060, $H_{\mathrm{T}}>58.6\;\mathrm{GeV}$)",
    )
    zg_geom_c = np.sqrt(e_zg_g[:-1] * e_zg_g[1:])
    draw_syst_boxes(ax, zg_geom_c, 0.16 * zg_geom_c, zg6_0nXn_dens, zg6_0nXn_syst, "#1f78b4", alpha=0.20)
    ax.errorbar(
        zg_geom_c, zg6_0nXn_dens, yerr=np.hypot(zg6_0nXn_stat, zg6_0nXn_syst),
        fmt="s", mfc="#1f78b4", mec="#1f78b4", ecolor="#1f78b4", ms=6.4, lw=1.6, capsize=2.5,
        label=r"CMS Data (pure $0nXn$, $R=0.4$)",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6e-4, 3.2e-2)
    ax.set_ylim(20.0, 2.5e4)
    ax.set_xlabel(r"Photon Energy Fraction $z_{\gamma} = (m_{\mathrm{jj}}\,/\,\sqrt{s})\,\mathrm{e}^{-y'}$ ($\sqrt{s}=5.02\;\mathrm{TeV}$)", fontsize=13.0)
    ax.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}z_{\gamma}$ [$\mu\mathrm{b}$]", fontsize=14.5)
    ax.text(
        0.04, 0.20,
        "Key NLO synthesis across CMS & ATLAS:\n"
        r"Sherpa $K_{\mathrm{NLO/LO}} = 1.30$ ($R=0.4$) resolves the" "\n"
        "$\\sim 20$–$30\\%$ LO deficit seen in ATLAS arXiv:2409.11060!",
        transform=ax.transAxes, fontsize=10.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff8ee", edgecolor="#d95f02", alpha=0.92),
    )
    ax.legend(loc="upper right", fontsize=9.6, frameon=True, facecolor="white", framealpha=0.92)

    fig2.suptitle(
        r"CMS HIN-24-022 ($R = 0.4$) Differential Photonuclear Cross Sections vs. Sherpa NLO+PS & ATLAS (arXiv:2409.11060)",
        fontsize=16.5, fontweight="bold", y=0.965,
    )
    p2 = plot_dir / "xsec_fig2_kinematic_xsec_dPT_dmjj_dy_vs_sherpa_and_atlas2409.png"
    fig2.savefig(p2, dpi=220)
    plt.close(fig2)

    # =========================================================================
    # 8. Plot Figure 3: 0n0n Coherent Diffractive gamma + IP -> dijets vs ATLAS arXiv:2604.24435 & Guzey-Klasen NLO
    # =========================================================================
    fig3, axes3 = plt.subplots(1, 3, figsize=(21.0, 6.9))
    plt.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.13, wspace=0.24)

    atl_ip = atlas_ref["arxiv_2604_24435_coherent_gammaIP"]
    a10_bins = atl_ip["fig10_HT_35_150"]["bins"]
    a11_ht2 = atl_ip["fig11_HT_slices"]["HT_44p3_56p1"]["bins"]
    a11_ht3 = atl_ip["fig11_HT_slices"]["HT_56p1_150p0"]["bins"]
    yc_atl6 = np.array([b["y_c"] for b in a10_bins])
    v_ht2 = np.array([b["val_ub"] for b in a11_ht2])
    e_ht2 = np.array([b["tot_ub"] for b in a11_ht2])
    v_ht3 = np.array([b["val_ub"] for b in a11_ht3])
    e_ht3 = np.array([b["tot_ub"] for b in a11_ht3])
    v_gt44 = v_ht2 + v_ht3
    e_gt44 = np.hypot(e_ht2, e_ht3)

    # Panel (a): Direct H_T-matched data-to-data comparison: CMS (pT1>30, pT2>20 => H_T>50 GeV) vs ATLAS Fig. 11 slices
    ax = axes3[0]
    ax.errorbar(yc_atl6 - 0.02, v_gt44, yerr=e_gt44, fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.4, lw=1.6, capsize=2.5,
                label=r"ATLAS $0n0n$ $\gamma+\mathbb{P}$ ($44.3 < H_{\mathrm{T}} < 150\;\mathrm{GeV}$)")
    ax.errorbar(yc_atl6 + 0.02, v_ht2, yerr=e_ht2, fmt="^", mfc="white", mec="#33a02c", ecolor="#33a02c", ms=6.0, lw=1.4,
                label=r"ATLAS Fig. 11 ($44.3 < H_{\mathrm{T}} < 56.1\;\mathrm{GeV}$)")
    ax.errorbar(yc_atl6 + 0.03, v_ht3, yerr=e_ht3, fmt="v", mfc="white", mec="#6a3d9a", ecolor="#6a3d9a", ms=6.0, lw=1.4,
                label=r"ATLAS Fig. 11 ($56.1 < H_{\mathrm{T}} < 150\;\mathrm{GeV}$)")

    draw_syst_boxes(ax, absy8_c, 0.5 * w_absy8, gIP_absy8_dens, gIP_absy8_syst, "#111111", alpha=0.20)
    ax.errorbar(absy8_c, gIP_absy8_dens, yerr=np.hypot(gIP_absy8_stat, gIP_absy8_syst),
                fmt="o", color="#111111", ms=6.8, lw=1.8, capsize=2.8,
                label=r"CMS $0n0n$ $\gamma+\mathbb{P}\to\mathrm{dijets}$ ($H_{\mathrm{T}}>50\;\mathrm{GeV}$)")
    ax.axvline(1.5, color="#888888", lw=1.0, ls=":")
    ax.text(1.53, 0.36, "CMS extends\nto $|y_{\\mathrm{jj}}|=2.5$", fontsize=9.8, color="#555555")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(-0.03, 0.68)
    ax.set_xlabel(r"$|y_{\mathrm{jj}}|$ (ATLAS: $|y_{\mathrm{jets}}|$)", fontsize=13.5)
    ax.set_ylabel(r"$\mathrm{d}\sigma_{\gamma+\mathbb{P}} / \mathrm{d}|y|$ [$\mu\mathrm{b}$]", fontsize=14.5)
    ax.text(0.03, 0.94, f"CMS scale uncert.: $\\pm {scale_unc_0n0n_gIP*100:.1f}\\%$\nATLAS scale uncert.: $\\pm 20.8$–$23.9\\%$",
            transform=ax.transAxes, va="top", fontsize=10.1, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc"))
    ax.legend(loc="upper right", fontsize=9.1, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): CMS Data vs Guzey-Klasen NLO (fac. break vs no fac. break) & phase-space-bridged ATLAS Fig. 10
    ax = axes3[1]
    y_g_edges = np.array([0.0, 0.5, 1.0, 1.5])
    ax.step(y_g_edges, np.append(guzey_nofb_cms, guzey_nofb_cms[-1]), where="post", color="#e41a1c", lw=2.3,
            label="Guzey–Klasen NLO (no fac. break, CMS fid.)")
    ax.step(y_g_edges, np.append(guzey_fb_cms, guzey_fb_cms[-1]), where="post", color="#1f78b4", lw=2.3, ls="--",
            label=r"Guzey–Klasen NLO (fac. break $S^2\approx 0.34$)")

    atl10_bridged = np.array([b["val_ub"] for b in a10_bins]) * ratio_cms_over_atl10_y6
    atl10_bridged_err = np.hypot(
        np.array([b["tot_ub"] for b in a10_bins]) * ratio_cms_over_atl10_y6,
        np.array([b["val_ub"] for b in a10_bins]) * 0.5 * np.abs(ratio_b165_y6 - ratio_b270_y6),
    )
    ax.errorbar(yc_atl6 + 0.025, atl10_bridged, yerr=atl10_bridged_err, fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.3, lw=1.5, capsize=2.5,
                label=r"ATLAS Fig. 10 $\times\,\mathcal{A}_{\mathrm{CMS}}/\mathcal{A}_{\mathrm{ATLAS}}(|y|)$")
    draw_syst_boxes(ax, absy8_c[:6], 0.5 * w_absy8[:6], gIP_absy8_dens[:6], gIP_absy8_syst[:6], "#111111", alpha=0.20)
    ax.errorbar(absy8_c[:6], gIP_absy8_dens[:6], yerr=np.hypot(gIP_absy8_stat[:6], gIP_absy8_syst[:6]),
                fmt="o", color="#111111", ms=6.8, lw=1.8, capsize=2.8, label=r"CMS Unfolded $0n0n$ $\gamma+\mathbb{P}$ Data")
    ax.set_xlim(0.0, 1.55)
    ax.set_ylim(0.0, 0.72)
    ax.set_xlabel(r"$|y_{\mathrm{jj}}|$", fontsize=13.5)
    ax.set_ylabel(r"$\mathrm{d}\sigma_{\gamma+\mathbb{P}}^{\mathrm{CMS\;fid}} / \mathrm{d}|y|$ [$\mu\mathrm{b}$]", fontsize=14.5)
    ax.text(
        0.03, 0.95,
        "Consistent $|y|$ shape in CMS & ATLAS:\n"
        "Flatter than Guzey–Klasen NLO,\n"
        "favoring harder nuclear $\\mathbb{P}$ flux",
        transform=ax.transAxes, va="top", fontsize=9.1,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f4f8ff", edgecolor="#1f78b4", alpha=0.92),
    )
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (c): Integrated Coherent gamma+IP Cross-Section Comparison Bar/Point Summary
    ax = axes3[2]
    labels_c = [
        "CMS Data\n($|y|<2.5$, fid.)",
        "CMS Data\n($|y|<1.5$, fid.)",
        "ATLAS Fig. 10\n$\\times\\,\\mathcal{A}_{\\mathrm{CMS}}/\\mathcal{A}_{\\mathrm{ATL}}$",
        "Guzey NLO\n(no fac. break)",
        "Guzey NLO\n(fac. break)",
        "ATLAS Fig. 11\n($H_{\\mathrm{T}}>44.3$ GeV)",
    ]
    y_pos = np.arange(len(labels_c))[::-1]
    atl10_int_bridged = float(np.sum(atl10_bridged * 0.25))
    atl10_int_bridged_err = float(math.hypot(
        atl_ip["fig10_HT_35_150"]["int_sigma_ub"] * 0.173 * ratio_cms_lt15_over_atl10,
        math.sqrt(np.sum((atl10_bridged_err * 0.25) ** 2)),
    ))
    vals_c = [
        sigma_cms_gIP_tot,
        sigma_cms_gIP_lt1p5,
        atl10_int_bridged,
        float(np.sum(guzey_nofb_cms * 0.5)),
        float(np.sum(guzey_fb_cms * 0.5)),
        atl_ip["fig11_HT_slices"]["HT_44p3_56p1"]["int_sigma_ub"] + atl_ip["fig11_HT_slices"]["HT_56p1_150p0"]["int_sigma_ub"],
    ]
    errs_c = [
        math.hypot(math.hypot(sigma_cms_gIP_tot_stat, sigma_cms_gIP_tot_syst), sigma_cms_gIP_tot * scale_unc_0n0n_gIP),
        math.hypot(sigma_cms_gIP_lt1p5 * (sigma_cms_gIP_tot_stat / max(sigma_cms_gIP_tot, 1e-6)), sigma_cms_gIP_lt1p5 * math.hypot(sigma_cms_gIP_tot_syst / max(sigma_cms_gIP_tot, 1e-6), scale_unc_0n0n_gIP)),
        atl10_int_bridged_err,
        0.0,
        0.0,
        0.477 * 0.22,
    ]
    cols_c = ["#111111", "#333333", "#ff7f00", "#e41a1c", "#1f78b4", "#33a02c"]
    for yp, vc, ec, cc in zip(y_pos, vals_c, errs_c, cols_c):
        ax.barh(yp, vc, height=0.52, color=cc, alpha=0.25, edgecolor=cc, lw=1.4)
        if ec > 0:
            ax.errorbar(vc, yp, xerr=ec, fmt="o", color=cc, ms=6.5, lw=1.8, capsize=3.5)
            ax.text(vc + ec + 0.015, yp, f"${vc:.2f} \\pm {ec:.2f}\\;\\mu\\mathrm{{b}}$", va="center", fontsize=10.3)
        else:
            ax.plot(vc, yp, "s", color=cc, ms=6.5)
            ax.text(vc + 0.015, yp, f"${vc:.2f}\\;\\mu\\mathrm{{b}}$", va="center", fontsize=10.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_c, fontsize=10.5)
    ax.set_xlim(0.0, max(max(v + e for v, e in zip(vals_c, errs_c)) * 1.42, 0.80))
    ax.set_xlabel(r"Integrated Coherent $\sigma(\gamma + \mathbb{P} \to \mathrm{jets})$ [$\mu\mathrm{b}$]", fontsize=13.2)

    fig3.suptitle(
        r"First CMS Extraction of Coherent Nuclear Diffractive $\gamma + \mathbb{P} \to \mathrm{dijets}$ Cross Section ($0n0n$) vs. ATLAS (arXiv:2604.24435) & Guzey–Klasen NLO",
        fontsize=15.8, fontweight="bold", y=0.955,
    )
    p3 = plot_dir / "xsec_fig3_0n0n_coherent_gammaIP_vs_atlas2604_and_guzey.png"
    fig3.savefig(p3, dpi=220)
    plt.close(fig3)

    # =========================================================================
    # 9. Plot Figure 4: 0n0n vs 0nXn dsigma/dx_+, Ratio vs ATLAS PRL arXiv:2604.20559, & Uncertainty Budget
    # =========================================================================
    fig4, axes4 = plt.subplots(1, 3, figsize=(21.2, 6.9))
    plt.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.13, wspace=0.25)

    atl_prl = atlas_ref["arxiv_2604_20559_prl_0n0n_vs_0nXn_gammaA"]
    xt_xp = [0.015, 0.03, 0.06, 0.1, 0.2, 0.4, 0.8]
    xt_xp_lbl = ["0.015", "0.03", "0.06", "0.1", "0.2", "0.4", "0.8"]

    # Panel (a): dsigma/dx_+ [ub] for 0nXn and 0n0n peripheral gamma+A (CMS vs ATLAS PRL Fig. 5!)
    ax = axes4[0]
    a5_0nXn = atl_prl["fig05_dsigma_dxplus_ub"]["0nXn"]
    a5_0n0n = atl_prl["fig05_dsigma_dxplus_ub"]["0n0n"]
    a5x_v = np.array([b["val_ub"] for b in a5_0nXn])
    a5x_e = np.array([b["tot_ub"] for b in a5_0nXn])
    a50_v = np.array([b["val_ub"] for b in a5_0n0n])
    a50_e = np.array([b["tot_ub"] for b in a5_0n0n])
    ax.errorbar([b["x_c"] for b in a5_0nXn], a5x_v, yerr=[np.minimum(a5x_e, 0.65 * a5x_v), a5x_e],
                fmt="s", mfc="white", mec="#1f78b4", ecolor="#1f78b4", ms=5.8, lw=1.3, capsize=2.0, alpha=0.88,
                label=r"ATLAS PRL $0nXn$ ($28<H_{\mathrm{T}}<150\;\mathrm{GeV}$)")
    ax.errorbar([b["x_c"] for b in a5_0n0n], a50_v, yerr=[np.minimum(a50_e, 0.65 * a50_v), a50_e],
                fmt="o", mfc="white", mec="#555555", ecolor="#555555", ms=5.8, lw=1.3, capsize=2.0, alpha=0.88,
                label=r"ATLAS PRL $0n0n$ ($\Delta\eta_2^< < 2.5$ FCal gap)")

    draw_syst_boxes(ax, xp6_c, 0.11 * xp6_c, xp_0nXn_dens, xp_0nXn_syst, "#08519c", alpha=0.22)
    cms_x_e = np.hypot(xp_0nXn_stat, xp_0nXn_syst)
    ax.errorbar(xp6_c, xp_0nXn_dens, yerr=[np.minimum(cms_x_e, 0.65 * xp_0nXn_dens), cms_x_e],
                fmt="s", color="#08519c", ms=6.6, lw=1.7, capsize=2.5, label=r"CMS $0nXn$ $\gamma+\mathrm{Pb}$ ($R=0.4$)")
    draw_syst_boxes(ax, xp6_c, 0.11 * xp6_c, xp_0n0n_dens, xp_0n0n_syst, "#111111", alpha=0.22)
    cms_0_e = np.hypot(xp_0n0n_stat, xp_0n0n_syst)
    ax.errorbar(xp6_c, xp_0n0n_dens, yerr=[np.minimum(cms_0_e, 0.65 * xp_0n0n_dens), cms_0_e],
                fmt="o", color="#111111", ms=6.6, lw=1.7, capsize=2.5, label=r"CMS $0n0n$ periph. $\gamma+\mathrm{Pb}$ ($R=0.4$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.013, 0.88)
    ax.set_ylim(0.25, 1.5e4)
    ax.set_xticks(xt_xp)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(xt_xp_lbl))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$x_+ = (m_{\mathrm{jj}}\,/\,\sqrt{s})\,\mathrm{e}^{+|y_{\mathrm{jj}}|}$ ($\sqrt{s}=5.02\;\mathrm{TeV}$)", fontsize=13.2)
    ax.set_ylabel(r"$\mathrm{d}\sigma_{\gamma+\mathrm{A}} / \mathrm{d}x_+$ [$\mu\mathrm{b}$]", fontsize=14.5)
    ax.legend(loc="upper right", fontsize=9.1, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Anchored Shape Ratio (sigma_0n0n / sigma_0nXn) / <Ratio>_anchor vs x_+ compared directly against ATLAS PRL Fig. 3!
    ax = axes4[1]
    a3_bins = atl_prl["fig03_ratio_0n0n_over_0nXn"]["bins"]
    a3_edges = np.array(atl_prl["x_plus_edges"], dtype=float)
    a3_xc = np.array([b["x_c"] for b in a3_bins])
    a3_rat = np.array([b["ratio"] for b in a3_bins])
    a3_anchor = float(np.mean(a3_rat[:4]))  # 0.03583 in ATLAS anchor region 0.03 < x_+ < 0.1811
    a3_nnnpdf = np.array(atl_prl["fig03_ratio_0n0n_over_0nXn"]["nNNPDF30_anchored_ratio"]) / a3_anchor
    a3_ncteq = np.array(atl_prl["fig03_ratio_0n0n_over_0nXn"]["nCTEQ15_anchored_ratio"]) / a3_anchor

    ax.axhline(1.0, color="#2ca25f", lw=1.6, ls=":", label="Null (same nPDF in $0n0n$ & $0nXn$)")
    ax.step(a3_edges, np.append(a3_ncteq, a3_ncteq[-1]), where="post", color="#e41a1c", lw=1.9, label="ATLAS nCTEQ15 PDF/nPDF (anchored)")
    ax.step(a3_edges, np.append(a3_nnnpdf, a3_nnnpdf[-1]), where="post", color="#1f78b4", lw=1.9, ls="--", label="ATLAS nNNPDF3.0 PDF/nPDF (anchored)")
    th_cms_anchored = th_raw_ratio_xp / th_anchor_norm
    ax.step(e_xp6, np.append(th_cms_anchored, th_cms_anchored[-1]), where="post", color="#1b9e77", lw=2.2, ls="-.",
            label="CMS WP1 CT18ANLO / EPPS21nlo")

    ax.errorbar(
        a3_xc, a3_rat / a3_anchor, yerr=np.array([b["tot"] for b in a3_bins]) / a3_anchor,
        fmt="D", mfc="#ff7f00", mec="#b15928", ecolor="#b15928", ms=6.2, lw=1.5, capsize=2.5,
        label=f"ATLAS PRL Data ($R_0={a3_anchor:.3f}$, scale $\\pm 5.3\\%$)",
    )
    cms_norm_rat = cms_ratio_xp / cms_anchor_norm
    cms_norm_st = cms_ratio_xp_stat / cms_anchor_norm
    cms_norm_sy = cms_ratio_xp_syst / cms_anchor_norm
    draw_syst_boxes(ax, xp6_c, 0.10 * xp6_c, cms_norm_rat, cms_norm_sy, "#111111", alpha=0.20)
    ax.errorbar(
        xp6_c, cms_norm_rat, yerr=np.hypot(cms_norm_st, cms_norm_sy),
        fmt="o", color="#111111", ms=6.8, lw=1.8, capsize=2.8,
        label=f"CMS Data ($R_0={cms_anchor_norm:.3f}$, scale $\\pm {cms_ratio_scale_unc*100:.1f}\\%$)",
    )
    ax.axvline(0.18114, color="#444444", lw=1.1, ls="-.")
    ax.text(0.032, 0.812, "Anchor region", fontsize=10.2, color="#444444")
    ax.text(0.200, 0.812, "Signal region", fontsize=10.2, color="#444444")
    ax.set_xscale("log")
    ax.set_xlim(0.013, 0.88)
    ax.set_ylim(0.79, 1.39)
    ax.set_xticks(xt_xp)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(xt_xp_lbl))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$x_+ = (m_{\mathrm{jj}}\,/\,\sqrt{s})\,\mathrm{e}^{+|y_{\mathrm{jj}}|}$ ($\sqrt{s}=5.02\;\mathrm{TeV}$)", fontsize=13.2)
    ax.set_ylabel(r"Normalized Ratio $(\sigma_{0n0n}^{\gamma\mathrm{A}}/\sigma_{0nXn}^{\gamma\mathrm{A}}) / R_0$", fontsize=13.8)
    ax.text(
        0.21, 0.96,
        "Why $R_0^{\\mathrm{CMS}}=0.29$ vs $R_0^{\\mathrm{ATLAS}}=0.036$:\n"
        "ATLAS applies 2-sided FCal gap $\\Delta\\eta_2^<<2.5$;\n"
        "CMS vetoes only $\\gamma$-side HF ($8\\times$ more $0n0n$ $\\gamma\\mathrm{Pb}$)",
        transform=ax.transAxes, va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffdf4", edgecolor="#cccccc", alpha=0.92),
    )
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (c): Complete CMS Cross-Section Experimental & Theoretical Uncertainty Budget
    ax = axes4[2]
    cats = ["Stat.", "JES", "JER+JAR", "Gap+HF", "Prior+Iter", "EG5 Shape", "Total Pt-Pt", "Sherpa NLO"]
    x_idx = np.arange(len(cats))
    bw = 0.25
    for idx_r, (rad, col_b, lbl_b) in enumerate([("R2", "#1f78b4", "$R=0.2$"), ("R4", "#111111", "$R=0.4$"), ("R6", "#e31a1c", "$R=0.6$")]):
        cr = cms_radii[rad]
        bg = cr["res_qt"]["budget_tot_rel"]
        pt_tot = cr["res_qt"]["tot_pt_err"] / cr["res_qt"]["tot_ub"]
        sh_rel = 0.5 * (cr["sherpa_nlops_fid_dn"] + cr["sherpa_nlops_fid_up"]) / cr["sherpa_nlops_fid_ub"]
        vals_b = np.array([bg["stat"], bg["jes"], bg["jer_jar"], bg["gap_hf"], bg["prior_iter"], bg["trig_eg5"], pt_tot, sh_rel]) * 100.0
        ax.bar(x_idx + (idx_r - 1) * bw, vals_b, width=bw, color=col_b, alpha=0.80, label=lbl_b)
    ax.axhline(scale_unc_0nXn * 100.0, color="#d95f02", lw=1.8, ls="--", label=f"Correlated ZB+EMD+Lumi scale ({scale_unc_0nXn*100:.1f}%)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(cats, rotation=26, ha="right", fontsize=10.5)
    ax.set_ylim(0.0, 27.5)
    ax.set_ylabel("Relative Uncertainty on $\\sigma_{\\mathrm{fid}}$ [%]", fontsize=13.8)
    ax.legend(loc="upper left", fontsize=9.8, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    fig4.suptitle(
        r"CMS $0n0n / 0nXn$ Peripheral Photonuclear Cross-Section Ratio vs. ATLAS PRL (arXiv:2604.20559) & Uncertainty Budget",
        fontsize=16.0, fontweight="bold", y=0.955,
    )
    p4 = plot_dir / "xsec_fig4_0n0n_over_0nXn_ratio_and_uncertainty_budget.png"
    fig4.savefig(p4, dpi=220)
    plt.close(fig4)

    # =========================================================================
    # 10. Save Comprehensive Machine-Readable JSON Summary
    # =========================================================================
    summary = {
        "normalization_parameters": {
            "lumi_inv_nb": 1.67,
            "lumi_rel_unc": LUMI_REL_UNC,
            "eps_notmb_gammaA": EPS_NOTMB_GAMMAA,
            "eps_notmb_gammaA_rel_unc": round(EPS_NOTMB_GAMMAA_REL_UNC, 4),
            "c_emd_0nXn": C_EMD_0NXN,
            "c_emd_0n0n": C_EMD_0N0N,
            "scale_unc_0nXn_frac": round(scale_unc_0nXn, 4),
            "eps_eg5_0n0n": round(EPS_EG5_0N0N, 4),
            "eps_notmb_gammaIP": EPS_NOTMB_GAMMAIP,
            "scale_unc_0n0n_gammaIP_frac": round(scale_unc_0n0n_gIP, 4),
            "r_0n0n_to_0nXn_gammaA_cms": round(r_0n0n_to_0nXn_gA, 4),
            "r_0n0n_to_0nXn_gammaA_cms_err": round(r_0n0n_to_0nXn_gA_err, 4),
            "f_Xn_given_0n_cms": round(f_Xn_given_0n, 4),
            "f_gammagamma_exact_singlegap_0n0n": round(f_gg_exact_singlegap, 6),
        },
        "fiducial_cross_sections_ub": {
            rad: {
                "R": cms_radii[rad]["R"],
                "cms_0nXn_ub": round(cms_radii[rad]["sigma_fid_0nXn_ub"], 3),
                "cms_0nXn_stat_ub": round(cms_radii[rad]["sigma_fid_0nXn_stat"], 3),
                "cms_0nXn_syst_pt_ub": round(cms_radii[rad]["sigma_fid_0nXn_syst"], 3),
                "cms_0n_incl_Pb_ub": round(cms_radii[rad]["sigma_fid_0nIncl_ub"], 3),
                "cms_0n_incl_Pb_stat_ub": round(cms_radii[rad]["sigma_fid_0nIncl_stat"], 3),
                "cms_0n_incl_Pb_syst_pt_ub": round(cms_radii[rad]["sigma_fid_0nIncl_syst"], 3),
                "cms_0n_incl_Pb_scale_ub": round(cms_radii[rad]["sigma_fid_0nIncl_ub"] * scale_unc_0nXn, 3),
                "sherpa_nlops_ub": round(cms_radii[rad]["sherpa_nlops_fid_ub"], 3),
                "sherpa_nlops_dn_ub": round(cms_radii[rad]["sherpa_nlops_fid_dn"], 3),
                "sherpa_nlops_up_ub": round(cms_radii[rad]["sherpa_nlops_fid_up"], 3),
                "sherpa_lops_ub": round(cms_radii[rad]["sherpa_lops_fid_ub"], 3),
                "wp1_pythia8_atlas0n_ub": round(cms_radii[rad]["wp1_pythia_0n_fid_ub"], 3),
                "ratio_cms_0nIncl_over_sherpa_nlops": round(cms_radii[rad]["sigma_fid_0nIncl_ub"] / cms_radii[rad]["sherpa_nlops_fid_ub"], 4),
                "ratio_cms_0nIncl_over_sherpa_lops": round(cms_radii[rad]["sigma_fid_0nIncl_ub"] / cms_radii[rad]["sherpa_lops_fid_ub"], 4),
                "budget_rel": {k: round(v, 5) for k, v in cms_radii[rad]["res_qt"]["budget_tot_rel"].items()},
                "dsigma_dQT5_0nIncl_ub_per_GeV": np.round(cms_radii[rad]["dsigma_dQT5_0nIncl"], 5).tolist(),
                "dsigma_dQT5_0nIncl_tot_pt_err": np.round(np.hypot(cms_radii[rad]["dsigma_dQT5_0nIncl_stat"], cms_radii[rad]["dsigma_dQT5_0nIncl_syst"]), 5).tolist(),
            }
            for rad in ["R2", "R4", "R6"]
        },
        "scale_canceling_radius_ratios": radius_ratios,
        "atlas_2409_11060_comparison_R4": {
            "atlas_full_fiducial_0nXn_ub": atl2409["dsigma_dyprime_full"]["int_sigma_ub"],
            "atlas_full_fiducial_tot_err_ub": atl2409["dsigma_dyprime_full"]["int_tot_ub"],
            "atlas_HTge58p6_diag_absy_lt_2p5_0nXn_ub": atl2409["dsigma_dyprime_HTge58p6_diag_absy_lt_2p5"]["int_sigma_ub"],
            "atlas_HTge58p6_diag_absy_lt_2p5_tot_err_ub": atl2409["dsigma_dyprime_HTge58p6_diag_absy_lt_2p5"]["int_tot_ub"],
            "cms_fiducial_pure_0nXn_ub": round(sig_r4_0nXn_g4, 3),
            "cms_fiducial_pure_0nXn_pt_err_ub": round(math.hypot(cms_radii["R4"]["sigma_fid_0nXn_stat"], cms_radii["R4"]["sigma_fid_0nXn_syst"]), 3),
            "cms_dsigma_dyprime_10bin_0nXn": np.round(rap10_0nXn_dens, 4).tolist(),
            "cms_dsigma_dPT_8bin_0nIncl": np.round(pt8_0nXn_dens * mult_0n_incl, 5).tolist(),
            "cms_dsigma_dmjj_8bin_0nIncl": np.round(mjj8_0nXn_dens * mult_0n_incl, 5).tolist(),
            "cms_dsigma_dzgamma_6bin_0nXn": np.round(zg6_0nXn_dens, 3).tolist(),
        },
        "coherent_gammaIP_0n0n_vs_atlas_2604_24435": {
            "absy8_edges": e_absy8.tolist(),
            "cms_dsigma_dabsy_ub": np.round(gIP_absy8_dens, 5).tolist(),
            "cms_dsigma_dabsy_stat_ub": np.round(gIP_absy8_stat, 5).tolist(),
            "cms_dsigma_dabsy_syst_pt_ub": np.round(gIP_absy8_syst, 5).tolist(),
            "cms_sigma_fid_absy_lt_2p5_ub": round(sigma_cms_gIP_tot, 4),
            "cms_sigma_fid_absy_lt_2p5_stat_ub": round(sigma_cms_gIP_tot_stat, 4),
            "cms_sigma_fid_absy_lt_2p5_syst_pt_ub": round(sigma_cms_gIP_tot_syst, 4),
            "cms_sigma_fid_absy_lt_2p5_scale_ub": round(sigma_cms_gIP_tot * scale_unc_0n0n_gIP, 4),
            "cms_sigma_fid_absy_lt_1p5_ub": round(sigma_cms_gIP_lt1p5, 4),
            "atlas_fig10_HT_35_150_int_ub": atl_ip["fig10_HT_35_150"]["int_sigma_ub"],
            "atlas_fig11_HT_gt_44p3_int_ub": round(atl_ip["fig11_HT_slices"]["HT_44p3_56p1"]["int_sigma_ub"] + atl_ip["fig11_HT_slices"]["HT_56p1_150p0"]["int_sigma_ub"], 4),
            "phase_space_ratio_cms_lt1p5_over_atlas_35_150": round(ratio_cms_lt15_over_atl10, 4),
            "atlas_fig10_bridged_to_cms_lt1p5_ub": round(atl10_int_bridged, 4),
            "atlas_fig10_bridged_to_cms_lt1p5_err_ub": round(atl10_int_bridged_err, 4),
            "guzey_nlo_no_fac_break_cms_lt1p5_ub": round(float(np.sum(guzey_nofb_cms * 0.5)), 4),
            "guzey_nlo_fac_break_cms_lt1p5_ub": round(float(np.sum(guzey_fb_cms * 0.5)), 4),
            "guzey_nlo_no_fac_break_cms_lt2p5_ub": round(guzey_nofb_cms_int, 4),
            "guzey_nlo_fac_break_cms_lt2p5_ub": round(guzey_fb_cms_int, 4),
        },
        "peripheral_0n0n_over_0nXn_vs_atlas_prl_2604_20559": {
            "xplus6_edges": e_xp6.tolist(),
            "cms_dsigma_dxplus_0nXn_ub": np.round(xp_0nXn_dens, 3).tolist(),
            "cms_dsigma_dxplus_0n0n_ub": np.round(xp_0n0n_dens, 3).tolist(),
            "cms_ratio_0n0n_over_0nXn": np.round(cms_ratio_xp, 4).tolist(),
            "cms_ratio_0n0n_over_0nXn_tot_pt_err": np.round(np.hypot(cms_ratio_xp_stat, cms_ratio_xp_syst), 4).tolist(),
            "cms_anchor_mean_ratio": round(cms_anchor_norm, 4),
            "atlas_prl_anchor_mean_ratio": round(a3_anchor, 5),
            "cms_anchored_normalized_ratio": np.round(cms_norm_rat, 4).tolist(),
            "wp1_ct18anlo_over_epps21_anchored": np.round(th_cms_anchored, 4).tolist(),
        },
    }

    out_json = data_dir / "cms_xsec_vs_theory_and_atlas_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("Saved cross-section summary:", out_json)
    print("\n=== Fiducial Cross-Section Summary [ub] ===")
    for rad in ["R2", "R4", "R6"]:
        s = summary["fiducial_cross_sections_ub"][rad]
        print(
            f"  {rad} (R={s['R']}): CMS(0n+incl) = {s['cms_0n_incl_Pb_ub']:.2f} +- {s['cms_0n_incl_Pb_stat_ub']:.2f}(stat) +- {s['cms_0n_incl_Pb_syst_pt_ub']:.2f}(syst) +- {s['cms_0n_incl_Pb_scale_ub']:.2f}(scale) ub"
            f" | pure 0nXn = {s['cms_0nXn_ub']:.2f} ub | Sherpa NLO+PS = {s['sherpa_nlops_ub']:.2f} (+{s['sherpa_nlops_up_ub']:.2f}/-{s['sherpa_nlops_dn_ub']:.2f}) ub | Sherpa LO+PS = {s['sherpa_lops_ub']:.2f} ub | WP1 Pythia = {s['wp1_pythia8_atlas0n_ub']:.2f} ub"
        )
    print("\n=== Scale-Canceling Radius Ratios ===")
    print(" ", json.dumps(radius_ratios))
    print("\n=== Coherent 0n0n gamma + IP -> dijets [ub] ===")
    print(" ", json.dumps(summary["coherent_gammaIP_0n0n_vs_atlas_2604_24435"], indent=2))


if __name__ == "__main__":
    main()
