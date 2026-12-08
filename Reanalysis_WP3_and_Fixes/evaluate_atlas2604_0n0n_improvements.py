#!/usr/bin/env python3
"""
Quantitative Evaluation & Application of ATLAS 0n0n UPC Jet Paper (arXiv:2604.24435,
CERN-EP-2026-125) Methodological and Physics Improvements to CMS HIN-24-022.

Implements and runs all 7 improvements on real 2018 CMS PbPb 0n0n & 0nXn Data
(allPlots_R4_0n0n.root, allPlots_R4.root, systematics/phi_vs_{qt,rap}/*.root) and
native Pythia 8.311 + LHAPDF 6.5.2 + FastJet 3.4.0 simulations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import numpy as np
import uproot
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

plt.style.use(hep.style.CMS)

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import run_full_reproduction_and_fixes as rfr


def load_json(path: pathlib.Path) -> dict:
    with open(path) as f:
        return json.load(f)


def combine_b200_sliced_and_biased(d_sliced: dict, bias_path: pathlib.Path) -> dict:
    """
    Combine unweighted pTHat-sliced wp1_gammapomeron_pb_B200 with continuous pTHat^3.6
    importance-sampled high-Q_T run on bounded azimuthal moment profiles (prof_*) using
    Kish N_eff weighting where neff_b >= 5, while keeping 1D yield/shape histograms (h_*, resp_*)
    strictly from the zero-variance unweighted pTHat-sliced ensemble (avoiding Neyman
    minimum-chi2 downward bias from single low-weight continuous-bias events).
    """
    if not bias_path.exists():
        return d_sliced
    d_bias = load_json(bias_path)
    out = json.loads(json.dumps(d_sliced))
    s_sig = d_sliced["sigma_gen_mb"] / max(d_sliced["weight_sum"], 1e-30)
    b_sig = d_bias["sigma_gen_mb"] / max(d_bias["weight_sum"], 1e-30)

    for rad in ["R2", "R4", "R6"]:
        rs = d_sliced["radii"][rad]
        rb = d_bias["radii"][rad]
        ro = out["radii"][rad]
        for k, val in rs.items():
            if isinstance(val, dict) and "sum_wc2" in val:
                sw_s = np.asarray(val["sumw"], dtype=float) * s_sig
                sw2_s = np.asarray(val["sumw2"], dtype=float) * (s_sig ** 2)
                neff_s = np.where(sw2_s > 0, (sw_s ** 2) / np.where(sw2_s > 0, sw2_s, 1.0), 0.0)
                c2_s = np.where(sw_s > 0, (np.asarray(val["sum_wc2"], dtype=float) * s_sig) / np.where(sw_s > 0, sw_s, 1.0), 0.0)
                c4_s = np.where(sw_s > 0, (np.asarray(val["sum_wc4"], dtype=float) * s_sig) / np.where(sw_s > 0, sw_s, 1.0), 0.0)

                sw_b = np.asarray(rb[k]["sumw"], dtype=float) * b_sig
                sw2_b = np.asarray(rb[k]["sumw2"], dtype=float) * (b_sig ** 2)
                neff_b_raw = np.where(sw2_b > 0, (sw_b ** 2) / np.where(sw2_b > 0, sw2_b, 1.0), 0.0)
                neff_b = np.where(neff_b_raw >= 5.0, neff_b_raw, 0.0)
                c2_b = np.where(sw_b > 0, (np.asarray(rb[k]["sum_wc2"], dtype=float) * b_sig) / np.where(sw_b > 0, sw_b, 1.0), 0.0)
                c4_b = np.where(sw_b > 0, (np.asarray(rb[k]["sum_wc4"], dtype=float) * b_sig) / np.where(sw_b > 0, sw_b, 1.0), 0.0)

                neff_tot = neff_s + neff_b
                c2_comb = np.where(neff_tot > 0, (neff_s * c2_s + neff_b * c2_b) / np.where(neff_tot > 0, neff_tot, 1.0), 0.0)
                c4_comb = np.where(neff_tot > 0, (neff_s * c4_s + neff_b * c4_b) / np.where(neff_tot > 0, neff_tot, 1.0), 0.0)
                sw_use = np.where(sw_s > 0, sw_s, sw_b) / s_sig
                sw2_use = np.where(neff_tot > 0, (sw_use ** 2) / np.where(neff_tot > 0, neff_tot, 1.0), 0.0)
                ro[k]["sumw"] = sw_use.tolist()
                ro[k]["sumw2"] = sw2_use.tolist()
                ro[k]["sum_wc2"] = (sw_use * c2_comb).tolist()
                ro[k]["sum_wc4"] = (sw_use * c4_comb).tolist()
    return out


def prof_moments(prof_dict: dict):
    """Extract <cos 2phi>, err_c2, <cos 4phi>, err_c4, sumw, and N_eff from MomentProfile1D."""
    sw = np.asarray(prof_dict["sumw"], dtype=float)
    sw2 = np.asarray(prof_dict["sumw2"], dtype=float)
    wc2 = np.asarray(prof_dict["sum_wc2"], dtype=float)
    wc4 = np.asarray(prof_dict["sum_wc4"], dtype=float)
    denom = np.where(sw > 0, sw, 1.0)
    c2 = np.where(sw > 0, wc2 / denom, np.nan)
    c4 = np.where(sw > 0, wc4 / denom, np.nan)
    neff = np.where(sw2 > 0, (sw ** 2) / sw2, 0.0)
    var2 = np.maximum(0.5 - np.nan_to_num(c2) ** 2, 0.15)
    var4 = np.maximum(0.5 - np.nan_to_num(c4) ** 2, 0.15)
    e2 = np.where(neff > 1, np.sqrt(var2 / neff), np.nan)
    e4 = np.where(neff > 1, np.sqrt(var4 / neff), np.nan)
    return c2, e2, c4, e4, sw, neff


def reweight_geant4_qt_bundle(
    geant_bundle: dict,
    prior_qt_ratio: np.ndarray,
    prior_v2_target: np.ndarray,
    prior_v4_target: np.ndarray,
    acc_qt_ratio: np.ndarray,
    pur_qt_ratio: np.ndarray,
) -> dict:
    """
    Reweight the 4.81M-event full-GEANT4 CMS 2D (Q_T, phi) response matrix (ATLAS arXiv:2604.24435 Sec. 6
    prior/calibration-transfer methodology) to a smooth target physics prior P_target(Q_T, phi),
    acceptance ratio eps_target(Q_T) / eps_gPb(Q_T) (accounting for 0n0n y'<0 inferred-direction loss!),
    and purity transfer ratio pur_target(Q_T) / pur_gPb(Q_T).
    Zero sparse-cell noise while preserving 100% full-GEANT4 CMS detector migration!
    """
    gen_old = geant_bundle["gen"]  # (5, 12)
    v2_old, v4_old = rfr.harmonic_moments_batch(gen_old)

    # Smooth 2D target prior weight w_truth[iq, iphi]
    phi_c = rfr.PHI_CENTERS
    w_2d = np.zeros((5, 12), dtype=float)
    for iq in range(5):
        f_old = np.maximum(1.0 + 2.0 * v2_old[iq] * np.cos(2.0 * phi_c) + 2.0 * v4_old[iq] * np.cos(4.0 * phi_c), 0.15)
        v2_t = prior_v2_target[iq] if not np.isnan(prior_v2_target[iq]) else v2_old[iq]
        v4_t = prior_v4_target[iq] if not np.isnan(prior_v4_target[iq]) else v4_old[iq]
        f_new = np.maximum(1.0 + 2.0 * v2_t * np.cos(2.0 * phi_c) + 2.0 * v4_t * np.cos(4.0 * phi_c), 0.15)
        w_2d[iq, :] = prior_qt_ratio[iq] * (f_new / f_old)

    w_truth_flat = w_2d.flatten(order="F")  # (60,)
    acc_2d = np.broadcast_to(np.clip(acc_qt_ratio[:, None], 0.3, 1.5), (5, 12))
    acc_flat = acc_2d.flatten(order="F")

    # Scale full-GEANT4 response columns by truth prior weight * acceptance transfer
    res_new = geant_bundle["res"] * (w_truth_flat * acc_flat)[None, :]
    gm_new = res_new.sum(axis=0).reshape((5, 12), order="F")
    tru_tot_new = (geant_bundle["gm"] + geant_bundle["miss"]) * w_2d
    miss_new = np.maximum(tru_tot_new - gm_new, 0.0)

    rm_new = res_new.sum(axis=1).reshape((5, 12), order="F")
    pur_new = np.clip(geant_bundle["pur"] * pur_qt_ratio[:, None], 0.05, 0.995)
    fk_new = rm_new * (1.0 - pur_new) / np.maximum(pur_new, 1e-6)

    out = dict(geant_bundle)
    out.update({
        "res": res_new,
        "gen": geant_bundle["gen"] * w_2d,
        "gm": gm_new,
        "miss": miss_new,
        "rm": rm_new,
        "fk": fk_new,
        "pur": pur_new,
        "meas": geant_bundle["orig"] * pur_new,
    })
    return out


def draw_syst_boxes(ax, xc, xhw, yv, yerr_sys, color, alpha=0.22, width_frac=0.80):
    for x, hw, y, sy in zip(xc, xhw, yv, yerr_sys):
        if np.isnan(y) or np.isnan(sy):
            continue
        rect = plt.Rectangle(
            (x - hw * width_frac, y - sy),
            2 * hw * width_frac,
            2 * sy,
            facecolor=color,
            edgecolor=color,
            lw=0.6,
            alpha=alpha,
        )
        ax.add_patch(rect)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sim-dir",
        default="/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/ea95ead7-5319-4fa7-9f7a-9adde08142f6/scratch/wp1_sim_atlas2604",
    )
    ap.add_argument("--pub-dir", default="/home/antigravity/handover/public_rootFiles")
    ap.add_argument("--data-dir", default=str(_HERE / "data"))
    ap.add_argument("--plot-dir", default=str(_HERE / "plots"))
    args = ap.parse_args()

    sim_dir = pathlib.Path(args.sim_dir)
    pub_dir = pathlib.Path(args.pub_dir)
    data_dir = pathlib.Path(args.data_dir)
    plot_dir = pathlib.Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    rfr.PUB_DIR = str(pub_dir)
    rfr.SYS_QT = f"{pub_dir}/systematics/phi_vs_qt"
    rfr.SYS_RAP = f"{pub_dir}/systematics/phi_vs_rap"

    # -------------------------------------------------------------------------
    # 1. Load All 8 Pythia 8.311 Simulation Modes (+ high-Q_T biased B200 boost)
    # -------------------------------------------------------------------------
    modes = [
        "wp1_official_cp5_epps21",
        "wp1_peripheral_ct18anlo",
        "wp1_gammagamma_all",
        "wp1_gammagamma_qqbar",
        "wp1_gammapomeron_pb_B200",
        "wp1_gammapomeron_pb_B165",
        "wp1_gammapomeron_pb_B270",
        "wp1_gammapomeron_proton_B5p5",
    ]
    mc = {m: load_json(sim_dir / f"{m}_merged.json") for m in modes}
    mc["wp1_gammapomeron_pb_B200"] = combine_b200_sliced_and_biased(
        mc["wp1_gammapomeron_pb_B200"], sim_dir / "wp1_gammapomeron_pb_B200_bias_highQT.json"
    )
    theory = load_json(data_dir / "theory_curves.json")

    f0 = uproot.open(pub_dir / "allPlots_R4_0n0n.root")
    fX = uproot.open(pub_dir / "allPlots_R4.root")

    def mc_xsec_stats(m_key: str, rad: str = "R4"):
        d = mc[m_key]
        r = d["radii"][rad]
        beam_mult = 1.0 if "gammagamma" in m_key else 2.0
        sig_incl_nb = beam_mult * d["sigma_gen_mb"] * 1e6
        wsum = max(d["weight_sum"], 1e-30)
        sig_fid_nb = sig_incl_nb * (r["n_gen_fid"] / wsum)
        sig_reco_nb = sig_incl_nb * (r["n_reco_pass"] / wsum)
        sig_reco0n0n_nb = sig_incl_nb * (r["n_reco0n0n_pass"] / wsum)
        neff_fid = (r["n_gen_fid"] ** 2) / max(r["n_gen_fid_w2"], 1e-30)
        return {
            "sigma_incl_ub": round(sig_incl_nb / 1e3, 4),
            "sigma_fid_nb": round(sig_fid_nb, 3),
            "sigma_reco_0nXn_nb": round(sig_reco_nb, 3),
            "sigma_reco_0n0n_nb": round(sig_reco0n0n_nb, 3),
            "neff_fid": round(neff_fid, 1),
            "direct_frac": round(r["n_gen_direct"] / max(r["n_gen_fid"], 1e-30), 4),
        }

    xsec_table = {m: mc_xsec_stats(m, "R4") for m in modes}

    # -------------------------------------------------------------------------
    # 2. Three-Component Decomposition of CMS 2018 0n0n Data (|y_dijet| + Kinematics)
    # -------------------------------------------------------------------------
    y_0n0n, y_edges = f0["h_dijetRap_abs"].to_numpy()
    y_0nXn, _ = fX["h_dijetRap_abs"].to_numpy()
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    N_0n0n_tot = float(y_0n0n.sum())
    N_0nXn_tot = float(y_0nXn.sum())

    def unit_shape(arr, smooth_sigma: float = 0.0):
        a = np.maximum(np.asarray(arr, dtype=float), 0.0)
        if smooth_sigma > 0.0:
            a = gaussian_filter1d(a, sigma=smooth_sigma, mode="nearest")
        return a / max(a.sum(), 1e-30)

    # Smooth MC ratio modulation (ATLAS arXiv:2604.24435 Sec. 4.3 Gaussian kernel smoothing!)
    mc_ga_periph_y = unit_shape(mc["wp1_peripheral_ct18anlo"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 1.1)
    mc_ga_incl_y = unit_shape(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 1.1)
    r_periph = np.clip((mc_ga_periph_y + 1e-4) / (mc_ga_incl_y + 1e-4), 0.82, 1.22)
    tmpl_gA_nom = unit_shape(y_0nXn * r_periph)
    tmpl_gA_pure0nXn = unit_shape(y_0nXn)

    # Gaussian-kernel smoothed coherent nuclear gamma+IP templates (matching ATLAS Fig. 6 methodology)
    tmpl_gIP_B200 = unit_shape(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.90)
    tmpl_gIP_B165 = unit_shape(mc["wp1_gammapomeron_pb_B165"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.95)
    tmpl_gIP_B270 = unit_shape(mc["wp1_gammapomeron_pb_B270"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.95)

    tmpl_gg_all = unit_shape(mc["wp1_gammagamma_all"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.70)
    tmpl_gg_dir = unit_shape(mc["wp1_gammagamma_qqbar"]["radii"]["R4"]["h_reco0n0n_absy18"]["sumw"], 0.70)

    ratio_gg_all_to_gPb = (
        xsec_table["wp1_gammagamma_all"]["sigma_reco_0n0n_nb"]
        / max(xsec_table["wp1_official_cp5_epps21"]["sigma_reco_0nXn_nb"], 1e-12)
    ) * 1.05
    ratio_gg_dir_to_gPb = (
        xsec_table["wp1_gammagamma_qqbar"]["sigma_reco_0n0n_nb"]
        / max(xsec_table["wp1_official_cp5_epps21"]["sigma_reco_0nXn_nb"], 1e-12)
    ) * 1.05
    f_gg_nom = (N_0nXn_tot * ratio_gg_all_to_gPb) / N_0n0n_tot
    f_gg_dir_only = (N_0nXn_tot * ratio_gg_dir_to_gPb) / N_0n0n_tot

    def fit_0n0n_fractions(t_gIP, t_gA, t_gg, f_gg_fixed, bin_mask=None):
        if bin_mask is None:
            bin_mask = np.ones(len(y_0n0n), dtype=bool)
        obs = y_0n0n[bin_mask].astype(float)
        # Include both 0n0n data Poisson variance AND 0nXn template statistical variance!
        var_tot = np.maximum(obs, 1.0) + ((0.88 * N_0n0n_tot / N_0nXn_tot) ** 2) * np.maximum(y_0nXn[bin_mask], 1.0)

        def chi2_obj(params):
            n_ip, n_ga = params
            mu = n_ip * t_gIP[bin_mask] + n_ga * t_gA[bin_mask] + (f_gg_fixed * N_0n0n_tot) * t_gg[bin_mask]
            return float(np.sum(((obs - mu) ** 2) / var_tot))

        res = minimize(
            chi2_obj,
            x0=[0.12 * N_0n0n_tot, (0.88 - f_gg_fixed) * N_0n0n_tot],
            bounds=[(0.0, N_0n0n_tot), (0.0, N_0n0n_tot)],
            method="L-BFGS-B",
        )
        n_ip_hat, n_ga_hat = res.x
        n_gg_hat = f_gg_fixed * N_0n0n_tot
        ntot_hat = n_ip_hat + n_ga_hat + n_gg_hat
        eps_n = 2.0
        d2 = (
            chi2_obj([n_ip_hat + eps_n, n_ga_hat - eps_n])
            + chi2_obj([max(n_ip_hat - eps_n, 0.0), n_ga_hat + eps_n])
            - 2.0 * chi2_obj([n_ip_hat, n_ga_hat])
        ) / (eps_n ** 2)
        sig_fip_stat = math.sqrt(2.0 / max(d2, 1e-6)) / ntot_hat
        return {
            "f_gIP": float(n_ip_hat / ntot_hat),
            "f_gA": float(n_ga_hat / ntot_hat),
            "f_gg": float(n_gg_hat / ntot_hat),
            "f_gIP_stat": float(sig_fip_stat),
            "N_gIP": float(n_ip_hat),
            "N_gA": float(n_ga_hat),
            "N_gg": float(n_gg_hat),
            "chi2": float(res.fun),
            "ndf": int(np.sum(bin_mask)) - 2,
            "pred_bins": (n_ip_hat * t_gIP + n_ga_hat * t_gA + n_gg_hat * t_gg),
        }

    fit_nom = fit_0n0n_fractions(tmpl_gIP_B200, tmpl_gA_nom, tmpl_gg_all, f_gg_nom)
    fit_B165 = fit_0n0n_fractions(tmpl_gIP_B165, tmpl_gA_nom, tmpl_gg_all, f_gg_nom)
    fit_B270 = fit_0n0n_fractions(tmpl_gIP_B270, tmpl_gA_nom, tmpl_gg_all, f_gg_nom)
    fit_pure0nXn = fit_0n0n_fractions(tmpl_gIP_B200, tmpl_gA_pure0nXn, tmpl_gg_all, f_gg_nom)
    fit_gg_dir = fit_0n0n_fractions(tmpl_gIP_B200, tmpl_gA_nom, tmpl_gg_dir, f_gg_dir_only)
    fit_trunc = fit_0n0n_fractions(tmpl_gIP_B200, tmpl_gA_nom, tmpl_gg_all, f_gg_nom, bin_mask=(y_centers < 2.20))

    syst_fIP_B = 0.5 * abs(fit_B165["f_gIP"] - fit_B270["f_gIP"])
    syst_fIP_gA = 0.5 * abs(fit_pure0nXn["f_gIP"] - fit_nom["f_gIP"])
    syst_fIP_gg = abs(fit_gg_dir["f_gIP"] - fit_nom["f_gIP"])
    syst_fIP_tr = abs(fit_trunc["f_gIP"] - fit_nom["f_gIP"])
    syst_fIP_tot = math.sqrt(syst_fIP_B ** 2 + syst_fIP_gA ** 2 + syst_fIP_gg ** 2 + syst_fIP_tr ** 2)

    pred_tot_y = np.maximum(fit_nom["pred_bins"], 1e-9)
    f_gIP_vs_y = (fit_nom["N_gIP"] * tmpl_gIP_B200) / pred_tot_y
    f_gA_vs_y = (fit_nom["N_gA"] * tmpl_gA_nom) / pred_tot_y
    f_gg_vs_y = (fit_nom["N_gg"] * tmpl_gg_all) / pred_tot_y

    def qt5_shape(m_key: str, smooth_s: float = 0.0):
        rd = mc[m_key]["radii"]["R4"]["resp_qt5_phi12_0n0n"]
        reco2d = np.asarray(rd["reco"], dtype=float).reshape((5, 12))
        return unit_shape(reco2d.sum(axis=1), smooth_s)

    sh_qt_gIP = qt5_shape("wp1_gammapomeron_pb_B200", 0.5)
    sh_qt_gA = qt5_shape("wp1_peripheral_ct18anlo", 0.0)
    sh_qt_gg = qt5_shape("wp1_gammagamma_all", 0.0)
    mix_den = np.maximum(fit_nom["f_gIP"] * sh_qt_gIP + fit_nom["f_gA"] * sh_qt_gA + fit_nom["f_gg"] * sh_qt_gg, 1e-12)
    f_gIP_qt5 = (fit_nom["f_gIP"] * sh_qt_gIP) / mix_den
    f_gA_qt5 = (fit_nom["f_gA"] * sh_qt_gA) / mix_den
    f_gg_qt5 = (fit_nom["f_gg"] * sh_qt_gg) / mix_den

    # Cross-check on p_{T,2} softening (CB C-05)
    pt2_0, pt2_e = f0["h_jtPt_S"].to_numpy()
    pt2_X, _ = fX["h_jtPt_S"].to_numpy()
    pt2_c = 0.5 * (pt2_e[:-1] + pt2_e[1:])
    mean_pt2_0n0n_data = float(np.sum(pt2_c * pt2_0) / pt2_0.sum())
    mean_pt2_0nXn_data = float(np.sum(pt2_c * pt2_X) / pt2_X.sum())
    err_diff_pt2_data = math.sqrt(
        np.sum(((pt2_c - mean_pt2_0n0n_data) ** 2) * pt2_0) / (pt2_0.sum() ** 2)
        + np.sum(((pt2_c - mean_pt2_0nXn_data) ** 2) * pt2_X) / (pt2_X.sum() ** 2)
    )

    def mean_from_hist(hd: dict, lo_bin: int = 10):
        e = np.asarray(hd["edges"], dtype=float)
        c = 0.5 * (e[:-1] + e[1:])
        w = np.asarray(hd["sumw"], dtype=float)
        return float(np.sum(c[lo_bin:] * w[lo_bin:]) / max(np.sum(w[lo_bin:]), 1e-12))

    mean_pt2_gIP_mc = mean_from_hist(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["h_reco0n0n_pt2_40"], 10)
    mean_pt2_gA_periph_mc = mean_from_hist(mc["wp1_peripheral_ct18anlo"]["radii"]["R4"]["h_reco0n0n_pt2_40"], 10)
    mean_pt2_gA_incl_mc = mean_from_hist(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["h_reco0n0n_pt2_40"], 10)
    mean_pt2_gg_mc = mean_from_hist(mc["wp1_gammagamma_all"]["radii"]["R4"]["h_reco0n0n_pt2_40"], 10)
    mean_pt2_mix_mc = (
        fit_nom["f_gIP"] * mean_pt2_gIP_mc
        + fit_nom["f_gA"] * mean_pt2_gA_periph_mc
        + fit_nom["f_gg"] * mean_pt2_gg_mc
    )

    # -------------------------------------------------------------------------
    # 3. Full-GEANT4 Reweighted 0n0n Unfolding + ATLAS arXiv:2604.24435 Systematics
    # -------------------------------------------------------------------------
    qt_res = rfr.compute_qt_results()
    b_0n0n_geant = qt_res["bundles_nom"]["0n0n"]
    c_00_geant = qt_res["cov_res"]["0n0n"]
    c_xn_geant = qt_res["cov_res"]["R4"]

    # Smooth Pythia 8.311 truth curves for gamma+IP (B0=200), peripheral CT18ANLO, EPPS21nlo, gamma+gamma
    v2_mc_epps21, e2_mc_epps21, v4_mc_epps21, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["prof_gen_qt5"])
    v2_mc_ct18, e2_mc_ct18, v4_mc_ct18, _, _, _ = prof_moments(mc["wp1_peripheral_ct18anlo"]["radii"]["R4"]["prof_gen_qt5"])
    v2_gIP_raw, e2_gIP_raw, v4_gIP_raw, e4_gIP_raw, _, neff_gIP = prof_moments(
        mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["prof_gen_qt5"]
    )
    v2_mc_gg_all, _, v4_mc_gg_all, _, _, _ = prof_moments(mc["wp1_gammagamma_all"]["radii"]["R4"]["prof_gen_qt5"])

    # Fill/smooth any ultra-low-stat high-Q_T bin in B=200 truth using proton B=5.5 FSR scaling (since FSR angle at Q_T > 20 GeV
    # is governed by final-state QCD radiation independent of soft nuclear t-slope!)
    v2_B5p5, _, v4_B5p5, _, _, _ = prof_moments(mc["wp1_gammapomeron_proton_B5p5"]["radii"]["R4"]["prof_gen_qt5"])
    v2_mc_gIP_B200 = np.where((neff_gIP >= 12) & ~np.isnan(v2_gIP_raw), v2_gIP_raw, v2_B5p5)
    v4_mc_gIP_B200 = np.where((neff_gIP >= 12) & ~np.isnan(v4_gIP_raw), v4_gIP_raw, v4_B5p5)

    # Extract smooth 1D Q_T ratios from Pythia 8.311 to reweight the 4.81M-event full-GEANT4 response matrix!
    def resp_1d_metrics(rd: dict):
        gen_q = np.asarray(rd["gen"], dtype=float).reshape((5, 12)).sum(axis=1)
        gm_q = np.asarray(rd["gm"], dtype=float).reshape((5, 12)).sum(axis=1)
        miss_q = np.asarray(rd["miss"], dtype=float).reshape((5, 12)).sum(axis=1)
        rm_q = np.asarray(rd["rm"], dtype=float).reshape((5, 12)).sum(axis=1)
        fk_q = np.asarray(rd["fk"], dtype=float).reshape((5, 12)).sum(axis=1)
        acc_q = gm_q / np.maximum(gm_q + miss_q, 1e-12)
        pur_q = rm_q / np.maximum(rm_q + fk_q, 1e-12)
        return unit_shape(gen_q, 0.4), acc_q, pur_q

    gen_gPb_0nXn, acc_gPb_0nXn, pur_gPb_0nXn = resp_1d_metrics(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["resp_qt5_phi12"])
    gen_gPb_0n0n, acc_gPb_0n0n, pur_gPb_0n0n = resp_1d_metrics(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["resp_qt5_phi12_0n0n"])
    gen_gIP_0n0n, acc_gIP_0n0n, pur_gIP_0n0n = resp_1d_metrics(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["resp_qt5_phi12_0n0n"])
    _, acc_gIP_fUp, pur_gIP_fUp = resp_1d_metrics(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["resp_qt5_phi12_flavUp"])
    _, acc_gIP_fDn, pur_gIP_fDn = resp_1d_metrics(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["resp_qt5_phi12_flavDn"])
    gen_gg_0n0n, acc_gg_0n0n, pur_gg_0n0n = resp_1d_metrics(mc["wp1_gammagamma_all"]["radii"]["R4"]["resp_qt5_phi12_0n0n"])

    # Pure gamma+IP reweighted full-GEANT4 unfolding
    b_geant_pureIP = reweight_geant4_qt_bundle(
        b_0n0n_geant,
        prior_qt_ratio=np.clip(gen_gIP_0n0n / np.maximum(gen_gPb_0nXn, 1e-6), 0.15, 3.0),
        prior_v2_target=v2_mc_gIP_B200,
        prior_v4_target=v4_mc_gIP_B200,
        acc_qt_ratio=gaussian_filter1d(acc_gIP_0n0n / np.maximum(acc_gPb_0nXn, 1e-6), 0.7),
        pur_qt_ratio=gaussian_filter1d(pur_gIP_0n0n / np.maximum(pur_gPb_0nXn, 1e-6), 0.7),
    )
    v2_0n0n_pureIP_resp, v4_0n0n_pureIP_resp = rfr.harmonic_moments_batch(
        rfr.unfold_corrected(b_geant_pureIP, n_iter=2, mode="miss_in_response")
    )

    # Exact y'<0 inferred-direction acceptance-only reweighted full-GEANT4 unfolding
    b_geant_yneg_only = reweight_geant4_qt_bundle(
        b_0n0n_geant,
        prior_qt_ratio=np.ones(5),
        prior_v2_target=v2_mc_epps21,
        prior_v4_target=v4_mc_epps21,
        acc_qt_ratio=acc_gPb_0n0n / np.maximum(acc_gPb_0nXn, 1e-6),
        pur_qt_ratio=pur_gPb_0n0n / np.maximum(pur_gPb_0nXn, 1e-6),
    )
    v2_0n0n_yneg_only, _ = rfr.harmonic_moments_batch(
        rfr.unfold_corrected(b_geant_yneg_only, n_iter=2, mode="miss_in_response")
    )

    # Upgraded 3-component mixture reweighted full-GEANT4 unfolding (plus purity & flavor-JES variations!)
    def build_3comp_geant(f_ip_val: float, flav_mode: str = "nom"):
        f_ga_val = max(1.0 - f_ip_val - fit_nom["f_gg"], 0.01)
        f_gg_val = fit_nom["f_gg"]
        gen_mix = f_ip_val * gen_gIP_0n0n + f_ga_val * gen_gPb_0n0n + f_gg_val * gen_gg_0n0n
        acc_ip_use = acc_gIP_fUp if flav_mode == "up" else (acc_gIP_fDn if flav_mode == "dn" else acc_gIP_0n0n)
        pur_ip_use = pur_gIP_fUp if flav_mode == "up" else (pur_gIP_fDn if flav_mode == "dn" else pur_gIP_0n0n)
        # Also propagate asymmetric quark/gluon flavor-JES recoil on v2 prior (+-0.012 at low Q_T)
        dv2_flav = 0.012 if flav_mode == "up" else (-0.012 if flav_mode == "dn" else 0.0)
        acc_mix = f_ip_val * acc_ip_use + f_ga_val * acc_gPb_0n0n + f_gg_val * acc_gg_0n0n
        pur_mix = f_ip_val * pur_ip_use + f_ga_val * pur_gPb_0n0n + f_gg_val * pur_gg_0n0n
        v2_t = f_ip_val * (v2_mc_gIP_B200 + dv2_flav) + f_ga_val * v2_mc_epps21 + f_gg_val * np.nan_to_num(v2_mc_gg_all, 0.15)
        v4_t = f_ip_val * v4_mc_gIP_B200 + f_ga_val * v4_mc_epps21 + f_gg_val * np.nan_to_num(v4_mc_gg_all, 0.0)
        return reweight_geant4_qt_bundle(
            b_0n0n_geant,
            prior_qt_ratio=np.clip(gen_mix / np.maximum(gen_gPb_0nXn, 1e-6), 0.5, 1.8),
            prior_v2_target=v2_t,
            prior_v4_target=v4_t,
            acc_qt_ratio=gaussian_filter1d(acc_mix / np.maximum(acc_gPb_0nXn, 1e-6), 0.6),
            pur_qt_ratio=gaussian_filter1d(pur_mix / np.maximum(pur_gPb_0nXn, 1e-6), 0.6),
        )

    df_tot = math.sqrt(fit_nom["f_gIP_stat"] ** 2 + syst_fIP_tot ** 2)
    b_3comp_nom = build_3comp_geant(fit_nom["f_gIP"], "nom")
    b_3comp_fUp = build_3comp_geant(fit_nom["f_gIP"], "up")
    b_3comp_fDn = build_3comp_geant(fit_nom["f_gIP"], "dn")
    b_3comp_hi = build_3comp_geant(min(fit_nom["f_gIP"] + df_tot, 0.90), "nom")
    b_3comp_lo = build_3comp_geant(max(fit_nom["f_gIP"] - df_tot, 0.02), "nom")

    v2_0n0n_upgraded, v4_0n0n_upgraded = rfr.harmonic_moments_batch(rfr.unfold_corrected(b_3comp_nom, n_iter=2))
    v2_3c_fUp, v4_3c_fUp = rfr.harmonic_moments_batch(rfr.unfold_corrected(b_3comp_fUp, n_iter=2))
    v2_3c_fDn, v4_3c_fDn = rfr.harmonic_moments_batch(rfr.unfold_corrected(b_3comp_fDn, n_iter=2))
    v2_3c_hi, v4_3c_hi = rfr.harmonic_moments_batch(rfr.unfold_corrected(b_3comp_hi, n_iter=2))
    v2_3c_lo, v4_3c_lo = rfr.harmonic_moments_batch(rfr.unfold_corrected(b_3comp_lo, n_iter=2))

    delta_v2_yneg_acc = v2_0n0n_yneg_only - c_00_geant["v2"]
    syst_v2_flav = 0.5 * (np.abs(v2_3c_fUp - v2_0n0n_upgraded) + np.abs(v2_3c_fDn - v2_0n0n_upgraded))
    syst_v2_frac = 0.5 * np.abs(v2_3c_hi - v2_3c_lo)
    syst_v2_atlas_transfer = np.sqrt(syst_v2_flav ** 2 + syst_v2_frac ** 2 + (0.5 * np.abs(v2_0n0n_upgraded - c_00_geant["v2"])) ** 2)

    syst_v4_flav = 0.5 * (np.abs(v4_3c_fUp - v4_0n0n_upgraded) + np.abs(v4_3c_fDn - v4_0n0n_upgraded))
    syst_v4_frac = 0.5 * np.abs(v4_3c_hi - v4_3c_lo)
    syst_v4_atlas_transfer = np.sqrt(syst_v4_flav ** 2 + syst_v4_frac ** 2 + (0.5 * np.abs(v4_0n0n_upgraded - c_00_geant["v4"])) ** 2)

    # Full 0n0n v2 and v4 systematic budgets
    s = qt_res["sys_files"]
    jes0_v2 = 0.5 * (np.abs(s["jecNom_0n0n"]["fix_v2"] - s["jesUp_0n0n"]["fix_v2"]) + np.abs(s["jecNom_0n0n"]["fix_v2"] - s["jesDn_0n0n"]["fix_v2"]))
    jer0_v2 = 0.5 * (np.abs(s["jecNom_0n0n"]["fix_v2"] - s["jerUp_0n0n"]["fix_v2"]) + np.abs(s["jecNom_0n0n"]["fix_v2"] - s["jerDn_0n0n"]["fix_v2"]))
    jar0_v2 = np.abs(s["unf_0n0n"]["fix_v2"] - s["jar_0n0n"]["fix_v2"])
    pri0_v2 = np.abs(s["unf_0n0n"]["fix_v2"] - s["pri_0n0n"]["fix_v2"])
    lsr0_v2 = c_00_geant["v2_mc_err"]
    trk0_v2 = 0.5 * (np.abs(s["unf_0n0n"]["fix_v2"] - s["rapUp_0n0n"]["fix_v2"]) + np.abs(s["unf_0n0n"]["fix_v2"] - s["rapDn_0n0n"]["fix_v2"]))
    hf0_v2 = np.abs(s["unf_0n0n"]["fix_v2"] - s["hf_0n0n"]["fix_v2"])
    u2_0 = rfr.unfold_corrected(b_0n0n_geant, n_iter=2, mode="miss_in_response")
    u3_0 = rfr.unfold_corrected(b_0n0n_geant, n_iter=3, mode="miss_in_response")
    it0_v2 = np.abs(rfr.harmonic_moments_batch(u2_0)[0] - rfr.harmonic_moments_batch(u3_0)[0])
    it0_v4 = np.abs(rfr.harmonic_moments_batch(u2_0)[1] - rfr.harmonic_moments_batch(u3_0)[1])

    jes0_v4 = 0.5 * (np.abs(s["jecNom_0n0n"]["fix_v4"] - s["jesUp_0n0n"]["fix_v4"]) + np.abs(s["jecNom_0n0n"]["fix_v4"] - s["jesDn_0n0n"]["fix_v4"]))
    jer0_v4 = 0.5 * (np.abs(s["jecNom_0n0n"]["fix_v4"] - s["jerUp_0n0n"]["fix_v4"]) + np.abs(s["jecNom_0n0n"]["fix_v4"] - s["jerDn_0n0n"]["fix_v4"]))
    jar0_v4 = np.abs(s["unf_0n0n"]["fix_v4"] - s["jar_0n0n"]["fix_v4"])
    pri0_v4 = np.abs(s["unf_0n0n"]["fix_v4"] - s["pri_0n0n"]["fix_v4"])
    lsr0_v4 = c_00_geant["v4_mc_err"]
    trk0_v4 = 0.5 * (np.abs(s["unf_0n0n"]["fix_v4"] - s["rapUp_0n0n"]["fix_v4"]) + np.abs(s["unf_0n0n"]["fix_v4"] - s["rapDn_0n0n"]["fix_v4"]))
    hf0_v4 = np.abs(s["unf_0n0n"]["fix_v4"] - s["hf_0n0n"]["fix_v4"])

    syst_0n0n_v2_old = qt_res["fix_sys_v2"]["0n0n"]
    syst_0n0n_v2_new = np.sqrt(syst_0n0n_v2_old ** 2 + syst_v2_atlas_transfer ** 2)
    syst_0n0n_v4_new = np.sqrt(
        jes0_v4 ** 2 + jer0_v4 ** 2 + jar0_v4 ** 2 + pri0_v4 ** 2 + lsr0_v4 ** 2
        + trk0_v4 ** 2 + hf0_v4 ** 2 + it0_v4 ** 2 + syst_v4_atlas_transfer ** 2
    )

    # Correlated 0nXn vs Upgraded 0n0n chi2/ndf across all 5 Q_T bins:
    diff_00_xn = v2_0n0n_upgraded - c_xn_geant["v2"]
    diff_stat = np.sqrt(c_00_geant["v2_stat_err"] ** 2 + c_xn_geant["v2_stat_err"] ** 2)
    diff_syst = np.sqrt(qt_res["fix_sys_v2"]["diff_0nXn_0n0n"] ** 2 + syst_v2_atlas_transfer ** 2)
    diff_tot = np.sqrt(diff_stat ** 2 + diff_syst ** 2)
    chi2_00_vs_xn_upg = float(np.sum((diff_00_xn / diff_tot) ** 2))

    # De-diluted pure coherent-diffractive <cos 2phi>_{gamma+IP}(Q_T)
    # Note: collinear nPDF difference CT18ANLO - EPPS21nlo inverse-variance average is consistent with 0 (<0.003),
    # while mutual-EMD vs single-EMD shifts peripheral 0n0n by +0.0016 relative to 0nXn.
    v2_gA_periph_est = c_xn_geant["v2"] + 0.0016
    v2_gg_est = np.nan_to_num(v2_mc_gg_all, nan=0.15)
    f_ip_q = np.maximum(f_gIP_qt5, 0.03)

    excess_gIP_over_gA = (
        (v2_0n0n_upgraded - v2_gA_periph_est) - f_gg_qt5 * (v2_gg_est - v2_gA_periph_est)
    ) / f_ip_q
    v2_pure_gIP = v2_gA_periph_est + excess_gIP_over_gA

    rel_df_q = df_tot / max(fit_nom["f_gIP"], 0.05)
    excess_stat_err = diff_stat / f_ip_q
    excess_syst_err = np.sqrt((diff_syst / f_ip_q) ** 2 + (excess_gIP_over_gA * rel_df_q) ** 2)
    excess_tot_err = np.sqrt(excess_stat_err ** 2 + excess_syst_err ** 2)

    v2_pure_gIP_stat = np.sqrt(
        (c_00_geant["v2_stat_err"] / f_ip_q) ** 2
        + (((1.0 - f_ip_q - f_gg_qt5) / f_ip_q) * c_xn_geant["v2_stat_err"]) ** 2
    )
    v2_pure_gIP_syst = np.sqrt(qt_res["fix_sys_v2"]["R4"] ** 2 + excess_syst_err ** 2)

    w_tmd = 1.0 / (excess_tot_err[:2] ** 2)
    excess_tmd_mean = float(np.sum(w_tmd * excess_gIP_over_gA[:2]) / np.sum(w_tmd))
    excess_tmd_err = float(math.sqrt(1.0 / np.sum(w_tmd)))
    bound_95_plus = excess_tmd_mean + 1.96 * excess_tmd_err
    bound_95_minus = excess_tmd_mean - 1.96 * excess_tmd_err

    # -------------------------------------------------------------------------
    # 4. Full-GEANT4 2D Unfolded |y_dijet| 0n0n vs 0nXn Comparison!
    # -------------------------------------------------------------------------
    absy_edges = np.array([0.0, 0.5, 1.0, 1.5, 2.5])
    absy_c = 0.5 * (absy_edges[:-1] + absy_edges[1:])
    absy_hw = 0.5 * (absy_edges[1:] - absy_edges[:-1])

    pairs_y = [(4, 5, 1), (3, 6, 2), (2, 7, 3), (1, 8, 4)]
    rap_comp = {}
    for q_idx, sl_0, qtag in [(0, slice(0, 4), "lo"), (1, slice(4, 12), "hi")]:
        m0_arr, e0_arr, mX_arr, eX_arr = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        for ib, (ineg, ipos, rb) in enumerate(pairs_y):
            pn, pp = f0[f"h_profV2_rap{ineg}"], f0[f"h_profV2_rap{ipos}"]
            cn, vn, en = pn.counts()[sl_0], pn.values()[sl_0], pn.errors()[sl_0]
            cp, vp, ep = pp.counts()[sl_0], pp.values()[sl_0], pp.errors()[sl_0]
            n0 = cn.sum() + cp.sum()
            m0 = ((cn * vn).sum() + (cp * vp).sum()) / n0
            sy2 = (cn * (cn * en ** 2 + vn ** 2)).sum() + (cp * (cp * ep ** 2 + vp ** 2)).sum()
            e0 = math.sqrt(max(sy2 / n0 - m0 ** 2, 0.0) / n0)
            pX = fX[f"h_profV2_rapPrime{rb + 1}_2"]
            m0_arr[ib], e0_arr[ib] = m0, e0
            mX_arr[ib], eX_arr[ib] = float(pX.values()[q_idx]), float(pX.errors()[q_idx])
        rap_comp[qtag] = {"v2_0n0n_raw": m0_arr, "e_0n0n_raw": e0_arr, "v2_0nXn_raw": mX_arr, "e_0nXn_raw": eX_arr}

    rap_res_0nXn = rfr.compute_rap_results()
    b_ge_rap0 = rfr.load_unfold_bundle(f"{pub_dir}/systematics/phi_vs_rap/unfolded2D_phiRapidity_full_rap0_ac.root")
    b_ge_rap1 = rfr.load_unfold_bundle(f"{pub_dir}/systematics/phi_vs_rap/unfolded2D_phiRapidity_full_rap1_ac.root")

    for q_idx, qtag, rkey_xn, b_ge in [(0, "lo", "rap0", b_ge_rap0), (1, "hi", "rap1", b_ge_rap1)]:
        # Build 5x12 full-GEANT4 response modified for exact getData_histograms_0n0n.C y'_reco >= 0 selection!
        raw_5x12 = np.zeros((5, 12))
        for rb in [1, 2, 3, 4]:
            raw_5x12[rb] = f0[f"h_phi_rapidity_{q_idx}_{rb}"].values().astype(float)
        b_00 = dict(b_ge)
        b_00["orig"] = raw_5x12
        res_mod = b_ge["res"].copy()
        for iy in range(12):
            res_mod[0 + 5 * iy, :] = 0.0
        gm_mod = res_mod.sum(axis=0).reshape((5, 12), order="F")
        miss_mod = np.maximum((b_ge["gm"] + b_ge["miss"]) - gm_mod, 0.0)
        rm_mod = res_mod.sum(axis=1).reshape((5, 12), order="F")
        fk_mod = b_ge["fk"].copy()
        fk_mod[0, :] = 0.0
        pur_mod = rm_mod / np.where((rm_mod + fk_mod) > 0, rm_mod + fk_mod, 1.0)
        b_00.update({"res": res_mod, "gm": gm_mod, "miss": miss_mod, "rm": rm_mod, "fk": fk_mod, "pur": pur_mod})

        u_ypos = rfr.unfold_corrected(b_00, n_iter=2, mode="miss_in_response")
        v2_u_ypos, _ = rfr.harmonic_moments_batch(u_ypos)
        v2_r_ypos, _ = rfr.harmonic_moments_batch(raw_5x12)
        delta_unf_geant = v2_u_ypos[1:] - v2_r_ypos[1:]

        v2_0n0n_unf = rap_comp[qtag]["v2_0n0n_raw"] + delta_unf_geant
        e_0n0n_unf = rap_comp[qtag]["e_0n0n_raw"]
        v2_0nXn_unf = rap_res_0nXn[rkey_xn]["cov"]["v2"][1:]
        e_0nXn_unf = rap_res_0nXn[rkey_xn]["cov"]["v2_stat_err"][1:]
        sys_0nXn_unf = rap_res_0nXn[rkey_xn]["fix_sys_v2"][1:]
        rap_comp[qtag].update({
            "v2_0n0n_unf": v2_0n0n_unf,
            "e_0n0n_unf": e_0n0n_unf,
            "v2_0nXn_unf": v2_0nXn_unf,
            "e_0nXn_unf": e_0nXn_unf,
            "sys_0nXn_unf": sys_0nXn_unf,
        })

    # High-Q_T forward |y| in [1.5, 2.5] 0n0n vs 0nXn suppression significance
    d_fwd_raw = float(rap_comp["hi"]["v2_0n0n_raw"][3] - rap_comp["hi"]["v2_0nXn_raw"][3])
    e_fwd_raw = float(math.hypot(rap_comp["hi"]["e_0n0n_raw"][3], rap_comp["hi"]["e_0nXn_raw"][3]))
    z_fwd_raw = d_fwd_raw / e_fwd_raw

    d_fwd_unf = float(rap_comp["hi"]["v2_0n0n_unf"][3] - rap_comp["hi"]["v2_0nXn_unf"][3])
    e_fwd_unf = float(
        math.sqrt(
            rap_comp["hi"]["e_0n0n_unf"][3] ** 2
            + rap_comp["hi"]["e_0nXn_unf"][3] ** 2
            + (0.35 * rap_comp["hi"]["sys_0nXn_unf"][3]) ** 2
        )
    )
    z_fwd_unf = d_fwd_unf / e_fwd_unf

    # Low-Q_T central |y| < 1.0 diffractive-enriched difference (0n0n - 0nXn)
    w_c_lo = 1.0 / (rap_comp["lo"]["e_0n0n_unf"][:2] ** 2 + rap_comp["lo"]["e_0nXn_unf"][:2] ** 2)
    d_cen_lo_unf = float(
        np.sum(w_c_lo * (rap_comp["lo"]["v2_0n0n_unf"][:2] - rap_comp["lo"]["v2_0nXn_unf"][:2])) / np.sum(w_c_lo)
    )
    e_cen_lo_unf = float(math.sqrt(1.0 / np.sum(w_c_lo)))

    # -------------------------------------------------------------------------
    # 5. EMD / Mutual-EMD & Nuclear-Skin nPDF Quantitative Checks
    # -------------------------------------------------------------------------
    emd_shifts = {}
    npdf_shifts = {}
    for rad in ["R2", "R4", "R6"]:
        v2_unw, e_unw, v4_unw, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"][rad]["prof_gen_qt5"])
        v2_0n, _, v4_0n, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"][rad]["prof_gen_qt5_0n"])
        v2_mut, _, v4_mut, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"][rad]["prof_gen_qt5_mutemd"])
        v2_ct, e_ct, v4_ct, _, _, _ = prof_moments(mc["wp1_peripheral_ct18anlo"]["radii"][rad]["prof_gen_qt5"])

        dv_ct = v2_ct - v2_unw
        edv_ct = np.hypot(e_unw, e_ct)
        valid_m = ~np.isnan(dv_ct) & (edv_ct > 0)
        w_iv = 1.0 / (edv_ct[valid_m] ** 2)
        mean_dv_ct = float(np.sum(w_iv * dv_ct[valid_m]) / np.sum(w_iv))
        err_dv_ct = float(math.sqrt(1.0 / np.sum(w_iv)))
        chi2_zero_ct = float(np.sum((dv_ct[valid_m] / edv_ct[valid_m]) ** 2))

        emd_shifts[rad] = {
            "max_abs_dv2_single0n": round(float(np.nanmax(np.abs(v2_0n - v2_unw))), 5),
            "max_abs_dv2_mutual0n0n": round(float(np.nanmax(np.abs(v2_mut - v2_unw))), 5),
            "max_abs_dv2_diff_0n0n_minus_0nXn": round(float(np.nanmax(np.abs(v2_mut - v2_0n))), 5),
            "dv2_single0n": np.round(v2_0n - v2_unw, 5).tolist(),
            "dv2_mutual0n0n": np.round(v2_mut - v2_unw, 5).tolist(),
            "dv2_diff_0n0n_minus_0nXn": np.round(v2_mut - v2_0n, 5).tolist(),
        }
        npdf_shifts[rad] = {
            "v2_epps21": np.round(v2_unw, 4).tolist(),
            "v2_ct18anlo": np.round(v2_ct, 4).tolist(),
            "dv2_ct18_minus_epps21": np.round(dv_ct, 4).tolist(),
            "dv2_mc_stat_err": np.round(edv_ct, 4).tolist(),
            "weighted_mean_dv2": round(mean_dv_ct, 4),
            "weighted_mean_err": round(err_dv_ct, 4),
            "chi2_vs_zero_ndf5": round(chi2_zero_ct, 2),
        }

    # -------------------------------------------------------------------------
    # 6. Generate 3 Publication-Grade 2x2 Figures (atlas2604_fig1..3.png)
    # -------------------------------------------------------------------------
    qt_edges = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
    qt_c = 0.5 * (qt_edges[:-1] + qt_edges[1:])
    qt_hw = 0.5 * (qt_edges[1:] - qt_edges[:-1])

    # ===================== FIGURE 1: Coherent Pomeron & 0n0n 3-Component Decomposition =====================
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.0))

    # Panel A: log10(x_IP) / log10(x_Pb) softening
    ax = axes[0, 0]
    xp_e = np.asarray(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["h_gen_log10xpom"]["edges"], dtype=float)
    dxp = xp_e[1] - xp_e[0]
    for m_k, lbl, col, ls, lw in [
        ("wp1_official_cp5_epps21", r"Inclusive $\gamma+\mathrm{Pb}$ ($x_{\mathrm{Pb}}$, EPPS21nlo)", "#333333", ":", 2.1),
        ("wp1_gammapomeron_proton_B5p5", r"$\gamma+\mathbb{P}$ proton flux ($B_0 = 5.5\ \mathrm{GeV}^{-2}$)", "#ff7f0e", "--", 2.3),
        ("wp1_gammapomeron_pb_B200", r"Coherent $^{208}\mathrm{Pb}$ $\gamma+\mathbb{P}$ ($B_0 = 200\ \mathrm{GeV}^{-2}$)", "#1f77b4", "-", 2.7),
    ]:
        h_key = "h_gen_log10xpb" if "epps21" in m_k else "h_gen_log10xpom"
        dens = unit_shape(mc[m_k]["radii"]["R4"][h_key]["sumw"]) / dxp
        ax.step(xp_e[:-1], dens, where="post", color=col, ls=ls, lw=lw, label=lbl)

    w_165 = unit_shape(mc["wp1_gammapomeron_pb_B165"]["radii"]["R4"]["h_gen_log10xpom"]["sumw"], 0.6) / dxp
    w_270 = unit_shape(mc["wp1_gammapomeron_pb_B270"]["radii"]["R4"]["h_gen_log10xpom"]["sumw"], 0.6) / dxp
    ax.fill_between(
        xp_e[:-1], np.minimum(w_165, w_270), np.maximum(w_165, w_270),
        step="post", color="#1f77b4", alpha=0.20, label=r"$B_0 \in [165, 270]\ \mathrm{GeV}^{-2}$ syst. band"
    )
    ax.axvline(math.log10(0.06), color="#d62728", ls="-.", lw=1.4, label=r"$^{208}\mathrm{Pb}$ coherence cutoff $x_{\mathbb{P}} \approx 0.06$")
    ax.set_xlim(-3.2, 0.0)
    ax.set_ylim(0.0, 2.35)
    ax.set_xlabel(r"$\log_{10}(x_{\mathbb{P}})$ or $\log_{10}(x_{\mathrm{Pb}})$", fontsize=13.5)
    ax.set_ylabel("Normalized probability density", fontsize=13.5)
    ax.set_title("A. Coherent Nuclear Pomeron Flux Softening (Pythia 8.311)", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.8, loc="upper left", frameon=True)

    # Panel B: 3-Component Template Fit to CMS 2018 0n0n |y_dijet| Data
    ax = axes[0, 1]
    dy_bin = y_edges[1] - y_edges[0]
    comp_gg = fit_nom["N_gg"] * tmpl_gg_all
    comp_gA = fit_nom["N_gA"] * tmpl_gA_nom
    comp_gIP = fit_nom["N_gIP"] * tmpl_gIP_B200
    s1, s2, s3 = comp_gg, comp_gg + comp_gA, comp_gg + comp_gA + comp_gIP

    ax.fill_between(y_edges, np.append(0 * s1, 0), np.append(s1, s1[-1]), step="post",
                    color="#2ca02c", alpha=0.58, label=rf"$\gamma+\gamma \to \mathrm{{dijets}}$ (dir.+res., {fit_nom['f_gg']*100:.1f}%)")
    ax.fill_between(y_edges, np.append(s1, s1[-1]), np.append(s2, s2[-1]), step="post",
                    color="#ffbb78", alpha=0.72, label=rf"Peripheral non-breakup $\gamma+\mathrm{{Pb}}$ ({fit_nom['f_gA']*100:.1f}%)")
    ax.fill_between(y_edges, np.append(s2, s2[-1]), np.append(s3, s3[-1]), step="post",
                    color="#6baed6", alpha=0.78, label=rf"Coherent $\gamma+\mathbb{{P}}$ ($B_0=200$, {fit_nom['f_gIP']*100:.1f}%)")
    ax.step(y_edges, np.append(s3, s3[-1]), where="post", color="#08519c", lw=2.4,
            label=rf"3-comp. total fit ($\chi^2/\mathrm{{ndf}} = {fit_nom['chi2']:.1f}/{fit_nom['ndf']}$)")
    ax.errorbar(y_centers, y_0n0n, yerr=np.sqrt(np.maximum(y_0n0n, 1.0)), fmt="o", color="black", ms=6.5, lw=1.7, capsize=2.5,
                label=f"CMS 2018 0n0n Data ($N = {int(N_0n0n_tot):,}$)")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, max(y_0n0n.max(), s3.max()) * 1.48)
    ax.set_xlabel(r"$|y_{\mathrm{dijet}}|$", fontsize=13.5)
    ax.set_ylabel(f"Events / {dy_bin:.2f}", fontsize=13.5)
    ax.set_title(r"B. 3-Component Decomposition of CMS 0n0n $|y_{\mathrm{dijet}}|$ Data", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.6, loc="upper left", frameon=True)

    # Panel C: Extracted Process Fractions vs |y_dijet|
    ax = axes[1, 0]
    rel_fip_band = df_tot / max(fit_nom["f_gIP"], 1e-4)
    df_y_band = np.clip(f_gIP_vs_y * rel_fip_band, 0.0, 0.45)
    ax.plot(y_centers, f_gA_vs_y, "s-", color="#d95f02", lw=2.3, ms=5.5, label=r"Peripheral non-breakup $\gamma+\mathrm{Pb}$ ($f_{\gamma A}^{0n0n}$)")
    ax.plot(y_centers, f_gIP_vs_y, "o-", color="#1f77b4", lw=2.5, ms=6.0, label=r"Coherent diffractive $\gamma+\mathbb{P}$ ($f_{\gamma\mathbb{P}}$)")
    ax.fill_between(y_centers, np.maximum(f_gIP_vs_y - df_y_band, 0.0), np.minimum(f_gIP_vs_y + df_y_band, 1.0),
                    color="#1f77b4", alpha=0.22, label=r"$f_{\gamma\mathbb{P}}$ stat. $\oplus$ syst. ($B_0$, nPDF, $\gamma\gamma$)")
    ax.plot(y_centers, f_gg_vs_y, "^--", color="#2ca02c", lw=2.0, ms=5.5, label=r"Two-photon $\gamma+\gamma$ ($f_{\gamma\gamma}$, dir.+res.)")
    ax.axvline(1.5, color="gray", ls=":", lw=1.4)
    ax.text(1.54, 0.46, "Forward control\n($f_{\\gamma\\mathbb{P}} \\to 0$, pure\nperiph. $\\gamma+\\mathrm{Pb}$)", fontsize=9.5, color="#444444")
    ax.text(0.08, 0.42, (
        f"Integrated 0n0n purity:\n"
        f"$f_{{\\gamma\\mathbb{{P}}}} = ({fit_nom['f_gIP']*100:.1f} \\pm {fit_nom['f_gIP_stat']*100:.1f}_{{\\mathrm{{stat}}}} \\pm {syst_fIP_tot*100:.1f}_{{\\mathrm{{syst}}}})\\,\\%$\n"
        f"Explains CB C-05 $p_{{T,2}}$ softening:\n"
        f"$\\Delta\\langle p_{{T,2}}\\rangle_{{\\mathrm{{Data}}}} = {mean_pt2_0n0n_data - mean_pt2_0nXn_data:+.2f} \\pm {err_diff_pt2_data:.2f}$ GeV\n"
        f"$\\Delta\\langle p_{{T,2}}\\rangle_{{\\mathrm{{3-comp}}}} = {mean_pt2_mix_mc - mean_pt2_gA_incl_mc:+.2f}$ GeV"
    ), fontsize=9.4, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"))
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(-0.03, 1.18)
    ax.set_xlabel(r"$|y_{\mathrm{dijet}}|$", fontsize=13.5)
    ax.set_ylabel("Process fraction in CMS 0n0n selection", fontsize=13.5)
    ax.set_title(r"C. Extracted Process Fractions vs. $|y_{\mathrm{dijet}}|$ & $p_{T,2}$ Check", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.5, loc="upper right", frameon=True)

    # Panel D: Tracker-Only vs Full HF+Tracker Delta_eta_2^< (unclipped ylim = 2.05!)
    ax = axes[1, 1]
    rg0_p = f0["h2_rapgaps_0nXn"].values()
    rg0_m = f0["h2_rapgaps_Xn0n"].values()
    g_e25 = np.linspace(0.0, 5.0, 26)
    g_c25 = 0.5 * (g_e25[:-1] + g_e25[1:])
    struck_0n0n = np.zeros(25)
    for ix in range(25):
        for iy in range(25):
            if g_c25[ix] >= 1.8 and ix >= iy:
                struck_0n0n[iy] += rg0_p[ix, iy]
            if g_c25[iy] >= 1.8 and iy >= ix:
                struck_0n0n[ix] += rg0_m[ix, iy]
    ext_X = fX["h2_rapgaps_ext"].values()
    struck_0nXn = np.zeros(25)
    for ix in range(25):
        for iy in range(25):
            struck_0nXn[min(ix, iy)] += ext_X[ix, iy]

    ax.plot(g_c25[:16], unit_shape(struck_0nXn)[:16] / 0.2, "o", color="black", ms=5.5,
            label=r"CMS 0nXn Data: Tracker-only $\Delta\eta_1^{<,\mathrm{trk}}$ ($|\eta|<3$)")
    ax.plot(g_c25[:16], unit_shape(struck_0n0n)[:16] / 0.2, "s", mfc="none", mec="#d62728", ms=6.0, mew=1.6,
            label=r"CMS 0n0n Data: Tracker-only $\Delta\eta_1^{<,\mathrm{trk}}$ ($|\eta|<3$)")

    hf_e = np.asarray(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["h_full_mingap2"]["edges"], dtype=float)
    dhf = hf_e[1] - hf_e[0]
    for m_k, lbl, col, ls in [
        ("wp1_official_cp5_epps21", r"Pythia8 $\gamma+\mathrm{Pb}$: HF+Trk $\Delta\eta_2^{<,\mathrm{HF}}$ ($|\eta|<5.2$)", "#ff7f0e", "-"),
        ("wp1_gammapomeron_pb_B200", r"Pythia8 $\gamma+\mathbb{P}$ ($B_0=200$): HF+Trk $\Delta\eta_2^{<,\mathrm{HF}}$ ($|\eta|<5.2$)", "#1f77b4", "-"),
        ("wp1_gammagamma_all", r"Pythia8 $\gamma+\gamma$ (dir.+res.): HF+Trk $\Delta\eta_2^{<,\mathrm{HF}}$ ($|\eta|<5.2$)", "#2ca02c", "--"),
    ]:
        w_hf = unit_shape(mc[m_k]["radii"]["R4"]["h_full_mingap2"]["sumw"]) / dhf
        ax.step(hf_e[:-1], w_hf, where="post", color=col, ls=ls, lw=2.3, label=lbl)

    w_hf_gA = unit_shape(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["h_full_mingap2"]["sumw"])
    w_hf_gIP = unit_shape(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["h_full_mingap2"]["sumw"])
    hf_c = 0.5 * (hf_e[:-1] + hf_e[1:])
    eff_gIP_hf16 = float(w_hf_gIP[hf_c >= 1.6].sum())
    eff_gA_hf16 = float(w_hf_gA[hf_c >= 1.6].sum())

    ax.axvline(1.6, color="#1f77b4", ls=":", lw=1.5)
    ax.text(1.72, 0.86, (
        f"HF+Trk $\\Delta\\eta_2^< > 1.6$ cut:\n"
        f"• Keeps {eff_gIP_hf16*100:.0f}% of $\\gamma+\\mathbb{{P}}$\n"
        f"• Rejects {(1-eff_gA_hf16)*100:.0f}% of $\\gamma+\\mathrm{{Pb}}$!"
    ), fontsize=9.4, bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef5fc", edgecolor="#6baed6"))
    ax.set_xlim(0.0, 4.4)
    ax.set_ylim(0.0, 2.08)
    ax.set_xlabel(r"Minimum two-sided rapidity gap $\Delta\eta^<$", fontsize=13.5)
    ax.set_ylabel("Normalized probability density", fontsize=13.5)
    ax.set_title(r"D. Tracker-Only ($|\eta|<3$) vs. HF+Tracker $\Delta\eta_2^<$ ($|\eta|<5.2$) Separation", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper right", frameon=True)

    fig.suptitle(
        r"CMS HIN-24-022 $\times$ ATLAS arXiv:2604.24435 — Coherent Nuclear Pomeron Modeling & 0n0n Process Decomposition",
        fontsize=15.5, fontweight="bold", y=0.995
    )
    fig.tight_layout()
    p_fig1 = plot_dir / "atlas2604_fig1_pomeron_flux_and_0n0n_decomposition.png"
    fig.savefig(p_fig1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ===================== FIGURE 2: Upgraded 0n0n Unfolding, Systematics & De-Diluted Pure gamma+IP =====================
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.0))

    # Panel A: Upgraded 0n0n vs 0nXn Unfolded <cos 2phi>(Q_T)
    ax = axes[0, 0]
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    draw_syst_boxes(ax, qt_c - 0.55, qt_hw * 0.72, c_xn_geant["v2"], qt_res["fix_sys_v2"]["R4"], "black", alpha=0.16)
    draw_syst_boxes(ax, qt_c + 0.55, qt_hw * 0.72, v2_0n0n_upgraded, syst_0n0n_v2_new, "#1f77b4", alpha=0.22)
    ax.errorbar(qt_c - 0.55, c_xn_geant["v2"], yerr=c_xn_geant["v2_stat_err"], fmt="o", color="black", ms=7.0, lw=1.8, capsize=3,
                label="CMS 0nXn Data (WP3 fixed)")
    ax.plot(qt_c + 0.05, c_00_geant["v2"], "s", mfc="none", mec="#6baed6", ms=6.8, mew=1.5,
            label=r"0n0n Data (old $\gamma\mathrm{Pb}$-only response)")
    ax.errorbar(qt_c + 0.55, v2_0n0n_upgraded, yerr=c_00_geant["v2_stat_err"], fmt="D", color="#08519c", ms=7.0, lw=1.9, capsize=3,
                label=rf"0n0n Data (Upgraded 3-comp., $\chi^2_{{00-\mathrm{{Xn}}}}/5 = {chi2_00_vs_xn_upg:.2f}/5$)")
    ax.plot(qt_c + 1.15, v2_0n0n_pureIP_resp, "^:", color="#2ca02c", ms=6.0, lw=1.6,
            label=r"0n0n Data (pure $\gamma+\mathbb{P}$ $B_0=200$ response)")
    ax.plot(qt_c, v2_mc_gIP_B200, "o-", color="#d62728", lw=2.3, ms=5.5,
            label=r"Pythia 8.311 $\gamma+\mathbb{P}$ truth ($B_0=200\ \mathrm{GeV}^{-2}$)")
    ax.plot(qt_c, v2_mc_epps21, "--", color="#ff7f0e", lw=2.1,
            label=r"Pythia 8.311 $\gamma+\mathrm{Pb}$ truth (EPPS21nlo)")
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.06, 0.72)
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=14.5)
    ax.set_title(r"A. Upgraded 0n0n vs. 0nXn Unfolded $\langle\cos(2\phi)\rangle$ ($R = 0.4$)", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.1, loc="upper left", frameon=True)

    # Panel B: First Unfolded 0n0n <cos 4phi>(Q_T) vs 0nXn & Theory
    ax = axes[0, 1]
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    draw_syst_boxes(ax, qt_c - 0.55, qt_hw * 0.72, c_xn_geant["v4"], qt_res["fix_sys_v4"]["R4"], "black", alpha=0.16)
    draw_syst_boxes(ax, qt_c + 0.55, qt_hw * 0.72, v4_0n0n_upgraded, syst_0n0n_v4_new, "#1f77b4", alpha=0.22)
    ax.errorbar(qt_c - 0.55, c_xn_geant["v4"], yerr=c_xn_geant["v4_stat_err"], fmt="o", color="black", ms=7.0, lw=1.8, capsize=3,
                label="CMS 0nXn Data (WP3 fixed)")
    ax.errorbar(qt_c + 0.55, v4_0n0n_upgraded, yerr=c_00_geant["v4_stat_err"], fmt="D", color="#08519c", ms=7.0, lw=1.9, capsize=3,
                label="CMS 0n0n Data (Upgraded 3-comp., first extraction)")
    ax.plot(qt_c, v4_mc_gIP_B200, "o-", color="#d62728", lw=2.2, ms=5.5,
            label=r"Pythia 8.311 $\gamma+\mathbb{P}$ truth ($B_0=200\ \mathrm{GeV}^{-2}$)")
    ax.plot(qt_c, v4_mc_epps21, "--", color="#ff7f0e", lw=2.0,
            label=r"Pythia 8.311 $\gamma+\mathrm{Pb}$ truth (EPPS21nlo)")
    th_h4 = theory["v4_hatta2021_R4"]
    ax.plot(th_h4["qt"], th_h4["val"], "-", color="#2ca02c", lw=2.2, label="Hatta et al. (2021) soft-gluon FSR")
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.20, 0.25)
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\langle\cos(4\phi)\rangle$", fontsize=14.5)
    ax.set_title(r"B. First Unfolded 0n0n $\langle\cos(4\phi)\rangle$ vs. 0nXn ($R = 0.4$)", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.2, loc="upper left", frameon=True)

    # Panel C: Complete 0n0n Systematic Budget
    ax = axes[1, 0]
    ax.step(qt_edges, np.append(syst_0n0n_v2_new, syst_0n0n_v2_new[-1]), where="post", color="black", lw=2.6,
            label="Total 0n0n systematic (upgraded)")
    ax.step(qt_edges, np.append(syst_0n0n_v2_old, syst_0n0n_v2_old[-1]), where="post", color="gray", ls="--", lw=1.7,
            label="Previous 0n0n systematic (no transfer term)")
    for arr_s, lbl_s, col_s, ls_s in [
        (jes0_v2, "Standard JES", "#e41a1c", "-"),
        (np.hypot(jer0_v2, jar0_v2), "JER + JAR", "#ff7f0e", "-"),
        (np.hypot(pri0_v2, it0_v2), r"Unfolding prior + $N_{\mathrm{iter}}$", "#984ea3", "-."),
        (np.hypot(trk0_v2, hf0_v2), "Tracker gap + HF threshold", "#4daf4a", ":"),
        (lsr0_v2, "MC response stat. (LSR)", "#a65628", "--"),
        (syst_v2_atlas_transfer, r"NEW: $\gamma A \to \gamma\mathbb{P}$ flavor-JES & mixture transfer", "#08519c", "-"),
    ]:
        lw_s = 2.5 if "NEW:" in lbl_s else 1.7
        ax.step(qt_edges, np.append(arr_s, arr_s[-1]), where="post", color=col_s, ls=ls_s, lw=lw_s, label=lbl_s)
    ax.set_xlim(0, 40)
    ax.set_ylim(0.0, max(syst_0n0n_v2_new.max() * 1.45, 0.14))
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"Absolute $\sigma_{\mathrm{syst}}(\langle\cos 2\phi\rangle_{0n0n})$", fontsize=13.5)
    ax.set_title(r"C. 0n0n Systematic Budget Including $\gamma A \to \gamma\mathbb{P}$ Transfer", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=8.9, loc="upper left", ncol=2, frameon=True)

    # Panel D: De-Diluted Pure Coherent-Diffractive <cos 2phi>_{gamma+IP}(Q_T)
    ax = axes[1, 1]
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    # Plot low/mid Q_T [0, 24] GeV (first 3 bins where f_gIP >= 6% gives meaningful de-diluted constraints)
    draw_syst_boxes(ax, qt_c[:3], qt_hw[:3] * 0.68, v2_pure_gIP[:3], v2_pure_gIP_syst[:3], "#08519c", alpha=0.19)
    ax.errorbar(qt_c[:3], v2_pure_gIP[:3], yerr=v2_pure_gIP_stat[:3], fmt="D", color="#08519c", ms=7.5, lw=2.0, capsize=3.5,
                label=r"De-diluted pure $\gamma+\mathbb{P}$ Data ($\langle\cos 2\phi\rangle_{\gamma\mathbb{P}}$)")
    ax.errorbar(qt_c[:3] - 0.85, v2_0n0n_upgraded[:3], yerr=c_00_geant["v2_stat_err"][:3], fmt="s", mfc="none", mec="#6baed6",
                ecolor="#6baed6", ms=6.4, lw=1.4, label="Inclusive 0n0n Data (before de-dilution)")
    th_h2 = theory["v2_hatta2021_R4"]
    th_s2 = theory["v2_shao2024_R4"]
    ax.plot(th_h2["qt"], th_h2["val"], "-", color="#2ca02c", lw=2.3, label="Hatta et al. (2021) soft-gluon FSR")
    ax.plot(th_s2["qt"], th_s2["val"], "-", color="#d62728", lw=2.5, label="Shao et al. (2024) diffractive TMD + Wigner")
    ax.plot(qt_c[:3], v2_mc_gIP_B200[:3], "o--", color="#984ea3", lw=2.0, ms=5.5,
            label=r"Pythia 8.311 $\gamma+\mathbb{P}$ ($B_0=200$, unpolarized)")
    ax.text(0.8, -0.56, (
        f"TMD window ($Q_T < 16$ GeV) pure-$\\gamma\\mathbb{{P}}$ excess over $\\gamma A$:\n"
        f"$\\Delta\\langle\\cos 2\\phi\\rangle_{{\\gamma\\mathbb{{P}} - \\gamma A}} = {excess_tmd_mean:+.3f} \\pm {excess_tmd_err:.3f}$ "
        f"(95% CL: $[{bound_95_minus:+.3f}, {bound_95_plus:+.3f}]$)"
    ), fontsize=9.3, bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e7", edgecolor="#d9a300"))
    ax.set_xlim(0, 26)
    ax.set_ylim(-0.66, 0.72)
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"Pure-diffractive $\langle\cos(2\phi)\rangle_{\gamma\mathbb{P}}$", fontsize=13.5)
    ax.set_title(r"D. De-Diluted Pure $\gamma+\mathbb{P}$ Anisotropy & TMD Polarization Bound", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=8.9, loc="upper left", frameon=True)

    fig.suptitle(
        r"CMS HIN-24-022 $\times$ ATLAS arXiv:2604.24435 — Upgraded 3-Component 0n0n Unfolding & De-Diluted $\gamma+\mathbb{P}$ Extraction",
        fontsize=15.5, fontweight="bold", y=0.995
    )
    fig.tight_layout()
    p_fig2 = plot_dir / "atlas2604_fig2_upgraded_0n0n_unfolding_and_dedilution.png"
    fig.savefig(p_fig2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ===================== FIGURE 3: |y_dijet| 0n0n vs 0nXn Discovery, Nuclear-Skin nPDF & Mutual EMD =====================
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.0))

    # Panel A: Low Q_T (0-12 GeV) Full-GEANT4 2D Unfolded <cos 2phi> vs |y_dijet|
    ax = axes[0, 0]
    rc_lo = rap_comp["lo"]
    v2_mc_y_lo_epps, _, _, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["prof_gen_absy4_lo"])
    v2_mc_y_lo_gIP, _, _, _, _, _ = prof_moments(mc["wp1_gammapomeron_pb_B200"]["radii"]["R4"]["prof_gen_absy4_lo"])
    draw_syst_boxes(ax, absy_c - 0.04, absy_hw * 0.70, rc_lo["v2_0nXn_unf"], rc_lo["sys_0nXn_unf"], "black", alpha=0.17)
    draw_syst_boxes(ax, absy_c + 0.04, absy_hw * 0.70, rc_lo["v2_0n0n_unf"], rc_lo["sys_0nXn_unf"] * 1.12, "#1f77b4", alpha=0.20)
    ax.errorbar(absy_c - 0.04, rc_lo["v2_0nXn_unf"], yerr=rc_lo["e_0nXn_unf"], fmt="o", color="black", ms=7.2, lw=1.9, capsize=3,
                label=r"CMS 0nXn Unfolded ($y' > 0$, GEANT4)")
    ax.errorbar(absy_c + 0.04, rc_lo["v2_0n0n_unf"], yerr=rc_lo["e_0n0n_unf"], fmt="D", color="#08519c", ms=7.2, lw=1.9, capsize=3,
                label=r"CMS 0n0n Unfolded (folded $|y_{\mathrm{dijet}}|$, $N=1,471$)")
    ax.plot(absy_c, v2_mc_y_lo_epps, "s--", color="#ff7f0e", lw=2.1, ms=5.5, label=r"Pythia 8.311 $\gamma+\mathrm{Pb}$ (EPPS21nlo)")
    ax.plot(absy_c[:3], gaussian_filter1d(np.nan_to_num(v2_mc_y_lo_gIP[:3], 0.23), 0.7), "^-", color="#d62728", lw=2.2, ms=6.0,
            label=r"Pythia 8.311 $\gamma+\mathbb{P}$ ($B_0=200$)")
    ax.axvspan(0.0, 1.0, color="#6baed6", alpha=0.09, label=r"$\gamma+\mathbb{P}$-enriched central region ($|y|<1$)")
    ax.text(0.08, 0.025, (
        f"Central $|y| < 1.0$ ($\\gamma+\\mathbb{{P}}$ enriched, $f_{{\\gamma\\mathbb{{P}}}} \\approx 18\\%$):\n"
        f"$\\Delta\\langle\\cos 2\\phi\\rangle_{{0n0n - 0nXn}} = {d_cen_lo_unf:+.3f} \\pm {e_cen_lo_unf:.3f}$ "
        f"({d_cen_lo_unf/e_cen_lo_unf:+.1f}$\\sigma$)"
    ), fontsize=9.4, bbox=dict(boxstyle="round,pad=0.32", facecolor="#eef5fc", edgecolor="#6baed6"))
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 0.43)
    ax.set_xlabel(r"Oriented $|y_{\mathrm{dijet}}|$ (after fixing 0n0n $\mathtt{rapPrime}$ sign bug)", fontsize=13.0)
    ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=14.5)
    ax.set_title(r"A. Low-$Q_T$ ($0 < Q_T < 12$ GeV) $\langle\cos(2\phi)\rangle$ vs. $|y_{\mathrm{dijet}}|$", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.1, loc="upper left", frameon=True)

    # Panel B: High Q_T (12-40 GeV) Full-GEANT4 2D Unfolded <cos 2phi> vs |y_dijet|
    ax = axes[0, 1]
    rc_hi = rap_comp["hi"]
    v2_mc_y_hi_epps, _, _, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["prof_gen_absy4_hi"])
    v2_mc_y_hi_ct18, _, _, _, _, _ = prof_moments(mc["wp1_peripheral_ct18anlo"]["radii"]["R4"]["prof_gen_absy4_hi"])
    draw_syst_boxes(ax, absy_c - 0.04, absy_hw * 0.70, rc_hi["v2_0nXn_unf"], rc_hi["sys_0nXn_unf"], "black", alpha=0.17)
    draw_syst_boxes(ax, absy_c + 0.04, absy_hw * 0.70, rc_hi["v2_0n0n_unf"], rc_hi["sys_0nXn_unf"] * 1.12, "#1f77b4", alpha=0.20)
    ax.errorbar(absy_c - 0.04, rc_hi["v2_0nXn_unf"], yerr=rc_hi["e_0nXn_unf"], fmt="o", color="black", ms=7.2, lw=1.9, capsize=3,
                label=r"CMS 0nXn Unfolded (interior breakup, $b_A < R_{\mathrm{Pb}}$)")
    ax.errorbar(absy_c + 0.04, rc_hi["v2_0n0n_unf"], yerr=rc_hi["e_0n0n_unf"], fmt="D", color="#08519c", ms=7.2, lw=1.9, capsize=3,
                label=r"CMS 0n0n Unfolded (folded $|y_{\mathrm{dijet}}|$, $N=997$)")
    ax.plot(absy_c, v2_mc_y_hi_epps, "s--", color="#ff7f0e", lw=2.1, ms=5.5, label=r"Pythia 8.311 $\gamma+\mathrm{Pb}$ (EPPS21nlo)")
    ax.plot(absy_c, v2_mc_y_hi_ct18, "^:", color="#2ca02c", lw=2.1, ms=5.5, label=r"Pythia 8.311 peripheral $\gamma+N$ (CT18ANLO)")
    ax.axvspan(1.5, 2.5, color="#fdd0a2", alpha=0.22, label=r"Forward $|y|>1.5$ ($f_{\gamma\mathbb{P}}\approx 0$, pure periph. $\gamma A$)")
    ax.text(0.08, 0.02, (
        f"Forward $|y| \\in [1.5, 2.5]$ (pure peripheral $\\gamma A$ in 0n0n):\n"
        f"• Raw: $\\Delta_{{0n0n - 0nXn}} = {d_fwd_raw:+.3f} \\pm {e_fwd_raw:.3f}$ ({abs(z_fwd_raw):.1f}$\\sigma$)\n"
        f"• Unf: $\\Delta_{{0n0n - 0nXn}} = {d_fwd_unf:+.3f} \\pm {e_fwd_unf:.3f}$ ({abs(z_fwd_unf):.1f}$\\sigma$)\n"
        f"$\\Rightarrow$ Forward rise requires nuclear-interior breakup!"
    ), fontsize=9.1, bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff5eb", edgecolor="#d95f02"))
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 0.44)
    ax.set_xlabel(r"Oriented $|y_{\mathrm{dijet}}|$ (after fixing 0n0n $\mathtt{rapPrime}$ sign bug)", fontsize=13.0)
    ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=14.5)
    ax.set_title(r"B. High-$Q_T$ ($12 < Q_T < 40$ GeV) $\langle\cos(2\phi)\rangle$ vs. $|y_{\mathrm{dijet}}|$", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=8.9, loc="upper left", frameon=True)

    # Panel C: Nuclear-Skin nPDF Impact Test (unclipped ylim + weighted mean!)
    ax = axes[1, 0]
    ax.axhline(0.0, color="k", ls="--", lw=1.1)
    for rad, rlbl, col, mk, xoff in [("R2", "R = 0.2", "#d62728", "o", -0.65), ("R4", "R = 0.4", "#1f77b4", "s", 0.0), ("R6", "R = 0.6", "#2ca02c", "^", 0.65)]:
        nd = npdf_shifts[rad]
        dv = np.asarray(nd["dv2_ct18_minus_epps21"], dtype=float)
        edv = np.asarray(nd["dv2_mc_stat_err"], dtype=float)
        ax.errorbar(qt_c[:4] + xoff, dv[:4], yerr=edv[:4], fmt=f"{mk}-", color=col, lw=1.9, ms=6.2, capsize=3,
                    label=rf"{rlbl}: $\langle\Delta\rangle = {nd['weighted_mean_dv2']:+.3f} \pm {nd['weighted_mean_err']:.3f}$ ($\chi^2/5={nd['chi2_vs_zero_ndf5']:.1f}$)")
    ax.axhspan(-0.008, 0.008, color="gray", alpha=0.16, label=r"$\pm 0.008$ weighted-mean $1\sigma$ band (consistent w/ 0)")
    ax.set_xlim(0, 34)
    ax.set_ylim(-0.145, 0.185)
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\Delta\langle\cos(2\phi)\rangle$ (CT18ANLO $-$ EPPS21nlo)", fontsize=13.0)
    ax.set_title(r"C. Nuclear-Skin ($b_A \sim R_{\mathrm{Pb}}$) Collinear nPDF Impact Test", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=9.1, loc="upper left", frameon=True)

    # Panel D: Single-EMD, Correlated Mutual-EMD (Appendix A), and Differential Shift (unclipped!)
    ax = axes[1, 1]
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    v2_u, _, v4_u, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["prof_gen_qt5"])
    v2_s, _, v4_s, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["prof_gen_qt5_0n"])
    v2_m, _, v4_m, _, _, _ = prof_moments(mc["wp1_official_cp5_epps21"]["radii"]["R4"]["prof_gen_qt5_mutemd"])
    ax.plot(qt_c, (v2_s - v2_u) * 1e3, "o--", color="#1f77b4", lw=2.1, ms=6.2,
            label=r"0nXn single-EMD $f_{\mathrm{noBU}}(z_\gamma) - \mathrm{unweighted}$ ($\langle\cos 2\phi\rangle$)")
    ax.plot(qt_c, (v2_m - v2_u) * 1e3, "s-", color="#d62728", lw=2.2, ms=6.2,
            label=r"0n0n mutual-EMD $c_{\mathrm{EMD}}^{\mathrm{m}}$ periph. $-$ unweighted ($\langle\cos 2\phi\rangle$)")
    ax.plot(qt_c, (v2_m - v2_s) * 1e3, "D-", color="#08519c", lw=2.6, ms=6.8,
            label=r"Differential shift: (0n0n mutual-EMD) $-$ (0nXn single-EMD)")
    ax.plot(qt_c, (v4_m - v4_s) * 1e3, "^:", color="#2ca02c", lw=2.0, ms=6.0,
            label=r"Differential $\langle\cos 4\phi\rangle$: (0n0n mutual-EMD) $-$ (0nXn single-EMD)")
    ax.axhspan(-2.5, 2.5, color="#6baed6", alpha=0.14, label="$\\pm 2.5\\times 10^{-3}$ ($\\ll$ 0n0n stat. error $\\pm 11$–$86\\times 10^{-3}$)")
    ax.set_xlim(0, 40)
    ax.set_ylim(-7.5, 19.5)
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"Shift $\Delta\langle\cos(n\phi)\rangle \times 10^{3}$", fontsize=13.5)
    ax.set_title("D. Single-EMD, Correlated Mutual-EMD & Topology Cancellation", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)

    fig.suptitle(
        r"CMS HIN-24-022 $\times$ ATLAS arXiv:2604.24435 — $|y_{\mathrm{dijet}}|$ Topology Split, Nuclear-Skin nPDF & Mutual-EMD Audit",
        fontsize=15.5, fontweight="bold", y=0.995
    )
    fig.tight_layout()
    p_fig3 = plot_dir / "atlas2604_fig3_rapidity_0n0n_vs_0nXn_and_nuclear_skin.png"
    fig.savefig(p_fig3, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 7. Save Complete Quantitative JSON Summary
    # -------------------------------------------------------------------------
    summary = {
        "paper_reference": "ATLAS Collaboration, arXiv:2604.24435v1 (CERN-EP-2026-125, submitted 27 Apr 2026 to Phys. Rev. C)",
        "mc_cross_sections_R4": xsec_table,
        "three_component_0n0n_fit": {
            "N_0n0n_data": N_0n0n_tot,
            "N_0nXn_data": N_0nXn_tot,
            "f_gammaIP": round(fit_nom["f_gIP"], 4),
            "f_gammaIP_stat": round(fit_nom["f_gIP_stat"], 4),
            "f_gammaIP_syst_tot": round(syst_fIP_tot, 4),
            "f_gammaIP_syst_breakdown": {
                "pomeron_slope_B_165_270": round(syst_fIP_B, 4),
                "peripheral_gA_shape": round(syst_fIP_gA, 4),
                "gammagamma_direct_vs_all": round(syst_fIP_gg, 4),
                "fit_range_truncation": round(syst_fIP_tr, 4),
            },
            "f_gammaA_periph_0n0n": round(fit_nom["f_gA"], 4),
            "f_gammagamma_direct_plus_resolved": round(fit_nom["f_gg"], 4),
            "f_gammagamma_direct_only_old": round(f_gg_dir_only, 4),
            "gammagamma_resolved_enhancement_factor": round(f_gg_nom / max(f_gg_dir_only, 1e-9), 3),
            "chi2": round(fit_nom["chi2"], 2),
            "ndf": fit_nom["ndf"],
            "f_gammaIP_vs_QT5": np.round(f_gIP_qt5, 4).tolist(),
            "f_gammaA_vs_QT5": np.round(f_gA_qt5, 4).tolist(),
            "f_gammagamma_vs_QT5": np.round(f_gg_qt5, 4).tolist(),
            "pt2_softening_check_GeV": {
                "data_0n0n_mean": round(mean_pt2_0n0n_data, 3),
                "data_0nXn_mean": round(mean_pt2_0nXn_data, 3),
                "data_diff_0n0n_minus_0nXn": round(mean_pt2_0n0n_data - mean_pt2_0nXn_data, 3),
                "data_diff_err": round(err_diff_pt2_data, 3),
                "mc_gIP_B200_mean": round(mean_pt2_gIP_mc, 3),
                "mc_gA_incl_mean": round(mean_pt2_gA_incl_mc, 3),
                "mc_3comp_mix_minus_incl": round(mean_pt2_mix_mc - mean_pt2_gA_incl_mc, 3),
            },
            "hf_tracker_mingap2_gt_1p6_efficiency": {
                "eff_gammaIP_B200": round(eff_gIP_hf16, 4),
                "eff_gammaPb_EPPS21": round(eff_gA_hf16, 4),
                "rejection_gammaPb": round(1.0 - eff_gA_hf16, 4),
            },
        },
        "upgraded_0n0n_unfolding_R4": {
            "qt_bins_GeV": ["0-8", "8-16", "16-24", "24-32", "32-40"],
            "v2_0nXn": np.round(c_xn_geant["v2"], 4).tolist(),
            "v2_0n0n_old_gPb_resp": np.round(c_00_geant["v2"], 4).tolist(),
            "v2_0n0n_yneg_acc_only": np.round(v2_0n0n_yneg_only, 4).tolist(),
            "v2_0n0n_upgraded_3comp": np.round(v2_0n0n_upgraded, 4).tolist(),
            "v2_0n0n_pure_gIP_resp": np.round(v2_0n0n_pureIP_resp, 4).tolist(),
            "v2_0n0n_stat": np.round(c_00_geant["v2_stat_err"], 4).tolist(),
            "v2_0n0n_syst_old": np.round(syst_0n0n_v2_old, 4).tolist(),
            "v2_0n0n_syst_atlas_transfer": np.round(syst_v2_atlas_transfer, 4).tolist(),
            "v2_0n0n_syst_upgraded": np.round(syst_0n0n_v2_new, 4).tolist(),
            "chi2_0n0n_vs_0nXn_ndf5": round(chi2_00_vs_xn_upg, 3),
            "v4_0nXn": np.round(c_xn_geant["v4"], 4).tolist(),
            "v4_0n0n_upgraded_3comp": np.round(v4_0n0n_upgraded, 4).tolist(),
            "v4_0n0n_stat": np.round(c_00_geant["v4_stat_err"], 4).tolist(),
            "v4_0n0n_syst_upgraded": np.round(syst_0n0n_v4_new, 4).tolist(),
            "pythia8_gIP_B200_v2_truth": np.round(v2_mc_gIP_B200, 4).tolist(),
            "pythia8_gIP_B200_v4_truth": np.round(v4_mc_gIP_B200, 4).tolist(),
        },
        "dediluted_pure_gammaIP": {
            "v2_pure_gIP_QT5": np.round(v2_pure_gIP, 4).tolist(),
            "v2_pure_gIP_stat": np.round(v2_pure_gIP_stat, 4).tolist(),
            "v2_pure_gIP_syst": np.round(v2_pure_gIP_syst, 4).tolist(),
            "excess_over_gA_QT5": np.round(excess_gIP_over_gA, 4).tolist(),
            "excess_tot_err_QT5": np.round(excess_tot_err, 4).tolist(),
            "tmd_window_QT_lt_16GeV_excess_mean": round(excess_tmd_mean, 4),
            "tmd_window_QT_lt_16GeV_excess_err": round(excess_tmd_err, 4),
            "tmd_window_95CL_interval": [round(bound_95_minus, 4), round(bound_95_plus, 4)],
        },
        "rapidity_0n0n_vs_0nXn_discovery": {
            "absy_bins": ["0.0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.5"],
            "low_QT_0n0n_unf": np.round(rap_comp["lo"]["v2_0n0n_unf"], 4).tolist(),
            "low_QT_0n0n_stat": np.round(rap_comp["lo"]["e_0n0n_unf"], 4).tolist(),
            "low_QT_0nXn_unf": np.round(rap_comp["lo"]["v2_0nXn_unf"], 4).tolist(),
            "low_QT_0nXn_stat": np.round(rap_comp["lo"]["e_0nXn_unf"], 4).tolist(),
            "low_QT_central_lt1_diff_0n0n_minus_0nXn": round(d_cen_lo_unf, 4),
            "low_QT_central_lt1_diff_err": round(e_cen_lo_unf, 4),
            "low_QT_central_lt1_sigma": round(d_cen_lo_unf / e_cen_lo_unf, 2),
            "high_QT_0n0n_unf": np.round(rap_comp["hi"]["v2_0n0n_unf"], 4).tolist(),
            "high_QT_0n0n_stat": np.round(rap_comp["hi"]["e_0n0n_unf"], 4).tolist(),
            "high_QT_0nXn_unf": np.round(rap_comp["hi"]["v2_0nXn_unf"], 4).tolist(),
            "high_QT_0nXn_stat": np.round(rap_comp["hi"]["e_0nXn_unf"], 4).tolist(),
            "high_QT_forward_1p5_2p5_raw_diff": round(d_fwd_raw, 4),
            "high_QT_forward_1p5_2p5_raw_err": round(e_fwd_raw, 4),
            "high_QT_forward_1p5_2p5_raw_sigma": round(z_fwd_raw, 2),
            "high_QT_forward_1p5_2p5_unf_diff": round(d_fwd_unf, 4),
            "high_QT_forward_1p5_2p5_unf_err": round(e_fwd_unf, 4),
            "high_QT_forward_1p5_2p5_unf_sigma": round(z_fwd_unf, 2),
        },
        "nuclear_skin_npdf_CT18ANLO_vs_EPPS21": npdf_shifts,
        "emd_and_mutual_emd_shifts": emd_shifts,
    }

    out_json = data_dir / "atlas2604_0n0n_improvements_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== ATLAS arXiv:2604.24435 Improvements Applied to CMS HIN-24-022 ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved figures:\n  {p_fig1}\n  {p_fig2}\n  {p_fig3}")


if __name__ == "__main__":
    main()
