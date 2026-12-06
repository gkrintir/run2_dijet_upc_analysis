#!/usr/bin/env python3
"""
Master WP2 Evaluation, Unfolding-Bias Propagation, and Publication Plotting Suite
for HIN-24-022 (Resolves Approval Comments C-22 & C-70).

Reads:
  - Reanalysis_WP3_and_Fixes/data/wp2_data_trigger_raw_counts.pkl
  - Reanalysis_WP3_and_Fixes/data/wp3_R{2,4,6}.npz
  - handover/public_rootFiles/allPlots_R{2,4,6}.root

Writes:
  - Reanalysis_WP3_and_Fixes/data/wp2_trigger_efficiency_summary.json
  - Data/produceForest/triggerStudy_WP2/wp2_trigger_efficiency_summary.json
  - Artifact & repo plots:
      * wp2_fig1_data_vs_mc_turnon.png
      * wp2_fig2_kinematic_flatness_and_unfolding_impact.png
"""

import json
import os
import pickle
import shutil
import numpy as np
import uproot
from scipy.stats import beta
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

plt.style.use(hep.style.CMS)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
WP3_DATA_DIR = os.environ.get("HIN24022_WP3_DATA_DIR", os.path.join(HERE, "data"))
RAW_PKL = os.environ.get("HIN24022_WP2_RAW_PKL", os.path.join(WP3_DATA_DIR, "wp2_data_trigger_raw_counts.pkl"))
PUB_ROOT_DIR = os.environ.get("HIN24022_PUB_ROOT_DIR", "/home/antigravity/handover/public_rootFiles")
REPO_WP2_DIR = os.path.join(REPO_ROOT, "Data", "produceForest", "triggerStudy_WP2")
ARTIFACT_DIR = os.environ.get("HIN24022_PLOT_OUT_DIR", os.path.join(REPO_WP2_DIR, "plots"))

PT1_EDGES = np.array([18.0, 22.0, 26.0, 30.0, 34.0, 38.0, 44.0, 52.0, 65.0, 85.0])
PT_AN_EDGES = np.linspace(20.0, 75.0, 13)
QT5_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
QT6_EDGES = np.array([0.0, 4.0, 8.0, 16.0, 24.0, 32.0, 40.0])
RAP_EDGES = np.array([-2.5, 0.0, 0.5, 1.0, 1.5, 2.5])
PHI_EDGES = np.linspace(-np.pi, np.pi, 13)
JETA_EDGES = np.array([0.0, 0.5, 1.0, 1.44, 1.57, 2.0, 2.5, 3.0])

DPHI = PHI_EDGES[1] - PHI_EDGES[0]
PHI_CENTERS = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
SINC_2 = np.sin(2.0 * DPHI / 2.0) / (2.0 * DPHI / 2.0)
SINC_4 = np.sin(4.0 * DPHI / 2.0) / (4.0 * DPHI / 2.0)

# Exact AN-23-118 v18 Fig. 4 Pythia 8.311 MC trigger efficiency curve (11 populated bins in [24.583, 75.0] GeV)
AN_MC_EDGES = PT_AN_EDGES[1:]
AN_MC_CENTERS = 0.5 * (AN_MC_EDGES[:-1] + AN_MC_EDGES[1:])
AN_MC_HALF_W = 0.5 * (AN_MC_EDGES[1:] - AN_MC_EDGES[:-1])
AN_MC_EFF = np.array([0.1890, 0.2226, 0.2374, 0.2619, 0.2710, 0.2581, 0.2510, 0.2987, 0.2735, 0.2781, 0.3265])
AN_MC_ERR = np.array([0.0029, 0.0039, 0.0058, 0.0087, 0.0120, 0.0158, 0.0203, 0.0274, 0.0374, 0.0397, 0.0542])


def clopper_pearson(num, den, cl=0.682689492137086):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if np.any(num > den):
        raise ValueError(f"num > den detected: {num} vs {den}")
    alpha = 0.5 * (1.0 - cl)
    eff = np.full_like(den, np.nan, dtype=np.float64)
    lo = np.full_like(den, np.nan, dtype=np.float64)
    hi = np.full_like(den, np.nan, dtype=np.float64)
    m = den > 0
    k, n = num[m], den[m]
    eff[m] = k / n
    lo[m] = np.where(k > 0, beta.ppf(alpha, np.maximum(k, 1e-9), n - k + 1.0), 0.0)
    hi[m] = np.where(k < n, beta.ppf(1.0 - alpha, k + 1.0, np.maximum(n - k, 1e-9)), 1.0)
    return eff, lo, hi


def serialize_1d(edges, num, den):
    eff, lo, hi = clopper_pearson(num, den)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bins = []
    for i in range(len(centers)):
        if den[i] > 0:
            bins.append({
                "lo": round(float(edges[i]), 4),
                "hi": round(float(edges[i + 1]), 4),
                "center": round(float(centers[i]), 4),
                "num": int(num[i]),
                "den": int(den[i]),
                "eff": round(float(eff[i]), 5),
                "err_lo": round(float(eff[i] - lo[i]), 5),
                "err_hi": round(float(hi[i] - eff[i]), 5),
            })
    tn, td = int(np.sum(num)), int(np.sum(den))
    if td > 0:
        pe, plo, phi_ = clopper_pearson([tn], [td])
        pooled = {
            "num": tn,
            "den": td,
            "eff": round(float(pe[0]), 5),
            "err_lo": round(float(pe[0] - plo[0]), 5),
            "err_hi": round(float(phi_[0] - pe[0]), 5),
        }
    else:
        pooled = {"num": 0, "den": 0, "eff": None, "err_lo": None, "err_hi": None}
    return {"pooled": pooled, "bins": bins}


def fit_phi_harmonics(phi_num, phi_den):
    """Weighted least-squares fit of eps(phi) = eps0 * [1 + 2*a2*cos(2phi) + 2*a4*cos(4phi)]."""
    eff, lo, hi = clopper_pearson(phi_num, phi_den)
    m = phi_den > 0
    if int(m.sum()) < 4:
        return {"eps0": None, "a2": 0.0, "a2_err": 0.0, "a4": 0.0, "a4_err": 0.0, "chi2_ndf": None}
    y = eff[m]
    sigma = np.maximum(0.5 * (hi[m] - lo[m]), 1e-4)
    ph = PHI_CENTERS[m]
    X = np.column_stack([np.ones_like(ph), 2.0 * np.cos(2.0 * ph), 2.0 * np.cos(4.0 * ph)])
    W = np.diag(1.0 / (sigma * sigma))
    cov_beta = np.linalg.inv(X.T @ W @ X)
    beta_hat = cov_beta @ (X.T @ W @ y)
    resid = y - X @ beta_hat
    chi2 = float(resid.T @ W @ resid)
    ndf = max(int(m.sum()) - 3, 1)
    eps0 = float(beta_hat[0])
    a2 = float(beta_hat[1] / max(eps0, 1e-6))
    a4 = float(beta_hat[2] / max(eps0, 1e-6))
    a2_err = float(np.sqrt(cov_beta[1, 1]) / max(eps0, 1e-6))
    a4_err = float(np.sqrt(cov_beta[2, 2]) / max(eps0, 1e-6))
    return {
        "eps0": round(eps0, 5),
        "a2": round(a2, 5),
        "a2_err": round(a2_err, 5),
        "a4": round(a4, 5),
        "a4_err": round(a4_err, 5),
        "chi2": round(chi2, 3),
        "ndf": ndf,
        "chi2_ndf": round(chi2 / ndf, 3),
    }


def d_agostini_2d(R, m_flat, tru_prior, n_iter=2):
    eps = R.sum(axis=0) / np.where(tru_prior > 0, tru_prior, 1.0)
    P_cond = R / np.where(tru_prior[None, :] > 0, tru_prior[None, :], 1.0)
    n_c = tru_prior.astype(float).copy()
    for _ in range(n_iter):
        f_pred = P_cond @ n_c
        ratio = m_flat / np.where(f_pred > 0, f_pred, 1.0)
        n_c = n_c * (ratio @ P_cond) / np.where(eps > 0, eps, 1.0)
    return n_c


def moments_phi12(h2):
    norm = np.sum(h2, axis=-1, keepdims=True)
    w = h2 / np.where(norm > 0, norm, 1.0)
    v2 = np.sum(w * np.cos(2.0 * PHI_CENTERS), axis=-1) / SINC_2
    v4 = np.sum(w * np.cos(4.0 * PHI_CENTERS), axis=-1) / SINC_4
    return v2, v4


def unfold_with_trigger_corrections(raw):
    """Propagate measured 1D and 2D SingleEG5 trigger efficiencies through WP3 2D Bayesian unfolding."""
    results = {}
    for r in ["R2", "R4", "R6"]:
        npz = np.load(f"{WP3_DATA_DIR}/wp3_{r}.npz")
        with uproot.open(f"{PUB_ROOT_DIR}/allPlots_{r}.root") as fa:
            d_qt = fa["h2_phiQTPT_QT_mpi"].values().astype(float)
            d_rap0 = fa["h2_phi12_rap_qt0"].values().astype(float)
            d_rap1 = fa["h2_phi12_rap_qt1"].values().astype(float)

        mu = raw["1n"][r]["SingleMu_NotMBHF2"]
        harm = fit_phi_harmonics(mu["phi_num"], mu["phi_den"])

        r_out = {"phi_harmonic_fit": harm}
        for obs, d_orig, n1_key, d1_key, n2_key, d2_key in [
            ("qt", d_qt, "qt5_num", "qt5_den", "qt5_phi12_num", "qt5_phi12_den"),
            ("rap0", d_rap0, "rap0_num", "rap0_den", "rap0_phi12_num", "rap0_phi12_den"),
            ("rap1", d_rap1, "rap1_num", "rap1_den", "rap1_phi12_num", "rap1_phi12_den"),
        ]:
            rm = npz[f"{obs}__nom__rm"]
            fk = npz[f"{obs}__nom__fk"]
            gm = npz[f"{obs}__nom__gm"]
            miss = npz[f"{obs}__nom__miss"]
            res = npz[f"{obs}__nom__res"]
            pur = rm / np.where((rm + fk) > 0, rm + fk, 1.0)
            tru = (gm + miss).flatten(order="F")
            nx, ny = gm.shape

            u_nom = d_agostini_2d(res, (d_orig * pur).flatten(order="F"), tru, n_iter=2).reshape((nx, ny), order="F")
            v2_nom, v4_nom = moments_phi12(u_nom)

            # 1a) Raw 1D bin-by-bin trigger efficiency reweight
            eff_1d, lo_1d, hi_1d = clopper_pearson(mu[n1_key], mu[d1_key])
            pooled_eff = float(mu[n1_key].sum()) / max(float(mu[d1_key].sum()), 1.0)
            eff_1d_safe = np.where(np.isfinite(eff_1d) & (mu[d1_key] >= 5) & (eff_1d > 0.05), eff_1d, pooled_eff)
            d_corr_1d_raw = d_orig / eff_1d_safe[:, None]
            u_1d_raw = d_agostini_2d(res, (d_corr_1d_raw * pur).flatten(order="F"), tru, n_iter=2).reshape((nx, ny), order="F")
            v2_1d_raw, v4_1d_raw = moments_phi12(u_1d_raw)

            # 1b) Smooth weighted-linear 1D trigger efficiency model (suppresses reference-trigger Poisson noise in sparse tail bins)
            x_edges = QT5_EDGES if obs == "qt" else RAP_EDGES
            xc = 0.5 * (x_edges[:-1] + x_edges[1:])
            vm = (mu[d1_key] >= 3) & np.isfinite(eff_1d)
            if int(vm.sum()) >= 2:
                sig1 = np.maximum(0.5 * (hi_1d[vm] - lo_1d[vm]), 1e-3)
                w1 = 1.0 / (sig1 * sig1)
                xbar = float(np.sum(w1 * xc[vm]) / np.sum(w1))
                ybar = float(np.sum(w1 * eff_1d[vm]) / np.sum(w1))
                denom_x = float(np.sum(w1 * (xc[vm] - xbar) ** 2))
                slope = float(np.sum(w1 * (xc[vm] - xbar) * (eff_1d[vm] - ybar)) / denom_x) if denom_x > 1e-9 else 0.0
                eff_1d_smooth = np.clip(ybar + slope * (xc - xbar), 0.10, 0.98)
            else:
                eff_1d_smooth = np.full(nx, pooled_eff)
                slope = 0.0
            d_corr_1d = d_orig / eff_1d_smooth[:, None]
            u_1d = d_agostini_2d(res, (d_corr_1d * pur).flatten(order="F"), tru, n_iter=2).reshape((nx, ny), order="F")
            v2_1d, v4_1d = moments_phi12(u_1d)

            # 2) Factorized 2D (smooth 1D x fitted Fourier phi modulation) trigger efficiency correction
            mod_phi = 1.0 + 2.0 * harm["a2"] * np.cos(2.0 * PHI_CENTERS) + 2.0 * harm["a4"] * np.cos(4.0 * PHI_CENTERS)
            mod_phi = np.clip(mod_phi, 0.5, 1.5)
            d_corr_2dfit = d_orig / (eff_1d_smooth[:, None] * mod_phi[None, :])
            u_2dfit = d_agostini_2d(res, (d_corr_2dfit * pur).flatten(order="F"), tru, n_iter=2).reshape((nx, ny), order="F")
            v2_2dfit, v4_2dfit = moments_phi12(u_2dfit)

            # 3) Bayesian-shrunk 2D bin-by-bin efficiency
            n2 = mu[n2_key].astype(float)
            d2 = mu[d2_key].astype(float)
            prior_strength = 15.0
            eff_2d_shrunk = (n2 + prior_strength * eff_1d_smooth[:, None]) / (d2 + prior_strength)
            d_corr_2draw = d_orig / np.clip(eff_2d_shrunk, 0.10, 1.0)
            u_2draw = d_agostini_2d(res, (d_corr_2draw * pur).flatten(order="F"), tru, n_iter=2).reshape((nx, ny), order="F")
            v2_2draw, v4_2draw = moments_phi12(u_2draw)

            r_out[obs] = {
                "slope_per_unit": round(slope, 6),
                "v2_nom": [round(float(x), 5) for x in v2_nom],
                "dv2_1d_migration": [round(float(x), 5) for x in (v2_1d - v2_nom)],
                "dv2_1d_raw_binbybin": [round(float(x), 5) for x in (v2_1d_raw - v2_nom)],
                "dv2_2d_fourier": [round(float(x), 5) for x in (v2_2dfit - v2_nom)],
                "dv2_2d_shrunk": [round(float(x), 5) for x in (v2_2draw - v2_nom)],
                "max_abs_dv2_1d": round(float(np.max(np.abs(v2_1d - v2_nom))), 5),
                "max_abs_dv2_1d_raw": round(float(np.max(np.abs(v2_1d_raw - v2_nom))), 5),
                "max_abs_dv2_2dfit": round(float(np.max(np.abs(v2_2dfit - v2_nom))), 5),
                "max_abs_dv2_2dshrunk": round(float(np.max(np.abs(v2_2draw - v2_nom))), 5),
                "v4_nom": [round(float(x), 5) for x in v4_nom],
                "dv4_1d_migration": [round(float(x), 5) for x in (v4_1d - v4_nom)],
                "dv4_2d_fourier": [round(float(x), 5) for x in (v4_2dfit - v4_nom)],
                "dv4_2d_shrunk": [round(float(x), 5) for x in (v4_2draw - v4_nom)],
                "max_abs_dv4_1d": round(float(np.max(np.abs(v4_1d - v4_nom))), 5),
                "max_abs_dv4_2dfit": round(float(np.max(np.abs(v4_2dfit - v4_nom))), 5),
                "max_abs_dv4_2dshrunk": round(float(np.max(np.abs(v4_2draw - v4_nom))), 5),
            }
        results[r] = r_out
    return results


def plot_err(ax, edges, num, den, fmt, color, label, dx=0.0, show_xerr=True, ms=6.5, alpha=1.0, min_den=1):
    eff, lo, hi = clopper_pearson(num, den)
    m = den >= min_den
    if not np.any(m):
        return
    c = 0.5 * (edges[:-1] + edges[1:])
    hw = 0.5 * (edges[1:] - edges[:-1])
    ax.errorbar(
        c[m] + dx,
        eff[m],
        yerr=[eff[m] - lo[m], hi[m] - eff[m]],
        xerr=hw[m] if show_xerr else None,
        fmt=fmt,
        color=color,
        ms=ms,
        lw=1.6,
        ls="none",
        capsize=2.5,
        alpha=alpha,
        label=label,
    )


def make_fig1(raw, out_path):
    fig = plt.figure(figsize=(16, 12.5))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.24)

    # Panel (a) with ratio subpanel: Data vs Pythia8 MC (AN Fig. 4 exact binning!)
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[3.0, 1.15], hspace=0.06)
    ax_a = fig.add_subplot(gs_a[0])
    ax_ar = fig.add_subplot(gs_a[1], sharex=ax_a)

    ax_a.errorbar(
        AN_MC_CENTERS,
        AN_MC_EFF,
        yerr=AN_MC_ERR,
        xerr=AN_MC_HALF_W,
        fmt="s",
        mfc="white",
        mec="#111111",
        ecolor="#111111",
        ms=6.5,
        lw=1.6,
        ls="none",
        capsize=2.5,
        label="Pythia 8.311 MC (AN v18 Fig. 4)",
    )
    tnp4 = raw["tnp"]["R4"]
    plot_err(
        ax_a,
        PT_AN_EDGES,
        tnp4["probe_pt_an_eg5_num"],
        tnp4["probe_pt_an_den"],
        "D",
        "#1f77b4",
        r"Data $R=0.4$ 1-jet recoil TnP ($\mathrm{L1\_EG5}$)",
        dx=-0.5,
        show_xerr=False,
        min_den=3,
    )
    # Analytical 2-jet OR prediction from 1-jet TnP: 1 - (1 - eps_1(pT1)) * (1 - eps_2(<pT2>~26 GeV))
    e1_vec, _, _ = clopper_pearson(tnp4["probe_pt_an_eg5_num"], tnp4["probe_pt_an_den"])
    m_e1 = tnp4["probe_pt_an_den"] >= 3
    if np.any(m_e1):
        c_an = 0.5 * (PT_AN_EDGES[:-1] + PT_AN_EDGES[1:])
        # Average subleading jet efficiency at pT2 ~ 24-30 GeV (bins 1..2)
        eps_sub = float(np.nanmean(e1_vec[1:3])) if np.any(np.isfinite(e1_vec[1:3])) else 0.25
        e_2jet_pred = 1.0 - (1.0 - e1_vec[m_e1]) * (1.0 - eps_sub)
        ax_a.plot(c_an[m_e1], e_2jet_pred, color="#1f77b4", ls="-.", lw=1.8, label=r"$1-(1-\varepsilon_1)(1-\varepsilon_2)$ from 1-jet TnP")

    mu4 = raw["1n"]["R4"]["SingleMu_NotMBHF2"]
    plot_err(
        ax_a,
        PT_AN_EDGES,
        mu4["pt_an_p20_num"],
        mu4["pt_an_p20_den"],
        "o",
        "#d62728",
        r"Data $R=0.4$ dijet ($\mathrm{SingleMu\_NotMBHF2}$ ref.)",
        dx=+0.5,
        show_xerr=False,
        min_den=3,
    )
    # Rebin ZeroBias_PixelTrack into 3 coarse bins [18, 30, 44, 85] GeV for clean visual precision
    zb4 = raw["1n"]["R4"]["ZeroBias_PixelTrack"]
    if zb4["pt1_den"].sum() > 0:
        zb_edges = np.array([18.0, 30.0, 44.0, 85.0])
        zb_num = np.array([zb4["pt1_num"][0:3].sum(), zb4["pt1_num"][3:6].sum(), zb4["pt1_num"][6:9].sum()])
        zb_den = np.array([zb4["pt1_den"][0:3].sum(), zb4["pt1_den"][3:6].sum(), zb4["pt1_den"][6:9].sum()])
        plot_err(
            ax_a,
            zb_edges,
            zb_num,
            zb_den,
            "^",
            "#2ca02c",
            r"Data $R=0.4$ joint $\mathrm{EG5\times NotMBHF2}$ ($\mathrm{ZeroBias}$ ref.)",
            dx=0.0,
            show_xerr=True,
            ms=7.0,
            min_den=2,
        )

    ax_a.axvline(30.0, color="0.35", ls="--", lw=1.4, label=r"Analysis $p_{\mathrm{T},1} > 30\;\mathrm{GeV}$")
    ax_a.set_ylabel("Trigger Efficiency", fontsize=13)
    ax_a.set_ylim(0.0, 0.90)
    ax_a.set_xlim(18.0, 77.0)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(fontsize=8.3, loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    plt.setp(ax_a.get_xticklabels(), visible=False)
    hep.cms.label("Internal", data=True, rlabel=r"PbPb $1.67\;\mathrm{nb}^{-1}$ (5.02 TeV)", ax=ax_a, fontsize=12.5)

    # Ratio panel: Data 1-jet TnP / MC & Data dijet / MC on bins [1:]
    e_tnp, lo_tnp, hi_tnp = clopper_pearson(tnp4["probe_pt_an_eg5_num"][1:], tnp4["probe_pt_an_den"][1:])
    e_dij, lo_dij, hi_dij = clopper_pearson(mu4["pt_an_p20_num"][1:], mu4["pt_an_p20_den"][1:])
    for e_d, lo_d, hi_d, den_v, col, fmt, lbl, dx in [
        (e_tnp, lo_tnp, hi_tnp, tnp4["probe_pt_an_den"][1:], "#1f77b4", "D", "1-jet TnP / MC", -0.4),
        (e_dij, lo_dij, hi_dij, mu4["pt_an_p20_den"][1:], "#d62728", "o", "Dijet / MC", +0.4),
    ]:
        v = np.isfinite(e_d) & (den_v >= 3) & (AN_MC_EFF > 0)
        if np.any(v):
            rat = e_d[v] / AN_MC_EFF[v]
            s_d = 0.5 * (hi_d[v] - lo_d[v])
            r_err = rat * np.hypot(s_d / np.maximum(e_d[v], 1e-4), AN_MC_ERR[v] / AN_MC_EFF[v])
            ax_ar.errorbar(AN_MC_CENTERS[v] + dx, rat, yerr=r_err, fmt=fmt, color=col, ms=5.5, lw=1.4, ls="none", capsize=2.0, label=lbl)
    ax_ar.axhline(1.0, color="0.3", ls=":", lw=1.2)
    ax_ar.set_xlabel(r"Jet $p_{\mathrm{T}}$ / Leading jet $p_{\mathrm{T},1}$ [GeV]", fontsize=12.5)
    ax_ar.set_ylabel("Data / MC", fontsize=11.5)
    ax_ar.set_ylim(0.5, 2.85)
    ax_ar.grid(True, alpha=0.25)
    ax_ar.legend(fontsize=8.3, loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")

    # Panel (b): Jet Radius Hierarchy (R = 0.2, 0.4, 0.6) vs p_{T,1}
    ax_b = fig.add_subplot(gs[0, 1])
    for r, col, fmt, dx, lbl in [
        ("R2", "#d62728", "o", -0.55, r"$R = 0.2$ ($\mathrm{ak2PF}$)"),
        ("R4", "#1f77b4", "s", 0.0, r"$R = 0.4$ ($\mathrm{ak4PF}$)"),
        ("R6", "#2ca02c", "^", +0.55, r"$R = 0.6$ ($\mathrm{ak6PF}$)"),
    ]:
        pk = raw["1n"][r]["SingleMu_NotMBHF2"]
        plot_err(ax_b, PT1_EDGES, pk["pt1_num"], pk["pt1_den"], fmt, col, lbl, dx=dx, show_xerr=(dx == 0.0), min_den=2)
    ax_b.axvline(30.0, color="0.35", ls="--", lw=1.4, label=r"Fiducial $p_{\mathrm{T},1} > 30\;\mathrm{GeV}$")
    ax_b.set_xlabel(r"Leading jet $p_{\mathrm{T},1}$ [GeV] ($p_{\mathrm{T},2} > 15\;\mathrm{GeV}$)", fontsize=12.5)
    ax_b.set_ylabel(r"$\mathrm{SingleEG5}$ Dijet Efficiency ($0nXn + Xn0n$)", fontsize=12.5)
    ax_b.set_ylim(0.0, 0.90)
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(fontsize=10.0, loc="lower right", title="Ref: HLT_HIUPC_SingleMu*_NotMBHF2", title_fontsize=9.5, frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    ax_b.set_title("(b) Jet-Radius Collimation Hierarchy in Data", fontsize=13, pad=8)

    # Panel (c): Orthogonal Reference Family & Online HF-Veto Factorization Check (R = 0.4)
    ax_c = fig.add_subplot(gs[1, 0])
    ref_styles = [
        ("OnlineHFVeto_EG5Bptx", "P", "#9467bd", r"Online $\mathrm{NotMBHF2AND}$ survival ($\mathrm{EG5\_Bptx\_MaxPixTrk}$ ref.)", 0.0),
        ("LowECAL_EG3", "v", "#ff7f0e", r"Conditional ECAL ref.: $\mathrm{HLT\_HIUPC\_SingleEG3}$", +0.45),
        ("SingleMuOpen_Only", "o", "#d62728", r"Orthogonal $\mu$ ref.: $\mathrm{HLT\_HIUPC\_SingleMuOpen}$", -0.45),
        ("SingleMu0_Only", "s", "#1f77b4", r"Orthogonal $\mu$ ref.: $\mathrm{HLT\_HIUPC\_SingleMu0}$", 0.0),
    ]
    for rn, fmt, col, lbl, dx in ref_styles:
        pk = raw["1n"]["R4"][rn]
        if pk["pt1_den"].sum() > 0:
            plot_err(ax_c, PT1_EDGES, pk["pt1_num"], pk["pt1_den"], fmt, col, lbl, dx=dx, show_xerr=False, min_den=2)
    if zb4["pt1_den"].sum() > 0:
        zb_edges = np.array([18.0, 30.0, 44.0, 85.0])
        zb_num = np.array([zb4["pt1_num"][0:3].sum(), zb4["pt1_num"][3:6].sum(), zb4["pt1_num"][6:9].sum()])
        zb_den = np.array([zb4["pt1_den"][0:3].sum(), zb4["pt1_den"][3:6].sum(), zb4["pt1_den"][6:9].sum()])
        plot_err(ax_c, zb_edges, zb_num, zb_den, "^", "#2ca02c", r"Unvetoed joint ref.: $\mathrm{HLT\_HIUPC\_ZeroBias\_SinglePixelTrack}$", dx=+0.2, show_xerr=True, min_den=2)
    ax_c.axvline(30.0, color="0.35", ls="--", lw=1.4)
    ax_c.set_xlabel(r"Leading jet $p_{\mathrm{T},1}$ [GeV] ($R = 0.4$)", fontsize=12.5)
    ax_c.set_ylabel("Measured Efficiency / Survival", fontsize=12.5)
    ax_c.set_ylim(0.0, 1.10)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=8.6, loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    ax_c.set_title("(c) Reference-Trigger Independence & Online HF-Veto Survival", fontsize=13, pad=8)

    # Panel (d): Single-Jet Unbiased Recoil Tag-and-Probe Efficiency vs |eta_jet| (EB/EE transition!)
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axvspan(1.44, 1.57, color="0.85", alpha=0.7, label=r"EB/EE transition ($1.44 < |\eta| < 1.57$)")
    ax_d.axvspan(2.50, 3.00, color="#fde8e8", alpha=0.55, label=r"L1 e/$\gamma$ masked ($|\eta| > 2.5$)")
    for r, col, fmt, dx, lbl in [
        ("R2", "#d62728", "o", -0.02, r"$R = 0.2$ unbiased recoil jet"),
        ("R4", "#1f77b4", "s", 0.00, r"$R = 0.4$ unbiased recoil jet"),
        ("R6", "#2ca02c", "^", +0.02, r"$R = 0.6$ unbiased recoil jet"),
    ]:
        tp = raw["tnp"][r]
        plot_err(ax_d, JETA_EDGES, tp["probe_eta_eg5_num"], tp["probe_eta_den"], fmt, col, lbl, dx=dx, show_xerr=(dx == 0.0))
    ax_d.set_xlabel(r"Probe jet $|\eta_{\mathrm{jet}}|$ ($p_{\mathrm{T,probe}} > 25\;\mathrm{GeV}$)", fontsize=12.5)
    ax_d.set_ylabel(r"Single-Jet $\mathrm{L1\_EG5}$ Efficiency", fontsize=12.5)
    ax_d.set_ylim(0.0, 0.72)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(fontsize=9.0, loc="upper right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    ax_d.set_title(r"(d) Per-Jet $\mathrm{L1\_EG5}$ Response vs. $|\eta|$ (Unbiased Recoil TnP)", fontsize=13, pad=8)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2(raw, unf_impact, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.8))
    plt.subplots_adjust(hspace=0.28, wspace=0.24)

    # Panel (a): Trigger efficiency vs Dijet Q_T across R=0.2, 0.4, 0.6 + 0n0n R=0.4
    ax = axes[0, 0]
    for r, col, fmt, dx, lbl in [
        ("R2", "#d62728", "o", -0.4, r"$0nXn$: $R = 0.2$"),
        ("R4", "#1f77b4", "s", 0.0, r"$0nXn$: $R = 0.4$"),
        ("R6", "#2ca02c", "^", +0.4, r"$0nXn$: $R = 0.6$"),
    ]:
        pk = raw["1n"][r]["SingleMu_NotMBHF2"]
        plot_err(ax, QT5_EDGES, pk["qt5_num"], pk["qt5_den"], fmt, col, lbl, dx=dx, show_xerr=(dx == 0.0))
    pk0n = raw["0n"]["R4"]["SingleMu_NotMBHF2"]
    if pk0n["qt5_den"].sum() > 0:
        plot_err(ax, QT5_EDGES, pk0n["qt5_num"], pk0n["qt5_den"], "D", "#9467bd", r"$0n0n$: $R = 0.4$", dx=+0.8, show_xerr=False, min_den=2)
    ax.set_xlabel(r"Dijet $Q_{\mathrm{T}}$ [GeV] ($p_{\mathrm{T},1}>30,\,p_{\mathrm{T},2}>20\;\mathrm{GeV}$)", fontsize=12.5)
    ax.set_ylabel(r"$\mathrm{SingleEG5}$ Efficiency", fontsize=12.5)
    ax.set_ylim(0.0, 0.88)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9.8, loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    hep.cms.label("Internal", data=True, rlabel=r"PbPb $1.67\;\mathrm{nb}^{-1}$ (5.02 TeV)", ax=ax, fontsize=12.5)

    # Panel (b): Trigger efficiency vs oriented rapidity y' in rap0 (Q_T < 12) and rap1 (12 < Q_T < 40)
    ax = axes[0, 1]
    for r, col, fmt, dx in [("R2", "#d62728", "o", -0.05), ("R4", "#1f77b4", "s", 0.0), ("R6", "#2ca02c", "^", +0.05)]:
        pk = raw["1n"][r]["SingleMu_NotMBHF2"]
        plot_err(ax, RAP_EDGES, pk["rap0_num"], pk["rap0_den"], fmt, col, rf"$R=0.{r[1]}$ ($0 < Q_{{\mathrm{{T}}}} < 12\;\mathrm{{GeV}}$)", dx=dx - 0.02, show_xerr=False, min_den=3)
        eff1, lo1, hi1 = clopper_pearson(pk["rap1_num"], pk["rap1_den"])
        m1 = pk["rap1_den"] >= 3
        if np.any(m1):
            c = 0.5 * (RAP_EDGES[:-1] + RAP_EDGES[1:])
            ax.errorbar(
                c[m1] + dx + 0.02,
                eff1[m1],
                yerr=[eff1[m1] - lo1[m1], hi1[m1] - eff1[m1]],
                fmt=fmt,
                mfc="white",
                mec=col,
                ecolor=col,
                ms=6.5,
                lw=1.5,
                ls="none",
                capsize=2.5,
                label=rf"$R=0.{r[1]}$ ($12 < Q_{{\mathrm{{T}}}} < 40\;\mathrm{{GeV}}$)",
            )
    ax.set_xlabel(r"Oriented dijet rapidity $y'$", fontsize=12.5)
    ax.set_ylabel(r"$\mathrm{SingleEG5}$ Efficiency", fontsize=12.5)
    ax.set_ylim(0.0, 1.04)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.4, ncol=2, loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    ax.set_title(r"(b) Efficiency vs. $y'$ in Low- and High-$Q_{\mathrm{T}}$ Slices", fontsize=13, pad=8)

    # Panel (c): Azimuthal flatness vs phi = angle(Q_T, P_T) + Fourier harmonic fit
    ax = axes[1, 0]
    phi_grid = np.linspace(-np.pi, np.pi, 200)
    for r, col, fmt, dx, lbl in [
        ("R2", "#d62728", "o", -0.04, r"$R = 0.2$"),
        ("R4", "#1f77b4", "s", 0.00, r"$R = 0.4$"),
        ("R6", "#2ca02c", "^", +0.04, r"$R = 0.6$"),
    ]:
        pk = raw["1n"][r]["SingleMu_NotMBHF2"]
        hf = unf_impact[r]["phi_harmonic_fit"]
        fit_lbl = f"{lbl}: $a_2 = {hf['a2']:+.3f} \\pm {hf['a2_err']:.3f}$"
        plot_err(ax, PHI_EDGES, pk["phi_num"], pk["phi_den"], fmt, col, fit_lbl, dx=dx, show_xerr=(dx == 0.0))
        if hf["eps0"] is not None:
            y_fit = hf["eps0"] * (1.0 + 2.0 * hf["a2"] * np.cos(2.0 * phi_grid) + 2.0 * hf["a4"] * np.cos(4.0 * phi_grid))
            ax.plot(phi_grid, y_fit, color=col, lw=1.6, ls="-", alpha=0.8)
    ax.set_xlabel(r"Dijet azimuthal angle $\phi = \angle(\vec{Q}_{\mathrm{T}}, \vec{P}_{\mathrm{T}})$ [rad]", fontsize=12.5)
    ax.set_ylabel(r"$\mathrm{SingleEG5}$ Efficiency", fontsize=12.5)
    ax.set_ylim(0.0, 0.88)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9.2, loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    ax.set_title(r"(c) Azimuthal Flatness $\varepsilon_{\mathrm{trig}}(\phi)$ & $\cos(2\phi)$ Fit", fontsize=13, pad=8)

    # Panel (d): Propagated 2D Bayesian Unfolded Shift Delta<cos(2phi)> vs Q_T compared to Data stat error
    ax = axes[1, 1]
    qt_c = 0.5 * (QT5_EDGES[:-1] + QT5_EDGES[1:])
    wp3_sum = json.load(open(f"{WP3_DATA_DIR}/wp3_results_summary.json"))
    stat_r4 = np.array(wp3_sum["qt"]["R4"]["v2_stat"])
    ax.fill_between(qt_c, -stat_r4, +stat_r4, color="0.82", alpha=0.65, label=r"$R = 0.4$ Data $\pm 1\sigma_{\mathrm{stat}}$")
    ax.axhline(0.0, color="0.25", lw=1.2, ls=":")
    peak_pos = 0.035
    peak_neg = -0.035
    for r, col, fmt in [("R2", "#d62728", "o"), ("R4", "#1f77b4", "s"), ("R6", "#2ca02c", "^")]:
        dv2_1d = np.array(unf_impact[r]["qt"]["dv2_1d_migration"])
        dv2_2d = np.array(unf_impact[r]["qt"]["dv2_2d_fourier"])
        peak_pos = max(peak_pos, float(np.max(dv2_1d)), float(np.max(dv2_2d)))
        peak_neg = min(peak_neg, float(np.min(dv2_1d)), float(np.min(dv2_2d)))
        ax.plot(qt_c, dv2_1d, marker=fmt, color=col, lw=1.8, ls="-", ms=6.5, label=rf"$R=0.{r[1]}$: $1/\varepsilon(Q_{{\mathrm{{T}}}})$ migration")
        ax.plot(qt_c, dv2_2d, marker=fmt, mfc="white", mec=col, color=col, lw=1.6, ls="--", ms=6.5, label=rf"$R=0.{r[1]}$: $1/\varepsilon(Q_{{\mathrm{{T}}}},\phi)$ 2D Fourier")
    ax.set_xlabel(r"Dijet $Q_{\mathrm{T}}$ [GeV]", fontsize=12.5)
    ax.set_ylabel(r"Unfolded shift $\Delta\langle\cos(2\phi)\rangle_{\mathrm{trig}}$", fontsize=12.5)
    ax.set_ylim(min(-0.048, 1.2 * peak_neg), max(0.062, 1.38 * peak_pos))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, ncol=2, loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd")
    ax.set_title(r"(d) Impact on 2D Bayesian Unfolded $\langle\cos(2\phi)\rangle$", fontsize=13, pad=8)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    raw = pickle.load(open(RAW_PKL, "rb"))
    unf_impact = unfold_with_trigger_corrections(raw)

    summary = {
        "meta": raw["meta"],
        "an_v18_mc_fig4": {
            "centers_gev": [round(float(x), 3) for x in AN_MC_CENTERS],
            "eff": [float(x) for x in AN_MC_EFF],
            "err": [float(x) for x in AN_MC_ERR],
        },
        "0nXn_Xn0n": {
            r: {
                rn: {
                    "pt1_wide": serialize_1d(PT1_EDGES, pk["pt1_num"], pk["pt1_den"]),
                    "pt1_an_grid_pt2_20": serialize_1d(PT_AN_EDGES, pk["pt_an_p20_num"], pk["pt_an_p20_den"]),
                    "pt1_an_grid_pt2_15": serialize_1d(PT_AN_EDGES, pk["pt_an_p15_num"], pk["pt_an_p15_den"]),
                    "qt5": serialize_1d(QT5_EDGES, pk["qt5_num"], pk["qt5_den"]),
                    "qt6": serialize_1d(QT6_EDGES, pk["qt6_num"], pk["qt6_den"]),
                    "rap_all": serialize_1d(RAP_EDGES, pk["rap_all_num"], pk["rap_all_den"]),
                    "rap0": serialize_1d(RAP_EDGES, pk["rap0_num"], pk["rap0_den"]),
                    "rap1": serialize_1d(RAP_EDGES, pk["rap1_num"], pk["rap1_den"]),
                    "phi": serialize_1d(PHI_EDGES, pk["phi_num"], pk["phi_den"]),
                }
                for rn, pk in rdict.items()
            }
            for r, rdict in raw["1n"].items()
        },
        "0n0n": {
            r: {
                rn: {
                    "pt1_wide": serialize_1d(PT1_EDGES, pk["pt1_num"], pk["pt1_den"]),
                    "qt5": serialize_1d(QT5_EDGES, pk["qt5_num"], pk["qt5_den"]),
                    "phi": serialize_1d(PHI_EDGES, pk["phi_num"], pk["phi_den"]),
                }
                for rn, pk in rdict.items()
            }
            for r, rdict in raw["0n"].items()
        },
        "unbiased_recoil_tnp": {
            r: {
                "probe_pt_an_eg5": serialize_1d(PT_AN_EDGES, tp["probe_pt_an_eg5_num"], tp["probe_pt_an_den"]),
                "probe_pt1_eg5": serialize_1d(PT1_EDGES, tp["probe_pt1_eg5_num"], tp["probe_pt1_den"]),
                "probe_pt1_hlt_notag": serialize_1d(PT1_EDGES, tp["probe_pt1_hlt_notag_num"], tp["probe_pt1_hlt_notag_den"]),
                "probe_eta_eg5": serialize_1d(JETA_EDGES, tp["probe_eta_eg5_num"], tp["probe_eta_den"]),
            }
            for r, tp in raw["tnp"].items()
        },
        "syst_checks_R4_SingleMu": {
            "trk_pt02_qt5": serialize_1d(QT5_EDGES, raw["syst_checks_R4_SingleMu"]["trk_pt02_qt5_num"], raw["syst_checks_R4_SingleMu"]["trk_pt02_qt5_den"]),
            "trk_pt07_qt5": serialize_1d(QT5_EDGES, raw["syst_checks_R4_SingleMu"]["trk_pt07_qt5_num"], raw["syst_checks_R4_SingleMu"]["trk_pt07_qt5_den"]),
            "hf_1075_qt5": serialize_1d(QT5_EDGES, raw["syst_checks_R4_SingleMu"]["hf_1075_qt5_num"], raw["syst_checks_R4_SingleMu"]["hf_1075_qt5_den"]),
        },
        "unfolding_propagation": unf_impact,
    }

    for out_j in [
        f"{WP3_DATA_DIR}/wp2_trigger_efficiency_summary.json",
        f"{REPO_WP2_DIR}/wp2_trigger_efficiency_summary.json",
    ]:
        with open(out_j, "w") as fp:
            json.dump(summary, fp, indent=2)

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    f1_art = f"{ARTIFACT_DIR}/wp2_fig1_data_vs_mc_turnon.png"
    f2_art = f"{ARTIFACT_DIR}/wp2_fig2_kinematic_flatness_and_unfolding_impact.png"
    make_fig1(raw, f1_art)
    make_fig2(raw, unf_impact, f2_art)

    os.makedirs(f"{REPO_WP2_DIR}/plots", exist_ok=True)
    if os.path.abspath(ARTIFACT_DIR) != os.path.abspath(f"{REPO_WP2_DIR}/plots"):
        shutil.copy2(f1_art, f"{REPO_WP2_DIR}/plots/wp2_fig1_data_vs_mc_turnon.png")
        shutil.copy2(f2_art, f"{REPO_WP2_DIR}/plots/wp2_fig2_kinematic_flatness_and_unfolding_impact.png")

    print("=== WP2 EVALUATION COMPLETE ===")
    for r in ["R2", "R4", "R6"]:
        p_mu = summary["0nXn_Xn0n"][r]["SingleMu_NotMBHF2"]["qt5"]["pooled"]
        p_zb = summary["0nXn_Xn0n"][r]["ZeroBias_PixelTrack"]["qt5"]["pooled"]
        p_hf = summary["0nXn_Xn0n"][r]["OnlineHFVeto_EG5Bptx"]["qt5"]["pooled"]
        hf_fit = unf_impact[r]["phi_harmonic_fit"]
        u_qt = unf_impact[r]["qt"]
        print(
            f"  {r}: fid SingleMu = {p_mu['eff']} ({p_mu['num']}/{p_mu['den']}), "
            f"ZeroBias = {p_zb['eff']} ({p_zb['num']}/{p_zb['den']}), "
            f"OnlineHFVeto = {p_hf['eff']} ({p_hf['num']}/{p_hf['den']}) | "
            f"a2 = {hf_fit['a2']:+.4f}+-{hf_fit['a2_err']:.4f} | "
            f"max|dv2|_1d = {u_qt['max_abs_dv2_1d']:.5f}, max|dv2|_2dfit = {u_qt['max_abs_dv2_2dfit']:.5f}"
        )


if __name__ == "__main__":
    main()
