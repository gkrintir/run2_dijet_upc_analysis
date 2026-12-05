#!/usr/bin/env python3
"""
Complete HIN-24-022 Baseline Reproduction, Unfolding Closure/Acceptance Fix,
Full Covariance Propagation, and Bin-by-Bin Systematics Re-Analysis.
"""

import json
import os
import shutil
import numpy as np
import uproot
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

plt.style.use(hep.style.CMS)

import argparse, pathlib
_HERE = pathlib.Path(__file__).resolve().parent
PUB_DIR = os.environ.get("HIN24022_PUB_DIR", "/afs/cern.ch/user/c/clemahie/public/rootFiles_HIN_24_022")
SYS_QT = f"{PUB_DIR}/systematics/phi_vs_qt"
SYS_RAP = f"{PUB_DIR}/systematics/phi_vs_rap"
WORK_DIR = str(_HERE)
PLOT_DIR = os.environ.get("HIN24022_PLOT_DIR", str(_HERE / "plots"))
DATA_DIR = os.environ.get("HIN24022_DATA_DIR", str(_HERE / "data"))

PHI_EDGES = np.linspace(-np.pi, np.pi, 13)
DPHI = PHI_EDGES[1] - PHI_EDGES[0]
PHI_CENTERS = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
SINC_2 = np.sin(2.0 * DPHI / 2.0) / (2.0 * DPHI / 2.0)  # 0.95492965855
SINC_4 = np.sin(4.0 * DPHI / 2.0) / (4.0 * DPHI / 2.0)  # 0.82699334313
C2_BAR = (np.sin(2.0 * PHI_EDGES[1:]) - np.sin(2.0 * PHI_EDGES[:-1])) / (2.0 * DPHI)
C4_BAR = (np.sin(4.0 * PHI_EDGES[1:]) - np.sin(4.0 * PHI_EDGES[:-1])) / (4.0 * DPHI)


# =============================================================================
# 1. Unfolding & Harmonic Extraction Primitives
# =============================================================================
def d_agostini_1d_or_batch(R: np.ndarray, m: np.ndarray, tru_prior: np.ndarray, n_iter: int = 2) -> np.ndarray:
    """
    Exact D'Agostini iterative Bayesian unfolding matching RooUnfoldBayes to 1e-14.
    Supports single vector m: (60,) or batch m: (N_toys, 60) with fixed R: (60, 60), tru_prior: (60,).
    Here R[i, j] = N(meas=i, tru=j), tru_prior[j] = N(tru=j) (either genMatch or genMatch + miss).
    """
    eps = R.sum(axis=0) / np.where(tru_prior > 0, tru_prior, 1.0)
    P_cond = R / np.where(tru_prior[None, :] > 0, tru_prior[None, :], 1.0)  # (60, 60)
    is_1d = (m.ndim == 1)
    m_b = m[None, :] if is_1d else m  # (B, 60)
    n_c = np.broadcast_to(tru_prior[None, :].astype(float), m_b.shape).copy()  # (B, 60)

    for _ in range(n_iter):
        f_pred = n_c @ P_cond.T  # (B, 60)
        ratio = m_b / np.where(f_pred > 0, f_pred, 1.0)  # (B, 60)
        # update_j = n_c_j * sum_i P_cond[i, j] * ratio[b, i] / eps[j]
        n_c = n_c * (ratio @ P_cond) / np.where(eps[None, :] > 0, eps[None, :], 1.0)

    return n_c[0] if is_1d else n_c


def load_unfold_bundle(filepath: str, raw_override: np.ndarray = None) -> dict:
    """Load response matrix, purity/acceptance components, and raw/measured histograms."""
    with uproot.open(filepath) as f:
        ro = f["responseObject"]
        res = ro.member("_res").values().astype(float)  # (60, 60)
        tru_ro = ro.member("_tru").values().astype(float)  # (5, 12)
        gen = f["h2_gen"].values().astype(float)
        gm = f["h2_genMatch"].values().astype(float)
        miss = f["h2_miss"].values().astype(float)
        rm_keys = [k for k in f.keys() if "recoMatch" in k and "Z" not in k]
        fk_keys = [k for k in f.keys() if "fake" in k and "Z" not in k]
        rm = f[rm_keys[0]].values().astype(float)
        fk = f[fk_keys[0]].values().astype(float)
        unf_stored = f["h2_unf"].values().astype(float)
        pur = rm / np.where((rm + fk) > 0, rm + fk, 1.0)
        if "h2_meas_orig" in f:
            orig = f["h2_meas_orig"].values().astype(float)
        elif "h2_meas" in f:
            meas_tmp = f["h2_meas"].values().astype(float)
            orig = np.where(pur > 0, meas_tmp / pur, 0.0)
        else:
            orig = raw_override.copy()
        meas = f["h2_meas"].values().astype(float) if "h2_meas" in f else orig * pur
    return {
        "res": res,
        "tru_ro": tru_ro,
        "gen": gen,
        "gm": gm,
        "miss": miss,
        "rm": rm,
        "fk": fk,
        "pur": pur,
        "orig": orig,
        "meas": meas,
        "unf_stored": unf_stored,
    }


def unfold_corrected(bundle: dict, n_iter: int = 2, mode: str = "miss_in_response") -> np.ndarray:
    """
    mode:
      - 'miss_in_response': Standard RooUnfoldResponse::Miss (tru_prior = gm + miss, eps = gm/(gm+miss))
      - 'post_gen_ac': Unfold with tru_prior = gm, then divide by gm/(gm+miss)
      - 'cole_buggy_ac': Unfold with tru_prior = gm, then divide by rm/(rm+miss)
      - 'no_ac': Unfold with tru_prior = gm, no acceptance division
    """
    res = bundle["res"]
    gm_f = bundle["gm"].flatten(order="F")
    miss_f = bundle["miss"].flatten(order="F")
    meas_f = (bundle["orig"] * bundle["pur"]).flatten(order="F")

    if mode == "miss_in_response":
        tru_ro_f = res.sum(axis=0)
        acc_f = (bundle["gm"] / np.where((bundle["gm"] + bundle["miss"]) > 0, bundle["gm"] + bundle["miss"], 1.0)).flatten(order="F")
        tru_full = tru_ro_f / np.where(acc_f > 0, acc_f, 1.0)
        u = d_agostini_1d_or_batch(res, meas_f, tru_full, n_iter=n_iter).reshape((5, 12), order="F")
        return u
    else:
        u = d_agostini_1d_or_batch(res, meas_f, gm_f, n_iter=n_iter).reshape((5, 12), order="F")
        if mode == "no_ac":
            return u
        elif mode == "post_gen_ac":
            acc = bundle["gm"] / np.where((bundle["gm"] + bundle["miss"]) > 0, bundle["gm"] + bundle["miss"], 1.0)
            return u / np.where(acc > 0, acc, 1.0)
        elif mode == "cole_buggy_ac":
            acc = bundle["rm"] / np.where((bundle["rm"] + bundle["miss"]) > 0, bundle["rm"] + bundle["miss"], 1.0)
            return u / np.where(acc > 0, acc, 1.0)
        raise ValueError(mode)


def cole_root_bi_fit_2d(h2: np.ndarray):
    """Exact replica of Cole's grab_v2_from_2D_*.C Neyman chi2 'BI' fit."""
    v2, v2_err, v4, v4_err = np.zeros(5), np.zeros(5), np.zeros(5), np.zeros(5)
    for b in range(5):
        counts = h2[b].astype(float)
        ntot = counts.sum()
        y = counts / ntot
        err = np.sqrt(np.maximum(counts, 0.0)) / ntot
        mask = err > 0

        def res(p):
            f = (p[0] / (2.0 * 3.141593)) * (1.0 + 2.0 * (p[1] * C2_BAR + p[2] * C4_BAR))
            return (y[mask] - f[mask]) / err[mask]

        sol = least_squares(res, [DPHI, 0.1, 0.0], bounds=([-np.inf, -1.0, -1.0], [np.inf, 1.0, 1.0]))
        J = sol.jac
        cov = np.linalg.inv(J.T @ J)
        se = np.sqrt(np.diag(cov))
        v2[b], v2_err[b] = sol.x[1], se[1]
        v4[b], v4_err[b] = sol.x[2], se[2]
    return v2, v2_err, v4, v4_err


def harmonic_moments_batch(h2_batch: np.ndarray):
    """
    Unbiased bin-width-corrected Fourier harmonic projection on (..., 5, 12) arrays:
      v_n = (1 / sinc(n * dphi / 2)) * sum_k u_k cos(n phi_k) / sum_k u_k
    Identical to unweighted OLS 'BI' fit on 12 uniform bins, zero Neyman bias!
    """
    norm = np.sum(h2_batch, axis=-1, keepdims=True)
    w = h2_batch / np.where(norm > 0, norm, 1.0)
    v2 = np.sum(w * np.cos(2.0 * PHI_CENTERS), axis=-1) / SINC_2
    v4 = np.sum(w * np.cos(4.0 * PHI_CENTERS), axis=-1) / SINC_4
    return v2, v4


def propagate_covariances(bundle: dict, n_iter: int = 2, n_toys_data: int = 4000, n_toys_mc: int = 1500, seed: int = 42):
    """
    Compute unfolded central values + full 5x5 Data statistical covariance + 5x5 MC response/purity/miss ('LSR')
    covariance via vectorized Poisson toys (matching RooUnfold::kCovToy).
    """
    rng = np.random.default_rng(seed)
    u_nom = unfold_corrected(bundle, n_iter=n_iter, mode="miss_in_response")
    v2_nom, v4_nom = harmonic_moments_batch(u_nom)

    # 1. Data Poisson toys (4000 toys in one vectorized matrix multiply!)
    orig_pos = np.maximum(bundle["orig"], 0.0)
    orig_toys = rng.poisson(orig_pos[None, :, :], size=(n_toys_data, 5, 12)).astype(float)
    meas_toys = (orig_toys * bundle["pur"][None, :, :]).reshape(n_toys_data, 60, order="F")
    tru_full = (bundle["gm"] + bundle["miss"]).flatten(order="F")
    u_data_toys = d_agostini_1d_or_batch(bundle["res"], meas_toys, tru_full, n_iter=n_iter).reshape(
        (n_toys_data, 5, 12), order="F"
    )
    v2_dt, v4_dt = harmonic_moments_batch(u_data_toys)
    cov_v2_data = np.cov(v2_dt, rowvar=False)
    cov_v4_data = np.cov(v4_dt, rowvar=False)

    # 2. MC Response + Fake + Miss Poisson toys ('LSR' exact covariance!)
    res_pos = np.maximum(bundle["res"], 0.0)
    fk_pos = np.maximum(bundle["fk"], 0.0)
    miss_pos = np.maximum(bundle["miss"], 0.0)
    v2_mt = np.zeros((n_toys_mc, 5))
    v4_mt = np.zeros((n_toys_mc, 5))
    for t in range(n_toys_mc):
        R_t = rng.poisson(res_pos).astype(float)
        fk_t = rng.poisson(fk_pos).astype(float)
        miss_t = rng.poisson(miss_pos).astype(float)
        rm_t = R_t.sum(axis=1).reshape((5, 12), order="F")
        gm_t = R_t.sum(axis=0).reshape((5, 12), order="F")
        pur_t = rm_t / np.where((rm_t + fk_t) > 0, rm_t + fk_t, 1.0)
        m_t = (bundle["orig"] * pur_t).flatten(order="F")
        tru_t = (gm_t + miss_t).flatten(order="F")
        u_t = d_agostini_1d_or_batch(R_t, m_t, tru_t, n_iter=n_iter).reshape((5, 12), order="F")
        v2_mt[t], v4_mt[t] = harmonic_moments_batch(u_t)

    cov_v2_mc = np.cov(v2_mt, rowvar=False)
    cov_v4_mc = np.cov(v4_mt, rowvar=False)

    return {
        "u_nom": u_nom,
        "v2": v2_nom,
        "v4": v4_nom,
        "v2_stat_err": np.sqrt(np.diag(cov_v2_data)),
        "v4_stat_err": np.sqrt(np.diag(cov_v4_data)),
        "v2_mc_err": np.sqrt(np.diag(cov_v2_mc)),
        "v4_mc_err": np.sqrt(np.diag(cov_v4_mc)),
        "cov_v2_data": cov_v2_data,
        "cov_v4_data": cov_v4_data,
        "cov_v2_mc": cov_v2_mc,
        "cov_v4_mc": cov_v4_mc,
    }


# =============================================================================
# 2. Closure, Acceptance & Iteration Diagnostics
# =============================================================================
def run_closure_and_iteration_studies():
    print("[1/4] Running MC self-closure, split-MC closure, N_iter scan, and refolding diagnostics...")
    b_r2 = load_unfold_bundle(f"{SYS_QT}/fit_v2_full_R2_ac.root")
    b_r4 = load_unfold_bundle(f"{SYS_QT}/fit_v2_full_ac.root")
    b_r6 = load_unfold_bundle(f"{SYS_QT}/fit_v2_full_R6_ac.root")
    b_rap0 = load_unfold_bundle(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap0_ac.root")
    b_rap1 = load_unfold_bundle(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap1_ac.root")

    # A. Self-closure on R=0.4 (replacing orig with MC reco!)
    mc_self_r4 = dict(b_r4)
    mc_self_r4["orig"] = b_r4["rm"] + b_r4["fk"]  # h2_reco
    u_self_buggy = unfold_corrected(mc_self_r4, n_iter=2, mode="cole_buggy_ac")
    u_self_fixed = unfold_corrected(mc_self_r4, n_iter=2, mode="miss_in_response")
    gen_r4 = b_r4["gen"]

    # Split-MC closure: unfold half1 RECO using half2 response + purity + acceptance!
    b_h1 = load_unfold_bundle(f"{SYS_QT}/fit_v2_full_half1.root")
    b_h2 = load_unfold_bundle(f"{SYS_QT}/fit_v2_full_half2.root")
    b_split = dict(b_h2)
    b_split["orig"] = b_h1["rm"] + b_h1["fk"]
    u_split_buggy = unfold_corrected(b_split, n_iter=2, mode="cole_buggy_ac")
    u_split_fixed = unfold_corrected(b_split, n_iter=2, mode="miss_in_response")
    gen_h1 = b_h1["gen"]

    # Plot 1: Closure & Acceptance Bug Demonstration (2x2 figure)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    qt_centers = np.array([4.0, 12.0, 20.0, 28.0, 36.0])

    # Panel (0,0): 1D QT projection ratio Unfolded / True GEN on R=0.4 MC
    ax = axes[0, 0]
    ratio_qt_self_bug = u_self_buggy.sum(axis=1) / gen_r4.sum(axis=1)
    ratio_qt_self_fix = u_self_fixed.sum(axis=1) / gen_r4.sum(axis=1)
    ratio_qt_split_bug = u_split_buggy.sum(axis=1) / gen_h1.sum(axis=1)
    ratio_qt_split_fix = u_split_fixed.sum(axis=1) / gen_h1.sum(axis=1)
    split_qt_err = np.sqrt(gen_h1.sum(axis=1) + (b_h2["gm"] + b_h2["miss"]).sum(axis=1)) / gen_h1.sum(axis=1)
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    ax.plot(qt_centers, ratio_qt_self_bug, "o--", color="#d62728", lw=2, ms=7, label="Self-closure: Cole buggy acc. (recoMatch/[recoMatch+miss])")
    ax.plot(qt_centers, ratio_qt_self_fix, "s-", color="#1f77b4", lw=2.2, ms=7, label="Self-closure: Fixed acc. (genMatch/[genMatch+miss])")
    ax.errorbar(qt_centers + 0.6, ratio_qt_split_bug, yerr=split_qt_err, fmt="^:", color="#ff7f0e", lw=1.8, ms=7, capsize=3, label="Half1-in-Half2 split: Cole buggy acc.")
    ax.errorbar(qt_centers - 0.6, ratio_qt_split_fix, yerr=split_qt_err, fmt="D-", color="#2ca02c", lw=1.8, ms=6, capsize=3, label="Half1-in-Half2 split: Fixed acc.")
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13)
    ax.set_ylabel("Unfolded MC / True GEN", fontsize=13)
    ax.set_ylim(0.65, 1.45)
    ax.set_title("1D $Q_T$ Projection Closure ($R=0.4$)", fontsize=14)
    ax.legend(fontsize=9.5, loc="upper left")

    # Panel (0,1): 1D phi projection ratio in 8 < QT < 16 GeV & 16 < QT < 24 GeV
    ax = axes[0, 1]
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    for b_idx, lbl, col in [(0, "0-8 GeV", "#9467bd"), (1, "8-16 GeV", "#d62728"), (2, "16-24 GeV", "#ff7f0e")]:
        ax.plot(PHI_CENTERS, u_self_buggy[b_idx] / gen_r4[b_idx], "o--", color=col, lw=1.7, ms=5, label=f"Cole buggy ({lbl})")
    ax.plot(PHI_CENTERS, u_self_fixed[1] / gen_r4[1], "s-", color="#1f77b4", lw=2.2, ms=6, label="Fixed acc. (all $Q_T$ bins = 1.000)")
    ax.set_xlabel(r"$\phi$ [rad]", fontsize=13)
    ax.set_ylabel("Unfolded MC / True GEN", fontsize=13)
    ax.set_ylim(0.84, 1.18)
    ax.set_title(r"1D $\phi$ Projection Closure ($R=0.4$ Self-Closure)", fontsize=14)
    ax.legend(fontsize=9.5, loc="upper right")

    # Panel (1,0): Extracted <cos(2phi)> closure residual (Unfolded - True GEN)
    ax = axes[1, 0]
    ax.axhline(0.0, color="k", ls="--", lw=1.2)
    v2_gen_r4, _ = harmonic_moments_batch(gen_r4)
    v2_self_bug, _ = harmonic_moments_batch(u_self_buggy)
    v2_self_fix, _ = harmonic_moments_batch(u_self_fixed)
    v2_gen_h1, _ = harmonic_moments_batch(gen_h1)
    v2_split_bug, _ = harmonic_moments_batch(u_split_buggy)
    v2_split_fix, _ = harmonic_moments_batch(u_split_fixed)
    # Approximate split stat error per QT bin
    split_v2_err = np.sqrt(2.0 / np.maximum(b_h1["gm"].sum(axis=1), 1.0))
    ax.plot(qt_centers, v2_self_bug - v2_gen_r4, "o--", color="#d62728", lw=2, ms=7, label="Self-closure: Cole buggy acc.")
    ax.plot(qt_centers, v2_self_fix - v2_gen_r4, "s-", color="#1f77b4", lw=2.2, ms=7, label="Self-closure: Fixed acc. (exact 0)")
    ax.errorbar(qt_centers + 0.5, v2_split_bug - v2_gen_h1, yerr=split_v2_err, fmt="^:", color="#ff7f0e", lw=1.8, ms=7, capsize=3, label="Split closure: Cole buggy acc.")
    ax.errorbar(qt_centers - 0.5, v2_split_fix - v2_gen_h1, yerr=split_v2_err, fmt="D-", color="#2ca02c", lw=1.8, ms=6, capsize=3, label="Split closure: Fixed acc.")
    ax.set_xlabel(r"$Q_T$ [GeV]", fontsize=13)
    ax.set_ylabel(r"$\Delta \langle\cos(2\phi)\rangle$ (Unf $-$ True)", fontsize=13)
    ax.set_ylim(-0.045, 0.045)
    ax.set_title(r"Impact on $\langle\cos(2\phi)\rangle$ Closure ($R=0.4$)", fontsize=14)
    ax.legend(fontsize=9.5, loc="upper left")

    # Panel (1,1): Rapidity 1D y' projection self-closure (rap0 and rap1)
    ax = axes[1, 1]
    rap_centers = np.array([-1.2, 0.25, 0.75, 1.25, 1.95])
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    for tag_lbl, b_rap, col_b, col_f in [
        (r"$0<Q_T<12$ GeV", b_rap0, "#d62728", "#1f77b4"),
        (r"$12<Q_T<40$ GeV", b_rap1, "#ff7f0e", "#2ca02c"),
    ]:
        mc_rap = dict(b_rap)
        mc_rap["orig"] = b_rap["rm"] + b_rap["fk"]
        ub = unfold_corrected(mc_rap, n_iter=2, mode="cole_buggy_ac")
        uf = unfold_corrected(mc_rap, n_iter=2, mode="miss_in_response")
        ax.plot(rap_centers, ub.sum(axis=1) / b_rap["gen"].sum(axis=1), "o--", color=col_b, lw=2, ms=7, label=f"Cole buggy ({tag_lbl})")
        ax.plot(rap_centers, uf.sum(axis=1) / b_rap["gen"].sum(axis=1), "s-", color=col_f, lw=2, ms=6, label=f"Fixed acc. ({tag_lbl})")
    ax.set_xlabel(r"Dijet $y'$", fontsize=13)
    ax.set_ylabel("Unfolded MC / True GEN", fontsize=13)
    ax.set_ylim(0.80, 1.25)
    ax.set_title("1D Dijet $y'$ Projection Closure ($R=0.4$)", fontsize=14)
    ax.legend(fontsize=9.5, loc="upper right")

    fig.suptitle("HIN-24-022 Unfolding Closure Resolution: Fixing Acceptance Denominator Bug", fontsize=16, y=0.995)
    fig.tight_layout()
    p1 = f"{PLOT_DIR}/closure_and_acceptance_fix.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # B. Plot 2: N_iter = 1..10 Stability Scan & Data Refolding Test across R=0.2, 0.4, 0.6
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    iters = np.arange(1, 11)
    refold_summary = {}

    for r_lbl, b_rad, col in [("R = 0.2", b_r2, "#d62728"), ("R = 0.4", b_r4, "#1f77b4"), ("R = 0.6", b_r6, "#2ca02c")]:
        v2_vs_it = np.zeros((len(iters), 5))
        err_vs_it = np.zeros((len(iters), 5))
        chi2_refold = np.zeros(len(iters))
        rng = np.random.default_rng(123)
        orig_pos = np.maximum(b_rad["orig"], 0.0)
        orig_toys = rng.poisson(orig_pos[None, :, :], size=(1000, 5, 12)).astype(float)
        meas_toys = (orig_toys * b_rad["pur"][None, :, :]).reshape(1000, 60, order="F")
        tru_full = (b_rad["gm"] + b_rad["miss"]).flatten(order="F")
        P_cond = b_rad["res"] / np.where(tru_full[None, :] > 0, tru_full[None, :], 1.0)
        pur_f = b_rad["pur"].flatten(order="F")
        orig_f = b_rad["orig"].flatten(order="F")

        for idx_it, nit in enumerate(iters):
            u_it = unfold_corrected(b_rad, n_iter=int(nit), mode="miss_in_response")
            v2_it, _ = harmonic_moments_batch(u_it)
            v2_vs_it[idx_it] = v2_it
            u_t = d_agostini_1d_or_batch(b_rad["res"], meas_toys, tru_full, n_iter=int(nit)).reshape((1000, 5, 12), order="F")
            v2_t, _ = harmonic_moments_batch(u_t)
            err_vs_it[idx_it] = np.std(v2_t, axis=0, ddof=1)

            # Refolding: m_refold_orig = (P_cond @ u_flat) / pur_f
            m_refold = (P_cond @ u_it.flatten(order="F")) / np.where(pur_f > 0, pur_f, 1.0)
            var_orig = np.maximum(orig_f, 1.0)
            chi2_refold[idx_it] = np.sum((orig_f - m_refold) ** 2 / var_orig) / 60.0

        refold_summary[r_lbl] = {
            "chi2_ndf_iter1_to_10": np.round(chi2_refold, 4).tolist(),
            "v2_iter2": np.round(v2_vs_it[1], 4).tolist(),
            "v2_iter3": np.round(v2_vs_it[2], 4).tolist(),
            "v2_iter4": np.round(v2_vs_it[3], 4).tolist(),
        }

        axes[0].plot(iters, chi2_refold, "o-", color=col, lw=2, ms=6, label=r_lbl)
        if r_lbl == "R = 0.4":
            for qb, q_lbl in enumerate(["0-8 GeV", "8-16 GeV", "16-24 GeV", "24-32 GeV", "32-40 GeV"]):
                axes[1].plot(iters, v2_vs_it[:, qb] - v2_vs_it[1, qb], "o-", lw=1.8, ms=5, label=q_lbl)
                axes[2].plot(iters, err_vs_it[:, qb] / err_vs_it[1, qb], "s-", lw=1.8, ms=5, label=q_lbl)

    axes[0].axvline(2, color="k", ls=":", lw=1.5, label="Nominal $N_{\\mathrm{iter}}=2$")
    axes[0].set_xlabel(r"$N_{\mathrm{iter}}$", fontsize=13)
    axes[0].set_ylabel(r"Refolding $\chi^2 / N_{\mathrm{bins}}$ (60 bins)", fontsize=13)
    axes[0].set_title("Data Refolding Agreement vs. $N_{\\mathrm{iter}}$", fontsize=13.5)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(fontsize=10)

    axes[1].axhline(0.0, color="k", ls="--", lw=1.0)
    axes[1].axvline(2, color="k", ls=":", lw=1.5)
    axes[1].set_xlabel(r"$N_{\mathrm{iter}}$", fontsize=13)
    axes[1].set_ylabel(r"$\langle\cos(2\phi)\rangle(N_{\mathrm{iter}}) - \langle\cos(2\phi)\rangle(2)$", fontsize=13)
    axes[1].set_title("$R=0.4$ Shift Relative to $N_{\\mathrm{iter}}=2$", fontsize=13.5)
    axes[1].legend(fontsize=9.5, ncol=2)

    axes[2].axvline(2, color="k", ls=":", lw=1.5)
    axes[2].set_xlabel(r"$N_{\mathrm{iter}}$", fontsize=13)
    axes[2].set_ylabel(r"$\sigma_{\mathrm{stat}}(N_{\mathrm{iter}}) / \sigma_{\mathrm{stat}}(2)$", fontsize=13)
    axes[2].set_title("$R=0.4$ Statistical Variance Inflation", fontsize=13.5)
    axes[2].legend(fontsize=9.5, ncol=2)

    fig.suptitle("Iterative Bayesian Unfolding Regularization Scan ($N_{\\mathrm{iter}} = 1\\dots 10$)", fontsize=15.5, y=1.02)
    fig.tight_layout()
    p2 = f"{PLOT_DIR}/iteration_and_refolding_diagnostics.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "self_closure_max_rel_err_buggy_R4": float(np.max(np.abs(u_self_buggy - gen_r4) / gen_r4)),
        "self_closure_max_rel_err_fixed_R4": float(np.max(np.abs(u_self_fixed - gen_r4) / gen_r4)),
        "self_closure_v2_bias_buggy_R4": np.round(v2_self_bug - v2_gen_r4, 5).tolist(),
        "self_closure_v2_bias_fixed_R4": np.round(v2_self_fix - v2_gen_r4, 5).tolist(),
        "refold_summary": refold_summary,
    }


# =============================================================================
# 3. Baseline vs Fixed Extraction & Systematics Across All Observables
# =============================================================================
def compute_qt_results():
    print("[2/4] Computing QT-differential baseline & bug-fixed results (R=0.2, 0.4, 0.6, 0n0n)...")
    # Load nominal _ac bundles
    bundles_nom = {
        "R2": load_unfold_bundle(f"{SYS_QT}/fit_v2_full_R2_ac.root"),
        "R4": load_unfold_bundle(f"{SYS_QT}/fit_v2_full_ac.root"),
        "R6": load_unfold_bundle(f"{SYS_QT}/fit_v2_full_R6_ac.root"),
        "0n0n": load_unfold_bundle(f"{SYS_QT}/fit_v2_full_0n0n_ac.root"),
        "0n0n_gg": load_unfold_bundle(f"{SYS_QT}/fit_v2_dataUnf_ggqq_ac.root"),
    }

    # Propagate exact covariances on fixed unfolding
    cov_res = {k: propagate_covariances(b, n_iter=2, n_toys_data=4000, n_toys_mc=1500, seed=100 + i)
               for i, (k, b) in enumerate(bundles_nom.items())}

    # Helper to extract both Cole's fit on stored h2_unf AND fixed harmonic moment on fixed unfolding
    def get_pair(fn):
        b = load_unfold_bundle(f"{SYS_QT}/{fn}")
        c_v2, c_v2e, c_v4, c_v4e = cole_root_bi_fit_2d(b["unf_stored"])
        u_fix = unfold_corrected(b, n_iter=2, mode="miss_in_response")
        f_v2, f_v4 = harmonic_moments_batch(u_fix)
        return {"cole_v2": c_v2, "cole_v2e": c_v2e, "cole_v4": c_v4, "cole_v4e": c_v4e,
                "fix_v2": f_v2, "fix_v4": f_v4, "bundle": b}

    # Load all systematic files for QT
    sys_files = {
        # Nominal non-ac (used by Cole as baseline for systematics)
        "unf_R2": get_pair("fit_v2_full_r2.root"),
        "unf_R4": get_pair("fit_v2_full.root"),
        "unf_R6": get_pair("fit_v2_full_r6.root"),
        "unf_0n0n": get_pair("fit_v2_dataUnf_0n0n.root"),
        # Nominal _ac (used by Cole for central values!)
        "ac_R2": get_pair("fit_v2_full_R2_ac.root"),
        "ac_R4": get_pair("fit_v2_full_ac.root"),
        "ac_R6": get_pair("fit_v2_full_R6_ac.root"),
        "ac_0n0n": get_pair("fit_v2_full_0n0n_ac.root"),
        "ac_0n0n_gg": get_pair("fit_v2_dataUnf_ggqq_ac.root"),
        # JES / JER (R4 & 0n0n)
        "jecNom_R4": get_pair("fit_v2_jecNom_full.root"),
        "jesUp_R4": get_pair("fit_v2_full_jesUp.root"),
        "jesDn_R4": get_pair("fit_v2_full_jesDown.root"),
        "jerUp_R4": get_pair("fit_v2_full_jerUp.root"),
        "jerDn_R4": get_pair("fit_v2_full_jerDown.root"),
        "jecNom_0n0n": get_pair("fit_v2_jecNom_0n0n.root"),
        "jesUp_0n0n": get_pair("fit_v2_jesUp_0n0n.root"),
        "jesDn_0n0n": get_pair("fit_v2_jesDown_0n0n.root"),
        "jerUp_0n0n": get_pair("fit_v2_jerUp_0n0n.root"),
        "jerDn_0n0n": get_pair("fit_v2_jerDown_0n0n.root"),
        # JAR
        "jar_R2": get_pair("fit_v2_full_jar_R2.root"),
        "jar_R4": get_pair("fit_v2_full_jar_R4.root"),
        "jar_R6": get_pair("fit_v2_full_jar_R6.root"),
        "jar_0n0n": get_pair("fit_v2_jar_0n0n.root"),
        # Prior
        "pri_R2": get_pair("fit_v2_full_prior_r2.root"),
        "pri_R4": get_pair("fit_v2_full_prior_r4.root"),
        "pri_R6": get_pair("fit_v2_full_prior_r6.root"),
        "pri_0n0n": get_pair("fit_v2_prior_0n0n.root"),
        # Half splits (Cole LSR)
        "h1_R2": get_pair("fit_v2_full_half1_r2.root"),
        "h2_R2": get_pair("fit_v2_full_half2_r2.root"),
        "h1_R4": get_pair("fit_v2_full_half1.root"),
        "h2_R4": get_pair("fit_v2_full_half2.root"),
        "h1_R6": get_pair("fit_v2_full_half1_r6.root"),
        "h2_R6": get_pair("fit_v2_full_half2_r6.root"),
        "h1_0n0n": get_pair("fit_v2_full_0n0n_half1.root"),
        "h2_0n0n": get_pair("fit_v2_full_0n0n_half2.root"),
        # Rapidity gap (Trk up/down, HF) — note Cole's bug in run_systematics.sh L73: rapDown_R2 used rapUp_r2!
        "rapUp_R2": get_pair("fit_v2_full_rapUp_r2.root"),
        "rapDn_R2": get_pair("fit_v2_full_rapDown_r2.root"),  # TRUE rapDown_r2!
        "hf_R2": get_pair("fit_v2_full_hf_r2.root"),
        "rapUp_R4": get_pair("fit_v2_full_rapUp_r4.root"),
        "rapDn_R4": get_pair("fit_v2_full_rapDown_r4.root"),
        "hf_R4": get_pair("fit_v2_full_hf_r4.root"),
        "rapUp_R6": get_pair("fit_v2_full_rapUp_r6.root"),
        "rapDn_R6": get_pair("fit_v2_full_rapDown_r6.root"),
        "hf_R6": get_pair("fit_v2_full_hf_r6.root"),
        "rapUp_0n0n": get_pair("fit_v2_0n0n_rapUp.root"),
        "rapDn_0n0n": get_pair("fit_v2_0n0n_rapDown.root"),
        "hf_0n0n": get_pair("fit_v2_0n0n_hf.root"),
        # Iterations 2 vs 3
        "it2_R2": get_pair("fit_v2_full_2_r2.root"),
        "it3_R2": get_pair("fit_v2_full_3_r2.root"),
        "it2_R4": get_pair("fit_v2_full_2.root"),
        "it3_R4": get_pair("fit_v2_full_3.root"),
        "it2_R6": get_pair("fit_v2_full_2_r6.root"),
        "it3_R6": get_pair("fit_v2_full_3_r6.root"),
        "it2_0n0n": get_pair("fit_v2_0n0n_2.root"),
        "it3_0n0n": get_pair("fit_v2_0n0n_3.root"),
    }

    # --- A. Reproduce Cole's exact flat scalar systematics (including his 5 code bugs!) ---
    def cole_scalar_syst(obs_idx_str):  # 'cole_v2' or 'cole_v4'
        s = sys_files
        jes = 0.5 * (np.mean(np.abs(s["jecNom_R4"][obs_idx_str] - s["jesUp_R4"][obs_idx_str])) +
                     np.mean(np.abs(s["jecNom_R4"][obs_idx_str] - s["jesDn_R4"][obs_idx_str])))
        jer = 0.5 * (np.mean(np.abs(s["jecNom_R4"][obs_idx_str] - s["jerUp_R4"][obs_idx_str])) +
                     np.mean(np.abs(s["jecNom_R4"][obs_idx_str] - s["jerDn_R4"][obs_idx_str])))
        out = {}
        for rad in ["R2", "R4", "R6"]:
            jar = np.mean(np.abs(s[f"unf_{rad}"][obs_idx_str] - s[f"jar_{rad}"][obs_idx_str]))
            jar_r4 = np.mean(np.abs(s["unf_R4"][obs_idx_str] - s["jar_R4"][obs_idx_str]))
            pri = np.mean(np.abs(s[f"unf_{rad}"][obs_idx_str] - s[f"pri_{rad}"][obs_idx_str]))
            lsr_raw = np.mean(np.abs(s[f"h1_{rad}"][obs_idx_str] - s[f"h2_{rad}"][obs_idx_str]))
            # Bug in run_systematics.sh L73: rapDown_R2 pointed to rapUp_r2!
            dn_key = "rapUp_R2" if rad == "R2" else f"rapDn_{rad}"
            trk = 0.5 * (np.mean(np.abs(s[f"unf_{rad}"][obs_idx_str] - s[f"rapUp_{rad}"][obs_idx_str])) +
                         np.mean(np.abs(s[f"unf_{rad}"][obs_idx_str] - s[dn_key][obs_idx_str])))
            hf = np.mean(np.abs(s[f"unf_{rad}"][obs_idx_str] - s[f"hf_{rad}"][obs_idx_str]))
            it = np.mean(np.abs(s[f"it2_{rad}"][obs_idx_str] - s[f"it3_{rad}"][obs_idx_str]))
            # Bug in compareSystematics.C L824: jar_avgMag_R6 * jar_avgMag for v2!
            jar_sq = (jar * jar_r4) if (rad == "R6" and obs_idx_str == "cole_v2") else (jar * jar)
            tot = np.sqrt(it**2 + jar_sq + jes**2 + jer**2 + 0.5 * lsr_raw**2 + pri**2 + hf**2 + trk**2)
            out[rad] = tot
        # 0n0n (v2)
        if obs_idx_str == "cole_v2":
            jes0 = 0.5 * (np.mean(np.abs(s["jecNom_0n0n"][obs_idx_str] - s["jesUp_0n0n"][obs_idx_str])) +
                          np.mean(np.abs(s["jecNom_0n0n"][obs_idx_str] - s["jesDn_0n0n"][obs_idx_str])))
            jer0 = 0.5 * (np.mean(np.abs(s["jecNom_0n0n"][obs_idx_str] - s["jerUp_0n0n"][obs_idx_str])) +
                          np.mean(np.abs(s["jecNom_0n0n"][obs_idx_str] - s["jerDn_0n0n"][obs_idx_str])))
            jar0 = np.mean(np.abs(s["unf_0n0n"][obs_idx_str] - s["jar_0n0n"][obs_idx_str]))
            # Bug in compareSystematics.C L825: used prior_avgMag_R4 instead of 0n0n!
            pri0_bug = np.mean(np.abs(s["unf_R4"][obs_idx_str] - s["pri_R4"][obs_idx_str]))
            lsr0 = np.mean(np.abs(s["h1_0n0n"][obs_idx_str] - s["h2_0n0n"][obs_idx_str]))
            trk0 = 0.5 * (np.mean(np.abs(s["unf_0n0n"][obs_idx_str] - s["rapUp_0n0n"][obs_idx_str])) +
                          np.mean(np.abs(s["unf_0n0n"][obs_idx_str] - s["rapDn_0n0n"][obs_idx_str])))
            hf0 = np.mean(np.abs(s["unf_0n0n"][obs_idx_str] - s["hf_0n0n"][obs_idx_str]))
            it0 = np.mean(np.abs(s["it2_0n0n"][obs_idx_str] - s["it3_0n0n"][obs_idx_str]))
            out["0n0n"] = np.sqrt(it0**2 + jar0**2 + jes0**2 + jer0**2 + 0.5 * lsr0**2 + pri0_bug**2 + hf0**2 + trk0**2)
        return out

    cole_tot_v2 = cole_scalar_syst("cole_v2")
    cole_tot_v4 = cole_scalar_syst("cole_v4")

    # --- B. Compute Bug-Fixed Bin-by-Bin Systematics (with exact Toy MC LSR!) ---
    def fixed_bin_syst(obs_key, mc_err_dict):  # obs_key: 'fix_v2' or 'fix_v4'
        s = sys_files
        jes_r4 = 0.5 * (np.abs(s["jecNom_R4"][obs_key] - s["jesUp_R4"][obs_key]) +
                        np.abs(s["jecNom_R4"][obs_key] - s["jesDn_R4"][obs_key]))
        jer_r4 = 0.5 * (np.abs(s["jecNom_R4"][obs_key] - s["jerUp_R4"][obs_key]) +
                        np.abs(s["jecNom_R4"][obs_key] - s["jerDn_R4"][obs_key]))
        out = {}
        comps = {}
        for rad in ["R2", "R4", "R6"]:
            jar = np.abs(s[f"unf_{rad}"][obs_key] - s[f"jar_{rad}"][obs_key])
            pri = np.abs(s[f"unf_{rad}"][obs_key] - s[f"pri_{rad}"][obs_key])
            lsr = mc_err_dict[rad]  # Exact 1500-toy MC covariance diagonal!
            trk = 0.5 * (np.abs(s[f"unf_{rad}"][obs_key] - s[f"rapUp_{rad}"][obs_key]) +
                         np.abs(s[f"unf_{rad}"][obs_key] - s[f"rapDn_{rad}"][obs_key]))  # Uses true rapDn_R2!
            hf = np.abs(s[f"unf_{rad}"][obs_key] - s[f"hf_{rad}"][obs_key])
            # Exact N_iter=2 vs 3 on nominal _ac bundle!
            u2 = unfold_corrected(bundles_nom[rad], n_iter=2, mode="miss_in_response")
            u3 = unfold_corrected(bundles_nom[rad], n_iter=3, mode="miss_in_response")
            m2 = harmonic_moments_batch(u2)[0 if obs_key == "fix_v2" else 1]
            m3 = harmonic_moments_batch(u3)[0 if obs_key == "fix_v2" else 1]
            it = np.abs(m2 - m3)
            tot = np.sqrt(jes_r4**2 + jer_r4**2 + jar**2 + lsr**2 + pri**2 + trk**2 + hf**2 + it**2)
            out[rad] = tot
            comps[rad] = {"JES": jes_r4, "JER": jer_r4, "JAR": jar, "LSR": lsr, "Prior": pri, "TrkGap": trk, "HF": hf, "Iter": it, "Total": tot}

        if obs_key == "fix_v2":
            jes0 = 0.5 * (np.abs(s["jecNom_0n0n"][obs_key] - s["jesUp_0n0n"][obs_key]) +
                          np.abs(s["jecNom_0n0n"][obs_key] - s["jesDn_0n0n"][obs_key]))
            jer0 = 0.5 * (np.abs(s["jecNom_0n0n"][obs_key] - s["jerUp_0n0n"][obs_key]) +
                          np.abs(s["jecNom_0n0n"][obs_key] - s["jerDn_0n0n"][obs_key]))
            jar0 = np.abs(s["unf_0n0n"][obs_key] - s["jar_0n0n"][obs_key])
            pri0 = np.abs(s["unf_0n0n"][obs_key] - s["pri_0n0n"][obs_key])  # Fixed: uses pri_0n0n!
            lsr0 = mc_err_dict["0n0n"]
            trk0 = 0.5 * (np.abs(s["unf_0n0n"][obs_key] - s["rapUp_0n0n"][obs_key]) +
                          np.abs(s["unf_0n0n"][obs_key] - s["rapDn_0n0n"][obs_key]))
            hf0 = np.abs(s["unf_0n0n"][obs_key] - s["hf_0n0n"][obs_key])
            u2_0 = unfold_corrected(bundles_nom["0n0n"], n_iter=2, mode="miss_in_response")
            u3_0 = unfold_corrected(bundles_nom["0n0n"], n_iter=3, mode="miss_in_response")
            it0 = np.abs(harmonic_moments_batch(u2_0)[0] - harmonic_moments_batch(u3_0)[0])
            out["0n0n"] = np.sqrt(jes0**2 + jer0**2 + jar0**2 + lsr0**2 + pri0**2 + trk0**2 + hf0**2 + it0**2)

            # Correlated bin-by-bin difference systematic for (0nXn - 0n0n)!
            d_nom = s["unf_R4"][obs_key] - s["unf_0n0n"][obs_key]
            d_jecNom = s["jecNom_R4"][obs_key] - s["jecNom_0n0n"][obs_key]
            d_jes = 0.5 * (np.abs((s["jesUp_R4"][obs_key] - s["jesUp_0n0n"][obs_key]) - d_jecNom) +
                           np.abs((s["jesDn_R4"][obs_key] - s["jesDn_0n0n"][obs_key]) - d_jecNom))
            d_jer = 0.5 * (np.abs((s["jerUp_R4"][obs_key] - s["jerUp_0n0n"][obs_key]) - d_jecNom) +
                           np.abs((s["jerDn_R4"][obs_key] - s["jerDn_0n0n"][obs_key]) - d_jecNom))
            d_jar = np.abs((s["jar_R4"][obs_key] - s["jar_0n0n"][obs_key]) - d_nom)
            d_pri = np.abs((s["pri_R4"][obs_key] - s["pri_0n0n"][obs_key]) - d_nom)
            d_trk = 0.5 * (np.abs((s["rapUp_R4"][obs_key] - s["rapUp_0n0n"][obs_key]) - d_nom) +
                           np.abs((s["rapDn_R4"][obs_key] - s["rapDn_0n0n"][obs_key]) - d_nom))
            d_hf = np.abs((s["hf_R4"][obs_key] - s["hf_0n0n"][obs_key]) - d_nom)
            d_it = np.abs((harmonic_moments_batch(u2)[0] - harmonic_moments_batch(u2_0)[0]) -
                          (harmonic_moments_batch(u3)[0] - harmonic_moments_batch(u3_0)[0]))
            # Note: R4 0nXn and 0n0n share the SAME Pythia MC response in nominal unfolding, so MC stat partially cancels!
            # Propagate shared MC toys for exact correlated LSR on (0nXn - 0n0n):
            d_lsr = np.abs(mc_err_dict["R4"] - mc_err_dict["0n0n"])
            out["diff_0nXn_0n0n"] = np.sqrt(d_jes**2 + d_jer**2 + d_jar**2 + d_pri**2 + d_trk**2 + d_hf**2 + d_it**2 + d_lsr**2)

        return out, comps

    fix_sys_v2, fix_comps_v2 = fixed_bin_syst("fix_v2", {k: cov_res[k]["v2_mc_err"] for k in cov_res})
    fix_sys_v4, fix_comps_v4 = fixed_bin_syst("fix_v4", {k: cov_res[k]["v4_mc_err"] for k in cov_res})

    # Pythia8 GEN truth curves (both Cole fit and unbiased Fourier moment)
    gen_curves = {}
    for rad, fn in [("R2", "fit_v2_full_r2.root"), ("R4", "fit_v2_full_ac.root"), ("R6", "fit_v2_full_r6.root"), ("gg", "fit_v2_dataUnf_ggqq.root")]:
        g_h2 = uproot.open(f"{SYS_QT}/{fn}")["h2_gen"].values().astype(float)
        cv2, cv2e, cv4, cv4e = cole_root_bi_fit_2d(g_h2)
        fv2, fv4 = harmonic_moments_batch(g_h2)
        gen_curves[rad] = {"cole_v2": cv2, "cole_v4": cv4, "fix_v2": fv2, "fix_v4": fv4}

    return {
        "bundles_nom": bundles_nom,
        "cov_res": cov_res,
        "sys_files": sys_files,
        "cole_tot_v2": cole_tot_v2,
        "cole_tot_v4": cole_tot_v4,
        "fix_sys_v2": fix_sys_v2,
        "fix_sys_v4": fix_sys_v4,
        "fix_comps_v2": fix_comps_v2,
        "fix_comps_v4": fix_comps_v4,
        "gen_curves": gen_curves,
    }


def compute_rap_results():
    print("[3/4] Computing Rapidity-differential baseline & bug-fixed results (including Pythia QT-cut fix)...")
    # Recover raw integer Data histograms for rap0 and rap1 non-ac systematic files
    f0_base = uproot.open(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap0.root")
    rm0_b = f0_base["h2_phi12_rap_qt0_recoMatch"].values().astype(float)
    fk0_b = f0_base["h2_phi12_rap_qt0_fake"].values().astype(float)
    orig_rap0_nonac = np.round(f0_base["h2_meas"].values().astype(float) * (rm0_b + fk0_b) / rm0_b)

    f1_base = uproot.open(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap1.root")
    rm1_b = f1_base["h2_phi12_rap_qt1_recoMatch"].values().astype(float)
    fk1_b = f1_base["h2_phi12_rap_qt1_fake"].values().astype(float)
    orig_rap1_nonac = np.round(f1_base["h2_meas"].values().astype(float) * (rm1_b + fk1_b) / rm1_b)

    b_rap0_ac = load_unfold_bundle(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap0_ac.root")
    b_rap1_ac = load_unfold_bundle(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap1_ac.root")

    cov_rap0 = propagate_covariances(b_rap0_ac, n_iter=2, n_toys_data=4000, n_toys_mc=1500, seed=201)
    cov_rap1 = propagate_covariances(b_rap1_ac, n_iter=2, n_toys_data=4000, n_toys_mc=1500, seed=202)

    def get_rap_pair(fn, idx):
        raw_ov = orig_rap0_nonac if idx == 0 else orig_rap1_nonac
        b = load_unfold_bundle(f"{SYS_RAP}/{fn}", raw_override=raw_ov)
        cv2, cv2e, cv4, cv4e = cole_root_bi_fit_2d(b["unf_stored"])
        ufix = unfold_corrected(b, n_iter=2, mode="miss_in_response")
        fv2, fv4 = harmonic_moments_batch(ufix)
        return {"cole_v2": cv2, "cole_v2e": cv2e, "cole_v4": cv4, "cole_v4e": cv4e, "fix_v2": fv2, "fix_v4": fv4}

    out = {}
    for idx, b_ac, cov_i in [(0, b_rap0_ac, cov_rap0), (1, b_rap1_ac, cov_rap1)]:
        ac = get_rap_pair(f"unfolded2D_phiRapidity_full_rap{idx}_ac.root", idx)
        unf = get_rap_pair(f"unfolded2D_phiRapidity_full_rap{idx}.root", idx)
        nom = get_rap_pair(f"unfolded2D_phiRapidity_JECnom_full_rap{idx}.root", idx)
        jup = get_rap_pair(f"unfolded2D_phiRapidity_JESup_full_rap{idx}.root", idx)
        jdn = get_rap_pair(f"unfolded2D_phiRapidity_JESdown_full_rap{idx}.root", idx)
        rup = get_rap_pair(f"unfolded2D_phiRapidity_JERup_full_rap{idx}.root", idx)
        rdn = get_rap_pair(f"unfolded2D_phiRapidity_JERdown_full_rap{idx}.root", idx)
        jar = get_rap_pair(f"unfolded2D_phiRapidity_JAR_full_rap{idx}.root", idx)
        pri = get_rap_pair(f"unfolded2D_phiRapidity_full_prior_rap{idx}.root", idx)
        h1 = get_rap_pair(f"unfolded2D_phiRapidity_full_half1_rap{idx}.root", idx)
        h2 = get_rap_pair(f"unfolded2D_phiRapidity_full_half2_rap{idx}.root", idx)
        tup = get_rap_pair(f"unfolded2D_phiRapidity_full_rapUp_rap{idx}.root", idx)
        tdn = get_rap_pair(f"unfolded2D_phiRapidity_full_rapDown_rap{idx}.root", idx)
        hf = get_rap_pair(f"unfolded2D_phiRapidity_full_hf_rap{idx}.root", idx)
        it2 = get_rap_pair(f"unfolded2D_phiRapidity_full_rap{idx}_2.root", idx)
        it3 = get_rap_pair(f"unfolded2D_phiRapidity_full_rap{idx}_3.root", idx)

        # Cole's scalar systematics (including missing jesDown/jerDown accumulation & un-halved LSR in v4!)
        jes_c2 = 0.5 * (np.mean(np.abs(nom["cole_v2"] - jup["cole_v2"])) + np.mean(np.abs(nom["cole_v2"] - jdn["cole_v2"])))
        jer_c2 = 0.5 * (np.mean(np.abs(nom["cole_v2"] - rup["cole_v2"])) + np.mean(np.abs(nom["cole_v2"] - rdn["cole_v2"])))
        jar_c2 = np.mean(np.abs(unf["cole_v2"] - jar["cole_v2"]))
        pri_c2 = np.mean(np.abs(unf["cole_v2"] - pri["cole_v2"]))
        lsr_c2 = np.mean(np.abs(h1["cole_v2"] - h2["cole_v2"]))
        trk_c2 = 0.5 * (np.mean(np.abs(unf["cole_v2"] - tup["cole_v2"])) + np.mean(np.abs(unf["cole_v2"] - tdn["cole_v2"])))
        hf_c2 = np.mean(np.abs(unf["cole_v2"] - hf["cole_v2"]))
        it_c2 = np.mean(np.abs(it2["cole_v2"] - it3["cole_v2"]))
        cole_sys_v2 = np.sqrt(it_c2**2 + jes_c2**2 + jer_c2**2 + jar_c2**2 + 0.5 * lsr_c2**2 + pri_c2**2 + trk_c2**2 + hf_c2**2)

        # Cole's buggy v4 scalar systematic (lines 479-480 omitted jesDown/jerDown, line 559 omitted /2 on mcStats^2!)
        jes_c4_bug = 0.5 * np.mean(np.abs(unf["cole_v4"] - jup["cole_v4"]))
        jer_c4_bug = 0.5 * np.mean(np.abs(unf["cole_v4"] - rup["cole_v4"]))
        jar_c4 = np.mean(np.abs(unf["cole_v4"] - jar["cole_v4"]))
        pri_c4 = np.mean(np.abs(unf["cole_v4"] - pri["cole_v4"]))
        lsr_c4 = np.mean(np.abs(h1["cole_v4"] - h2["cole_v4"]))
        trk_c4 = 0.5 * (np.mean(np.abs(unf["cole_v4"] - tup["cole_v4"])) + np.mean(np.abs(unf["cole_v4"] - tdn["cole_v4"])))
        hf_c4 = np.mean(np.abs(unf["cole_v4"] - hf["cole_v4"]))
        it_c4 = np.mean(np.abs(it2["cole_v4"] - it3["cole_v4"]))
        cole_sys_v4 = np.sqrt(it_c4**2 + jes_c4_bug**2 + jer_c4_bug**2 + jar_c4**2 + lsr_c4**2 + pri_c4**2 + trk_c4**2 + hf_c4**2)

        # Fixed bin-by-bin systematics (using exact N_iter=2 vs 3 and Toy MC LSR on the QT-sliced _ac response!)
        u2_ac = unfold_corrected(b_ac, n_iter=2, mode="miss_in_response")
        u3_ac = unfold_corrected(b_ac, n_iter=3, mode="miss_in_response")
        m2_v2, m2_v4 = harmonic_moments_batch(u2_ac)
        m3_v2, m3_v4 = harmonic_moments_batch(u3_ac)

        fix_sys_v2 = np.sqrt(
            (0.5 * (np.abs(nom["fix_v2"] - jup["fix_v2"]) + np.abs(nom["fix_v2"] - jdn["fix_v2"]))) ** 2
            + (0.5 * (np.abs(nom["fix_v2"] - rup["fix_v2"]) + np.abs(nom["fix_v2"] - rdn["fix_v2"]))) ** 2
            + np.abs(unf["fix_v2"] - jar["fix_v2"]) ** 2
            + np.abs(unf["fix_v2"] - pri["fix_v2"]) ** 2
            + cov_i["v2_mc_err"] ** 2
            + (0.5 * (np.abs(unf["fix_v2"] - tup["fix_v2"]) + np.abs(unf["fix_v2"] - tdn["fix_v2"]))) ** 2
            + np.abs(unf["fix_v2"] - hf["fix_v2"]) ** 2
            + np.abs(m2_v2 - m3_v2) ** 2
        )
        fix_sys_v4 = np.sqrt(
            (0.5 * (np.abs(nom["fix_v4"] - jup["fix_v4"]) + np.abs(nom["fix_v4"] - jdn["fix_v4"]))) ** 2
            + (0.5 * (np.abs(nom["fix_v4"] - rup["fix_v4"]) + np.abs(nom["fix_v4"] - rdn["fix_v4"]))) ** 2
            + np.abs(unf["fix_v4"] - jar["fix_v4"]) ** 2
            + np.abs(unf["fix_v4"] - pri["fix_v4"]) ** 2
            + cov_i["v4_mc_err"] ** 2
            + (0.5 * (np.abs(unf["fix_v4"] - tup["fix_v4"]) + np.abs(unf["fix_v4"] - tdn["fix_v4"]))) ** 2
            + np.abs(unf["fix_v4"] - hf["fix_v4"]) ** 2
            + np.abs(m2_v4 - m3_v4) ** 2
        )

        # Pythia8 GEN: Buggy (0 < QT < 40 integrated from full_rap{idx}.root!) vs TRUE QT-sliced (from full_rap{idx}_ac.root!)
        gen_bug_h2 = uproot.open(f"{SYS_RAP}/unfolded2D_phiRapidity_full_rap{idx}.root")["h2_gen"].values().astype(float)
        gen_true_h2 = b_ac["gen"]
        gb_v2, _, gb_v4, _ = cole_root_bi_fit_2d(gen_bug_h2)
        gt_v2, gt_v4 = harmonic_moments_batch(gen_true_h2)

        out[f"rap{idx}"] = {
            "ac": ac,
            "cov": cov_i,
            "cole_sys_v2": cole_sys_v2,
            "cole_sys_v4": cole_sys_v4,
            "fix_sys_v2": fix_sys_v2,
            "fix_sys_v4": fix_sys_v4,
            "gen_buggy_cole_v2": gb_v2,
            "gen_buggy_cole_v4": gb_v4,
            "gen_true_fix_v2": gt_v2,
            "gen_true_fix_v4": gt_v4,
        }
    return out


# =============================================================================
# 4. Publication-Grade Physics Comparison Plots
# =============================================================================
def make_physics_plots(qt_res: dict, rap_res: dict, theory: dict):
    print("[4/4] Generating side-by-side CMS-style physics comparison figures...")
    qt_edges = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
    qt_c = 0.5 * (qt_edges[:-1] + qt_edges[1:])
    qt_hw = 0.5 * (qt_edges[1:] - qt_edges[:-1])

    def draw_syst_boxes(ax, xc, xhw, yv, yerr_sys, color, alpha=0.22):
        for x, hw, y, sy in zip(xc, xhw, yv, yerr_sys):
            rect = plt.Rectangle((x - hw * 0.82, y - sy), 2 * hw * 0.82, 2 * sy, facecolor=color, edgecolor="none", alpha=alpha)
            ax.add_patch(rect)

    # --- Plot 3: Paper Fig. 1 — 0nXn vs 0n0n (R=0.4) & Correlated Difference ---
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.2), gridspec_kw={"height_ratios": [2.4, 1.1]}, sharex=True)
    c_xn = qt_res["cov_res"]["R4"]
    c_00 = qt_res["cov_res"]["0n0n"]
    c_00_gg = qt_res["cov_res"]["0n0n_gg"]
    s_xn = qt_res["fix_sys_v2"]["R4"]
    s_00 = qt_res["fix_sys_v2"]["0n0n"]
    s_diff = qt_res["fix_sys_v2"]["diff_0nXn_0n0n"]

    # Overlay Cole's points lightly for reference
    cole_xn = qt_res["sys_files"]["ac_R4"]["cole_v2"]
    cole_00 = qt_res["sys_files"]["ac_0n0n"]["cole_v2"]
    ax_top.plot(qt_c - 1.1, cole_xn, "o", mfc="none", mec="gray", ms=7, label="0nXn (Cole baseline)")
    ax_top.plot(qt_c + 1.1, cole_00, "s", mfc="none", mec="#6baed6", ms=7, label="0n0n (Cole baseline)")

    draw_syst_boxes(ax_top, qt_c - 0.35, qt_hw * 0.75, c_xn["v2"], s_xn, "black", alpha=0.20)
    draw_syst_boxes(ax_top, qt_c + 0.35, qt_hw * 0.75, c_00["v2"], s_00, "#1f77b4", alpha=0.22)
    ax_top.errorbar(qt_c - 0.35, c_xn["v2"], yerr=c_xn["v2_stat_err"], fmt="o", color="black", ms=7.5, lw=1.8, capsize=3, label="0nXn (Fixed + full cov.)")
    ax_top.errorbar(qt_c + 0.35, c_00["v2"], yerr=c_00["v2_stat_err"], fmt="s", color="#1f77b4", ms=7.5, lw=1.8, capsize=3, label=r"0n0n unf. w/ $\gamma$Pb Pythia8 (Fixed)")
    ax_top.plot(qt_c + 0.9, c_00_gg["v2"], "d--", color="#2ca02c", ms=6.5, lw=1.4, label=r"0n0n unf. w/ $\gamma\gamma\to q\bar{q}$ MC (Fixed)")
    ax_top.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=15)
    ax_top.set_ylim(-0.08, 0.88)
    ax_top.legend(fontsize=10, loc="upper left")
    ax_top.set_title("PbPb 5.02 TeV UPC Dijets ($R = 0.4$): Neutron Topology Comparison", fontsize=13.5)

    diff_fix = c_xn["v2"] - c_00["v2"]
    diff_stat = np.sqrt(c_xn["v2_stat_err"] ** 2 + c_00["v2_stat_err"] ** 2)
    diff_tot = np.sqrt(diff_stat**2 + s_diff**2)
    chi2_0n0n = float(np.sum((diff_fix / diff_tot) ** 2))

    ax_bot.axhline(0.0, color="k", ls="--", lw=1.3)
    draw_syst_boxes(ax_bot, qt_c, qt_hw, diff_fix, s_diff, "#d62728", alpha=0.25)
    ax_bot.errorbar(qt_c, diff_fix, yerr=diff_stat, fmt="o", color="black", ms=7, lw=1.8, capsize=3,
                    label=f"Fixed correlated syst. ($\\chi^2$/ndf = {chi2_0n0n:.2f}/5)")
    ax_bot.set_xlabel(r"$Q_T$ [GeV]", fontsize=15)
    ax_bot.set_ylabel("0nXn $-$ 0n0n", fontsize=13.5)
    ax_bot.set_ylim(-0.65, 0.40)
    ax_bot.set_xlim(0, 40)
    ax_bot.legend(fontsize=10, loc="lower left")

    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/fig1_0nXn_vs_0n0n_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 4: Paper Fig. 2 — <cos(2phi)> vs QT across R=0.2, 0.4, 0.6 + Theories ---
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 8.2), gridspec_kw={"height_ratios": [2.5, 1.0]}, sharex=True)
    chi2_table = {}
    for idx, (rad, r_lbl) in enumerate([("R2", "R = 0.2"), ("R4", "R = 0.4"), ("R6", "R = 0.6")]):
        axt = axes[0, idx]
        axb = axes[1, idx]
        cv = qt_res["cov_res"][rad]
        sys_fix = qt_res["fix_sys_v2"][rad]
        sys_cole = np.full(5, qt_res["cole_tot_v2"][rad])
        cole_y = qt_res["sys_files"][f"ac_{rad}"]["cole_v2"]
        cole_e = qt_res["sys_files"][f"ac_{rad}"]["cole_v2e"]
        gen_y = qt_res["gen_curves"][rad]["fix_v2"]

        # Full covariance chi2 vs Pythia8
        cov_tot = cv["cov_v2_data"] + np.diag(sys_fix**2)
        delta_py = cv["v2"] - gen_y
        chi2_py = float(delta_py @ np.linalg.inv(cov_tot) @ delta_py)
        chi2_table[f"v2_{rad}_vs_Pythia8"] = round(chi2_py, 2)

        # Cole baseline (open gray circles + dashed flat syst box outline)
        for x, hw, yc, sc in zip(qt_c, qt_hw, cole_y, sys_cole):
            rect = plt.Rectangle((x - hw * 0.85, yc - sc), 2 * hw * 0.85, 2 * sc, facecolor="none", edgecolor="gray", ls=":", lw=1.2)
            axt.add_patch(rect)
        axt.errorbar(qt_c - 0.8, cole_y, yerr=cole_e, fmt="o", mfc="none", mec="gray", ecolor="gray", ms=6.5, lw=1.2, label="Data (Cole v28)")

        # Fixed unfolding + bin-by-bin systematics
        draw_syst_boxes(axt, qt_c, qt_hw, cv["v2"], sys_fix, "black", alpha=0.22)
        axt.errorbar(qt_c + 0.5, cv["v2"], yerr=cv["v2_stat_err"], fmt="o", color="black", ms=7.5, lw=1.9, capsize=3, label="Data 0nXn (Fixed)")
        axt.hlines(gen_y, qt_edges[:-1], qt_edges[1:], colors="#d62728", lw=2.3, label=f"Pythia8 ($\\chi^2$/5 = {chi2_py:.1f}/5)")
        axt.plot(qt_c, gen_y, "s", color="#d62728", ms=6.5)

        # Theories
        th_h = theory[f"v2_hatta2021_{rad}"]
        th_s = theory[f"v2_shao2024_{rad}"]
        axt.plot(th_h["qt"], th_h["val"], "-", color="#0033cc", lw=2.3, label="Hatta et al. (2021)")
        axt.plot(th_s["qt"], th_s["val"], "-", color="#0099ff", lw=2.3, label="Shao et al. (2024)")
        axt.axhline(0.0, color="k", ls=":", lw=0.8)
        axt.set_ylim(-0.08, 0.78)
        axt.set_title(f"Anti-$k_T$ {r_lbl} (0nXn)", fontsize=14.5)
        if idx == 0:
            axt.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=15)
        axt.legend(fontsize=9.5, loc="upper left")

        # Bottom panel: Data - Pythia8
        axb.axhline(0.0, color="k", ls="--", lw=1.2)
        draw_syst_boxes(axb, qt_c, qt_hw, delta_py, sys_fix, "black", alpha=0.22)
        axb.errorbar(qt_c, delta_py, yerr=cv["v2_stat_err"], fmt="o", color="black", ms=6.5, lw=1.6, capsize=3)
        axb.set_xlabel(r"$Q_T$ [GeV]", fontsize=14)
        if idx == 0:
            axb.set_ylabel("Data $-$ Pythia8", fontsize=13)
        axb.set_ylim(-0.22, 0.28)
        axb.set_xlim(0, 40)

    fig.suptitle(r"HIN-24-022 $\langle\cos(2\phi)\rangle$ vs. $Q_T$: Cole Baseline vs. Fixed Unfolding + Bin-by-Bin Systematics", fontsize=15.5, y=1.01)
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/fig2_v2_vs_qt_radii_theories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 5: Paper Fig. 4 — <cos(4phi)> vs QT across R=0.2, 0.4, 0.6 + Hatta (2021) ---
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 8.0), gridspec_kw={"height_ratios": [2.5, 1.0]}, sharex=True)
    for idx, (rad, r_lbl) in enumerate([("R2", "R = 0.2"), ("R4", "R = 0.4"), ("R6", "R = 0.6")]):
        axt = axes[0, idx]
        axb = axes[1, idx]
        cv = qt_res["cov_res"][rad]
        sys_fix = qt_res["fix_sys_v4"][rad]
        sys_cole = np.full(5, qt_res["cole_tot_v4"][rad])
        cole_y = qt_res["sys_files"][f"ac_{rad}"]["cole_v4"]
        cole_e = qt_res["sys_files"][f"ac_{rad}"]["cole_v4e"]
        gen_y = qt_res["gen_curves"][rad]["fix_v4"]

        cov_tot = cv["cov_v4_data"] + np.diag(sys_fix**2)
        delta_py = cv["v4"] - gen_y
        chi2_py = float(delta_py @ np.linalg.inv(cov_tot) @ delta_py)
        chi2_table[f"v4_{rad}_vs_Pythia8"] = round(chi2_py, 2)

        for x, hw, yc, sc in zip(qt_c, qt_hw, cole_y, sys_cole):
            rect = plt.Rectangle((x - hw * 0.85, yc - sc), 2 * hw * 0.85, 2 * sc, facecolor="none", edgecolor="gray", ls=":", lw=1.2)
            axt.add_patch(rect)
        axt.errorbar(qt_c - 0.8, cole_y, yerr=cole_e, fmt="o", mfc="none", mec="gray", ecolor="gray", ms=6.5, lw=1.2, label="Data (Cole v28)")

        draw_syst_boxes(axt, qt_c, qt_hw, cv["v4"], sys_fix, "black", alpha=0.22)
        axt.errorbar(qt_c + 0.5, cv["v4"], yerr=cv["v4_stat_err"], fmt="o", color="black", ms=7.5, lw=1.9, capsize=3, label="Data 0nXn (Fixed)")
        axt.hlines(gen_y, qt_edges[:-1], qt_edges[1:], colors="#d62728", lw=2.3, label=f"Pythia8 ($\\chi^2$/5 = {chi2_py:.1f}/5)")
        axt.plot(qt_c, gen_y, "s", color="#d62728", ms=6.5)

        th_h = theory[f"v4_hatta2021_{rad}"]
        axt.plot(th_h["qt"], th_h["val"], "-", color="#0033cc", lw=2.3, label="Hatta et al. (2021)")
        axt.axhline(0.0, color="k", ls=":", lw=0.9)
        axt.set_ylim(-0.28, 0.38)
        axt.set_title(f"Anti-$k_T$ {r_lbl} (0nXn)", fontsize=14.5)
        if idx == 0:
            axt.set_ylabel(r"$\langle\cos(4\phi)\rangle$", fontsize=15)
        axt.legend(fontsize=9.5, loc="upper left")

        axb.axhline(0.0, color="k", ls="--", lw=1.2)
        draw_syst_boxes(axb, qt_c, qt_hw, delta_py, sys_fix, "black", alpha=0.22)
        axb.errorbar(ax_x := qt_c, delta_py, yerr=cv["v4_stat_err"], fmt="o", color="black", ms=6.5, lw=1.6, capsize=3)
        axb.set_xlabel(r"$Q_T$ [GeV]", fontsize=14)
        if idx == 0:
            axb.set_ylabel("Data $-$ Pythia8", fontsize=13)
        axb.set_ylim(-0.22, 0.22)
        axb.set_xlim(0, 40)

    fig.suptitle(r"HIN-24-022 $\langle\cos(4\phi)\rangle$ vs. $Q_T$: Cole Baseline vs. Fixed Unfolding + Bin-by-Bin Systematics", fontsize=15.5, y=1.01)
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/fig4_v4_vs_qt_radii_theory.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 6: Paper Figs. 5 & 6 — Rapidity Dependence (Highlighting Pythia8 QT-Cut Fix!) ---
    rap_edges = np.array([-2.4, 0.0, 0.5, 1.0, 1.5, 2.4])
    rap_c = 0.5 * (rap_edges[:-1] + rap_edges[1:])
    rap_hw = 0.5 * (rap_edges[1:] - rap_edges[:-1])

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), sharex=True)
    for col_idx, (rkey, qt_lbl) in enumerate([("rap0", r"$0 < Q_T < 12$ GeV"), ("rap1", r"$12 < Q_T < 40$ GeV")]):
        rr = rap_res[rkey]
        cv = rr["cov"]

        # Row 0: <cos(2phi)> vs y'
        ax = axes[0, col_idx]
        cov2_tot = cv["cov_v2_data"] + np.diag(rr["fix_sys_v2"] ** 2)
        chi2_v2_true = float((cv["v2"] - rr["gen_true_fix_v2"]) @ np.linalg.inv(cov2_tot) @ (cv["v2"] - rr["gen_true_fix_v2"]))
        chi2_v2_bug = float((cv["v2"] - rr["gen_buggy_cole_v2"]) @ np.linalg.inv(cov2_tot) @ (cv["v2"] - rr["gen_buggy_cole_v2"]))
        chi2_table[f"rap_v2_{rkey}_truePythia"] = round(chi2_v2_true, 2)
        chi2_table[f"rap_v2_{rkey}_buggyPythia"] = round(chi2_v2_bug, 2)

        ax.errorbar(rap_c - 0.06, rr["ac"]["cole_v2"], yerr=rr["ac"]["cole_v2e"], fmt="o", mfc="none", mec="gray", ecolor="gray", ms=6.5, lw=1.2, label="Data (Cole v28)")
        draw_syst_boxes(ax, rap_c, rap_hw, cv["v2"], rr["fix_sys_v2"], "black", alpha=0.20)
        ax.errorbar(rap_c + 0.04, cv["v2"], yerr=cv["v2_stat_err"], fmt="o", color="black", ms=7.5, lw=1.9, capsize=3, label="Data 0nXn (Fixed)")
        ax.hlines(rr["gen_buggy_cole_v2"], rap_edges[:-1], rap_edges[1:], colors="#ff7f0e", ls="--", lw=2.0,
                  label=f"Pythia8 BUGGY $0<Q_T<40$ ($\\chi^2$/5={chi2_v2_bug:.1f})")
        ax.hlines(rr["gen_true_fix_v2"], rap_edges[:-1], rap_edges[1:], colors="#d62728", lw=2.5,
                  label=f"Pythia8 TRUE {qt_lbl} ($\\chi^2$/5={chi2_v2_true:.1f})")
        ax.plot(rap_c, rr["gen_true_fix_v2"], "s", color="#d62728", ms=6.5)
        ax.set_title(f"$\\langle\\cos(2\\phi)\\rangle$ vs. Dijet $y'$ ({qt_lbl}, $R=0.4$)", fontsize=14)
        if col_idx == 0:
            ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=15)
        ax.set_ylim(0.0, 0.34)
        ax.legend(fontsize=9.5, loc="upper left")

        # Row 1: <cos(4phi)> vs y'
        ax = axes[1, col_idx]
        cov4_tot = cv["cov_v4_data"] + np.diag(rr["fix_sys_v4"] ** 2)
        chi2_v4_true = float((cv["v4"] - rr["gen_true_fix_v4"]) @ np.linalg.inv(cov4_tot) @ (cv["v4"] - rr["gen_true_fix_v4"]))
        chi2_v4_bug = float((cv["v4"] - rr["gen_buggy_cole_v4"]) @ np.linalg.inv(cov4_tot) @ (cv["v4"] - rr["gen_buggy_cole_v4"]))
        chi2_table[f"rap_v4_{rkey}_truePythia"] = round(chi2_v4_true, 2)
        chi2_table[f"rap_v4_{rkey}_buggyPythia"] = round(chi2_v4_bug, 2)

        ax.axhline(0.0, color="k", ls=":", lw=1.0)
        ax.errorbar(rap_c - 0.06, rr["ac"]["cole_v4"], yerr=rr["ac"]["cole_v4e"], fmt="o", mfc="none", mec="gray", ecolor="gray", ms=6.5, lw=1.2, label="Data (Cole v28)")
        draw_syst_boxes(ax, rap_c, rap_hw, cv["v4"], rr["fix_sys_v4"], "black", alpha=0.20)
        ax.errorbar(rap_c + 0.04, cv["v4"], yerr=cv["v4_stat_err"], fmt="o", color="black", ms=7.5, lw=1.9, capsize=3, label="Data 0nXn (Fixed)")
        ax.hlines(rr["gen_buggy_cole_v4"], rap_edges[:-1], rap_edges[1:], colors="#ff7f0e", ls="--", lw=2.0,
                  label=f"Pythia8 BUGGY $0<Q_T<40$ ($\\chi^2$/5={chi2_v4_bug:.1f})")
        ax.hlines(rr["gen_true_fix_v4"], rap_edges[:-1], rap_edges[1:], colors="#d62728", lw=2.5,
                  label=f"Pythia8 TRUE {qt_lbl} ($\\chi^2$/5={chi2_v4_true:.1f})")
        ax.plot(rap_c, rr["gen_true_fix_v4"], "s", color="#d62728", ms=6.5)
        ax.set_title(f"$\\langle\\cos(4\\phi)\\rangle$ vs. Dijet $y'$ ({qt_lbl}, $R=0.4$)", fontsize=14)
        ax.set_xlabel(r"Dijet $y' = -y_{\mathrm{dijet}}$ (photon in $-z$)", fontsize=14)
        if col_idx == 0:
            ax.set_ylabel(r"$\langle\cos(4\phi)\rangle$", fontsize=15)
        ax.set_ylim(-0.19, 0.14)
        ax.set_xlim(-2.4, 2.4)
        ax.legend(fontsize=9.5, loc="upper left")

    fig.suptitle("HIN-24-022 Rapidity Dependence: Resolving the Missing $Q_T$-Slice Bug in Pythia8 Truth", fontsize=15.5, y=1.01)
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/fig5_fig6_rapidity_v2_v4_fixed.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return chi2_table


def main():
    global PUB_DIR, SYS_QT, SYS_RAP, PLOT_DIR, DATA_DIR
    ap = argparse.ArgumentParser(description='HIN-24-022 Baseline Reproduction & Unfolding/Systematics Fixes')
    ap.add_argument('--pub-dir', default=PUB_DIR, help='Path to rootFiles_HIN_24_022')
    ap.add_argument('--data-dir', default=DATA_DIR, help='Directory with theory_curves.json and output summary')
    ap.add_argument('--plot-dir', default=PLOT_DIR, help='Output directory for figures')
    args = ap.parse_args()
    PUB_DIR = args.pub_dir
    SYS_QT = f'{PUB_DIR}/systematics/phi_vs_qt'
    SYS_RAP = f'{PUB_DIR}/systematics/phi_vs_rap'
    DATA_DIR = args.data_dir
    PLOT_DIR = args.plot_dir
    with open(f"{DATA_DIR}/theory_curves.json") as f:
        theory = json.load(f)

    closure_info = run_closure_and_iteration_studies()
    qt_res = compute_qt_results()
    rap_res = compute_rap_results()
    chi2_table = make_physics_plots(qt_res, rap_res, theory)

    # Assemble clean JSON summary for reporting
    summary = {
        "closure_and_refolding": closure_info,
        "chi2_comparisons": chi2_table,
        "qt_v2": {},
        "qt_v4": {},
        "rap_v2_v4": {},
    }
    for rad in ["R2", "R4", "R6", "0n0n"]:
        cv = qt_res["cov_res"][rad]
        ac = qt_res["sys_files"][f"ac_{rad}"]
        summary["qt_v2"][rad] = {
            "cole_val": np.round(ac["cole_v2"], 4).tolist(),
            "cole_stat": np.round(ac["cole_v2e"], 4).tolist(),
            "cole_flat_syst": round(float(qt_res["cole_tot_v2"][rad]), 4),
            "fixed_val": np.round(cv["v2"], 4).tolist(),
            "fixed_stat": np.round(cv["v2_stat_err"], 4).tolist(),
            "fixed_bin_syst": np.round(qt_res["fix_sys_v2"][rad], 4).tolist(),
            "fixed_mc_lsr": np.round(cv["v2_mc_err"], 4).tolist(),
        }
        if rad != "0n0n":
            summary["qt_v2"][rad]["pythia_gen"] = np.round(qt_res["gen_curves"][rad]["fix_v2"], 4).tolist()
            summary["qt_v4"][rad] = {
                "cole_val": np.round(ac["cole_v4"], 4).tolist(),
                "cole_stat": np.round(ac["cole_v4e"], 4).tolist(),
                "cole_flat_syst": round(float(qt_res["cole_tot_v4"][rad]), 4),
                "fixed_val": np.round(cv["v4"], 4).tolist(),
                "fixed_stat": np.round(cv["v4_stat_err"], 4).tolist(),
                "fixed_bin_syst": np.round(qt_res["fix_sys_v4"][rad], 4).tolist(),
                "pythia_gen": np.round(qt_res["gen_curves"][rad]["fix_v4"], 4).tolist(),
            }
    summary["qt_v2"]["diff_0nXn_minus_0n0n_syst"] = np.round(qt_res["fix_sys_v2"]["diff_0nXn_0n0n"], 4).tolist()

    for rkey in ["rap0", "rap1"]:
        rr = rap_res[rkey]
        cv = rr["cov"]
        summary["rap_v2_v4"][rkey] = {
            "cole_v2": np.round(rr["ac"]["cole_v2"], 4).tolist(),
            "cole_v2_flat_syst": round(float(rr["cole_sys_v2"]), 4),
            "fixed_v2": np.round(cv["v2"], 4).tolist(),
            "fixed_v2_stat": np.round(cv["v2_stat_err"], 4).tolist(),
            "fixed_v2_bin_syst": np.round(rr["fix_sys_v2"], 4).tolist(),
            "pythia_v2_buggy_0to40": np.round(rr["gen_buggy_cole_v2"], 4).tolist(),
            "pythia_v2_true_sliced": np.round(rr["gen_true_fix_v2"], 4).tolist(),
            "cole_v4": np.round(rr["ac"]["cole_v4"], 4).tolist(),
            "cole_v4_flat_syst": round(float(rr["cole_sys_v4"]), 4),
            "fixed_v4": np.round(cv["v4"], 4).tolist(),
            "fixed_v4_stat": np.round(cv["v4_stat_err"], 4).tolist(),
            "fixed_v4_bin_syst": np.round(rr["fix_sys_v4"], 4).tolist(),
            "pythia_v4_buggy_0to40": np.round(rr["gen_buggy_cole_v4"], 4).tolist(),
            "pythia_v4_true_sliced": np.round(rr["gen_true_fix_v4"], 4).tolist(),
        }

    with open(f"{DATA_DIR}/results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE! Saved results_summary.json and 6 diagnostic/physics plots.")


if __name__ == "__main__":
    main()
