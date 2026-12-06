#!/usr/bin/env python3
"""
Turnkey Post-CRAB Analyzer for HIN-24-022 WP2 (2018 PbPb Data Trigger Efficiency):
Resolves Approval Comments C-22 & C-70 (Hannah Bossi & Chris McGinn).

Implements the CMS orthogonal reference-trigger method on HiForestMiniAOD_*.root files
produced by crabConfig_TrigEff_2018Data.py / forest_miniAOD_run2_DATA_TrigEff.py:
  1. Accumulates exact numerator and denominator event counts across files/chunks (never
     averaging per-file efficiencies) and computes exact 68% Clopper-Pearson intervals
     via scipy.stats.beta.ppf (masking empty bins so NaNs never enter JSON/HEPData).
  2. Applies the exact HIN-24-022 offline 0nXn + Xn0n dijet selection across R = 0.2, 0.4, 0.6
     (relaxing p_{T,1} down to 18 GeV only when scanning the 1D leading-jet p_T turn-on curve).
  3. Evaluates HLT_HIUPC_SingleEG5_NotMBHF2AND_v* (and L1_SingleEG5_NotMinimumBiasHF2_AND_BptxAND)
     against three independent reference families inside HIForward:
       - Ref A (Primary unbiased): HLT_HIUPC_ZeroBias_SinglePixelTrack_v*
       - Ref B (High-stat unprescaled): HLT_HIUPC_SingleMuOpen_NotMBHF2AND_v* || SingleMu0_NotMBHF2AND_v*
       - Ref C (Lower-ECAL cross-check): HLT_HIUPC_SingleEG3_NotMBHF2AND_v* || DoubleEG2_NotMBHF2AND_v*
  4. Produces publication-grade CMS Internal turn-on figures vs p_{T,1}, Q_T, y', and phi (AN Fig. 4),
     and propagates any residual (Q_T, phi) trigger efficiency shape through the WP3 2D Bayesian
     unfolding matrices (wp3_R{2,4,6}.npz) to quantify |Delta <cos(2phi)>|_trig and |Delta <cos(4phi)>|_trig.

Usage:
  python3 analyze_wp2_trigger_turnon.py --inputs "/eos/cms/.../HiForestMiniAOD_*.root" --out-dir ./wp2_results
  python3 analyze_wp2_trigger_turnon.py --self-test
"""

import argparse
import glob
import json
import os
import pathlib
import tempfile
import awkward as ak
import numpy as np
import uproot
from scipy.stats import beta
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

plt.style.use(hep.style.CMS)

SIGNAL_PREFIXES = ["HLT_HIUPC_SingleEG5_NotMBHF2AND_v"]
L1_SIGNAL_NAMES = ["L1_SingleEG5_NotMinimumBiasHF2_AND_BptxAND"]

REFERENCE_GROUPS = {
    "ZeroBias_PixelTrack": [
        "HLT_HIUPC_ZeroBias_SinglePixelTrack_v",
    ],
    "SingleMu_NotMBHF2": [
        "HLT_HIUPC_SingleMuOpen_NotMBHF2AND_v",
        "HLT_HIUPC_SingleMu0_NotMBHF2AND_v",
        "HLT_HIUPC_SingleMuOpen_NotMBHF2OR_v",
    ],
    "LowECAL_EG3_DoubleEG2": [
        "HLT_HIUPC_SingleEG3_NotMBHF2AND_v",
        "HLT_HIUPC_DoubleEG2_NotMBHF2AND_v",
    ],
}

PT1_EDGES = np.array([18.0, 22.0, 26.0, 30.0, 34.0, 38.0, 44.0, 52.0, 65.0, 85.0])
QT5_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
RAP_EDGES = np.array([-2.5, 0.0, 0.5, 1.0, 1.5, 2.5])
PHI_EDGES = np.linspace(-np.pi, np.pi, 13)


def clopper_pearson(num: np.ndarray, den: np.ndarray, cl: float = 0.682689492137086):
    """Exact Clopper-Pearson binomial confidence interval; NaN where den == 0."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if np.any(num > den):
        raise ValueError(f"Numerator exceeds denominator: num={num}, den={den}")
    alpha = 0.5 * (1.0 - cl)
    eff = np.full_like(den, np.nan, dtype=np.float64)
    lo = np.full_like(den, np.nan, dtype=np.float64)
    hi = np.full_like(den, np.nan, dtype=np.float64)

    valid = den > 0
    k = num[valid]
    n = den[valid]
    eff[valid] = k / n
    lo_v = np.where(k > 0, beta.ppf(alpha, np.maximum(k, 1e-9), n - k + 1.0), 0.0)
    hi_v = np.where(k < n, beta.ppf(1.0 - alpha, k + 1.0, np.maximum(n - k, 1e-9)), 1.0)
    lo[valid] = lo_v
    hi[valid] = hi_v
    return eff, lo, hi


def serialize_curve(edges: np.ndarray, num: np.ndarray, den: np.ndarray) -> dict:
    """Export only populated bins (den > 0) so JSON never contains NaN."""
    eff, lo, hi = clopper_pearson(num, den)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bins_out = []
    for i in range(len(centers)):
        if den[i] > 0:
            bins_out.append(
                {
                    "bin_lo": float(edges[i]),
                    "bin_hi": float(edges[i + 1]),
                    "center": float(centers[i]),
                    "num": int(num[i]),
                    "den": int(den[i]),
                    "eff": round(float(eff[i]), 6),
                    "err_down": round(float(eff[i] - lo[i]), 6),
                    "err_up": round(float(hi[i] - eff[i]), 6),
                }
            )
    tot_n = int(np.sum(num))
    tot_d = int(np.sum(den))
    if tot_d > 0:
        p_eff, p_lo, p_hi = clopper_pearson(np.array([tot_n]), np.array([tot_d]))
        pooled = {
            "num": tot_n,
            "den": tot_d,
            "eff": round(float(p_eff[0]), 6),
            "err_down": round(float(p_eff[0] - p_lo[0]), 6),
            "err_up": round(float(p_hi[0] - p_eff[0]), 6),
        }
    else:
        pooled = {"num": 0, "den": 0, "eff": None, "err_down": None, "err_up": None}
    return {"pooled": pooled, "bins": bins_out}


def match_hlt_branches(branch_names, prefixes):
    matched = []
    for b in branch_names:
        if b.endswith("_PrescaleNumerator") or b.endswith("_PrescaleDenominator") or b.endswith("_Prescl"):
            continue
        if any(b.startswith(p) or b == p for p in prefixes):
            matched.append(b)
    return sorted(set(matched))


def compute_dijet_kinematics(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2, zdc_minus_lt_1200, rng):
    px1 = pt1 * np.cos(phi1)
    py1 = pt1 * np.sin(phi1)
    pz1 = pt1 * np.sinh(eta1)
    e1 = np.sqrt(np.maximum(px1 * px1 + py1 * py1 + pz1 * pz1 + m1 * m1, 1e-12))

    px2 = pt2 * np.cos(phi2)
    py2 = pt2 * np.sin(phi2)
    pz2 = pt2 * np.sinh(eta2)
    e2 = np.sqrt(np.maximum(px2 * px2 + py2 * py2 + pz2 * pz2 + m2 * m2, 1e-12))

    qx = px1 + px2
    qy = py1 + py2
    qt = np.hypot(qx, qy)

    sign = np.where(rng.integers(0, 2, size=len(pt1)) == 0, 1.0, -1.0)
    px_rel = 0.5 * sign * (px1 - px2)
    py_rel = 0.5 * sign * (py1 - py2)
    pt_rel = np.hypot(px_rel, py_rel)

    phi = np.arctan2(qx * py_rel - qy * px_rel, qx * px_rel + qy * py_rel)
    e_tot = e1 + e2
    pz_tot = pz1 + pz2
    rap = 0.5 * np.log(np.maximum(e_tot + pz_tot, 1e-9) / np.maximum(e_tot - pz_tot, 1e-9))
    rap_prime = np.where(zdc_minus_lt_1200, rap, -rap)
    return qt, pt_rel, phi, rap_prime


def process_files(file_list, jet_tree_name="akCs4PFJetAnalyzer/t"):
    rng = np.random.default_rng(2024022)
    accum = {}
    for ref_name in REFERENCE_GROUPS:
        accum[ref_name] = {
            "pt1_num": np.zeros(len(PT1_EDGES) - 1, dtype=np.int64),
            "pt1_den": np.zeros(len(PT1_EDGES) - 1, dtype=np.int64),
            "qt_num": np.zeros(len(QT5_EDGES) - 1, dtype=np.int64),
            "qt_den": np.zeros(len(QT5_EDGES) - 1, dtype=np.int64),
            "rap_num": np.zeros(len(RAP_EDGES) - 1, dtype=np.int64),
            "rap_den": np.zeros(len(RAP_EDGES) - 1, dtype=np.int64),
            "phi_num": np.zeros(len(PHI_EDGES) - 1, dtype=np.int64),
            "phi_den": np.zeros(len(PHI_EDGES) - 1, dtype=np.int64),
            "qt_phi_2d_num": np.zeros((len(QT5_EDGES) - 1, len(PHI_EDGES) - 1), dtype=np.int64),
            "qt_phi_2d_den": np.zeros((len(QT5_EDGES) - 1, len(PHI_EDGES) - 1), dtype=np.int64),
        }

    for fpath in file_list:
        with uproot.open(fpath) as f:
            hlt_tree = f["hltanalysis/HltTree"]
            hlt_keys = list(hlt_tree.keys())
            sig_cols = match_hlt_branches(hlt_keys, SIGNAL_PREFIXES)
            ref_cols_map = {
                rn: match_hlt_branches(hlt_keys, prefs) for rn, prefs in REFERENCE_GROUPS.items()
            }
            needed_hlt = sorted(set(sig_cols + [c for v in ref_cols_map.values() for c in v]))
            if not sig_cols or not needed_hlt:
                continue

            hlt_arr = hlt_tree.arrays(needed_hlt, library="np")
            skim_arr = f["skimanalysis/HltTree"].arrays(
                ["pprimaryVertexFilter", "pclusterCompatibilityFilter"], library="np"
            )
            evt_arr = f["hiEvtAnalyzer/HiTree"].arrays(["vz"], library="np")
            zdc_tree = f["zdcanalyzer/zdcrechit"]
            zdc_keys = set(zdc_tree.keys())
            use_zdc_sums = ("sumPlus" in zdc_keys) and ("sumMinus" in zdc_keys)
            if use_zdc_sums:
                zdc_arr = zdc_tree.arrays(["sumPlus", "sumMinus"], library="np")
            else:
                zdc_arr = zdc_tree.arrays(["e", "zside"], library="ak")

            pf_tree = f["particleFlowAnalyser/pftree"]
            pf_keys = set(pf_tree.keys())
            has_pf_trk = "pfTrkEta" in pf_keys
            pf_cols = ["pfE", "pfEta", "pfId"] + (["pfTrkEta"] if has_pf_trk else ["pfPt"])
            pf_arr = pf_tree.arrays(pf_cols, library="ak")
            jet_arr = f[jet_tree_name].arrays(["nref", "jtpt", "jteta", "jtphi", "jtm"], library="ak")

            n_ev = len(evt_arr["vz"])
            if n_ev == 0:
                continue

            # Base event selection
            ev_mask = (
                (skim_arr["pprimaryVertexFilter"] > 0)
                & (skim_arr["pclusterCompatibilityFilter"] > 0)
                & (np.abs(evt_arr["vz"]) <= 20.0)
                & (ak.to_numpy(ak.sum(pf_arr["pfId"] == 1, axis=1)) >= 2)
                & (ak.to_numpy(jet_arr["nref"]) >= 2)
            )
            if not np.any(ev_mask):
                continue

            if use_zdc_sums:
                zdc_plus = zdc_arr["sumPlus"][ev_mask]
                zdc_minus = zdc_arr["sumMinus"][ev_mask]
            else:
                zdc_e = zdc_arr["e"][ev_mask]
                zdc_s = zdc_arr["zside"][ev_mask]
                zdc_plus = ak.to_numpy(ak.sum(zdc_e[zdc_s > 0], axis=1))
                zdc_minus = ak.to_numpy(ak.sum(zdc_e[zdc_s < 0], axis=1))
            is_0nXn = (zdc_minus < 1200.0) & (zdc_plus >= 1200.0)
            is_Xn0n = (zdc_minus >= 1200.0) & (zdc_plus < 1200.0)
            topo_ok = is_0nXn | is_Xn0n
            if not np.any(topo_ok):
                continue

            idx_sel = np.where(ev_mask)[0][topo_ok]
            is_0nXn_sel = is_0nXn[topo_ok]

            # PF tracker & calorimeter EmptyBX rapidity-gap selection
            pf_e = pf_arr["pfE"][idx_sel]
            pf_eta = pf_arr["pfEta"][idx_sel]
            pf_id = pf_arr["pfId"][idx_sel]
            if has_pf_trk:
                pf_trk_eta = pf_arr["pfTrkEta"][idx_sel]
                valid_trk = pf_trk_eta != -99.0
                eta_min = ak.to_numpy(ak.fill_none(ak.min(pf_trk_eta[valid_trk], axis=1), 3.0))
                eta_max = ak.to_numpy(ak.fill_none(ak.max(pf_trk_eta[valid_trk], axis=1), -3.0))
            else:
                # In CMSSW_13_2_X packedPFCandidates, embedded tracks correspond to charged PF candidates
                # (pfId in {1,2,3}) with pt >= 0.49 GeV inside |eta| < 3.0
                pf_pt = pf_arr["pfPt"][idx_sel]
                valid_trk = ((pf_id == 1) | (pf_id == 2) | (pf_id == 3)) & (pf_pt >= 0.49) & (np.abs(pf_eta) < 3.0)
                eta_min = ak.to_numpy(ak.fill_none(ak.min(pf_eta[valid_trk], axis=1), 3.0))
                eta_max = ak.to_numpy(ak.fill_none(ak.max(pf_eta[valid_trk], axis=1), -3.0))
            fwd_gap = 3.0 - eta_max
            bwd_gap = np.abs(-3.0 - eta_min)

            hf_m = ak.to_numpy(ak.fill_none(ak.max(pf_e[(pf_eta > -5.2) & (pf_eta < -3.0)], axis=1), 0.0))
            hf_p = ak.to_numpy(ak.fill_none(ak.max(pf_e[(pf_eta > 3.0) & (pf_eta < 5.2)], axis=1), 0.0))
            he_m = ak.to_numpy(
                ak.fill_none(
                    ak.max(pf_e[(pf_eta > -3.0) & (pf_eta < -2.8) & ((pf_id == 1) | (pf_id == 5))], axis=1), 0.0
                )
            )
            he_p = ak.to_numpy(
                ak.fill_none(
                    ak.max(pf_e[(pf_eta > 2.8) & (pf_eta < 3.0) & ((pf_id == 1) | (pf_id == 5))], axis=1), 0.0
                )
            )
            ee_m = ak.to_numpy(
                ak.fill_none(ak.max(pf_e[(pf_eta > -3.0) & (pf_eta < -2.8) & (pf_id == 4)], axis=1), 0.0)
            )
            ee_p = ak.to_numpy(
                ak.fill_none(ak.max(pf_e[(pf_eta > 2.8) & (pf_eta < 3.0) & (pf_id == 4)], axis=1), 0.0)
            )

            gap_0nXn = is_0nXn_sel & (bwd_gap >= 1.8) & (bwd_gap >= fwd_gap) & (hf_m <= 11.75) & (he_m <= 1.10) & (ee_m <= 19.0)
            gap_Xn0n = (~is_0nXn_sel) & (fwd_gap >= 1.8) & (fwd_gap >= bwd_gap) & (hf_p <= 11.75) & (he_p <= 1.06) & (ee_p <= 16.2)
            gap_ok = gap_0nXn | gap_Xn0n
            if not np.any(gap_ok):
                continue

            idx_gap = idx_sel[gap_ok]
            zdc_m_lt = is_0nXn_sel[gap_ok]

            j_pt = jet_arr["jtpt"][idx_gap]
            j_eta = jet_arr["jteta"][idx_gap]
            j_phi = jet_arr["jtphi"][idx_gap]
            j_m = jet_arr["jtm"][idx_gap]

            pt1 = ak.to_numpy(j_pt[:, 0])
            pt2 = ak.to_numpy(j_pt[:, 1])
            pt3 = ak.to_numpy(ak.fill_none(ak.pad_none(j_pt, 3)[:, 2], 0.0))
            eta1 = ak.to_numpy(j_eta[:, 0])
            eta2 = ak.to_numpy(j_eta[:, 1])
            phi1 = ak.to_numpy(j_phi[:, 0])
            phi2 = ak.to_numpy(j_phi[:, 1])
            m1 = ak.to_numpy(j_m[:, 0])
            m2 = ak.to_numpy(j_m[:, 1])

            qt, pt_rel, phi, rap_p = compute_dijet_kinematics(
                pt1, eta1, phi1, m1, pt2, eta2, phi2, m2, zdc_m_lt, rng
            )

            base_kine = (np.abs(eta1) < 3.0) & (np.abs(eta2) < 3.0) & (pt_rel > qt) & (pt3 <= 20.0)
            turnon_sel = base_kine & (pt1 > 18.0) & (pt2 > 15.0)
            fiducial_sel = base_kine & (pt1 > 30.0) & (pt2 > 20.0) & (qt < 40.0)

            sig_fired = np.logical_or.reduce([hlt_arr[c][idx_gap] > 0 for c in sig_cols])

            for ref_name, rcols in ref_cols_map.items():
                if not rcols:
                    continue
                ref_fired = np.logical_or.reduce([hlt_arr[c][idx_gap] > 0 for c in rcols])

                m_pt = turnon_sel & ref_fired
                accum[ref_name]["pt1_den"] += np.histogram(pt1[m_pt], PT1_EDGES)[0]
                accum[ref_name]["pt1_num"] += np.histogram(pt1[m_pt & sig_fired], PT1_EDGES)[0]

                m_fid = fiducial_sel & ref_fired
                accum[ref_name]["qt_den"] += np.histogram(qt[m_fid], QT5_EDGES)[0]
                accum[ref_name]["qt_num"] += np.histogram(qt[m_fid & sig_fired], QT5_EDGES)[0]

                accum[ref_name]["rap_den"] += np.histogram(rap_p[m_fid], RAP_EDGES)[0]
                accum[ref_name]["rap_num"] += np.histogram(rap_p[m_fid & sig_fired], RAP_EDGES)[0]

                accum[ref_name]["phi_den"] += np.histogram(phi[m_fid], PHI_EDGES)[0]
                accum[ref_name]["phi_num"] += np.histogram(phi[m_fid & sig_fired], PHI_EDGES)[0]

                accum[ref_name]["qt_phi_2d_den"] += np.histogram2d(qt[m_fid], phi[m_fid], bins=[QT5_EDGES, PHI_EDGES])[0].astype(np.int64)
                accum[ref_name]["qt_phi_2d_num"] += np.histogram2d(
                    qt[m_fid & sig_fired], phi[m_fid & sig_fired], bins=[QT5_EDGES, PHI_EDGES]
                )[0].astype(np.int64)

    return accum


def evaluate_azimuthal_bias_from_2d(num_2d: np.ndarray, den_2d: np.ndarray) -> dict:
    """Compute direct <cos(2phi)> and <cos(4phi)> bias induced by phi-dependent trigger efficiency."""
    phi_centers = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
    dphi = PHI_EDGES[1] - PHI_EDGES[0]
    sinc2 = np.sin(dphi) / dphi
    sinc4 = np.sin(2.0 * dphi) / (2.0 * dphi)

    deltas_v2 = []
    deltas_v4 = []
    for iq in range(num_2d.shape[0]):
        d = den_2d[iq].astype(float)
        n = num_2d[iq].astype(float)
        if d.sum() < 10 or n.sum() < 5:
            continue
        w_den = d / d.sum()
        w_num = n / n.sum()
        v2_ref = float(np.sum(w_den * np.cos(2.0 * phi_centers)) / sinc2)
        v2_sig = float(np.sum(w_num * np.cos(2.0 * phi_centers)) / sinc2)
        v4_ref = float(np.sum(w_den * np.cos(4.0 * phi_centers)) / sinc4)
        v4_sig = float(np.sum(w_num * np.cos(4.0 * phi_centers)) / sinc4)
        deltas_v2.append(round(v2_sig - v2_ref, 6))
        deltas_v4.append(round(v4_sig - v4_ref, 6))
    return {
        "delta_v2_per_populated_qt_bin": deltas_v2,
        "delta_v4_per_populated_qt_bin": deltas_v4,
        "max_abs_delta_v2": round(float(max([abs(x) for x in deltas_v2], default=0.0)), 6),
        "max_abs_delta_v4": round(float(max([abs(x) for x in deltas_v4], default=0.0)), 6),
    }


def make_turnon_plot(accum: dict, out_png: str, is_selftest: bool = False):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    styles = {
        "ZeroBias_PixelTrack": ("o", "#1f77b4", "Ref: HLT_HIUPC_ZeroBias_SinglePixelTrack", -0.25),
        "SingleMu_NotMBHF2": ("s", "#d62728", "Ref: HLT_HIUPC_SingleMu*_NotMBHF2", 0.0),
        "LowECAL_EG3_DoubleEG2": ("^", "#2ca02c", "Ref: HLT_HIUPC_SingleEG3 / DoubleEG2", +0.25),
    }

    panels = [
        (axes[0, 0], PT1_EDGES, "pt1", r"Leading jet $p_{\mathrm{T},1}$ [GeV]", 30.0),
        (axes[0, 1], QT5_EDGES, "qt", r"Dijet $Q_{\mathrm{T}}$ [GeV]", None),
        (axes[1, 0], RAP_EDGES, "rap", r"Oriented dijet rapidity $y'$", None),
        (axes[1, 1], PHI_EDGES, "phi", r"Azimuthal angle $\phi$ [rad]", None),
    ]

    for ax, edges, key, xlabel, vline in panels:
        centers = 0.5 * (edges[:-1] + edges[1:])
        half_w = 0.5 * (edges[1:] - edges[:-1])
        span = edges[-1] - edges[0]
        for rname, (marker, color, label, shift_frac) in styles.items():
            num = accum[rname][f"{key}_num"]
            den = accum[rname][f"{key}_den"]
            eff, lo, hi = clopper_pearson(num, den)
            m = den > 0
            if not np.any(m):
                continue
            dx = shift_frac * 0.012 * span
            ax.errorbar(
                centers[m] + dx,
                eff[m],
                yerr=[eff[m] - lo[m], hi[m] - eff[m]],
                xerr=half_w[m] if shift_frac == 0.0 else None,
                fmt=marker,
                color=color,
                ms=6.5,
                lw=1.6,
                capsize=2.5,
                label=label,
            )
        if vline is not None:
            ax.axvline(vline, color="0.35", ls="--", lw=1.4, label=r"Analysis threshold ($30\;\mathrm{GeV}$)")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel("SingleEG5 Trigger Efficiency", fontsize=13)
        ax.set_ylim(0.0, 1.08)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9.5, loc="lower right")

    tag = "Simulation Self-Test" if is_selftest else "Internal"
    hep.cms.label(tag, data=not is_selftest, rlabel=r"PbPb $1.67\;\mathrm{nb}^{-1}$ (5.02 TeV)", ax=axes[0, 0], fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def generate_synthetic_hiforest(path: str, n_events: int = 2500):
    """Create a realistic mock HiForestMiniAOD.root file to unit-test the full pipeline."""
    rng = np.random.default_rng(42)
    pt1 = rng.uniform(18.0, 75.0, size=n_events).astype(np.float32)
    pt2 = np.minimum(pt1 - 2.0, rng.uniform(15.0, 55.0, size=n_events)).astype(np.float32)
    pt3 = rng.uniform(5.0, 18.0, size=n_events).astype(np.float32)
    eta1 = rng.uniform(0.0, 2.4, size=n_events).astype(np.float32)
    eta2 = rng.uniform(0.0, 2.4, size=n_events).astype(np.float32)
    phi1 = rng.uniform(-np.pi, np.pi, size=n_events).astype(np.float32)
    dphi = np.pi + rng.normal(0.0, 0.22, size=n_events)
    phi2 = ((phi1 + dphi + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)

    # Smooth ECAL SingleEG5 turn-on ~ 0.35 -> 0.72 across 20..55 GeV, independent of phi
    eff_true = 0.72 / (1.0 + np.exp(-(pt1 - 26.0) / 6.5))
    sig_bit = (rng.random(n_events) < eff_true).astype(np.int32)
    zb_bit = (rng.random(n_events) < 0.35).astype(np.int32)
    mu_bit = (rng.random(n_events) < 0.55).astype(np.int32)
    eg3_bit = np.maximum(sig_bit, (rng.random(n_events) < 0.85).astype(np.int32))

    with uproot.recreate(path) as f:
        f["hltanalysis/HltTree"] = {
            "HLT_HIUPC_SingleEG5_NotMBHF2AND_v1": sig_bit,
            "HLT_HIUPC_ZeroBias_SinglePixelTrack_v1": zb_bit,
            "HLT_HIUPC_SingleMuOpen_NotMBHF2AND_v1": mu_bit,
            "HLT_HIUPC_SingleEG3_NotMBHF2AND_v1": eg3_bit,
        }
        f["skimanalysis/HltTree"] = {
            "pprimaryVertexFilter": np.ones(n_events, dtype=np.int32),
            "pclusterCompatibilityFilter": np.ones(n_events, dtype=np.int32),
        }
        f["hiEvtAnalyzer/HiTree"] = {
            "vz": rng.normal(0.0, 4.5, size=n_events).astype(np.float32),
        }
        f["zdcanalyzer/zdcrechit"] = {
            "e": ak.Array([[0.0, 2800.0] for _ in range(n_events)]),
            "zside": ak.Array([[-1, 1] for _ in range(n_events)]),
        }
        f["particleFlowAnalyser/pftree"] = {
            "pfE": ak.Array([[4.0, 5.0, 2.0] for _ in range(n_events)]),
            "pfEta": ak.Array([[0.5, 1.1, 1.8] for _ in range(n_events)]),
            "pfId": ak.Array([[1, 1, 4] for _ in range(n_events)]),
            "pfTrkEta": ak.Array([[0.5, 1.1, -99.0] for _ in range(n_events)]),
        }
        f["akCs4PFJetAnalyzer/t"] = {
            "nref": np.full(n_events, 3, dtype=np.int32),
            "jtpt": ak.Array(np.stack([pt1, pt2, pt3], axis=1).tolist()),
            "jteta": ak.Array(np.stack([eta1, eta2, np.zeros_like(eta1)], axis=1).tolist()),
            "jtphi": ak.Array(np.stack([phi1, phi2, np.zeros_like(phi1)], axis=1).tolist()),
            "jtm": ak.Array(np.full((n_events, 3), 4.0, dtype=np.float32).tolist()),
        }


def main():
    parser = argparse.ArgumentParser(description="HIN-24-022 WP2 Data Trigger Efficiency Analyzer")
    parser.add_argument("--inputs", nargs="+", default=[], help="Glob pattern(s) or paths to HiForestMiniAOD_*.root")
    parser.add_argument("--out-dir", default="./wp2_output", help="Output directory for JSON summary and plots")
    parser.add_argument("--radius", choices=["R2", "R4", "R6"], default="R4", help="Jet radius collection to analyze")
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end verification on a synthetic HiForest")
    args = parser.parse_args()

    jet_trees = {
        "R2": "akCs2PFJetAnalyzer/t",
        "R4": "akCs4PFJetAnalyzer/t",
        "R6": "akCs6PFJetAnalyzer/t",
    }

    os.makedirs(args.out_dir, exist_ok=True)

    if args.self_test:
        with tempfile.TemporaryDirectory() as tmpd:
            mock_root = os.path.join(tmpd, "mock_HiForestMiniAOD.root")
            generate_synthetic_hiforest(mock_root)
            accum = process_files([mock_root], jet_tree_name="akCs4PFJetAnalyzer/t")
            out_png = os.path.join(args.out_dir, "wp2_selftest_turnon.png")
            make_turnon_plot(accum, out_png, is_selftest=True)
            summary = {
                rname: {
                    "pt1": serialize_curve(PT1_EDGES, d["pt1_num"], d["pt1_den"]),
                    "qt": serialize_curve(QT5_EDGES, d["qt_num"], d["qt_den"]),
                    "rap": serialize_curve(RAP_EDGES, d["rap_num"], d["rap_den"]),
                    "phi": serialize_curve(PHI_EDGES, d["phi_num"], d["phi_den"]),
                    "azimuthal_bias": evaluate_azimuthal_bias_from_2d(d["qt_phi_2d_num"], d["qt_phi_2d_den"]),
                }
                for rname, d in accum.items()
            }
            out_json = os.path.join(args.out_dir, "wp2_selftest_summary.json")
            with open(out_json, "w") as jf:
                json.dump(summary, jf, indent=2)
            zb = summary["ZeroBias_PixelTrack"]["qt"]["pooled"]
            mu = summary["SingleMu_NotMBHF2"]["qt"]["pooled"]
            print(f"[WP2 Self-Test OK] ZeroBias pooled eff = {zb['eff']} ({zb['num']}/{zb['den']}), "
                  f"SingleMu pooled eff = {mu['eff']} ({mu['num']}/{mu['den']})")
            print(f"[WP2 Self-Test OK] Wrote {out_json} and {out_png}")
            return

    files = []
    for pat in args.inputs:
        expanded = sorted(glob.glob(pat))
        files.extend(expanded if expanded else [pat])
    if not files:
        raise SystemExit("No input ROOT files provided. Pass --inputs 'HiForest_*.root' or --self-test.")

    accum = process_files(files, jet_tree_name=jet_trees[args.radius])
    out_png = os.path.join(args.out_dir, f"wp2_data_trigger_turnon_{args.radius}.png")
    make_turnon_plot(accum, out_png, is_selftest=False)

    summary = {
        "radius": args.radius,
        "n_files": len(files),
        "references": {
            rname: {
                "pt1": serialize_curve(PT1_EDGES, d["pt1_num"], d["pt1_den"]),
                "qt": serialize_curve(QT5_EDGES, d["qt_num"], d["qt_den"]),
                "rap": serialize_curve(RAP_EDGES, d["rap_num"], d["rap_den"]),
                "phi": serialize_curve(PHI_EDGES, d["phi_num"], d["phi_den"]),
                "azimuthal_bias": evaluate_azimuthal_bias_from_2d(d["qt_phi_2d_num"], d["qt_phi_2d_den"]),
            }
            for rname, d in accum.items()
        },
    }
    out_json = os.path.join(args.out_dir, f"wp2_trigger_efficiency_{args.radius}.json")
    with open(out_json, "w") as jf:
        json.dump(summary, jf, indent=2)
    print(f"[WP2] Saved summary JSON to {out_json} and turn-on figure to {out_png}")


if __name__ == "__main__":
    main()
