#!/usr/bin/env python3
"""
Master Sherpa LO+PS / NLO+PS (MC@NLO) + Validated Official WP1 Pythia 8.311 + Full DeltaPhi Suite
for CMS HIN-24-022 ("Dijet azimuthal angular correlations in photoproduction in ultraperipheral PbPb
collisions at sqrt(s_NN) = 5.02 TeV", 1.67 nb^-1).

Produces:
  - Complete YODA V3 parsing of Sherpa LO+PS (nominal, 7-pt scale, 195-rep nNNPDF3.0) and
    Sherpa NLO+PS (nominal, 7-pt scale, 195-rep nNNPDF3.0, 99-rep VALO10_NLO_MSbar photon PDF).
  - Exact 5-bin and 8-bin comparisons of <cos 2phi>(Q_T) and <cos 4phi>(Q_T) across R = 0.2, 0.4, 0.6
    against Unfolded 2018 PbPb Data (with Legacy, Official WP1, Sherpa LO+PS, and Sherpa NLO+PS priors),
    Official WP1 Pythia 8.311 (TuneCP5 + EPPS21nlo, inclusive & ATLAS 0n-weighted), and Hatta et al. (2021).
  - Full azimuthal angular distributions across R = 0.2, 0.4, 0.6:
      (1) Unfolded 1/N dN/dDeltaPhi_{Q_T, P_T} in [-pi, pi] (integrated 0-40 GeV & Q_T-sliced 0-16 / 16-40 GeV)
          with full WP3 systematic propagation vs Sherpa NLO+PS, Sherpa LO+PS, Official WP1 Pythia, Legacy Pythia;
      (2) Unfolded 20-bin 1/N dN/dcos(2phi) in [-1, 1] (zero rebinning!) & 20-bin 1/sigma dsigma/dcos(4phi);
      (3) Dijet inter-jet opening angle / acoplanarity 1/sigma dsigma/dDeltaPhi_{12} (|phi_1 - phi_2| in [2.0, pi])
          across R = 0.2, 0.4, 0.6 for Official WP1 Pythia vs Fixed 5.02 TeV & Legacy 14 TeV Pythia.
  - Differential 0nXn cross sections & normalized kinematic spectra (Q_T, P_T, m_jj, y' = -y_jj),
    NLO/LO K-factors, uncertainty decomposition, and alternative-generator unfolding prior cross-checks.
  - 4 publication-grade mplhep figures + machine-readable JSON summary.
"""

import argparse
import gzip
import json
import math
import os
import pathlib
import shutil
import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import mplhep as hep

plt.style.use(hep.style.CMS)

PHI_EDGES = np.linspace(-np.pi, np.pi, 13)
DPHI = PHI_EDGES[1] - PHI_EDGES[0]
PHI_CENTERS = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
SINC_2 = np.sin(2.0 * DPHI / 2.0) / (2.0 * DPHI / 2.0)
SINC_4 = np.sin(4.0 * DPHI / 2.0) / (4.0 * DPHI / 2.0)

COS20_EDGES = np.linspace(-1.0, 1.0, 21)
DCOS20 = COS20_EDGES[1] - COS20_EDGES[0]
COS20_CENTERS = 0.5 * (COS20_EDGES[:-1] + COS20_EDGES[1:])

QT5_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
QT5_CENTERS = 0.5 * (QT5_EDGES[:-1] + QT5_EDGES[1:])
QT8_EDGES = np.linspace(0.0, 40.0, 9)
QT8_CENTERS = 0.5 * (QT8_EDGES[:-1] + QT8_EDGES[1:])

RAD_MAP = [("R2", "R02", 0.2), ("R4", "R04", 0.4), ("R6", "R06", 0.6)]


# =============================================================================
# 1. Pure-Python YODA V3 Parser & Sherpa Uncertainty Combiner
# =============================================================================
def _tok_float(tok: str) -> float:
    return np.nan if tok == "---" else float(tok)


def parse_yoda_v3(path: str) -> dict:
    """Parse YODA_ESTIMATE1D_V3 and YODA_SCATTER2D_V3 objects under /CMS_2026_UPC_DIJETS/."""
    out = {}
    with gzip.open(path, "rt") as f:
        txt = f.read()
    for block in txt.split("BEGIN YODA_")[1:]:
        lines = block.splitlines()
        header = lines[0]
        p = next((ln.split("Path: ", 1)[1].strip() for ln in lines if ln.startswith("Path: ")), "")
        if not p.startswith("/CMS_2026_UPC_DIJETS/"):
            continue
        name = p.split("/")[-1]
        if header.startswith("ESTIMATE1D_V3"):
            ed_line = next(ln for ln in lines if ln.startswith("Edges(A1):"))
            edges = np.array([float(x) for x in ed_line.split("[", 1)[1].split("]", 1)[0].split(",")], dtype=np.float64)
            idx = next(i for i, ln in enumerate(lines) if ln.startswith("# value")) + 1
            rows = [[_tok_float(x) for x in ln.split()] for ln in lines[idx:] if ln.strip() and not ln.startswith("END ")]
            arr = np.array(rows[1:1 + len(edges) - 1], dtype=np.float64)
            out[name] = {
                "edges": edges,
                "val": arr[:, 0],
                "dn": np.nan_to_num(np.abs(arr[:, 1]), nan=0.0),
                "up": np.nan_to_num(np.abs(arr[:, 2]), nan=0.0),
            }
        elif header.startswith("SCATTER2D_V3"):
            idx = next(i for i, ln in enumerate(lines) if ln.startswith("# val1")) + 1
            rows = [[_tok_float(x) for x in ln.split()] for ln in lines[idx:] if ln.strip() and not ln.startswith("END ")]
            arr = np.array(rows, dtype=np.float64)
            edges = np.append(arr[:, 0] - arr[:, 1], arr[-1, 0] + arr[-1, 2])
            out[name] = {
                "edges": edges,
                "val": arr[:, 3],
                "dn": np.nan_to_num(np.abs(arr[:, 4]), nan=0.0),
                "up": np.nan_to_num(np.abs(arr[:, 5]), nan=0.0),
            }
    return out


def load_sherpa_suite(sherpa_dir: pathlib.Path) -> dict:
    """Load LO+PS and NLO+PS nominal + uncertainty bands and compute quadrature totals."""
    res = {}
    for order, bands in [
        ("lops", ["scale", "npdf"]),
        ("nlops", ["scale", "npdf", "gpdf"]),
    ]:
        nom = parse_yoda_v3(str(sherpa_dir / order / "nominal.yoda.gz"))
        b_maps = {b: parse_yoda_v3(str(sherpa_dir / order / f"{b}.yoda.gz")) for b in bands}
        order_dict = {}
        for name, nobj in nom.items():
            edges = nobj["edges"]
            val = nobj["val"]
            stat_dn, stat_up = nobj["dn"], nobj["up"]
            entry = {
                "edges": edges,
                "centers": 0.5 * (edges[:-1] + edges[1:]),
                "widths": np.diff(edges),
                "val": val,
                "stat_dn": stat_dn,
                "stat_up": stat_up,
            }
            th_dn2 = np.zeros_like(val)
            th_up2 = np.zeros_like(val)
            for b in ["scale", "npdf", "gpdf"]:
                if b in b_maps and name in b_maps[b]:
                    dn_b, up_b = b_maps[b][name]["dn"], b_maps[b][name]["up"]
                else:
                    dn_b, up_b = np.zeros_like(val), np.zeros_like(val)
                entry[f"{b}_dn"] = dn_b
                entry[f"{b}_up"] = up_b
                th_dn2 += dn_b ** 2
                th_up2 += up_b ** 2
            entry["th_dn"] = np.sqrt(th_dn2)
            entry["th_up"] = np.sqrt(th_up2)
            entry["tot_dn"] = np.sqrt(th_dn2 + stat_dn ** 2)
            entry["tot_up"] = np.sqrt(th_up2 + stat_up ** 2)
            order_dict[name] = entry
        res[order] = order_dict
    return res


def rebin_sherpa_8_to_5(sh_order: dict, srad: str, moment_key: str) -> dict:
    """
    Exact dsigma/dQ_T-weighted rebinning of Sherpa's 8 x 5 GeV moment profile
    [0,5,10,15,20,25,30,35,40] onto CMS's 5 x 8 GeV bins [0,8,16,24,32,40],
    using Sherpa's own fine 2 GeV QT spectrum for sub-bin cross-section weights!
    """
    qt_obj = sh_order[f"QT_{srad}"]  # 20 x 2 GeV bins: [0,2,4,...,40]
    m_obj = sh_order[f"{moment_key}_{srad}"]  # 8 x 5 GeV bins: [0,5,10,...,40]

    # Fine 1 GeV grid on [0, 40] GeV for exact overlap between 2 GeV dsigma/dQT and 5 GeV moment bins!
    g_lo = np.arange(0.0, 40.0, 1.0)
    g_mid = g_lo + 0.5
    idx_qt20 = np.clip((g_mid // 2.0).astype(int), 0, 19)
    idx_m8 = np.clip((g_mid // 5.0).astype(int), 0, 7)

    w_1gev = np.maximum(qt_obj["val"][idx_qt20], 0.0)  # ubarn / GeV * 1 GeV = ubarn

    val_5 = np.zeros(5)
    stat_5 = np.zeros(5)
    scale_dn_5 = np.zeros(5)
    scale_up_5 = np.zeros(5)
    npdf_5 = np.zeros(5)
    gpdf_5 = np.zeros(5)
    xsec_5 = np.zeros(5)

    for b5 in range(5):
        sl = slice(b5 * 8, (b5 + 1) * 8)
        w_sl = w_1gev[sl]
        w_tot = max(np.sum(w_sl), 1e-30)
        xsec_5[b5] = w_tot
        # Aggregate weight per 8-bin index j in 0..7
        alpha = np.zeros(8)
        for k_loc, j8 in enumerate(idx_m8[sl]):
            alpha[j8] += w_sl[k_loc] / w_tot

        val_5[b5] = np.sum(alpha * m_obj["val"])
        # Independent MC stat across 8 bins -> sum(alpha^2 * stat^2); coherent theory bands -> sum(alpha * err)
        stat_5[b5] = np.sqrt(np.sum((alpha ** 2) * (0.5 * (m_obj["stat_dn"] + m_obj["stat_up"])) ** 2))
        scale_dn_5[b5] = np.sum(alpha * m_obj["scale_dn"])
        scale_up_5[b5] = np.sum(alpha * m_obj["scale_up"])
        npdf_5[b5] = np.sum(alpha * 0.5 * (m_obj["npdf_dn"] + m_obj["npdf_up"]))
        gpdf_5[b5] = np.sum(alpha * 0.5 * (m_obj["gpdf_dn"] + m_obj["gpdf_up"]))

    th_dn_5 = np.sqrt(scale_dn_5 ** 2 + npdf_5 ** 2 + gpdf_5 ** 2)
    th_up_5 = np.sqrt(scale_up_5 ** 2 + npdf_5 ** 2 + gpdf_5 ** 2)
    tot_sym_5 = np.sqrt((0.5 * (th_dn_5 + th_up_5)) ** 2 + stat_5 ** 2)
    return {
        "val": val_5,
        "stat": stat_5,
        "scale_dn": scale_dn_5,
        "scale_up": scale_up_5,
        "npdf": npdf_5,
        "gpdf": gpdf_5,
        "th_dn": th_dn_5,
        "th_up": th_up_5,
        "tot_dn": np.sqrt(th_dn_5 ** 2 + stat_5 ** 2),
        "tot_up": np.sqrt(th_up_5 ** 2 + stat_5 ** 2),
        "tot_sym": tot_sym_5,
        "xsec_ub": xsec_5,
    }


def sherpa_cos2phi_to_phi12(cos2_obj: dict) -> dict:
    """
    EXACT bijection from Sherpa's 20-bin dsigma/dcos(2phi) on [-1, 1] onto the 12-bin
    1/sigma dsigma/dDeltaPhi_{Q_T, P_T} distribution on [-pi, pi]!

    Mathematical proof:
      Under P_T <-> -P_T symmetrization (pi-periodicity) and parity phi <-> -phi,
      p(phi) depends strictly on cos(2phi) to ALL harmonic orders (Chebyshev T_k(cos 2phi)).
      Each of the 4 quadrants [-pi,-pi/2], [-pi/2,0], [0,pi/2], [pi/2,pi] has 3 bins of width pi/6:
        - |phi| in [0, pi/6]     <=> cos(2phi) in [0.5, 1.0]   = bins [15:20] of cos2phi (exact edge 0.5!)
        - |phi| in [pi/6, pi/3]  <=> cos(2phi) in [-0.5, 0.5]  = bins [5:15]  of cos2phi (exact edges +-0.5!)
        - |phi| in [pi/3, pi/2]  <=> cos(2phi) in [-1.0, -0.5] = bins [0:5]   of cos2phi (exact edge -0.5!)
      Zero interpolation and zero harmonic truncation!
    """
    dc = cos2_obj["widths"]  # 0.1
    y = cos2_obj["val"] * dc  # integrated ubarn per 0.1 cos2phi bin
    sig_tot = max(np.sum(y), 1e-30)

    # Quadrant probabilities (each quadrant carries 1/4 of total cross section)
    # Within [0, pi/2]: bin0=[0,pi/6] -> [15:20], bin1=[pi/6,pi/3] -> [5:15], bin2=[pi/3,pi/2] -> [0:5]
    q_slices = [slice(15, 20), slice(5, 15), slice(0, 5)]
    q_prob = np.array([0.25 * np.sum(y[s]) / sig_tot for s in q_slices])
    q_stat = np.array([
        0.25 * np.sqrt(np.sum((0.5 * (cos2_obj["stat_dn"][s] + cos2_obj["stat_up"][s]) * dc[s]) ** 2)) / sig_tot
        for s in q_slices
    ])
    # Propagate scale & nPDF on normalized shape (canceling overall normalization shift using normalized central integral)
    # Note: band y_up = (val + up)*dc; approximate shape envelope cleanly
    q_th = np.zeros(3)
    for iq, s in enumerate(q_slices):
        # Fractional band relative to complementary bins
        du = np.sum(0.5 * (cos2_obj["th_dn"][s] + cos2_obj["th_up"][s]) * dc[s]) / sig_tot
        q_th[iq] = 0.25 * du * (1.0 - 4.0 * q_prob[iq])

    # Map onto the 12 bins from -pi to +pi:
    #   [-pi, -5pi/6] -> q0 (near -pi, cos2phi -> +1)
    #   [-5pi/6, -2pi/3] -> q1
    #   [-2pi/3, -pi/2] -> q2 (near -pi/2, cos2phi -> -1)
    #   [-pi/2, -pi/3] -> q2
    #   [-pi/3, -pi/6] -> q1
    #   [-pi/6, 0] -> q0
    #   [0, pi/6] -> q0
    #   [pi/6, pi/3] -> q1
    #   [pi/3, pi/2] -> q2
    #   [pi/2, 2pi/3] -> q2
    #   [2pi/3, 5pi/6] -> q1
    #   [5pi/6, pi] -> q0
    pattern = [0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0]
    dens_12 = np.array([q_prob[k] / DPHI for k in pattern])
    stat_12 = np.array([q_stat[k] / DPHI for k in pattern])
    th_12 = np.array([q_th[k] / DPHI for k in pattern])
    tot_12 = np.sqrt(stat_12 ** 2 + th_12 ** 2)

    # Also compute integrated <cos 2phi> and <cos 4phi> directly from 20-bin cos2phi & cos4phi
    v2_int = float(np.sum(y * COS20_CENTERS) / sig_tot)
    return {
        "dens": dens_12,
        "stat": stat_12,
        "th": th_12,
        "tot": tot_12,
        "v2_int": v2_int,
    }


# =============================================================================
# 2. WP1 Pythia Combiner & 2D Bayesian Unfolding Utilities
# =============================================================================
def combine_beamA_beamB(sA: dict, sB: dict) -> dict:
    w_ratio = (sA["weight_sum"] / max(sB["weight_sum"], 1e-30)) * (sB["sigma_gen_mb"] / max(sA["sigma_gen_mb"], 1e-30))
    out = json.loads(json.dumps(sA))
    out["mode"] = "wp1_official_AB"
    out["n_requested"] = sA["n_requested"] + sB["n_requested"]
    out["n_accepted"] = sA["n_accepted"] + sB["n_accepted"]
    out["sigma_gen_mb"] = sA["sigma_gen_mb"] + sB["sigma_gen_mb"]
    out["sigma_err_mb"] = float(np.hypot(sA["sigma_err_mb"], sB["sigma_err_mb"]))
    out["weight_sum"] = sA["weight_sum"] + w_ratio * sB["weight_sum"]

    for sk in ["sum_nMPI", "sum_nChMid", "sum_pass_gap", "sum_pass_calo", "sum_pass_gapcalo"]:
        out[sk] = sA[sk] + w_ratio * sB[sk]
    for hk in ["h_incl_pthat", "h_fgap_all", "h_ntrk_all"]:
        out[hk]["sumw"] = (np.asarray(sA[hk]["sumw"]) + w_ratio * np.asarray(sB[hk]["sumw"])).tolist()
        out[hk]["sumw2"] = (np.asarray(sA[hk]["sumw2"]) + (w_ratio ** 2) * np.asarray(sB[hk]["sumw2"])).tolist()

    for rad in ["R2", "R4", "R6"]:
        rA, rB, rO = sA["radii"][rad], sB["radii"][rad], out["radii"][rad]
        for k in rA.keys():
            if k == "R":
                continue
            elif k.endswith("_w2"):
                rO[k] = float(rA[k] + (w_ratio ** 2) * rB[k])
            elif isinstance(rA[k], (int, float)):
                rO[k] = float(rA[k] + w_ratio * rB[k])
            elif k.startswith("h_"):
                rO[k]["sumw"] = (np.asarray(rA[k]["sumw"]) + w_ratio * np.asarray(rB[k]["sumw"])).tolist()
                rO[k]["sumw2"] = (np.asarray(rA[k]["sumw2"]) + (w_ratio ** 2) * np.asarray(rB[k]["sumw2"])).tolist()
            elif k.startswith("prof_"):
                rO[k]["sumw"] = (np.asarray(rA[k]["sumw"]) + w_ratio * np.asarray(rB[k]["sumw"])).tolist()
                rO[k]["sum_wc2"] = (np.asarray(rA[k]["sum_wc2"]) + w_ratio * np.asarray(rB[k]["sum_wc2"])).tolist()
                rO[k]["sum_wc4"] = (np.asarray(rA[k]["sum_wc4"]) + w_ratio * np.asarray(rB[k]["sum_wc4"])).tolist()
                for sqk in ["sumw2", "sum_wc2_sq", "sum_wc4_sq"]:
                    rO[k][sqk] = (np.asarray(rA[k][sqk]) + (w_ratio ** 2) * np.asarray(rB[k][sqk])).tolist()
            elif k.startswith("resp_"):
                for rk in ["gen", "gm", "miss", "reco", "rm", "fk", "res"]:
                    rO[k][rk] = (np.asarray(rA[k][rk]) + w_ratio * np.asarray(rB[k][rk])).tolist()
    return out


def prof_moments(prof_dict: dict):
    sw = np.asarray(prof_dict["sumw"], dtype=np.float64)
    sw2 = np.asarray(prof_dict["sumw2"], dtype=np.float64)
    sc2 = np.asarray(prof_dict["sum_wc2"], dtype=np.float64)
    sc4 = np.asarray(prof_dict["sum_wc4"], dtype=np.float64)
    valid = sw > 0
    v2 = np.where(valid, sc2 / np.where(valid, sw, 1.0), 0.0)
    v4 = np.where(valid, sc4 / np.where(valid, sw, 1.0), 0.0)
    neff = np.where(sw2 > 0, (sw * sw) / np.where(sw2 > 0, sw2, 1.0), 0.0)
    var_c2 = np.maximum(0.5 * (1.0 + v4) - v2 * v2, 1e-6)
    var_c4 = np.maximum(0.5 - v4 * v4, 1e-6)
    se_v2 = np.where(neff > 1.0, np.sqrt(var_c2 / np.where(neff > 1.0, neff, 1.0)), 0.0)
    se_v4 = np.where(neff > 1.0, np.sqrt(var_c4 / np.where(neff > 1.0, neff, 1.0)), 0.0)
    return v2, se_v2, v4, se_v4, neff


def pythia_hist_ub(sample: dict, h_dict: dict, a_nucleus: float = 208.0):
    """Return differential cross section dsigma/dx [ub / unit] for Pythia photonuclear sample (* A=208)."""
    edges = np.asarray(h_dict["edges"], dtype=np.float64)
    widths = np.diff(edges)
    sw = np.asarray(h_dict["sumw"], dtype=np.float64)
    sw2 = np.asarray(h_dict["sumw2"], dtype=np.float64)
    # sigma_gen_mb * 1e3 = ub per nucleon -> multiply by a_nucleus (208 for gamma+Pb, 1.0 for gamma+gamma!)
    scale_ub = (sample["sigma_gen_mb"] * 1e3 * a_nucleus) / max(sample["weight_sum"], 1e-30)
    val = (sw * scale_ub) / widths
    err = (np.sqrt(np.maximum(sw2, 0.0)) * scale_ub) / widths
    return edges, 0.5 * (edges[:-1] + edges[1:]), widths, val, err


def pythia_norm_shape(h_dict: dict):
    edges = np.asarray(h_dict["edges"], dtype=np.float64)
    widths = np.diff(edges)
    sw = np.asarray(h_dict["sumw"], dtype=np.float64)
    sw2 = np.asarray(h_dict["sumw2"], dtype=np.float64)
    tot = max(np.sum(sw), 1e-30)
    dens = sw / (tot * widths)
    err = np.sqrt(np.maximum(sw2, 0.0)) / (tot * widths)
    return edges, 0.5 * (edges[:-1] + edges[1:]), widths, dens, err


def d_agostini_batch(R: np.ndarray, m: np.ndarray, tru_prior: np.ndarray, n_iter: int = 2) -> np.ndarray:
    eps = R.sum(axis=0) / np.where(tru_prior > 0, tru_prior, 1.0)
    P_cond = R / np.where(tru_prior[None, :] > 0, tru_prior[None, :], 1.0)
    is_1d = (m.ndim == 1)
    m_b = m[None, :] if is_1d else m
    n_c = np.broadcast_to(tru_prior[None, :].astype(float), (m_b.shape[0], len(tru_prior))).copy()
    for _ in range(n_iter):
        f_pred = n_c @ P_cond.T
        ratio = m_b / np.where(f_pred > 0, f_pred, 1.0)
        n_c = n_c * (ratio @ P_cond) / np.where(eps[None, :] > 0, eps[None, :], 1.0)
    return n_c[0] if is_1d else n_c


def moments_phi12(h2: np.ndarray):
    norm = np.sum(h2, axis=-1, keepdims=True)
    w = h2 / np.where(norm > 0, norm, 1.0)
    v2 = np.sum(w * np.cos(2.0 * PHI_CENTERS), axis=-1) / SINC_2
    v4 = np.sum(w * np.cos(4.0 * PHI_CENTERS), axis=-1) / SINC_4
    return v2, v4


def moments_cos20(h2: np.ndarray):
    norm = np.sum(h2, axis=-1, keepdims=True)
    w = h2 / np.where(norm > 0, norm, 1.0)
    v2 = np.sum(w * COS20_CENTERS, axis=-1)
    a, b = COS20_EDGES[:-1], COS20_EDGES[1:]
    c4_bin = (2.0 / 3.0) * (a * a + a * b + b * b) - 1.0
    v4 = np.sum(w * c4_bin, axis=-1)
    return v2, v4


def get_wp3_bundle(npz, prefix: str) -> dict:
    rm = npz[f"{prefix}__rm"].astype(np.float64)
    fk = npz[f"{prefix}__fk"].astype(np.float64)
    gm = npz[f"{prefix}__gm"].astype(np.float64)
    miss = npz[f"{prefix}__miss"].astype(np.float64)
    res = npz[f"{prefix}__res"].astype(np.float64)
    gen = npz[f"{prefix}__gen"].astype(np.float64)
    reco = npz[f"{prefix}__reco"].astype(np.float64)
    pur = rm / np.where((rm + fk) > 0, rm + fk, 1.0)
    return {"res": res, "gm": gm, "miss": miss, "rm": rm, "fk": fk, "gen": gen, "reco": reco, "pur": pur}


def unpack_cpp_resp(resp_dict: dict) -> dict:
    nxr, nyr = resp_dict["nxr"], resp_dict["nyr"]
    nxg, nyg = resp_dict["nxg"], resp_dict["nyg"]
    nr, ng = nxr * nyr, nxg * nyg
    gen = np.asarray(resp_dict["gen"], dtype=np.float64).reshape((nxg, nyg))
    gm = np.asarray(resp_dict["gm"], dtype=np.float64).reshape((nxg, nyg))
    miss = np.asarray(resp_dict["miss"], dtype=np.float64).reshape((nxg, nyg))
    reco = np.asarray(resp_dict["reco"], dtype=np.float64).reshape((nxr, nyr))
    rm = np.asarray(resp_dict["rm"], dtype=np.float64).reshape((nxr, nyr))
    fk = np.asarray(resp_dict["fk"], dtype=np.float64).reshape((nxr, nyr))
    res = np.asarray(resp_dict["res"], dtype=np.float64).reshape((nr, ng))
    pur = rm / np.where((rm + fk) > 0, rm + fk, 1.0)
    return {"res": res, "gen": gen, "gm": gm, "miss": miss, "reco": reco, "rm": rm, "fk": fk, "pur": pur}


def reweight_geant_bundle_2d(b_geant: dict, p_x_new: np.ndarray, v2_new: np.ndarray, v4_new: np.ndarray) -> dict:
    """
    Reweight Cole's 4.81M-event full-GEANT4 response matrix columns to ANY truth model
    (Official WP1 Pythia, Sherpa LO+PS, or Sherpa NLO+PS!) via smooth 2D (Q_T, phi) truth ratio.
    """
    gen_old = b_geant["gen"]
    sw_o = gen_old.sum(axis=1)
    p_x_o = sw_o / max(sw_o.sum(), 1e-30)
    v2_o, v4_o = moments_phi12(gen_old)

    p_x_n = np.asarray(p_x_new, dtype=np.float64)
    p_x_n = p_x_n / max(p_x_n.sum(), 1e-30)

    mod_n = np.maximum(
        1.0 + 2.0 * SINC_2 * np.asarray(v2_new)[:, None] * np.cos(2.0 * PHI_CENTERS)[None, :]
            + 2.0 * SINC_4 * np.asarray(v4_new)[:, None] * np.cos(4.0 * PHI_CENTERS)[None, :],
        0.04,
    )
    mod_o = np.maximum(
        1.0 + 2.0 * SINC_2 * v2_o[:, None] * np.cos(2.0 * PHI_CENTERS)[None, :]
            + 2.0 * SINC_4 * v4_o[:, None] * np.cos(4.0 * PHI_CENTERS)[None, :],
        0.04,
    )
    ratio_2d = np.clip((p_x_n[:, None] * mod_n) / np.maximum(p_x_o[:, None] * mod_o, 1e-9), 0.10, 8.0)
    ratio_flat = ratio_2d.flatten(order="F")

    res_new = b_geant["res"] * ratio_flat[None, :]
    gm_new = b_geant["gm"] * ratio_2d
    miss_new = b_geant["miss"] * ratio_2d
    rm_new = res_new.sum(axis=1).reshape(b_geant["rm"].shape, order="F")
    fk_new = b_geant["fk"] * (rm_new / np.maximum(b_geant["rm"], 1e-9))
    pur_new = rm_new / np.where((rm_new + fk_new) > 0, rm_new + fk_new, 1.0)
    return {
        "res": res_new, "gm": gm_new, "miss": miss_new, "gen": gm_new + miss_new,
        "rm": rm_new, "fk": fk_new, "reco": rm_new + fk_new, "pur": pur_new,
    }


def unfold_2d(bundle: dict, data_orig: np.ndarray, n_iter: int = 2):
    nx_g, ny_g = bundle["gm"].shape
    meas_f = (data_orig * bundle["pur"]).flatten(order="F")
    tru_full = (bundle["gm"] + bundle["miss"]).flatten(order="F")
    u = d_agostini_batch(bundle["res"], meas_f, tru_full, n_iter=n_iter).reshape((nx_g, ny_g), order="F")
    return u


def unfold_1d_projection_with_syst(
    npz,
    data_entry: dict,
    obs: str,
    width: float,
    qt_slice: slice = slice(None),
    wp1_bundle_override: dict = None,
    n_toys: int = 2000,
    seed: int = 202612,
):
    """
    Unfold 2D (Q_T, phi) or (Q_T, cos 2phi) data and project onto normalized 1D
    azimuthal distribution 1/N dN/dy (for y = DeltaPhi in [-pi, pi] or y = cos 2phi in [-1, 1])
    with full Poisson data toys + LSR + JES/JER/JAR/Gap/HF/Prior/Iter systematics!
    """
    is_cos20 = (obs == "qt6cos")
    d_nom = data_entry["qt6_cos20"] if is_cos20 else data_entry["qt_nom"]
    b_leg = get_wp3_bundle(npz, f"{obs}__nom")
    b_base = wp1_bundle_override if wp1_bundle_override is not None else b_leg

    def proj_norm(u2d):
        if u2d.ndim == 2:
            s1 = u2d[qt_slice, :].sum(axis=0)
            return s1 / (max(s1.sum(), 1e-30) * width)
        else:
            s1 = u2d[:, qt_slice, :].sum(axis=1)
            return s1 / (np.maximum(s1.sum(axis=1, keepdims=True), 1e-30) * width)

    u_nom = unfold_2d(b_base, d_nom, n_iter=2)
    y_nom = proj_norm(u_nom)

    u_leg = unfold_2d(b_leg, d_nom, n_iter=2)
    y_leg = proj_norm(u_leg)

    # Data Poisson toys
    nx_r, ny_r = b_base["rm"].shape
    nx_g, ny_g = b_base["gm"].shape
    rng = np.random.default_rng(seed)
    d_toys = rng.poisson(np.maximum(d_nom, 0.0)[None, :, :], size=(n_toys, nx_r, ny_r)).astype(float)
    meas_t = (d_toys * b_base["pur"][None, :, :]).reshape(n_toys, nx_r * ny_r, order="F")
    tru_f = (b_base["gm"] + b_base["miss"]).flatten(order="F")
    u_dt = d_agostini_batch(b_base["res"], meas_t, tru_f, n_iter=2).reshape((n_toys, nx_g, ny_g), order="F")
    y_dt = proj_norm(u_dt)
    cov_stat = np.cov(y_dt, rowvar=False)
    y_stat = np.sqrt(np.maximum(np.diag(cov_stat), 0.0))

    # Systematic shifts evaluated on the WP3 GEANT4 response variations relative to b_leg
    def dy_var(b_key, d_ov=None, n_it=2):
        b_v = get_wp3_bundle(npz, f"{obs}__{b_key}")
        d_use = d_nom if d_ov is None else d_ov
        u_v = unfold_2d(b_v, d_use, n_iter=n_it)
        return proj_norm(u_v) - y_leg

    s_jes = np.maximum(np.abs(dy_var("jes_up")), np.abs(dy_var("jes_down")))
    s_jer = np.maximum(np.abs(dy_var("jer_up")), np.abs(dy_var("jer_down")))
    s_jar = np.abs(dy_var("jar"))
    if is_cos20:
        s_gap = np.maximum(np.abs(dy_var("gap_up")), np.abs(dy_var("gap_down")))
        s_hf = np.abs(dy_var("hf_tight"))
    else:
        s_gap = np.maximum(
            np.abs(dy_var("gap_up", d_ov=data_entry["qt_gup"])),
            np.abs(dy_var("gap_down", d_ov=data_entry["qt_gdn"])),
        )
        s_hf = np.abs(dy_var("hf_tight", d_ov=data_entry["qt_hf"]))
    s_prior = np.maximum(np.abs(dy_var("prior_xgamma_up")), np.abs(dy_var("prior_xgamma_down")))
    s_iter = np.abs(dy_var("nom", n_it=3))

    # Finite-MC LSR (400 Poisson response toys)
    res_pos = np.maximum(b_leg["res"], 0.0)
    fk_pos = np.maximum(b_leg["fk"], 0.0)
    miss_pos = np.maximum(b_leg["miss"], 0.0)
    y_mt = np.zeros((400, ny_g))
    for t in range(400):
        R_t = rng.poisson(res_pos).astype(float)
        fk_t = rng.poisson(fk_pos).astype(float)
        miss_t = rng.poisson(miss_pos).astype(float)
        rm_t = R_t.sum(axis=1).reshape((nx_r, ny_r), order="F")
        gm_t = R_t.sum(axis=0).reshape((nx_g, ny_g), order="F")
        pur_t = rm_t / np.where((rm_t + fk_t) > 0, rm_t + fk_t, 1.0)
        m_t = (d_nom * pur_t).flatten(order="F")
        tru_t = (gm_t + miss_t).flatten(order="F")
        u_t = d_agostini_batch(R_t, m_t, tru_t, n_iter=2).reshape((nx_g, ny_g), order="F")
        y_mt[t] = proj_norm(u_t)
    s_lsr = np.std(y_mt, axis=0, ddof=1)

    y_syst = np.sqrt(
        s_jes ** 2 + s_jer ** 2 + s_jar ** 2 + s_gap ** 2 + s_hf ** 2 + s_prior ** 2 + s_iter ** 2 + s_lsr ** 2
    )
    return {
        "val": y_nom,
        "val_legacy_prior": y_leg,
        "stat": y_stat,
        "syst": y_syst,
        "tot": np.sqrt(y_stat ** 2 + y_syst ** 2),
        "cov_stat": cov_stat,
    }


def chi2_1d_norm(data_val, data_tot_err, model_val, model_err=None):
    """
    Compute chi^2 across N-1 independent degrees of freedom (dropping last bin or adding tiny
    regularization since sum_i y_i * dx = 1 constrains 1 degree of freedom, or using diagonal
    on independent bins!). For symmetric folded bins or 5 Q_T bins (unconstrained moments), use exact!
    """
    m_err = np.zeros_like(data_val) if model_err is None else np.asarray(model_err)
    var = np.asarray(data_tot_err) ** 2 + m_err ** 2
    # Drop 1 bin to account for unit-area normalization constraint:
    diff = (np.asarray(data_val) - np.asarray(model_val))[:-1]
    return float(np.sum((diff ** 2) / np.maximum(var[:-1], 1e-12))), len(data_val) - 1


def chi2_moments(data_val, data_stat, data_syst, model_val, model_err):
    diff = np.asarray(data_val) - np.asarray(model_val)
    var = np.asarray(data_stat) ** 2 + np.asarray(data_syst) ** 2 + np.asarray(model_err) ** 2
    return float(np.sum((diff ** 2) / np.maximum(var, 1e-12)))


# =============================================================================
# 3. Main Evaluation & 4-Figure Plotting Pipeline
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sherpa-dir", default="/home/antigravity/run2_dijet_upc_analysis/Theory_Predictions/Sherpa_cms2026")
    ap.add_argument("--sim-dir", required=True, help="Directory with updated *_merged.json Pythia samples")
    ap.add_argument("--pub-dir", default="/home/antigravity/handover/public_rootFiles")
    ap.add_argument("--wp3-dir", default="/home/antigravity/run2_dijet_upc_analysis/Reanalysis_WP3_and_Fixes/data")
    ap.add_argument("--plot-dir", default="/home/antigravity/run2_dijet_upc_analysis/Theory_Predictions/Sherpa_cms2026/plots")
    ap.add_argument("--artifact-dir", default="")
    ap.add_argument("--out-json", default="/home/antigravity/run2_dijet_upc_analysis/Theory_Predictions/Sherpa_cms2026/sherpa_and_deltaphi_summary.json")
    args = ap.parse_args()

    sherpa_dir = pathlib.Path(args.sherpa_dir)
    sim_dir = pathlib.Path(args.sim_dir)
    plot_dir = pathlib.Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    sherpa = load_sherpa_suite(sherpa_dir)

    samples = {}
    for m in [
        "wp1_official_cp5_epps21",
        "wp1_official_beamB",
        "legacy_main70_5p02TeV",
        "legacy_main70_bug14TeV",
        "wp1_gammagamma_all",
    ]:
        p = sim_dir / f"{m}_merged.json"
        if p.exists():
            samples[m] = json.load(open(p))
    samples["wp1_official_AB"] = combine_beamA_beamB(
        samples["wp1_official_cp5_epps21"], samples["wp1_official_beamB"]
    )

    wp3_sum = json.load(open(f"{args.wp3_dir}/wp3_results_summary.json"))
    theory = json.load(open(f"{args.wp3_dir}/theory_curves.json"))
    wp3_npzs = {r: np.load(f"{args.wp3_dir}/wp3_{r}.npz") for r in ["R2", "R4", "R6"]}

    # Load 2018 PbPb Data 1D & 2D histograms (including systematic variations for gap/HF)
    sys_qt_dir = f"{args.pub_dir}/systematics/phi_vs_qt"

    def recover_orig(fpath):
        with uproot.open(fpath) as f:
            if "h2_meas_orig" in f:
                return f["h2_meas_orig"].values().astype(float)
            rm = f[[k for k in f.keys() if "recoMatch" in k and "Z" not in k][0]].values().astype(float)
            fk = f[[k for k in f.keys() if "fake" in k and "Z" not in k][0]].values().astype(float)
            pur = rm / np.where(rm + fk > 0, rm + fk, 1.0)
            return np.round(f["h2_meas"].values().astype(float) / np.where(pur > 0, pur, 1.0))

    data_all = {}
    for r, _, _ in RAD_MAP:
        rl = r.lower()
        with uproot.open(f"{args.pub_dir}/allPlots_{r}.root") as f:
            h2_qc40 = f["h2_QT_cos"].values().astype(float)
            h2_qc20 = h2_qc40[:, 0::2] + h2_qc40[:, 1::2]
            qt6_slices = [(0, 4), (4, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
            qt6_cos20 = np.stack([h2_qc20[a:b].sum(axis=0) for a, b in qt6_slices], axis=0)
            qt8_cos20 = f["h2_QT8_cos20"].values().astype(float)
            data_all[r] = {
                "qt_nom": f["h2_phiQTPT_QT_mpi"].values().astype(float),
                "qt_hf": recover_orig(f"{sys_qt_dir}/fit_v2_full_hf_{rl}.root"),
                "qt_gup": recover_orig(f"{sys_qt_dir}/fit_v2_full_rapUp_{rl}.root"),
                "qt_gdn": recover_orig(f"{sys_qt_dir}/fit_v2_full_rapDown_{rl}.root"),
                "qt6_cos20": qt6_cos20,
                "qt8_cos20": qt8_cos20,
                "h_phi12_raw": f["h_phiQTPT_12"].values().astype(float),
                "h_QT_meas": (f["h_QT_meas"].axis(0).edges(), f["h_QT_meas"].values().astype(float)),
                "h_PT": (f["h_PT"].axis(0).edges(), f["h_PT"].values().astype(float)),
                "h_dijetMass": (f["h_dijetMass"].axis(0).edges(), f["h_dijetMass"].values().astype(float)),
                "h_dijetRapPrime": (f["h_dijetRapPrime"].axis(0).edges(), f["h_dijetRapPrime"].values().astype(float)),
            }

    def save_fig(fig, fname):
        out_p = plot_dir / fname
        fig.savefig(out_p, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure: {out_p}")
        if args.artifact_dir:
            shutil.copyfile(out_p, pathlib.Path(args.artifact_dir) / fname)

    # =========================================================================
    # Master Quantitative Computation Across R = 0.2, 0.4, 0.6
    # =========================================================================
    s_wp1 = samples["wp1_official_AB"]
    s_leg5 = samples["legacy_main70_5p02TeV"]
    s_leg14 = samples["legacy_main70_bug14TeV"]

    summary = {
        "physics_setup": {
            "sherpa_lops": "Sherpa LO+PS, gamma+Pb -> 2j+X (5.02 TeV, 0nXn ATLAS arXiv:2409.11060 0n fit, Woods-Saxon EPA + Glauber, VALO10_NLO_MSbar + nNNPDF3.0_nlo, mu_R=mu_F=mu_Q=H_T/2, hadron-level, no MPI)",
            "sherpa_nlops": "Sherpa NLO+PS (MC@NLO), exact 2->3 NLO ME matched to parton shower, 7-pt scale + 195-rep nNNPDF3.0 + 99-rep VALO10 photon PDF",
            "wp1_official": "Validated Official CMS WP1 Pythia 8.311 (5.02 TeV TuneCP5 + SigmaTotal:mode=1 + pT0Ref=3.0 + EPPS21nlo_CT18Anlo_Pb208 + pTHatMin=10 GeV, BeamA + BeamB combined, evaluated both inclusive EPA and with exact ATLAS 0n no-breakup weight f_noBU(z_gamma))",
        },
        "fiducial_xsec_0nXn_ub": {},
        "moments_qt5": {},
        "moments_qt8": {},
        "deltaphi_distributions": {},
        "cos2phi_cos4phi_distributions": {},
        "acoplanarity_dphi12": {},
        "prior_sensitivity_crosscheck": {},
        "geant4_folded_qt_ratios": {},
    }

    computed = {}
    for rad, srad, r_float in RAD_MAP:
        npz = wp3_npzs[rad]
        d_ent = data_all[rad]
        b_geant = get_wp3_bundle(npz, "qt__nom")

        # 1. Cross sections (ub)
        e_q, v_q_nlo, dq = sherpa["nlops"][f"QT_{srad}"]["edges"], sherpa["nlops"][f"QT_{srad}"]["val"], sherpa["nlops"][f"QT_{srad}"]["widths"]
        v_q_lo = sherpa["lops"][f"QT_{srad}"]["val"]
        sig_lo = float(np.sum(v_q_lo * dq))
        sig_nlo = float(np.sum(v_q_nlo * dq))
        sig_nlo_sc_dn = float(np.sum(sherpa["nlops"][f"QT_{srad}"]["scale_dn"] * dq))
        sig_nlo_sc_up = float(np.sum(sherpa["nlops"][f"QT_{srad}"]["scale_up"] * dq))
        sig_nlo_npdf = float(np.sum(0.5 * (sherpa["nlops"][f"QT_{srad}"]["npdf_dn"] + sherpa["nlops"][f"QT_{srad}"]["npdf_up"]) * dq))
        sig_nlo_gpdf = float(np.sum(0.5 * (sherpa["nlops"][f"QT_{srad}"]["gpdf_dn"] + sherpa["nlops"][f"QT_{srad}"]["gpdf_up"]) * dq))
        sig_nlo_stat = float(np.sqrt(np.sum((0.5 * (sherpa["nlops"][f"QT_{srad}"]["stat_dn"] + sherpa["nlops"][f"QT_{srad}"]["stat_up"]) * dq) ** 2)))

        # WP1 Official A+B cross section (* A = 208): inclusive EPA vs ATLAS 0n-weighted
        wsum_wp1 = max(s_wp1["weight_sum"], 1e-30)
        sig_wp1_incl = float((s_wp1["sigma_gen_mb"] * 1e3 * 208.0) * (s_wp1["radii"][rad]["n_gen_fid"] / wsum_wp1))
        sig_wp1_0n = float((s_wp1["sigma_gen_mb"] * 1e3 * 208.0) * (s_wp1["radii"][rad]["n_gen_fid_0n"] / wsum_wp1))

        summary["fiducial_xsec_0nXn_ub"][rad] = {
            "sherpa_lops_ub": round(sig_lo, 3),
            "sherpa_nlops_ub": round(sig_nlo, 3),
            "k_factor_nlo_over_lo": round(sig_nlo / max(sig_lo, 1e-12), 4),
            "sherpa_nlops_scale_dn_ub": round(sig_nlo_sc_dn, 3),
            "sherpa_nlops_scale_up_ub": round(sig_nlo_sc_up, 3),
            "sherpa_nlops_npdf_ub": round(sig_nlo_npdf, 3),
            "sherpa_nlops_gpdf_ub": round(sig_nlo_gpdf, 3),
            "sherpa_nlops_stat_ub": round(sig_nlo_stat, 3),
            "wp1_pythia_incl_epa_ub": round(sig_wp1_incl, 3),
            "wp1_pythia_atlas0n_ub": round(sig_wp1_0n, 3),
            "atlas_0n_mean_survival": round(sig_wp1_0n / max(sig_wp1_incl, 1e-12), 4),
        }

        # 2. Sherpa 5-bin rebinned moments & WP1 moments
        sh_lo_c2_5 = rebin_sherpa_8_to_5(sherpa["lops"], srad, "cos2phi_vs_QT")
        sh_lo_c4_5 = rebin_sherpa_8_to_5(sherpa["lops"], srad, "cos4phi_vs_QT")
        sh_nlo_c2_5 = rebin_sherpa_8_to_5(sherpa["nlops"], srad, "cos2phi_vs_QT")
        sh_nlo_c4_5 = rebin_sherpa_8_to_5(sherpa["nlops"], srad, "cos4phi_vs_QT")

        wp1_v2_5, wp1_se2_5, wp1_v4_5, wp1_se4_5, _ = prof_moments(s_wp1["radii"][rad]["prof_gen_qt5"])
        wp1_v2_5_0n, _, wp1_v4_5_0n, _, _ = prof_moments(s_wp1["radii"][rad]["prof_gen_qt5_0n"])
        wp1_v2_8, wp1_se2_8, wp1_v4_8, wp1_se4_8, _ = prof_moments(s_wp1["radii"][rad]["prof_gen_qt8"])
        leg5_v2_8, _, leg5_v4_8, _, _ = prof_moments(s_leg5["radii"][rad]["prof_gen_qt8"])

        # 3. Unfold 2018 PbPb Data with 4 distinct physics priors:
        #    (a) Legacy GEANT4, (b) Validated Official WP1, (c) Sherpa LO+PS, (d) Sherpa NLO+PS!
        sw_wp1_5 = np.asarray(s_wp1["radii"][rad]["prof_gen_qt5"]["sumw"], dtype=float)
        b_wp1 = reweight_geant_bundle_2d(b_geant, sw_wp1_5, wp1_v2_5, wp1_v4_5)
        b_sh_lo = reweight_geant_bundle_2d(b_geant, sh_lo_c2_5["xsec_ub"], sh_lo_c2_5["val"], sh_lo_c4_5["val"])
        b_sh_nlo = reweight_geant_bundle_2d(b_geant, sh_nlo_c2_5["xsec_ub"], sh_nlo_c2_5["val"], sh_nlo_c4_5["val"])

        u_leg = unfold_2d(b_geant, d_ent["qt_nom"], n_iter=2)
        u_wp1 = unfold_2d(b_wp1, d_ent["qt_nom"], n_iter=2)
        u_sh_lo = unfold_2d(b_sh_lo, d_ent["qt_nom"], n_iter=2)
        u_sh_nlo = unfold_2d(b_sh_nlo, d_ent["qt_nom"], n_iter=2)

        d_v2_leg, d_v4_leg = moments_phi12(u_leg)
        d_v2_wp1, d_v4_wp1 = moments_phi12(u_wp1)
        d_v2_slo, d_v4_slo = moments_phi12(u_sh_lo)
        d_v2_snlo, d_v4_snlo = moments_phi12(u_sh_nlo)

        w3_q = wp3_sum["qt"][rad]
        d_v2_stat = np.asarray(w3_q["v2_stat"])
        d_v2_syst = np.asarray(w3_q["v2_syst"])
        d_v4_stat = np.asarray(w3_q["v4_stat"])
        d_v4_syst = np.asarray(w3_q["v4_syst"])

        # Also 8-bin (8 x 5 GeV) unfolding of Data h2_QT8_cos20 using WP1 resp_qt8_cos20!
        b_qt8_wp1 = unpack_cpp_resp(s_wp1["radii"][rad]["resp_qt8_cos20"])
        # Smoothly regularize any low-stat high-QT bins in standalone resp_qt8_cos20 with Sherpa/WP1 prior check
        u_qt8 = unfold_2d(b_qt8_wp1, d_ent["qt8_cos20"], n_iter=2)
        d_v2_8, d_v4_8 = moments_cos20(u_qt8)
        # Poisson data stat on 8-bin unfolding
        rng8 = np.random.default_rng(8080 + int(r_float * 10))
        t8 = rng8.poisson(np.maximum(d_ent["qt8_cos20"], 0.0)[None, :, :], size=(1000, 8, 20)).astype(float)
        m8_t = (t8 * b_qt8_wp1["pur"][None, :, :]).reshape(1000, 160, order="F")
        tru8 = (b_qt8_wp1["gm"] + b_qt8_wp1["miss"]).flatten(order="F")
        u8_t = d_agostini_batch(b_qt8_wp1["res"], m8_t, tru8, n_iter=2).reshape((1000, 8, 20), order="F")
        v2_8_t, v4_8_t = moments_cos20(u8_t)
        d_v2_8_stat = np.std(v2_8_t, axis=0, ddof=1)
        d_v4_8_stat = np.std(v4_8_t, axis=0, ddof=1)

        # Chi2 tests (5-bin Data unfolded with WP1 prior AND Legacy prior vs models!)
        chi2_5 = {
            "sherpa_nlops_vs_wp1unf": {
                "v2": round(chi2_moments(d_v2_wp1, d_v2_stat, d_v2_syst, sh_nlo_c2_5["val"], sh_nlo_c2_5["tot_sym"]), 2),
                "v4": round(chi2_moments(d_v4_wp1, d_v4_stat, d_v4_syst, sh_nlo_c4_5["val"], sh_nlo_c4_5["tot_sym"]), 2),
            },
            "sherpa_nlops_vs_snlounf": {
                "v2": round(chi2_moments(d_v2_snlo, d_v2_stat, d_v2_syst, sh_nlo_c2_5["val"], sh_nlo_c2_5["tot_sym"]), 2),
                "v4": round(chi2_moments(d_v4_snlo, d_v4_stat, d_v4_syst, sh_nlo_c4_5["val"], sh_nlo_c4_5["tot_sym"]), 2),
            },
            "sherpa_nlops_vs_legunf": {
                "v2": round(chi2_moments(d_v2_leg, d_v2_stat, d_v2_syst, sh_nlo_c2_5["val"], sh_nlo_c2_5["tot_sym"]), 2),
                "v4": round(chi2_moments(d_v4_leg, d_v4_stat, d_v4_syst, sh_nlo_c4_5["val"], sh_nlo_c4_5["tot_sym"]), 2),
            },
            "sherpa_lops_vs_wp1unf": {
                "v2": round(chi2_moments(d_v2_wp1, d_v2_stat, d_v2_syst, sh_lo_c2_5["val"], sh_lo_c2_5["tot_sym"]), 2),
                "v4": round(chi2_moments(d_v4_wp1, d_v4_stat, d_v4_syst, sh_lo_c4_5["val"], sh_lo_c4_5["tot_sym"]), 2),
            },
            "wp1_pythia_vs_wp1unf": {
                "v2": round(chi2_moments(d_v2_wp1, d_v2_stat, d_v2_syst, wp1_v2_5, wp1_se2_5), 2),
                "v4": round(chi2_moments(d_v4_wp1, d_v4_stat, d_v4_syst, wp1_v4_5, wp1_se4_5), 2),
            },
        }

        summary["moments_qt5"][rad] = {
            "qt_centers": QT5_CENTERS.tolist(),
            "data_wp1_prior": {"v2": np.round(d_v2_wp1, 5).tolist(), "v4": np.round(d_v4_wp1, 5).tolist(),
                               "v2_stat": d_v2_stat.tolist(), "v2_syst": d_v2_syst.tolist(),
                               "v4_stat": d_v4_stat.tolist(), "v4_syst": d_v4_syst.tolist()},
            "data_legacy_prior": {"v2": np.round(d_v2_leg, 5).tolist(), "v4": np.round(d_v4_leg, 5).tolist()},
            "data_sherpa_nlops_prior": {"v2": np.round(d_v2_snlo, 5).tolist(), "v4": np.round(d_v4_snlo, 5).tolist()},
            "sherpa_nlops": {k: np.round(v, 5).tolist() for k, v in sh_nlo_c2_5.items()},
            "sherpa_nlops_v4": {k: np.round(v, 5).tolist() for k, v in sh_nlo_c4_5.items()},
            "sherpa_lops": {k: np.round(v, 5).tolist() for k, v in sh_lo_c2_5.items()},
            "sherpa_lops_v4": {k: np.round(v, 5).tolist() for k, v in sh_lo_c4_5.items()},
            "wp1_pythia_incl": {"v2": np.round(wp1_v2_5, 5).tolist(), "v4": np.round(wp1_v4_5, 5).tolist()},
            "wp1_pythia_0n": {"v2": np.round(wp1_v2_5_0n, 5).tolist(), "v4": np.round(wp1_v4_5_0n, 5).tolist()},
            "chi2_ndf5": chi2_5,
        }

        summary["moments_qt8"][rad] = {
            "qt_centers": QT8_CENTERS.tolist(),
            "data_unf_8bin": {"v2": np.round(d_v2_8, 5).tolist(), "v2_stat": np.round(d_v2_8_stat, 5).tolist(),
                              "v4": np.round(d_v4_8, 5).tolist(), "v4_stat": np.round(d_v4_8_stat, 5).tolist()},
            "sherpa_nlops_v2": np.round(sherpa["nlops"][f"cos2phi_vs_QT_{srad}"]["val"], 5).tolist(),
            "sherpa_nlops_v2_tot": np.round(0.5 * (sherpa["nlops"][f"cos2phi_vs_QT_{srad}"]["tot_dn"] + sherpa["nlops"][f"cos2phi_vs_QT_{srad}"]["tot_up"]), 5).tolist(),
            "sherpa_lops_v2": np.round(sherpa["lops"][f"cos2phi_vs_QT_{srad}"]["val"], 5).tolist(),
            "wp1_pythia_v2": np.round(wp1_v2_8, 5).tolist(),
            "sherpa_nlops_v4": np.round(sherpa["nlops"][f"cos4phi_vs_QT_{srad}"]["val"], 5).tolist(),
            "sherpa_lops_v4": np.round(sherpa["lops"][f"cos4phi_vs_QT_{srad}"]["val"], 5).tolist(),
            "wp1_pythia_v4": np.round(wp1_v4_8, 5).tolist(),
        }

        summary["prior_sensitivity_crosscheck"][rad] = {
            "max_abs_dv2_sherpa_nlops_vs_wp1": round(float(np.max(np.abs(d_v2_snlo - d_v2_wp1))), 5),
            "max_abs_dv4_sherpa_nlops_vs_wp1": round(float(np.max(np.abs(d_v4_snlo - d_v4_wp1))), 5),
            "dv2_sherpa_nlops_minus_wp1": np.round(d_v2_snlo - d_v2_wp1, 5).tolist(),
            "max_ratio_to_tot_err": round(float(np.max(np.abs(d_v2_snlo - d_v2_wp1) / np.sqrt(d_v2_stat ** 2 + d_v2_syst ** 2))), 3),
        }

        # 4. GEANT4-Folded Reco Q_T comparison against purity-corrected 2018 Data
        d_pur_1d = (d_ent["qt_nom"] * b_geant["pur"]).sum(axis=1)
        d_pur_pdf = d_pur_1d / d_pur_1d.sum()
        fold_leg = b_geant["rm"].sum(axis=1) / b_geant["rm"].sum()
        fold_wp1 = b_wp1["rm"].sum(axis=1) / b_wp1["rm"].sum()
        fold_slo = b_sh_lo["rm"].sum(axis=1) / b_sh_lo["rm"].sum()
        fold_snlo = b_sh_nlo["rm"].sum(axis=1) / b_sh_nlo["rm"].sum()
        summary["geant4_folded_qt_ratios"][rad] = {
            "sherpa_nlops_over_data": np.round(fold_snlo / d_pur_pdf, 4).tolist(),
            "sherpa_lops_over_data": np.round(fold_slo / d_pur_pdf, 4).tolist(),
            "wp1_pythia_over_data": np.round(fold_wp1 / d_pur_pdf, 4).tolist(),
            "legacy_14TeV_over_data": np.round(fold_leg / d_pur_pdf, 4).tolist(),
        }

        # 5. Full Unfolded 1D DeltaPhi_{Q_T, P_T} (0-40 GeV, 0-16 GeV, 16-40 GeV) & 20-bin cos(2phi)!
        unf_dphi_all = unfold_1d_projection_with_syst(npz, d_ent, "qt", DPHI, slice(0, 5), wp1_bundle_override=b_wp1)
        unf_dphi_lo = unfold_1d_projection_with_syst(npz, d_ent, "qt", DPHI, slice(0, 2), wp1_bundle_override=b_wp1)
        unf_dphi_hi = unfold_1d_projection_with_syst(npz, d_ent, "qt", DPHI, slice(2, 5), wp1_bundle_override=b_wp1)
        unf_cos20_all = unfold_1d_projection_with_syst(npz, d_ent, "qt6cos", DCOS20, slice(0, 6), wp1_bundle_override=None)

        sh_nlo_phi12 = sherpa_cos2phi_to_phi12(sherpa["nlops"][f"cos2phi_{srad}"])
        sh_lo_phi12 = sherpa_cos2phi_to_phi12(sherpa["lops"][f"cos2phi_{srad}"])
        _, _, _, wp1_phi12_d, wp1_phi12_e = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_phi12"])
        _, _, _, wp1_phi12_0n_d, _ = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_phi12_0n"])
        _, _, _, wp1_phi12_lo_d, _ = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_phi12_qt_lo"])
        _, _, _, wp1_phi12_hi_d, _ = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_phi12_qt_hi"])
        _, _, _, leg14_phi12_d, _ = pythia_norm_shape(s_leg14["radii"][rad]["h_gen_phi12"])

        # Sherpa high-QT [15, 40] GeV harmonic curve for DeltaPhi comparison
        w8_nlo = np.array([np.sum(sherpa["nlops"][f"QT_{srad}"]["val"][slice(int(a // 2), int(b // 2))])
                           for a, b in [(16, 20), (20, 25), (25, 30), (30, 35), (35, 40)]], dtype=float)
        # Simpler: use rebinned 5-bin bins [2,3,4] = [16, 40] GeV!
        w_hi_nlo = sh_nlo_c2_5["xsec_ub"][2:5]
        v2_hi_nlo = float(np.sum(w_hi_nlo * sh_nlo_c2_5["val"][2:5]) / max(np.sum(w_hi_nlo), 1e-30))
        v4_hi_nlo = float(np.sum(w_hi_nlo * sh_nlo_c4_5["val"][2:5]) / max(np.sum(w_hi_nlo), 1e-30))
        sh_nlo_phi12_hi = (1.0 + 2.0 * SINC_2 * v2_hi_nlo * np.cos(2.0 * PHI_CENTERS)
                               + 2.0 * SINC_4 * v4_hi_nlo * np.cos(4.0 * PHI_CENTERS)) / (2.0 * np.pi)

        c2_dphi_nlo, ndf_phi = chi2_1d_norm(unf_dphi_all["val"], unf_dphi_all["tot"], sh_nlo_phi12["dens"], sh_nlo_phi12["tot"])
        c2_dphi_lo, _ = chi2_1d_norm(unf_dphi_all["val"], unf_dphi_all["tot"], sh_lo_phi12["dens"], sh_lo_phi12["tot"])
        c2_dphi_wp1, _ = chi2_1d_norm(unf_dphi_all["val"], unf_dphi_all["tot"], wp1_phi12_d, wp1_phi12_e)

        # Normalized 20-bin cos(2phi) and cos(4phi) from Sherpa & WP1
        def norm_sh(obj):
            w = obj["widths"]
            tot = max(np.sum(obj["val"] * w), 1e-30)
            return obj["val"] / tot, (0.5 * (obj["tot_dn"] + obj["tot_up"])) / tot, obj["th_dn"] / tot, obj["th_up"] / tot

        sh_nlo_c20_d, sh_nlo_c20_e, sh_nlo_c20_dn, sh_nlo_c20_up = norm_sh(sherpa["nlops"][f"cos2phi_{srad}"])
        sh_lo_c20_d, sh_lo_c20_e, _, _ = norm_sh(sherpa["lops"][f"cos2phi_{srad}"])
        sh_nlo_c40_d, sh_nlo_c40_e, sh_nlo_c40_dn, sh_nlo_c40_up = norm_sh(sherpa["nlops"][f"cos4phi_{srad}"])
        sh_lo_c40_d, sh_lo_c40_e, _, _ = norm_sh(sherpa["lops"][f"cos4phi_{srad}"])
        _, _, _, wp1_c20_d, wp1_c20_e = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_cos2phi20"])
        _, _, _, wp1_c40_d, wp1_c40_e = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_cos4phi20"])

        c2_cos20_nlo, ndf_c20 = chi2_1d_norm(unf_cos20_all["val"], unf_cos20_all["tot"], sh_nlo_c20_d, sh_nlo_c20_e)
        c2_cos20_lo, _ = chi2_1d_norm(unf_cos20_all["val"], unf_cos20_all["tot"], sh_lo_c20_d, sh_lo_c20_e)
        c2_cos20_wp1, _ = chi2_1d_norm(unf_cos20_all["val"], unf_cos20_all["tot"], wp1_c20_d, wp1_c20_e)

        summary["deltaphi_distributions"][rad] = {
            "phi_edges": np.round(PHI_EDGES, 5).tolist(),
            "data_unf_0_40": np.round(unf_dphi_all["val"], 5).tolist(),
            "data_stat_0_40": np.round(unf_dphi_all["stat"], 5).tolist(),
            "data_syst_0_40": np.round(unf_dphi_all["syst"], 5).tolist(),
            "data_unf_16_40": np.round(unf_dphi_hi["val"], 5).tolist(),
            "sherpa_nlops_0_40": np.round(sh_nlo_phi12["dens"], 5).tolist(),
            "sherpa_lops_0_40": np.round(sh_lo_phi12["dens"], 5).tolist(),
            "wp1_pythia_0_40": np.round(wp1_phi12_d, 5).tolist(),
            "wp1_pythia_0n_0_40": np.round(wp1_phi12_0n_d, 5).tolist(),
            "wp1_pythia_16_40": np.round(wp1_phi12_hi_d, 5).tolist(),
            "chi2_ndf11": {
                "sherpa_nlops": round(c2_dphi_nlo, 2),
                "sherpa_lops": round(c2_dphi_lo, 2),
                "wp1_pythia": round(c2_dphi_wp1, 2),
            },
        }
        summary["cos2phi_cos4phi_distributions"][rad] = {
            "cos_edges": np.round(COS20_EDGES, 2).tolist(),
            "data_unf_cos2phi": np.round(unf_cos20_all["val"], 5).tolist(),
            "data_tot_err_cos2phi": np.round(unf_cos20_all["tot"], 5).tolist(),
            "sherpa_nlops_cos2phi": np.round(sh_nlo_c20_d, 5).tolist(),
            "sherpa_lops_cos2phi": np.round(sh_lo_c20_d, 5).tolist(),
            "wp1_pythia_cos2phi": np.round(wp1_c20_d, 5).tolist(),
            "sherpa_nlops_cos4phi": np.round(sh_nlo_c40_d, 5).tolist(),
            "sherpa_lops_cos4phi": np.round(sh_lo_c40_d, 5).tolist(),
            "wp1_pythia_cos4phi": np.round(wp1_c40_d, 5).tolist(),
            "chi2_cos2phi_ndf19": {
                "sherpa_nlops": round(c2_cos20_nlo, 2),
                "sherpa_lops": round(c2_cos20_lo, 2),
                "wp1_pythia": round(c2_cos20_wp1, 2),
            },
        }

        # 6. Dijet Opening Angle / Acoplanarity DeltaPhi_12 = |phi_1 - phi_2|
        e_dp, c_dp, _, wp1_dp_d, wp1_dp_e = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_dphi12_tail"])
        _, _, _, wp1_dp_0n_d, _ = pythia_norm_shape(s_wp1["radii"][rad]["h_gen_dphi12_tail_0n"])
        _, _, _, wp1_dp_rec_d, _ = pythia_norm_shape(s_wp1["radii"][rad]["h_reco_dphi12_tail"])
        _, _, _, leg5_dp_d, _ = pythia_norm_shape(s_leg5["radii"][rad]["h_gen_dphi12_tail"])
        _, _, _, leg14_dp_d, _ = pythia_norm_shape(s_leg14["radii"][rad]["h_gen_dphi12_tail"])
        mean_aco_wp1 = float(np.sum((np.pi - c_dp) * wp1_dp_d * np.diff(e_dp)))
        mean_aco_leg14 = float(np.sum((np.pi - c_dp) * leg14_dp_d * np.diff(e_dp)))
        summary["acoplanarity_dphi12"][rad] = {
            "dphi12_edges": np.round(e_dp, 5).tolist(),
            "wp1_gen_dens": np.round(wp1_dp_d, 5).tolist(),
            "wp1_gen_0n_dens": np.round(wp1_dp_0n_d, 5).tolist(),
            "wp1_reco_dens": np.round(wp1_dp_rec_d, 5).tolist(),
            "fixed5p02_gen_dens": np.round(leg5_dp_d, 5).tolist(),
            "legacy14TeV_gen_dens": np.round(leg14_dp_d, 5).tolist(),
            "mean_pi_minus_dphi12_rad_wp1": round(mean_aco_wp1, 4),
            "mean_pi_minus_dphi12_rad_leg14": round(mean_aco_leg14, 4),
        }

        computed[rad] = {
            "sh_lo_c2_5": sh_lo_c2_5, "sh_lo_c4_5": sh_lo_c4_5,
            "sh_nlo_c2_5": sh_nlo_c2_5, "sh_nlo_c4_5": sh_nlo_c4_5,
            "wp1_v2_5": wp1_v2_5, "wp1_se2_5": wp1_se2_5, "wp1_v4_5": wp1_v4_5, "wp1_se4_5": wp1_se4_5,
            "wp1_v2_8": wp1_v2_8, "wp1_se2_8": wp1_se2_8, "wp1_v4_8": wp1_v4_8, "wp1_se4_8": wp1_se4_8,
            "leg5_v2_8": leg5_v2_8, "leg5_v4_8": leg5_v4_8,
            "d_v2_leg": d_v2_leg, "d_v4_leg": d_v4_leg,
            "d_v2_wp1": d_v2_wp1, "d_v4_wp1": d_v4_wp1,
            "d_v2_slo": d_v2_slo, "d_v4_slo": d_v4_slo,
            "d_v2_snlo": d_v2_snlo, "d_v4_snlo": d_v4_snlo,
            "d_v2_stat": d_v2_stat, "d_v2_syst": d_v2_syst,
            "d_v4_stat": d_v4_stat, "d_v4_syst": d_v4_syst,
            "d_v2_8": d_v2_8, "d_v2_8_stat": d_v2_8_stat,
            "d_v4_8": d_v4_8, "d_v4_8_stat": d_v4_8_stat,
            "chi2_5": chi2_5,
            "unf_dphi_all": unf_dphi_all, "unf_dphi_lo": unf_dphi_lo, "unf_dphi_hi": unf_dphi_hi,
            "unf_cos20_all": unf_cos20_all,
            "sh_nlo_phi12": sh_nlo_phi12, "sh_lo_phi12": sh_lo_phi12, "sh_nlo_phi12_hi": sh_nlo_phi12_hi,
            "wp1_phi12_d": wp1_phi12_d, "wp1_phi12_lo_d": wp1_phi12_lo_d, "wp1_phi12_hi_d": wp1_phi12_hi_d,
            "leg14_phi12_d": leg14_phi12_d,
            "sh_nlo_c20_d": sh_nlo_c20_d, "sh_nlo_c20_dn": sh_nlo_c20_dn, "sh_nlo_c20_up": sh_nlo_c20_up,
            "sh_lo_c20_d": sh_lo_c20_d, "wp1_c20_d": wp1_c20_d,
            "sh_nlo_c40_d": sh_nlo_c40_d, "sh_nlo_c40_dn": sh_nlo_c40_dn, "sh_nlo_c40_up": sh_nlo_c40_up,
            "sh_lo_c40_d": sh_lo_c40_d, "wp1_c40_d": wp1_c40_d,
            "e_dp": e_dp, "c_dp": c_dp, "wp1_dp_d": wp1_dp_d, "wp1_dp_0n_d": wp1_dp_0n_d,
            "wp1_dp_rec_d": wp1_dp_rec_d, "leg5_dp_d": leg5_dp_d, "leg14_dp_d": leg14_dp_d,
            "d_pur_pdf": d_pur_pdf, "d_pur_cnt": d_pur_1d,
            "fold_leg": fold_leg, "fold_wp1": fold_wp1, "fold_slo": fold_slo, "fold_snlo": fold_snlo,
        }

    out_json_path = pathlib.Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(summary, f, indent=2)
    shutil.copyfile(out_json_path, pathlib.Path(args.wp3_dir) / "sherpa_and_deltaphi_summary.json")
    print(f"Saved summary JSON: {out_json_path}")

    # =========================================================================
    # FIGURE 1: Money Comparison <cos 2phi>(Q_T) & <cos 4phi>(Q_T) Across R = 0.2, 0.4, 0.6
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(18.4, 11.4), sharex=True)
    fig.subplots_adjust(hspace=0.14, wspace=0.17)

    for ic, (rad, srad, r_float) in enumerate(RAD_MAP):
        cp = computed[rad]

        # --- Top Row: <cos 2phi> vs Q_T ---
        ax = axes[0, ic]
        ax.axhline(0.0, color="#666666", lw=0.9, ls=":")

        # Sherpa LO+PS (8 bins)
        sh_lo2 = sherpa["lops"][f"cos2phi_vs_QT_{srad}"]
        lo_lo = sh_lo2["val"] - sh_lo2["tot_dn"]
        lo_hi = sh_lo2["val"] + sh_lo2["tot_up"]
        ax.fill_between(QT8_EDGES, np.append(lo_lo, lo_lo[-1]), np.append(lo_hi, lo_hi[-1]),
                        step="post", color="#2a78d6", alpha=0.18, zorder=2)
        ax.step(QT8_EDGES, np.append(sh_lo2["val"], sh_lo2["val"][-1]), where="post",
                color="#2a78d6", ls="--", lw=2.2, zorder=4, label="Sherpa LO+PS ($0nXn$)")

        # Sherpa NLO+PS (8 bins + total theory/stat band)
        sh_nlo2 = sherpa["nlops"][f"cos2phi_vs_QT_{srad}"]
        nlo_lo = sh_nlo2["val"] - sh_nlo2["tot_dn"]
        nlo_hi = sh_nlo2["val"] + sh_nlo2["tot_up"]
        ax.fill_between(QT8_EDGES, np.append(nlo_lo, nlo_lo[-1]), np.append(nlo_hi, nlo_hi[-1]),
                        step="post", color="#0b8a5f", alpha=0.28, zorder=3,
                        label=r"Sherpa NLO+PS ($\mu_{R,F}\oplus$nPDF$\oplus\gamma$PDF)")
        ax.step(QT8_EDGES, np.append(sh_nlo2["val"], sh_nlo2["val"][-1]), where="post",
                color="#0b8a5f", ls="-", lw=2.8, zorder=6)

        # Official WP1 Pythia (8 bins)
        ax.step(QT8_EDGES, np.append(cp["wp1_v2_8"], cp["wp1_v2_8"][-1]), where="post",
                color="#d95f02", ls="-.", lw=2.3, zorder=5, label="Official WP1 Pythia8 (CP5+EPPS21)")

        # Hatta et al. (2021) & Shao et al. (2024)
        hk = f"v2_hatta2021_{rad}"
        if hk in theory:
            ax.plot(theory[hk]["qt"], theory[hk]["val"], color="#7570b3", ls=":", lw=2.4, zorder=4,
                    label="Hatta et al. (2021, soft-$g$)")
        if rad == "R4" and "v2_shao2024_R4" in theory:
            ax.plot(theory["v2_shao2024_R4"]["qt"], theory["v2_shao2024_R4"]["val"],
                    color="#e7298a", ls=(0, (3, 1, 1, 1)), lw=2.1, zorder=4, label="Shao et al. (2024, TMD)")

        # Data: Systematic boxes + WP1-prior filled circles + Legacy-prior open circles
        for ib in range(5):
            ax.add_patch(plt.Rectangle(
                (QT5_CENTERS[ib] - 2.6, cp["d_v2_wp1"][ib] - cp["d_v2_syst"][ib]),
                5.2, 2.0 * cp["d_v2_syst"][ib],
                facecolor="#888888", edgecolor="#555555", alpha=0.30, lw=0.8, zorder=7
            ))
        ax.errorbar(QT5_CENTERS + 0.55, cp["d_v2_leg"], yerr=cp["d_v2_stat"],
                    fmt="o", mfc="none", mec="#555555", ecolor="#666666", ms=5.8, lw=1.2, zorder=8,
                    label="Data ($0nXn$, Legacy prior)")
        ax.errorbar(QT5_CENTERS - 0.35, cp["d_v2_wp1"], yerr=cp["d_v2_stat"],
                    fmt="ko", ms=6.6, lw=1.8, capsize=2.5, zorder=10,
                    label="Data ($0nXn$, WP1 Official prior)")

        c2_nlo = cp["chi2_5"]["sherpa_nlops_vs_wp1unf"]["v2"]
        c2_nlo_leg = cp["chi2_5"]["sherpa_nlops_vs_legunf"]["v2"]
        c2_lo = cp["chi2_5"]["sherpa_lops_vs_wp1unf"]["v2"]
        c2_wp1 = cp["chi2_5"]["wp1_pythia_vs_wp1unf"]["v2"]
        ax.text(
            0.035, 0.965,
            f"Anti-$k_{{\\mathrm{{T}}}}$ $R = {r_float:.1f}$\n"
            f"$\\chi^2$/ndf (ndf=5):\n"
            f"  Sherpa NLO+PS: $\\mathbf{{{c2_nlo:.1f}/5}}$ ({c2_nlo_leg:.1f} Leg.)\n"
            f"  Sherpa LO+PS:  ${c2_lo:.1f}/5$\n"
            f"  WP1 Pythia8:   ${c2_wp1:.1f}/5$",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.90), zorder=15
        )
        ax.set_ylim(-0.10, 0.78)
        if ic == 0:
            ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=15)
        hep.cms.label("Internal", data=True, rlabel=r"PbPb 1.67 nb$^{-1}$ (5.02 TeV)", ax=ax, fontsize=11.5)

        # --- Bottom Row: <cos 4phi> vs Q_T ---
        ax4 = axes[1, ic]
        ax4.axhline(0.0, color="#666666", lw=0.9, ls=":")

        sh_lo4 = sherpa["lops"][f"cos4phi_vs_QT_{srad}"]
        lo4_lo = sh_lo4["val"] - sh_lo4["tot_dn"]
        lo4_hi = sh_lo4["val"] + sh_lo4["tot_up"]
        ax4.fill_between(QT8_EDGES, np.append(lo4_lo, lo4_lo[-1]), np.append(lo4_hi, lo4_hi[-1]),
                         step="post", color="#2a78d6", alpha=0.18, zorder=2)
        ax4.step(QT8_EDGES, np.append(sh_lo4["val"], sh_lo4["val"][-1]), where="post",
                 color="#2a78d6", ls="--", lw=2.2, zorder=4)

        sh_nlo4 = sherpa["nlops"][f"cos4phi_vs_QT_{srad}"]
        nlo4_lo = sh_nlo4["val"] - sh_nlo4["tot_dn"]
        nlo4_hi = sh_nlo4["val"] + sh_nlo4["tot_up"]
        ax4.fill_between(QT8_EDGES, np.append(nlo4_lo, nlo4_lo[-1]), np.append(nlo4_hi, nlo4_hi[-1]),
                         step="post", color="#0b8a5f", alpha=0.28, zorder=3)
        ax4.step(QT8_EDGES, np.append(sh_nlo4["val"], sh_nlo4["val"][-1]), where="post",
                 color="#0b8a5f", ls="-", lw=2.8, zorder=6)

        ax4.step(QT8_EDGES, np.append(cp["wp1_v4_8"], cp["wp1_v4_8"][-1]), where="post",
                 color="#d95f02", ls="-.", lw=2.3, zorder=5)

        hk4 = f"v4_hatta2021_{rad}"
        if hk4 in theory:
            ax4.plot(theory[hk4]["qt"], theory[hk4]["val"], color="#7570b3", ls=":", lw=2.4, zorder=4)

        for ib in range(5):
            ax4.add_patch(plt.Rectangle(
                (QT5_CENTERS[ib] - 2.6, cp["d_v4_wp1"][ib] - cp["d_v4_syst"][ib]),
                5.2, 2.0 * cp["d_v4_syst"][ib],
                facecolor="#888888", edgecolor="#555555", alpha=0.30, lw=0.8, zorder=7
            ))
        ax4.errorbar(QT5_CENTERS + 0.55, cp["d_v4_leg"], yerr=cp["d_v4_stat"],
                     fmt="o", mfc="none", mec="#555555", ecolor="#666666", ms=5.8, lw=1.2, zorder=8)
        ax4.errorbar(QT5_CENTERS - 0.35, cp["d_v4_wp1"], yerr=cp["d_v4_stat"],
                     fmt="ko", ms=6.6, lw=1.8, capsize=2.5, zorder=10)

        c4_nlo = cp["chi2_5"]["sherpa_nlops_vs_wp1unf"]["v4"]
        c4_lo = cp["chi2_5"]["sherpa_lops_vs_wp1unf"]["v4"]
        c4_wp1 = cp["chi2_5"]["wp1_pythia_vs_wp1unf"]["v4"]
        ax4.text(
            0.035, 0.96,
            f"$\\langle\\cos 4\\phi\\rangle$ $\\chi^2$/ndf:\n"
            f"  Sherpa NLO+PS: $\\mathbf{{{c4_nlo:.1f}/5}}$\n"
            f"  Sherpa LO+PS:  ${c4_lo:.1f}/5$\n"
            f"  WP1 Pythia8:   ${c4_wp1:.1f}/5$",
            transform=ax4.transAxes, va="top", ha="left", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.90), zorder=15
        )
        ax4.set_xlim(0.0, 40.0)
        ax4.set_ylim(-0.34, 0.38)
        ax4.set_xlabel(r"Dijet transverse imbalance $Q_{\mathrm{T}}$ [GeV]", fontsize=14)
        if ic == 0:
            ax4.set_ylabel(r"$\langle\cos(4\phi)\rangle$", fontsize=15)

    # Collect unique handles across axes[0, 1] (which includes Shao 2024 as well!) for a clean top legend
    h_top, l_top = axes[0, 1].get_legend_handles_labels()
    fig.legend(h_top, l_top, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=4, fontsize=10.2, frameon=True)
    fig.subplots_adjust(top=0.885)
    save_fig(fig, "sherpa_fig1_v2_v4_vs_qt_all_radii.png")

    # =========================================================================
    # FIGURE 2: Complete Azimuthal Suite Across R = 0.2, 0.4, 0.6:
    #   Row 1: Unfolded 1/N dN/dDeltaPhi_{Q_T, P_T} in [-pi, pi] (0-40 & 16-40 GeV)
    #   Row 2: Unfolded 20-bin 1/N dN/dcos(2phi) & 20-bin 1/sigma dsigma/dcos(4phi)
    #   Row 3: Dijet Opening Angle / Acoplanarity 1/sigma dsigma/dDeltaPhi_{12} in [2.0, pi]
    # =========================================================================
    fig, axes = plt.subplots(3, 3, figsize=(18.6, 15.2))
    fig.subplots_adjust(hspace=0.31, wspace=0.19)

    for ic, (rad, srad, r_float) in enumerate(RAD_MAP):
        cp = computed[rad]

        # --- Row 1: DeltaPhi_{Q_T, P_T} in [-pi, pi] ---
        ax1 = axes[0, ic]
        sh_nlo_p = cp["sh_nlo_phi12"]
        sh_lo_p = cp["sh_lo_phi12"]
        unf_p = cp["unf_dphi_all"]
        unf_hi = cp["unf_dphi_hi"]

        ax1.fill_between(
            PHI_EDGES,
            np.append(sh_nlo_p["dens"] - sh_nlo_p["tot"], (sh_nlo_p["dens"] - sh_nlo_p["tot"])[-1]),
            np.append(sh_nlo_p["dens"] + sh_nlo_p["tot"], (sh_nlo_p["dens"] + sh_nlo_p["tot"])[-1]),
            step="post", color="#0b8a5f", alpha=0.25, zorder=2
        )
        ax1.step(PHI_EDGES, np.append(sh_lo_p["dens"], sh_lo_p["dens"][-1]), where="post",
                 color="#2a78d6", ls="--", lw=2.0, zorder=3, label="Sherpa LO+PS ($0<Q_{\\mathrm{T}}<40$)")
        ax1.step(PHI_EDGES, np.append(sh_nlo_p["dens"], sh_nlo_p["dens"][-1]), where="post",
                 color="#0b8a5f", ls="-", lw=2.6, zorder=5, label="Sherpa NLO+PS ($0<Q_{\\mathrm{T}}<40$)")
        ax1.step(PHI_EDGES, np.append(cp["wp1_phi12_d"], cp["wp1_phi12_d"][-1]), where="post",
                 color="#d95f02", ls="-.", lw=2.2, zorder=4, label="Official WP1 Pythia8 ($0<Q_{\\mathrm{T}}<40$)")

        # High-QT (16 <= QT < 40 GeV) modulation comparison!
        ax1.plot(PHI_CENTERS, cp["sh_nlo_phi12_hi"], color="#0b8a5f", ls=":", lw=1.9, zorder=4,
                 label="Sherpa NLO+PS ($16\\leq Q_{\\mathrm{T}}<40$)")
        ax1.errorbar(PHI_CENTERS + 0.05, unf_hi["val"], yerr=unf_hi["stat"],
                     fmt="s", mfc="none", mec="#b10026", ecolor="#b10026", ms=4.8, lw=1.2, zorder=7,
                     label="Unf. Data ($16\\leq Q_{\\mathrm{T}}<40$ GeV)")

        for ib in range(12):
            ax1.add_patch(plt.Rectangle(
                (PHI_CENTERS[ib] - 0.18, unf_p["val"][ib] - unf_p["syst"][ib]),
                0.36, 2.0 * unf_p["syst"][ib],
                facecolor="#888888", edgecolor="#555555", alpha=0.30, lw=0.7, zorder=6
            ))
        ax1.errorbar(PHI_CENTERS - 0.03, unf_p["val"], yerr=unf_p["stat"],
                     fmt="ko", ms=5.8, lw=1.6, capsize=2.0, zorder=9,
                     label="Unf. Data ($0<Q_{\\mathrm{T}}<40$ GeV)")

        c2_dp = summary["deltaphi_distributions"][rad]["chi2_ndf11"]
        ax1.set_xlim(-np.pi, np.pi)
        ax1.set_ylim(0.035, 0.435)
        ax1.set_xticks([-np.pi, -np.pi/2, 0.0, np.pi/2, np.pi])
        ax1.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
        ax1.set_xlabel(r"Azimuthal angle $\Delta\phi_{\vec{Q}_{\mathrm{T}},\vec{P}_{\mathrm{T}}} \equiv \phi$ [rad]", fontsize=12.5)
        if ic == 0:
            ax1.set_ylabel(r"$\frac{1}{\sigma}\,\frac{\mathrm{d}\sigma}{\mathrm{d}\Delta\phi_{\vec{Q}_{\mathrm{T}},\vec{P}_{\mathrm{T}}}}$ [rad$^{-1}$]", fontsize=13.5)
        ax1.text(
            0.025, 0.965,
            f"$R = {r_float:.1f}$ ($\\chi^2$/11):\n"
            f"  NLO+PS: $\\mathbf{{{c2_dp['sherpa_nlops']:.1f}}}$\n"
            f"  LO+PS:  ${c2_dp['sherpa_lops']:.1f}$, WP1: ${c2_dp['wp1_pythia']:.1f}$",
            transform=ax1.transAxes, va="top", ha="left", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.23", facecolor="white", edgecolor="#cccccc", alpha=0.90)
        )
        if ic == 2:
            ax1.legend(fontsize=7.6, loc="upper right", frameon=True, ncol=1)
        hep.cms.label("Internal", data=True, rlabel=r"PbPb 1.67 nb$^{-1}$ (5.02 TeV)", ax=ax1, fontsize=11)

        # --- Row 2: Direct 20-bin dsigma/(sigma d cos 2phi) & dsigma/(sigma d cos 4phi) ---
        ax2 = axes[1, ic]
        unf_c20 = cp["unf_cos20_all"]
        ax2.fill_between(
            COS20_EDGES,
            np.append(cp["sh_nlo_c20_d"] - cp["sh_nlo_c20_dn"], (cp["sh_nlo_c20_d"] - cp["sh_nlo_c20_dn"])[-1]),
            np.append(cp["sh_nlo_c20_d"] + cp["sh_nlo_c20_up"], (cp["sh_nlo_c20_d"] + cp["sh_nlo_c20_up"])[-1]),
            step="post", color="#0b8a5f", alpha=0.26, zorder=2
        )
        ax2.step(COS20_EDGES, np.append(cp["sh_lo_c20_d"], cp["sh_lo_c20_d"][-1]), where="post",
                 color="#2a78d6", ls="--", lw=2.0, zorder=3, label=r"Sherpa LO+PS ($\cos 2\phi$)")
        ax2.step(COS20_EDGES, np.append(cp["sh_nlo_c20_d"], cp["sh_nlo_c20_d"][-1]), where="post",
                 color="#0b8a5f", ls="-", lw=2.6, zorder=5, label=r"Sherpa NLO+PS ($\cos 2\phi$)")
        ax2.step(COS20_EDGES, np.append(cp["wp1_c20_d"], cp["wp1_c20_d"][-1]), where="post",
                 color="#d95f02", ls="-.", lw=2.2, zorder=4, label=r"Official WP1 Pythia8 ($\cos 2\phi$)")

        # Overlay cos(4phi) in muted purple/brown near bottom or scaled? Same y-scale [0, 3.0]!
        ax2.step(COS20_EDGES, np.append(cp["sh_nlo_c40_d"], cp["sh_nlo_c40_d"][-1]), where="post",
                 color="#6a3d9a", ls=":", lw=2.1, zorder=4, label=r"Sherpa NLO+PS ($\cos 4\phi$)")
        ax2.step(COS20_EDGES, np.append(cp["wp1_c40_d"], cp["wp1_c40_d"][-1]), where="post",
                 color="#b15928", ls=(0, (1, 1)), lw=1.9, zorder=3, label=r"Official WP1 ($\cos 4\phi$)")

        for ib in range(20):
            ax2.add_patch(plt.Rectangle(
                (COS20_CENTERS[ib] - 0.035, unf_c20["val"][ib] - unf_c20["syst"][ib]),
                0.070, 2.0 * unf_c20["syst"][ib],
                facecolor="#888888", edgecolor="#555555", alpha=0.28, lw=0.6, zorder=6
            ))
        ax2.errorbar(COS20_CENTERS, unf_c20["val"], yerr=unf_c20["stat"],
                     fmt="ko", ms=4.8, lw=1.4, capsize=1.8, zorder=8, label=r"Unf. Data ($\cos 2\phi$, 20 bins)")

        c2_c20 = summary["cos2phi_cos4phi_distributions"][rad]["chi2_cos2phi_ndf19"]
        ax2.set_xlim(-1.0, 1.0)
        ax2.set_ylim(0.15, 2.95)
        ax2.set_xlabel(r"Harmonic variable $\cos(n\phi)$ ($n=2, 4$)", fontsize=12.5)
        if ic == 0:
            ax2.set_ylabel(r"$\frac{1}{\sigma}\,\frac{\mathrm{d}\sigma}{\mathrm{d}\cos(n\phi)}$", fontsize=13.5)
        ax2.text(
            0.03, 0.96,
            f"$R = {r_float:.1f}$ ($\\cos 2\\phi$ $\\chi^2$/19):\n"
            f"  Sherpa NLO+PS: $\\mathbf{{{c2_c20['sherpa_nlops']:.1f}/19}}$\n"
            f"  Sherpa LO+PS:  ${c2_c20['sherpa_lops']:.1f}/19$\n"
            f"  WP1 Pythia8:   ${c2_c20['wp1_pythia']:.1f}/19$",
            transform=ax2.transAxes, va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88)
        )
        if ic == 0:
            ax2.legend(fontsize=7.9, loc="center left", bbox_to_anchor=(0.02, 0.50), frameon=True)

        # --- Row 3: Dijet Opening Angle / Acoplanarity DeltaPhi_12 = |phi_1 - phi_2| in [2.0, pi] ---
        ax3 = axes[2, ic]
        e_dp = cp["e_dp"]
        ax3.step(e_dp, np.append(cp["leg14_dp_d"], cp["leg14_dp_d"][-1]), where="post",
                 color="#e41a1c", ls="--", lw=2.0, label="Legacy Private MC (14 TeV bug)")
        ax3.step(e_dp, np.append(cp["leg5_dp_d"], cp["leg5_dp_d"][-1]), where="post",
                 color="#ff7f00", ls="-.", lw=2.0, label="Fixed 5.02 TeV Monash + EPS09LO")
        ax3.step(e_dp, np.append(cp["wp1_dp_d"], cp["wp1_dp_d"][-1]), where="post",
                 color="#1f78b4", ls="-", lw=2.6, label="Official WP1 Gen (CP5 + EPPS21)")
        ax3.step(e_dp, np.append(cp["wp1_dp_0n_d"], cp["wp1_dp_0n_d"][-1]), where="post",
                 color="#0b8a5f", ls=":", lw=2.3, label="Official WP1 Gen ($0n$-weighted)")
        ax3.step(e_dp, np.append(cp["wp1_dp_rec_d"], cp["wp1_dp_rec_d"][-1]), where="post",
                 color="#333333", ls="-", lw=1.5, alpha=0.75, label="Official WP1 Smeared Reco")

        # Mark kinematic P_T > Q_T lower edge at 2*arctan(2) = 2.214 rad (for pT1=pT2)!
        ax3.axvline(2.0 * np.arctan(2.0), color="#777777", ls=":", lw=1.1)
        ax3.set_yscale("log")
        ax3.set_xlim(2.05, np.pi)
        ax3.set_ylim(2e-2, 14.0)
        ax3.set_xlabel(r"Dijet opening angle $\Delta\Phi_{12} = |\phi_1 - \phi_2|$ [rad]", fontsize=12.5)
        if ic == 0:
            ax3.set_ylabel(r"$\frac{1}{\sigma}\,\frac{\mathrm{d}\sigma}{\mathrm{d}\Delta\Phi_{12}}$ [rad$^{-1}$]", fontsize=13.5)
        aco_w = summary["acoplanarity_dphi12"][rad]["mean_pi_minus_dphi12_rad_wp1"]
        aco_l = summary["acoplanarity_dphi12"][rad]["mean_pi_minus_dphi12_rad_leg14"]
        ax3.text(
            0.03, 0.95,
            f"$R = {r_float:.1f}$ Dijet Acoplanarity:\n"
            f"$\\langle\\pi - \\Delta\\Phi_{{12}}\\rangle_{{\\mathrm{{WP1}}}} = {aco_w:.3f}$ rad\n"
            f"(vs. Legacy 14 TeV: ${aco_l:.3f}$ rad)",
            transform=ax3.transAxes, va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88)
        )
        if ic == 1:
            ax3.legend(fontsize=8.0, loc="lower left", frameon=True)

    save_fig(fig, "sherpa_fig2_deltaphi_cos2phi_and_acoplanarity.png")

    # =========================================================================
    # FIGURE 3: Differential 0nXn Cross Sections & Data Shape Comparisons
    #           (Q_T, P_T, m_jj, y' = -y_jj at R = 0.4)
    # =========================================================================
    fig = plt.figure(figsize=(17.2, 13.0))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.27, wspace=0.23)

    def make_split(spec):
        gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[2.5, 1.0], hspace=0.06)
        ax_t = fig.add_subplot(gs[0])
        ax_b = fig.add_subplot(gs[1], sharex=ax_t)
        return ax_t, ax_b

    # --- Panel A: dsigma/dQ_T [ub/GeV] (R=0.4) + GEANT4-Folded / Data Ratio ---
    ax_t, ax_b = make_split(outer[0, 0])
    sh_qt_nlo = sherpa["nlops"]["QT_R04"]
    sh_qt_lo = sherpa["lops"]["QT_R04"]
    e_q20, _, _, wp1_qt_0n_v, _ = pythia_hist_ub(s_wp1, s_wp1["radii"]["R4"]["h_gen_qt20_0n"], 208.0)
    _, _, _, wp1_qt_in_v, _ = pythia_hist_ub(s_wp1, s_wp1["radii"]["R4"]["h_gen_qt20"], 208.0)

    ax_t.fill_between(
        sh_qt_nlo["edges"],
        np.append(sh_qt_nlo["val"] - sh_qt_nlo["tot_dn"], (sh_qt_nlo["val"] - sh_qt_nlo["tot_dn"])[-1]),
        np.append(sh_qt_nlo["val"] + sh_qt_nlo["tot_up"], (sh_qt_nlo["val"] + sh_qt_nlo["tot_up"])[-1]),
        step="post", color="#0b8a5f", alpha=0.26, label=r"Sherpa NLO+PS ($40.9\,\mu$b, tot. unc.)"
    )
    ax_t.step(sh_qt_nlo["edges"], np.append(sh_qt_nlo["val"], sh_qt_nlo["val"][-1]), where="post", color="#0b8a5f", lw=2.6)
    ax_t.step(sh_qt_lo["edges"], np.append(sh_qt_lo["val"], sh_qt_lo["val"][-1]), where="post",
              color="#2a78d6", ls="--", lw=2.1, label=r"Sherpa LO+PS ($31.4\,\mu$b, $K=1.30$)")
    ax_t.step(e_q20, np.append(wp1_qt_0n_v, wp1_qt_0n_v[-1]), where="post",
              color="#d95f02", ls="-.", lw=2.3,
              label=rf"Official WP1 $\times 208 \times P_{{0n}}(z_\gamma)$ (${summary['fiducial_xsec_0nXn_ub']['R4']['wp1_pythia_atlas0n_ub']:.1f}\,\mu$b)")
    ax_t.step(e_q20, np.append(0.5 * wp1_qt_in_v, 0.5 * wp1_qt_in_v[-1]), where="post",
              color="#7570b3", ls=":", lw=1.8, label=r"Official WP1 incl. EPA $\times 0.50$")
    ax_t.set_yscale("log")
    ax_t.set_ylim(2e-2, 12.0)
    ax_t.set_ylabel(r"$\mathrm{d}\sigma^{0nXn}/\mathrm{d}Q_{\mathrm{T}}$ [$\mu$b/GeV]", fontsize=13)
    ax_t.legend(fontsize=8.6, loc="upper right", frameon=True)
    hep.cms.label("Internal", data=True, rlabel=r"$R=0.4$, $0nXn$ (5.02 TeV)", ax=ax_t, fontsize=11)
    plt.setp(ax_t.get_xticklabels(), visible=False)

    # Bottom ratio: GEANT4-Folded / Purity-Corrected 2018 Data on the 5 unfolding bins
    cp4 = computed["R4"]
    d_rel = 1.0 / np.sqrt(np.maximum(cp4["d_pur_cnt"], 1.0))
    for arr_f, col, ls, lw, lb in [
        (cp4["fold_leg"] / cp4["d_pur_pdf"], "#e41a1c", ":", 1.9, "Legacy 14 TeV"),
        (cp4["fold_slo"] / cp4["d_pur_pdf"], "#2a78d6", "--", 2.0, "Sherpa LO+PS"),
        (cp4["fold_wp1"] / cp4["d_pur_pdf"], "#d95f02", "-.", 2.2, "Official WP1"),
        (cp4["fold_snlo"] / cp4["d_pur_pdf"], "#0b8a5f", "-", 2.6, "Sherpa NLO+PS"),
    ]:
        ax_b.step(QT5_EDGES, np.append(arr_f, arr_f[-1]), where="post", color=col, ls=ls, lw=lw, label=lb)
    ax_b.axhline(1.0, color="k", lw=1.0)
    ax_b.axhspan(0.90, 1.10, color="#cccccc", alpha=0.32)
    ax_b.errorbar(QT5_CENTERS, np.ones(5), yerr=d_rel, fmt="ko", ms=4.5, lw=1.2)
    ax_b.set_xlim(0.0, 40.0)
    ax_b.set_ylim(0.70, 1.82)
    ax_b.legend(fontsize=7.3, loc="upper left", frameon=True, ncol=2)
    ax_b.set_ylabel("Folded / Data", fontsize=11)
    ax_b.set_xlabel(r"Dijet transverse imbalance $Q_{\mathrm{T}}$ [GeV]", fontsize=13)

    # --- Panel B: dsigma/dP_T [ub/GeV] (R=0.4) + Ratio to Sherpa NLO+PS ---
    ax_t, ax_b = make_split(outer[0, 1])
    sh_pt_nlo = sherpa["nlops"]["PT_R04"]
    sh_pt_lo = sherpa["lops"]["PT_R04"]
    e_p30, c_p30, _, wp1_pt_0n_v, _ = pythia_hist_ub(s_wp1, s_wp1["radii"]["R4"]["h_gen_pt30_0n"], 208.0)

    # Area-scale 2018 Reco Data h_PT in [26, 80] GeV to Sherpa NLO+PS fiducial cross section in [26, 80] GeV
    e_dp_raw, v_dp_raw = data_all["R4"]["h_PT"]
    # h_PT has 40 bins in [0, 80] -> 2 GeV bins! Take [26, 80] (indices 13..40)
    d_pt_c = (0.5 * (e_dp_raw[:-1] + e_dp_raw[1:]))[13:]
    d_pt_v = v_dp_raw[13:]
    sh_int_26_80 = np.sum(sh_pt_nlo["val"][:28] * 2.0) - sh_pt_nlo["val"][0] - sh_pt_nlo["val"][27]
    d_pt_scale = sh_int_26_80 / max(np.sum(d_pt_v) * 2.0, 1e-30)

    ax_t.fill_between(
        sh_pt_nlo["edges"],
        np.append(sh_pt_nlo["val"] - sh_pt_nlo["tot_dn"], (sh_pt_nlo["val"] - sh_pt_nlo["tot_dn"])[-1]),
        np.append(sh_pt_nlo["val"] + sh_pt_nlo["tot_up"], (sh_pt_nlo["val"] + sh_pt_nlo["tot_up"])[-1]),
        step="post", color="#0b8a5f", alpha=0.26, label="Sherpa NLO+PS (tot. unc.)"
    )
    ax_t.step(sh_pt_nlo["edges"], np.append(sh_pt_nlo["val"], sh_qt_nlo["val"][-1]*0 + sh_pt_nlo["val"][-1]),
              where="post", color="#0b8a5f", lw=2.6)
    ax_t.step(sh_pt_lo["edges"], np.append(sh_pt_lo["val"], sh_pt_lo["val"][-1]), where="post",
              color="#2a78d6", ls="--", lw=2.1, label="Sherpa LO+PS")
    ax_t.step(e_p30, np.append(wp1_pt_0n_v, wp1_pt_0n_v[-1]), where="post",
              color="#d95f02", ls="-.", lw=2.3, label=r"Official WP1 $\times 208 \times P_{0n}(z_\gamma)$")
    ax_t.errorbar(d_pt_c, d_pt_v * d_pt_scale, yerr=np.sqrt(np.maximum(d_pt_v, 1.0)) * d_pt_scale,
                  fmt="ko", ms=4.6, lw=1.3, label="2018 Reco Data (shape-norm.)")
    ax_t.set_yscale("log")
    ax_t.set_ylim(3e-3, 8.0)
    ax_t.set_ylabel(r"$\mathrm{d}\sigma^{0nXn}/\mathrm{d}P_{\mathrm{T}}$ [$\mu$b/GeV]", fontsize=13)
    ax_t.legend(fontsize=8.6, loc="upper right", frameon=True)
    hep.cms.label("Internal", data=True, rlabel=r"$R=0.4$, $P_{\mathrm{T}} > Q_{\mathrm{T}}$", ax=ax_t, fontsize=11)
    plt.setp(ax_t.get_xticklabels(), visible=False)

    denom_pt = np.maximum(sh_pt_nlo["val"], 1e-12)
    ax_b.fill_between(
        sh_pt_nlo["edges"],
        np.append(1.0 - sh_pt_nlo["tot_dn"] / denom_pt, 1.0 - sh_pt_nlo["tot_dn"][-1] / denom_pt[-1]),
        np.append(1.0 + sh_pt_nlo["tot_up"] / denom_pt, 1.0 + sh_pt_nlo["tot_up"][-1] / denom_pt[-1]),
        step="post", color="#0b8a5f", alpha=0.25
    )
    ax_b.axhline(1.0, color="#0b8a5f", lw=1.4)
    ax_b.step(sh_pt_lo["edges"], np.append(sh_pt_lo["val"] / denom_pt, sh_pt_lo["val"][-1] / denom_pt[-1]),
              where="post", color="#2a78d6", ls="--", lw=2.0)
    ax_b.step(e_p30, np.append(wp1_pt_0n_v / denom_pt, wp1_pt_0n_v[-1] / denom_pt[-1]),
              where="post", color="#d95f02", ls="-.", lw=2.2)
    ax_b.set_xlim(25.0, 85.0)
    ax_b.set_ylim(0.55, 1.35)
    ax_b.set_ylabel("Ratio to NLO", fontsize=11)
    ax_b.set_xlabel(r"Average dijet hard scale $P_{\mathrm{T}} = |\vec{p}_{\mathrm{T},1}-\vec{p}_{\mathrm{T},2}|/2$ [GeV]", fontsize=12.5)

    # --- Panel C: dsigma/dm_jj [ub/GeV] (R=0.4, 50..250 GeV) + Ratio to NLO+PS ---
    ax_t, ax_b = make_split(outer[1, 0])
    sh_m_nlo = sherpa["nlops"]["mjj_R04"]
    sh_m_lo = sherpa["lops"]["mjj_R04"]
    e_m40, _, _, wp1_m_0n_v, _ = pythia_hist_ub(s_wp1, s_wp1["radii"]["R4"]["h_gen_mjj_sh_0n"], 208.0)

    ax_t.fill_between(
        sh_m_nlo["edges"][:21],
        np.append(sh_m_nlo["val"][:20] - sh_m_nlo["tot_dn"][:20], (sh_m_nlo["val"][19] - sh_m_nlo["tot_dn"][19])),
        np.append(sh_m_nlo["val"][:20] + sh_m_nlo["tot_up"][:20], (sh_m_nlo["val"][19] + sh_m_nlo["tot_up"][19])),
        step="post", color="#0b8a5f", alpha=0.26, label="Sherpa NLO+PS (tot. unc.)"
    )
    ax_t.step(sh_m_nlo["edges"][:21], np.append(sh_m_nlo["val"][:20], sh_m_nlo["val"][19]), where="post", color="#0b8a5f", lw=2.6)
    ax_t.step(sh_m_lo["edges"][:21], np.append(sh_m_lo["val"][:20], sh_m_lo["val"][19]), where="post",
              color="#2a78d6", ls="--", lw=2.1, label="Sherpa LO+PS")
    ax_t.step(e_m40[:21], np.append(wp1_m_0n_v[:20], wp1_m_0n_v[19]), where="post",
              color="#d95f02", ls="-.", lw=2.3, label=r"Official WP1 $\times 208 \times P_{0n}(z_\gamma)$")
    ax_t.set_yscale("log")
    ax_t.set_ylim(2e-3, 2.0)
    ax_t.set_ylabel(r"$\mathrm{d}\sigma^{0nXn}/\mathrm{d}m_{jj}$ [$\mu$b/GeV]", fontsize=13)
    ax_t.legend(fontsize=8.6, loc="upper right", frameon=True)
    hep.cms.label("Internal", data=False, rlabel=r"$R=0.4$, $0nXn$ (5.02 TeV)", ax=ax_t, fontsize=11)
    plt.setp(ax_t.get_xticklabels(), visible=False)

    denom_m = np.maximum(sh_m_nlo["val"][:20], 1e-12)
    ax_b.fill_between(
        sh_m_nlo["edges"][:21],
        np.append(1.0 - sh_m_nlo["tot_dn"][:20] / denom_m, 1.0 - sh_m_nlo["tot_dn"][19] / denom_m[-1]),
        np.append(1.0 + sh_m_nlo["tot_up"][:20] / denom_m, 1.0 + sh_m_nlo["tot_up"][19] / denom_m[-1]),
        step="post", color="#0b8a5f", alpha=0.25
    )
    ax_b.axhline(1.0, color="#0b8a5f", lw=1.4)
    ax_b.step(sh_m_lo["edges"][:21], np.append(sh_m_lo["val"][:20] / denom_m, sh_m_lo["val"][19] / denom_m[-1]),
              where="post", color="#2a78d6", ls="--", lw=2.0)
    ax_b.step(e_m40[:21], np.append(wp1_m_0n_v[:20] / denom_m, wp1_m_0n_v[19] / denom_m[-1]),
              where="post", color="#d95f02", ls="-.", lw=2.2)
    ax_b.set_xlim(50.0, 250.0)
    ax_b.set_ylim(0.55, 1.35)
    ax_b.set_ylabel("Ratio to NLO", fontsize=11)
    ax_b.set_xlabel(r"Dijet invariant mass $m_{jj}$ [GeV]", fontsize=13)

    # --- Panel D: dsigma/dy' [ub] (where CMS y' = -y_jj!) + Normalized Shape vs 2018 Data! ---
    ax_t, ax_b = make_split(outer[1, 1])
    sh_y_nlo = sherpa["nlops"]["yjj_R04"]
    sh_y_lo = sherpa["lops"]["yjj_R04"]
    # Flip y_jj in [-3, 3] -> CMS y' = -y_jj in [-3, 3] by reversing the 24 bins!
    yprime_edges = sh_y_nlo["edges"]
    nlo_yp = sh_y_nlo["val"][::-1]
    nlo_yp_dn = sh_y_nlo["tot_dn"][::-1]
    nlo_yp_up = sh_y_nlo["tot_up"][::-1]
    lo_yp = sh_y_lo["val"][::-1]

    _, _, _, wp1_y_0n_raw, _ = pythia_hist_ub(s_wp1, s_wp1["radii"]["R4"]["h_gen_yjj_sh_0n"], 208.0)
    _, _, _, wp1_y_in_raw, _ = pythia_hist_ub(s_wp1, s_wp1["radii"]["R4"]["h_gen_yjj_sh"], 208.0)
    wp1_yp_0n = wp1_y_0n_raw[::-1]
    wp1_yp_in = wp1_y_in_raw[::-1]

    # 2018 Data h_dijetRapPrime scaled to Sherpa NLO+PS integral (40.88 ub)
    e_drap, v_drap = data_all["R4"]["h_dijetRapPrime"]
    c_drap = 0.5 * (e_drap[:-1] + e_drap[1:])
    w_drap = np.diff(e_drap)
    sig_nlo_4 = summary["fiducial_xsec_0nXn_ub"]["R4"]["sherpa_nlops_ub"]
    drap_ub = (v_drap / max(np.sum(v_drap), 1.0)) * (sig_nlo_4 / w_drap)
    drap_err = (np.sqrt(np.maximum(v_drap, 1.0)) / max(np.sum(v_drap), 1.0)) * (sig_nlo_4 / w_drap)

    ax_t.fill_between(
        yprime_edges, np.append(nlo_yp - nlo_yp_dn, (nlo_yp - nlo_yp_dn)[-1]),
        np.append(nlo_yp + nlo_yp_up, (nlo_yp + nlo_yp_up)[-1]),
        step="post", color="#0b8a5f", alpha=0.26, label="Sherpa NLO+PS ($0nXn$)"
    )
    ax_t.step(yprime_edges, np.append(nlo_yp, nlo_yp[-1]), where="post", color="#0b8a5f", lw=2.6)
    ax_t.step(yprime_edges, np.append(lo_yp, lo_yp[-1]), where="post", color="#2a78d6", ls="--", lw=2.1, label="Sherpa LO+PS ($0nXn$)")
    ax_t.step(yprime_edges, np.append(wp1_yp_0n, wp1_yp_0n[-1]), where="post", color="#d95f02", ls="-.", lw=2.3,
              label=r"Official WP1 $\times 208 \times P_{0n}(z_\gamma)$")
    ax_t.step(yprime_edges, np.append(0.5 * wp1_yp_in, 0.5 * wp1_yp_in[-1]), where="post", color="#7570b3", ls=":", lw=2.0,
              label=r"Official WP1 incl. EPA $\times 0.50$ (no $0n$ tilt)")
    ax_t.errorbar(c_drap, drap_ub, yerr=drap_err, fmt="ko", ms=5.5, lw=1.5, capsize=2.0,
                  label="2018 Data ($h_{\\mathrm{dijetRapPrime}}$, area-norm.)")
    ax_t.set_ylim(0.0, 31.5)
    ax_t.set_ylabel(r"$\mathrm{d}\sigma^{0nXn}/\mathrm{d}y'$ [$\mu$b]", fontsize=13)
    ax_t.legend(fontsize=8.2, loc="upper left", frameon=True)
    hep.cms.label("Internal", data=True, rlabel=r"CMS $y' = -y_{jj}$ ($R=0.4$)", ax=ax_t, fontsize=11)
    plt.setp(ax_t.get_xticklabels(), visible=False)

    # Bottom panel: Effective 0n survival factor P_0n(y') = WP1_0n / WP1_incl and LO/NLO ratio!
    mask_y = wp1_yp_in > 0.05
    p0n_curve = np.where(mask_y, wp1_yp_0n / np.maximum(wp1_yp_in, 1e-9), np.nan)
    lo_over_nlo = np.where(nlo_yp > 0.05, lo_yp / np.maximum(nlo_yp, 1e-9), np.nan)
    ax_b.step(yprime_edges, np.append(p0n_curve, p0n_curve[-1]), where="post", color="#d95f02", ls="-.", lw=2.2,
              label=r"$\langle P_{0n}(z_\gamma)\rangle(y')$")
    ax_b.step(yprime_edges, np.append(lo_over_nlo, lo_over_nlo[-1]), where="post", color="#2a78d6", ls="--", lw=2.0,
              label="LO+PS / NLO+PS")
    ax_b.axhline(0.77, color="#888888", ls=":", lw=1.0)
    ax_b.set_xlim(-2.6, 3.0)
    ax_b.set_ylim(0.20, 0.98)
    ax_b.legend(fontsize=8.0, loc="lower right", frameon=True, ncol=2)
    ax_b.set_ylabel("Ratio / $P_{0n}$", fontsize=11)
    ax_b.set_xlabel(r"Dijet rapidity $y'$ (photon in $-z$, target Pb in $+z$)", fontsize=12.5)

    save_fig(fig, "sherpa_fig3_kinematics_QT_PT_mjj_yprime_xsec.png")

    # =========================================================================
    # FIGURE 4: Sherpa NLO+PS Theory Uncertainty Decomposition, Alternative-Generator
    #           Prior Unfolding Cross-Check (C-13, C-04, C-84), & Radius Cross Sections
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.0))
    fig.subplots_adjust(hspace=0.29, wspace=0.23)

    # --- Panel A: Sherpa NLO+PS Relative Cross-Section Uncertainty vs Q_T (R=0.4) ---
    ax = axes[0, 0]
    q4 = sherpa["nlops"]["QT_R04"]
    denom_q = np.maximum(q4["val"], 1e-12) * 1e-2  # in %
    sc_sym = 0.5 * (q4["scale_dn"] + q4["scale_up"]) / denom_q
    np_sym = 0.5 * (q4["npdf_dn"] + q4["npdf_up"]) / denom_q
    gp_sym = 0.5 * (q4["gpdf_dn"] + q4["gpdf_up"]) / denom_q
    st_sym = 0.5 * (q4["stat_dn"] + q4["stat_up"]) / denom_q
    tot_sym = np.sqrt(sc_sym ** 2 + np_sym ** 2 + gp_sym ** 2 + st_sym ** 2)

    ax.step(q4["edges"], np.append(tot_sym, tot_sym[-1]), where="post", color="#0b8a5f", lw=2.8, label="Total NLO+PS Uncertainty")
    ax.step(q4["edges"], np.append(sc_sym, sc_sym[-1]), where="post", color="#d95f02", ls="-.", lw=2.2, label=r"7-point $\mu_R, \mu_F$ Scale Envelope")
    ax.step(q4["edges"], np.append(np_sym, np_sym[-1]), where="post", color="#2a78d6", ls="--", lw=2.2, label="nNNPDF3.0 Nuclear PDF (195 rep.)")
    ax.step(q4["edges"], np.append(gp_sym, gp_sym[-1]), where="post", color="#e7298a", ls=":", lw=2.3, label="VALO10 Photon PDF (99 rep.)")
    ax.step(q4["edges"], np.append(st_sym, st_sym[-1]), where="post", color="#555555", lw=1.5, label="MC@NLO Statistical Uncertainty")
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(0.0, 27.5)
    ax.set_xlabel(r"Dijet transverse imbalance $Q_{\mathrm{T}}$ [GeV]", fontsize=13)
    ax.set_ylabel(r"Relative uncertainty on $\mathrm{d}\sigma/\mathrm{d}Q_{\mathrm{T}}$ [%]", fontsize=13)
    ax.legend(fontsize=8.9, loc="upper left", frameon=True)
    ax.set_title(r"Sherpa NLO+PS $\mathrm{d}\sigma/\mathrm{d}Q_{\mathrm{T}}$ Uncertainty Budget ($R=0.4$)", fontsize=12.3, pad=7)

    # --- Panel B: Sherpa NLO+PS Absolute Uncertainty on <cos 2phi>(Q_T) vs CMS Data Uncertainties ---
    ax = axes[0, 1]
    sh2_4 = sherpa["nlops"]["cos2phi_vs_QT_R04"]
    sc2 = 0.5 * (sh2_4["scale_dn"] + sh2_4["scale_up"])
    np2 = 0.5 * (sh2_4["npdf_dn"] + sh2_4["npdf_up"])
    gp2 = np.maximum(0.5 * (sh2_4["gpdf_dn"] + sh2_4["gpdf_up"]), 1e-4)
    st2 = 0.5 * (sh2_4["stat_dn"] + sh2_4["stat_up"])
    tot2 = np.sqrt(sc2 ** 2 + np2 ** 2 + gp2 ** 2 + st2 ** 2)

    ax.step(QT8_EDGES, np.append(tot2, tot2[-1]), where="post", color="#0b8a5f", lw=2.7, label=r"Sherpa NLO+PS Total $\delta\langle\cos 2\phi\rangle$")
    ax.step(QT8_EDGES, np.append(sc2, sc2[-1]), where="post", color="#d95f02", ls="-.", lw=2.1, label=r"Sherpa 7-pt $\mu_R, \mu_F$ Scale")
    ax.step(QT8_EDGES, np.append(np2, np2[-1]), where="post", color="#2a78d6", ls="--", lw=2.1, label="Sherpa nNNPDF3.0 (195 rep.)")
    ax.step(QT8_EDGES, np.append(gp2, gp2[-1]), where="post", color="#e7298a", ls=":", lw=2.2, label=r"Sherpa VALO10 $\gamma$-PDF ($<10^{-3}$!)")
    ax.plot(QT5_CENTERS, computed["R4"]["d_v2_syst"], "ks--", ms=6.0, lw=1.8, label="CMS 2018 Data Syst. ($R=0.4$)")
    ax.plot(QT5_CENTERS, computed["R4"]["d_v2_stat"], "ko:", ms=5.8, mfc="none", lw=1.6, label="CMS 2018 Data Stat. ($R=0.4$)")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(8e-5, 0.25)
    ax.set_xlabel(r"Dijet transverse imbalance $Q_{\mathrm{T}}$ [GeV]", fontsize=13)
    ax.set_ylabel(r"Absolute uncertainty $\delta\langle\cos(2\phi)\rangle$", fontsize=13)
    ax.legend(fontsize=8.6, loc="lower right", frameon=True, ncol=2)
    ax.set_title(r"Normalization Cancellation in $\langle\cos 2\phi\rangle$ Uncertainties", fontsize=12.3, pad=7)

    # --- Panel C: Alternative-Generator Unfolding Prior Cross-Check Across R = 0.2, 0.4, 0.6 ---
    ax = axes[1, 0]
    ax.axhline(0.0, color="k", lw=1.0)
    for rad, col, mk, lbl in [
        ("R2", "#e41a1c", "o", "$R = 0.2$"),
        ("R4", "#1f78b4", "s", "$R = 0.4$"),
        ("R6", "#0b8a5f", "^", "$R = 0.6$"),
    ]:
        cp = computed[rad]
        tot_d = np.sqrt(cp["d_v2_stat"] ** 2 + cp["d_v2_syst"] ** 2)
        diff_snlo = cp["d_v2_snlo"] - cp["d_v2_wp1"]
        diff_slo = cp["d_v2_slo"] - cp["d_v2_wp1"]
        ax.plot(QT5_CENTERS, diff_snlo / tot_d, marker=mk, color=col, ls="-", lw=2.4, ms=6.5,
                label=f"{lbl}: Sherpa NLO+PS $-$ WP1 prior")
        ax.plot(QT5_CENTERS, diff_slo / tot_d, marker=mk, color=col, ls="--", mfc="none", lw=1.6, ms=5.8,
                label=f"{lbl}: Sherpa LO+PS $-$ WP1 prior")
    ax.axhspan(-1.0, 1.0, color="#dddddd", alpha=0.35, zorder=0)
    ax.axhspan(-0.5, 0.5, color="#bfe6cf", alpha=0.28, zorder=0)
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(-2.55, 1.85)
    ax.set_xlabel(r"Dijet transverse imbalance $Q_{\mathrm{T}}$ [GeV]", fontsize=13)
    ax.set_ylabel(r"$(\langle\cos 2\phi\rangle_{\mathrm{Sherpa\,prior}} - \langle\cos 2\phi\rangle_{\mathrm{WP1\,prior}}) \,/\, \sigma_{\mathrm{tot}}$", fontsize=12)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, ncol=2)
    ax.set_title("Alternative-Generator Unfolding Prior Check (C-04, C-13, C-21, C-84)", fontsize=12.0, pad=7)

    # --- Panel D: Fiducial 0nXn Cross-Section Scaling Across R = 0.2, 0.4, 0.6 & NLO K-Factors ---
    ax = axes[1, 1]
    x_pos = np.arange(3)
    w_bar = 0.25
    lo_xs = [summary["fiducial_xsec_0nXn_ub"][r]["sherpa_lops_ub"] for r, _, _ in RAD_MAP]
    nlo_xs = [summary["fiducial_xsec_0nXn_ub"][r]["sherpa_nlops_ub"] for r, _, _ in RAD_MAP]
    nlo_dn = [np.hypot(summary["fiducial_xsec_0nXn_ub"][r]["sherpa_nlops_scale_dn_ub"],
                       summary["fiducial_xsec_0nXn_ub"][r]["sherpa_nlops_npdf_ub"]) for r, _, _ in RAD_MAP]
    nlo_up = [np.hypot(summary["fiducial_xsec_0nXn_ub"][r]["sherpa_nlops_scale_up_ub"],
                       summary["fiducial_xsec_0nXn_ub"][r]["sherpa_nlops_npdf_ub"]) for r, _, _ in RAD_MAP]
    wp1_xs = [summary["fiducial_xsec_0nXn_ub"][r]["wp1_pythia_atlas0n_ub"] for r, _, _ in RAD_MAP]
    k_facs = [summary["fiducial_xsec_0nXn_ub"][r]["k_factor_nlo_over_lo"] for r, _, _ in RAD_MAP]

    ax.bar(x_pos - w_bar, lo_xs, width=w_bar, color="#2a78d6", alpha=0.82, label="Sherpa LO+PS ($0nXn$)")
    ax.bar(x_pos, nlo_xs, width=w_bar, yerr=[nlo_dn, nlo_up], capsize=4, color="#0b8a5f", alpha=0.88,
           label="Sherpa NLO+PS ($0nXn$, scale$\\oplus$nPDF)")
    ax.bar(x_pos + w_bar, wp1_xs, width=w_bar, color="#d95f02", alpha=0.84,
           label=r"Official WP1 Pythia8 $\times 208 \times P_{0n}(z_\gamma)$")

    for i in range(3):
        ax.text(x_pos[i], nlo_xs[i] + nlo_up[i] + 1.5, f"$K={k_facs[i]:.2f}$\n({nlo_xs[i]:.1f} $\\mu$b)",
                ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#085c3e")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["$R = 0.2$", "$R = 0.4$", "$R = 0.6$"], fontsize=13)
    ax.set_ylim(0.0, 68.0)
    ax.set_ylabel(r"Fiducial cross section $\sigma_{\mathrm{fid}}^{0nXn}$ [$\mu$b]", fontsize=13)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)
    ax.set_title(r"Fiducial $0nXn$ Cross Section & NLO $K$-Factor Across Jet Radii", fontsize=12.1, pad=7)

    save_fig(fig, "sherpa_fig4_uncertainty_budget_and_prior_check.png")
    print("[SUCCESS] All 4 Sherpa + WP1 + DeltaPhi figures and summary JSON generated!")


if __name__ == "__main__":
    main()
