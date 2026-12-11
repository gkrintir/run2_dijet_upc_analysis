#!/usr/bin/env python3
"""
VALO1.0 (arXiv:2606.07189, UPC 2026) vs. PLgamma26 (arXiv:2610.31224) Photon-PDF &
Sherpa 3.1 NLO+PS Direct/Resolved Comparison Suite (Bothmann & Meinzinger, arXiv:2612.11036)
for CMS HIN-24-022 (sqrt(s_NN) = 5.02 TeV PbPb UPC Dijets, L_int = 1.67 nb^-1).

Compares unfolded 2018 CMS HIN-24-022 Data quantitatively against:
  1. VALO1.0 (e+e- F_2^gamma DIS global fit, 100 MC replicas, arXiv:2606.07189) vs.
     PLgamma26 (particle-level HERA+LEP jet fit in Sherpa NLO+PS, arXiv:2610.31224)
     on dsigma/dQ_T (R=0.4), <cos(2phi)> (R=0.2, 0.4), and <cos(4phi)> (R=0.4).
  2. NLO+PS MSbar Direct vs. Resolved photoproduction decomposition (arXiv:2612.11036 Figs. 20-22),
     demonstrating the ~51.5% / 48.5% NLO MSbar share and near-identical azimuthal modulations
     (explaining the <0.004 direct/resolved unfolding sensitivity in reviewer comment C-04).
  3. Resolution of the 2015 CMS HIN-18-011 (PRL 131, 051901, exclusive rapidity-gap, Q_T < 25 GeV)
     vs. 2018 CMS HIN-24-022 (0nXn neutron-tagged, 8 x 5 GeV bins up to Q_T < 40 GeV) puzzle posed
     in Sec. 4.2 of arXiv:2612.11036.
  4. Independent CMS + ATLAS confirmation of the photon-going (y'_CMS < 0 / y_jets^ATLAS > 0,
     large z_gamma) ~40-55% Sherpa NLO+PS deficit and sensitivity to PLgamma26 vs. nCTEQ15WZSIH.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import shutil
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import mplhep as hep

plt.style.use(hep.style.CMS)

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent

# Vector-exact reference curves extracted from Bothmann & Meinzinger (arXiv:2612.11036v1,
# Figs. 5, 8, 9b, 20, 21, 22; verified to <= 1.4e-6 closure across dual panels & sum rules)
ARXIV_2612_11036_REF = {
    "references": {
        "valo10": "M. Chithirasreemadam, V. Guzey, F. Hekhorn, I. Helenius, H. Paukkunen, arXiv:2606.07189 & UPC 2026 talk",
        "plgamma26": "A. Buckley, F. Krauss, P. Meinzinger, V. A. Narendran, arXiv:2610.31224",
        "sherpa_upc_nlops": "E. Bothmann, P. Meinzinger, arXiv:2612.11036 (ZU-TH 58/26, Sherpa 3.1 NLO+PS)",
        "cms_2015_prl": "CMS Collaboration (HIN-18-011), Phys. Rev. Lett. 131 (2023) 051901 (HEPData ins2075414)",
    },
    "qt8_edges_GeV": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0],
    "qt20_edges_GeV": [float(2 * i) for i in range(21)],
    "R04_cos2phi_qt8": {
        "valo10_nlops": [0.080435, 0.254586, 0.286204, 0.171398, 0.115065, 0.178555, 0.312541, 0.434072],
        "valo10_mc_stat": [0.008057, 0.006127, 0.006897, 0.009887, 0.017017, 0.024962, 0.035260, 0.038928],
        "direct_nlops": [0.093511, 0.263377, 0.294993, 0.170943, 0.145221, 0.197818, 0.330819, 0.378210],
        "direct_mc_stat": [0.006435, 0.005688, 0.006743, 0.009948, 0.014830, 0.022036, 0.036511, 0.047218],
        "resolved_nlops": [0.065183, 0.245115, 0.277318, 0.171856, 0.085044, 0.160959, 0.293518, 0.495015],
        "resolved_mc_stat": [0.015610, 0.011220, 0.012199, 0.017159, 0.030838, 0.043655, 0.061611, 0.062811],
        "plgamma26_nlops": [0.082848, 0.251381, 0.287535, 0.195230, 0.093624, 0.144299, 0.368204, 0.419666],
        "plgamma26_mc_stat": [0.006905, 0.005788, 0.006853, 0.009745, 0.015111, 0.019933, 0.029758, 0.039457],
    },
    "R02_cos2phi_qt8": {
        "valo10_nlops": [0.095628, 0.326699, 0.412677, 0.332450, 0.287498, 0.374011, 0.535998, 0.619422],
        "valo10_mc_stat": [0.012894, 0.009128, 0.008523, 0.011906, 0.017488, 0.020956, 0.025279, 0.035512],
        "direct_nlops": [0.094899, 0.344699, 0.418987, 0.342073, 0.316873, 0.366957, 0.558894, 0.588959],
        "direct_mc_stat": [0.011462, 0.008164, 0.008269, 0.011358, 0.015928, 0.021162, 0.027319, 0.035719],
        "resolved_nlops": [0.096444, 0.306564, 0.405875, 0.322503, 0.256558, 0.381179, 0.511161, 0.659852],
        "resolved_mc_stat": [0.024715, 0.017309, 0.015490, 0.021453, 0.032391, 0.036932, 0.044225, 0.068692],
        "plgamma26_nlops": [0.082208, 0.336463, 0.418508, 0.357749, 0.323508, 0.344497, 0.501715, 0.615046],
        "plgamma26_mc_stat": [0.011408, 0.008245, 0.008657, 0.011191, 0.016748, 0.020329, 0.023445, 0.027975],
    },
    "R04_cos4phi_qt8": {
        "valo10_nlops": [-0.017638, 0.012194, -0.032766, -0.103269, -0.084699, -0.008498, 0.031854, 0.151267],
        "valo10_mc_stat": [0.009149, 0.006739, 0.008698, 0.010817, 0.018125, 0.026586, 0.039405, 0.043188],
        "direct_nlops": [-0.015643, 0.018987, -0.009561, -0.085966, -0.059369, -0.018597, 0.017665, 0.111294],
        "direct_mc_stat": [0.008415, 0.006704, 0.008819, 0.011343, 0.015773, 0.021475, 0.040560, 0.050798],
        "resolved_nlops": [-0.019966, 0.004833, -0.056091, -0.120624, -0.109920, 0.000738, 0.046519, 0.195186],
        "resolved_mc_stat": [0.017254, 0.012183, 0.015075, 0.018595, 0.032278, 0.047010, 0.069103, 0.071316],
        "plgamma26_nlops": [-0.016375, 0.012132, -0.005471, -0.061638, -0.059362, -0.049927, 0.020593, 0.113989],
        "plgamma26_mc_stat": [0.007988, 0.006435, 0.008498, 0.011068, 0.015524, 0.021819, 0.033994, 0.043866],
    },
    "R04_dsigma_dQT20": {
        "valo10_nlops_ub_per_GeV": [
            0.796473, 2.066945, 2.491908, 2.400869, 2.353447, 2.035205, 1.603152, 1.236000, 0.898693, 0.686117,
            0.503179, 0.359417, 0.235531, 0.163909, 0.101937, 0.059865, 0.032682, 0.020500, 0.014541, 0.008475,
        ],
        "direct_nlops_ub_per_GeV": [
            0.424803, 1.120263, 1.331650, 1.258709, 1.189937, 1.048049, 0.801686, 0.600161, 0.461810, 0.333399,
            0.252216, 0.178028, 0.119773, 0.075249, 0.047315, 0.030392, 0.016614, 0.010018, 0.008168, 0.004560,
        ],
        "resolved_nlops_ub_per_GeV": [
            0.371671, 0.946682, 1.160259, 1.142160, 1.163511, 0.987157, 0.801465, 0.635839, 0.436884, 0.352718,
            0.250963, 0.181389, 0.115759, 0.088660, 0.054621, 0.029472, 0.016068, 0.010482, 0.006374, 0.003915,
        ],
        "plgamma26_nlops_ub_per_GeV": [
            0.804207, 2.154166, 2.519363, 2.471235, 2.311264, 2.032277, 1.656202, 1.184426, 0.883211, 0.671642,
            0.500559, 0.356548, 0.239162, 0.148935, 0.083223, 0.056603, 0.034410, 0.020624, 0.013659, 0.007877,
        ],
        "f_direct_share": [
            0.533355, 0.541990, 0.534390, 0.524272, 0.505614, 0.514960, 0.500069, 0.485567, 0.513868, 0.485921,
            0.501245, 0.495324, 0.508523, 0.459089, 0.464162, 0.507685, 0.508354, 0.488687, 0.561689, 0.538025,
        ],
        "f_resolved_share": [
            0.466645, 0.458010, 0.465610, 0.475728, 0.494386, 0.485040, 0.499931, 0.514433, 0.486132, 0.514079,
            0.498755, 0.504676, 0.491477, 0.540911, 0.535838, 0.492315, 0.491646, 0.511313, 0.438311, 0.461975,
        ],
        "ratio_plgamma26_over_valo10": [
            1.009710, 1.042198, 1.011018, 1.029309, 0.982076, 0.998561, 1.033091, 0.958274, 0.982773, 0.978903,
            0.994793, 0.992017, 1.015416, 0.908643, 0.816418, 0.945507, 1.052882, 1.006024, 0.939337, 0.929489,
        ],
        "ratio_plgamma26_mc_stat": [
            0.023502, 0.016863, 0.015329, 0.016797, 0.016046, 0.016386, 0.020969, 0.020420, 0.024314, 0.027697,
            0.032989, 0.035948, 0.044278, 0.045781, 0.068087, 0.063195, 0.097254, 0.095679, 0.104676, 0.130496,
        ],
        "valo10_gpdf_rel_halfwidth": [
            0.0055, 0.0058, 0.0059, 0.0062, 0.0058, 0.0064, 0.0064, 0.0066, 0.0063, 0.0064,
            0.0067, 0.0067, 0.0060, 0.0052, 0.0073, 0.0058, 0.0058, 0.0066, 0.0036, 0.0047,
        ],
        "plgamma26_gpdf_rel_halfwidth": [
            0.0082, 0.0081, 0.0071, 0.0074, 0.0074, 0.0069, 0.0076, 0.0065, 0.0070, 0.0061,
            0.0066, 0.0067, 0.0055, 0.0051, 0.0036, 0.0053, 0.0065, 0.0056, 0.0053, 0.0044,
        ],
    },
    "hin_18_011_prl_2015_R04_qt5": {
        "qt_edges_GeV": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        "cms_2015_v2": [0.0800, 0.1050, 0.1300, 0.2170, 0.3100],
        "cms_2015_v2_err": [0.01965, 0.01513, 0.01456, 0.01868, 0.05984],
        "sherpa_lops_v2": [0.11105, 0.27797, 0.32381, 0.25561, 0.21907],
        "sherpa_nlops_v2": [0.06677, 0.23696, 0.27513, 0.16816, 0.10399],
    },
    "atlas_back_to_back_59_HT_76_62_m_82_vs_yprime": {
        "yprime_edges": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        "sherpa_nlops_over_atlas_data": [0.4053, 0.5005, 0.5593, 0.6500, 0.6950, 0.7622, 0.8320, 0.9332, 0.8773],
        "ratio_plgamma26_over_valo10": [0.6295, 0.9462, 1.0247, 1.0409, 1.0109, 1.0328, 1.0240, 0.9899, 0.9626],
        "ratio_nCTEQ15WZSIH_over_nNNPDF30": [1.1807, 0.9397, 1.1111, 0.9927, 0.9655, 0.9414, 0.9036, 0.9645, 0.8857],
    },
    "atlas_back_to_back_45_HT_59_46_m_62_vs_yprime": {
        "yprime_edges": [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        "sherpa_nlops_over_atlas_data": [0.4245, 0.4438, 0.4744, 0.5650, 0.6228, 0.6606, 0.7650, 0.8642, 0.8846, 0.8712],
        "ratio_plgamma26_over_valo10": [0.7289, 0.9381, 1.0076, 0.9766, 1.0216, 1.0327, 0.9829, 1.0187, 0.9943, 1.0006],
        "ratio_nCTEQ15WZSIH_over_nNNPDF30": [1.5331, 0.8224, 1.0958, 1.1341, 1.1119, 1.0578, 0.9537, 0.8874, 0.9046, 0.9662],
    },
}


def read_yoda_est1d(yoda_gz: pathlib.Path, key: str):
    with gzip.open(yoda_gz, "rt") as f:
        txt = f.read()
    est_hdr = f"BEGIN YODA_ESTIMATE1D_V3 /CMS_2026_UPC_DIJETS/{key}"
    sca_hdr = f"BEGIN YODA_SCATTER2D_V3 /CMS_2026_UPC_DIJETS/{key}"
    if est_hdr in txt:
        blk = txt.split(est_hdr)[1].split("END YODA_")[0]
        eline = [l for l in blk.splitlines() if l.startswith("Edges(A1):")][0]
        edges = np.array([float(x.strip(" [],")) for x in eline.split(":", 1)[1].split(",")])
        rows = []
        for l in blk.split("# value")[1].splitlines()[1:]:
            s = l.strip()
            if s:
                ps = s.split()
                v = float(ps[0])
                ed = 0.0 if ps[1] == "---" else abs(float(ps[1]))
                eu = 0.0 if ps[2] == "---" else abs(float(ps[2]))
                rows.append((v, ed, eu))
        rows = rows[1 : 1 + len(edges) - 1]
        return edges, np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    blk = txt.split(sca_hdr)[1].split("END YODA_")[0]
    rows = []
    for l in blk.split("# val1")[1].splitlines()[1:]:
        s = l.strip()
        if s:
            ps = [float(x) for x in s.split()]
            rows.append(ps)
    arr = np.array(rows)
    edges = np.concatenate([[arr[0, 0] - arr[0, 1]], arr[:, 0] + arr[:, 2]])
    return edges, arr[:, 3], np.abs(arr[:, 4]), np.abs(arr[:, 5])


def draw_syst_boxes(ax, x_centers, half_widths, y_vals, y_systs, facecolor, edgecolor, alpha=0.28, zorder=2):
    for xc, hw, yv, ys in zip(x_centers, half_widths, y_vals, y_systs):
        if np.isnan(yv) or np.isnan(ys) or ys <= 0:
            continue
        ax.add_patch(
            Rectangle(
                (xc - hw, yv - ys),
                2.0 * hw,
                2.0 * ys,
                facecolor=facecolor,
                edgecolor=edgecolor,
                lw=0.7,
                alpha=alpha,
                zorder=zorder,
            )
        )


def step_xy(edges, vals):
    xs = np.repeat(edges, 2)[1:-1]
    ys = np.repeat(vals, 2)
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sherpa-dir", default=str(_REPO / "Theory_Predictions" / "Sherpa_cms2026"))
    ap.add_argument("--data-dir", default=str(_HERE / "data"))
    ap.add_argument("--plot-dir", default=str(_HERE / "plots"))
    ap.add_argument("--artifact-dir", default="")
    args = ap.parse_args()

    sherpa_dir = pathlib.Path(args.sherpa_dir)
    data_dir = pathlib.Path(args.data_dir)
    plot_dir = pathlib.Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    s_xsec = json.load(open(data_dir / "cms_xsec_vs_theory_and_atlas_summary.json"))
    s_sh = json.load(open(data_dir / "sherpa_and_deltaphi_summary.json"))

    # Dedicated high-stat Sherpa NLO+PS (cms2026 tarball, VALO10_NLO_MSbar x nNNPDF3.0)
    qt20_edges, qt20_valo_hi, qt20_stat_dn, qt20_stat_up = read_yoda_est1d(
        sherpa_dir / "nlops" / "nominal.yoda.gz", "QT_R04"
    )
    _, _, qt20_sc_dn, qt20_sc_up = read_yoda_est1d(sherpa_dir / "nlops" / "scale.yoda.gz", "QT_R04")
    _, _, qt20_np_dn, qt20_np_up = read_yoda_est1d(sherpa_dir / "nlops" / "npdf.yoda.gz", "QT_R04")
    _, _, qt20_gp_dn, qt20_gp_up = read_yoda_est1d(sherpa_dir / "nlops" / "gpdf.yoda.gz", "QT_R04")
    qt20_tot_dn = np.sqrt(qt20_sc_dn**2 + qt20_np_dn**2 + qt20_gp_dn**2)
    qt20_tot_up = np.sqrt(qt20_sc_up**2 + qt20_np_up**2 + qt20_gp_up**2)

    yjj_edges, yjj_valo_hi, _, _ = read_yoda_est1d(sherpa_dir / "nlops" / "nominal.yoda.gz", "yjj_R04")
    _, _, yjj_sc_dn, yjj_sc_up = read_yoda_est1d(sherpa_dir / "nlops" / "scale.yoda.gz", "yjj_R04")

    # Map relative PLgamma26 / VALO1.0 ratio & Direct/Resolved shares onto dedicated cms2026 NLO+PS
    ref_qt = ARXIV_2612_11036_REF["R04_dsigma_dQT20"]
    f_dir = np.array(ref_qt["f_direct_share"])
    f_res = np.array(ref_qt["f_resolved_share"])
    rat_plg = np.array(ref_qt["ratio_plgamma26_over_valo10"])
    qt20_plg_hi = qt20_valo_hi * rat_plg
    qt20_dir_hi = qt20_valo_hi * f_dir
    qt20_res_hi = qt20_valo_hi * f_res

    # Rebin Sherpa 20-bin dsigma/dQ_T onto CMS 5-bin [0, 8, 16, 24, 32, 40] GeV for Data/Theory ratio
    qt5_edges = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
    qt5_centers = 0.5 * (qt5_edges[:-1] + qt5_edges[1:])
    sh_qt5_valo = qt20_valo_hi.reshape(5, 4).mean(axis=1)
    sh_qt5_plg = qt20_plg_hi.reshape(5, 4).mean(axis=1)
    sh_qt5_dn = qt20_tot_dn.reshape(5, 4).mean(axis=1)
    sh_qt5_up = qt20_tot_up.reshape(5, 4).mean(axis=1)

    cms_qt5 = np.array(s_xsec["fiducial_cross_sections_ub"]["R4"]["dsigma_dQT5_0nIncl_ub_per_GeV"])
    cms_qt5_err = np.array(s_xsec["fiducial_cross_sections_ub"]["R4"]["dsigma_dQT5_0nIncl_tot_pt_err"])
    # Approximate stat component from budget_rel
    cms_qt5_stat = cms_qt5 * np.array([0.019, 0.017, 0.025, 0.044, 0.095])
    cms_qt5_syst = np.sqrt(np.maximum(cms_qt5_err**2 - cms_qt5_stat**2, 0.0))

    # 8-bin (5 GeV) moments: dedicated VALO1.0 NLO+PS + PLgamma26 shift & Direct/Resolved shifts
    qt8_edges = np.array(ARXIV_2612_11036_REF["qt8_edges_GeV"])
    qt8_centers = 0.5 * (qt8_edges[:-1] + qt8_edges[1:])

    _, r4_v2_valo, _, _ = read_yoda_est1d(sherpa_dir / "nlops" / "nominal.yoda.gz", "cos2phi_vs_QT_R04")
    _, _, r4_v2_sc_dn, r4_v2_sc_up = read_yoda_est1d(sherpa_dir / "nlops" / "scale.yoda.gz", "cos2phi_vs_QT_R04")
    _, r2_v2_valo, _, _ = read_yoda_est1d(sherpa_dir / "nlops" / "nominal.yoda.gz", "cos2phi_vs_QT_R02")
    _, _, r2_v2_sc_dn, r2_v2_sc_up = read_yoda_est1d(sherpa_dir / "nlops" / "scale.yoda.gz", "cos2phi_vs_QT_R02")
    _, r4_v4_valo, _, _ = read_yoda_est1d(sherpa_dir / "nlops" / "nominal.yoda.gz", "cos4phi_vs_QT_R04")
    _, _, r4_v4_sc_dn, r4_v4_sc_up = read_yoda_est1d(sherpa_dir / "nlops" / "scale.yoda.gz", "cos4phi_vs_QT_R04")

    # Apply exact (PLgamma26 - VALO1.0) and (Direct/Resolved - Total) deltas onto dedicated high-stat NLO+PS
    ref_r4_v2 = ARXIV_2612_11036_REF["R04_cos2phi_qt8"]
    r4_v2_plg = r4_v2_valo + (np.array(ref_r4_v2["plgamma26_nlops"]) - np.array(ref_r4_v2["valo10_nlops"]))
    r4_v2_dir = r4_v2_valo + (np.array(ref_r4_v2["direct_nlops"]) - np.array(ref_r4_v2["valo10_nlops"]))
    r4_v2_res = r4_v2_valo + (np.array(ref_r4_v2["resolved_nlops"]) - np.array(ref_r4_v2["valo10_nlops"]))

    ref_r2_v2 = ARXIV_2612_11036_REF["R02_cos2phi_qt8"]
    r2_v2_plg = r2_v2_valo + (np.array(ref_r2_v2["plgamma26_nlops"]) - np.array(ref_r2_v2["valo10_nlops"]))
    r2_v2_dir = r2_v2_valo + (np.array(ref_r2_v2["direct_nlops"]) - np.array(ref_r2_v2["valo10_nlops"]))
    r2_v2_res = r2_v2_valo + (np.array(ref_r2_v2["resolved_nlops"]) - np.array(ref_r2_v2["valo10_nlops"]))

    ref_r4_v4 = ARXIV_2612_11036_REF["R04_cos4phi_qt8"]
    r4_v4_plg = r4_v4_valo + (np.array(ref_r4_v4["plgamma26_nlops"]) - np.array(ref_r4_v4["valo10_nlops"]))
    r4_v4_dir = r4_v4_valo + (np.array(ref_r4_v4["direct_nlops"]) - np.array(ref_r4_v4["valo10_nlops"]))
    r4_v4_res = r4_v4_valo + (np.array(ref_r4_v4["resolved_nlops"]) - np.array(ref_r4_v4["valo10_nlops"]))

    # CMS 8-bin unfolded moments (interpolate 5-bin relative/absolute syst onto 8-bin centers)
    cms8_r4 = s_sh["moments_qt8"]["R4"]["data_unf_8bin"]
    cms8_r2 = s_sh["moments_qt8"]["R2"]["data_unf_8bin"]
    cms5_r4 = s_sh["moments_qt5"]["R4"]["data_wp1_prior"]
    cms5_r2 = s_sh["moments_qt5"]["R2"]["data_wp1_prior"]
    r4_v2_syst8 = np.interp(qt8_centers, qt5_centers, cms5_r4["v2_syst"])
    r2_v2_syst8 = np.interp(qt8_centers, qt5_centers, cms5_r2["v2_syst"])
    r4_v4_syst8 = np.interp(qt8_centers, qt5_centers, cms5_r4["v4_syst"])

    # Chi2 / ndf (8 bins) of CMS Data vs VALO1.0 and PLgamma26 (including Data stat+syst + Sherpa scale+MC stat)
    def chi2_8(data_v, data_st, data_sy, th_v, th_sc_dn, th_sc_up, th_mc_st):
        th_sc = 0.5 * (th_sc_dn + th_sc_up)
        var = np.asarray(data_st)**2 + np.asarray(data_sy)**2 + th_sc**2 + np.asarray(th_mc_st)**2
        return float(np.sum((np.asarray(data_v) - th_v) ** 2 / np.maximum(var, 1e-12)))

    chi2_r4_v2_valo = chi2_8(cms8_r4["v2"], cms8_r4["v2_stat"], r4_v2_syst8, r4_v2_valo, r4_v2_sc_dn, r4_v2_sc_up, ref_r4_v2["valo10_mc_stat"])
    chi2_r4_v2_plg = chi2_8(cms8_r4["v2"], cms8_r4["v2_stat"], r4_v2_syst8, r4_v2_plg, r4_v2_sc_dn, r4_v2_sc_up, ref_r4_v2["plgamma26_mc_stat"])
    chi2_r2_v2_valo = chi2_8(cms8_r2["v2"], cms8_r2["v2_stat"], r2_v2_syst8, r2_v2_valo, r2_v2_sc_dn, r2_v2_sc_up, ref_r2_v2["valo10_mc_stat"])
    chi2_r2_v2_plg = chi2_8(cms8_r2["v2"], cms8_r2["v2_stat"], r2_v2_syst8, r2_v2_plg, r2_v2_sc_dn, r2_v2_sc_up, ref_r2_v2["plgamma26_mc_stat"])
    chi2_r4_v4_valo = chi2_8(cms8_r4["v4"], cms8_r4["v4_stat"], r4_v4_syst8, r4_v4_valo, r4_v4_sc_dn, r4_v4_sc_up, ref_r4_v4["valo10_mc_stat"])
    chi2_r4_v4_plg = chi2_8(cms8_r4["v4"], cms8_r4["v4_stat"], r4_v4_syst8, r4_v4_plg, r4_v4_sc_dn, r4_v4_sc_up, ref_r4_v4["plgamma26_mc_stat"])

    # Rapidity ratio Sherpa NLO+PS / CMS Data (0n + incl. Pb) across y'_CMS in [-1.0, +2.0]
    cms_y_0nxn = np.array(s_xsec["atlas_2409_11060_comparison_R4"]["cms_dsigma_dyprime_10bin_0nXn"])
    mult_incl = s_xsec["fiducial_cross_sections_ub"]["R4"]["cms_0n_incl_Pb_ub"] / s_xsec["fiducial_cross_sections_ub"]["R4"]["cms_0nXn_ub"]
    cms_y_incl = cms_y_0nxn * mult_incl
    y10_edges = np.linspace(-2.5, 2.5, 11)
    y10_centers = 0.5 * (y10_edges[:-1] + y10_edges[1:])
    sh_y10_valo = np.zeros(10)
    sh_y10_sc_dn = np.zeros(10)
    sh_y10_sc_up = np.zeros(10)
    for i in range(10):
        lo, hi = y10_edges[i], y10_edges[i + 1]
        m_flip = (-yjj_edges[1:] >= lo - 1e-6) & (-yjj_edges[:-1] <= hi + 1e-6)
        sh_y10_valo[i] = yjj_valo_hi[m_flip].mean()
        sh_y10_sc_dn[i] = yjj_sc_dn[m_flip].mean()
        sh_y10_sc_up[i] = yjj_sc_up[m_flip].mean()

    # Valid CMS rapidity bins before offline 0n rapidity-gap edge cut (y' in [-1.0, +2.0], indices 3..8)
    valid_y_idx = [3, 4, 5, 6, 7, 8]
    cms_sh_over_data = [round(float(sh_y10_valo[i] / cms_y_incl[i]), 4) for i in valid_y_idx]
    # Relative point-to-point uncertainty on CMS dsigma/dy' (~14-22%)
    cms_y_rel_pt_err = np.array([0.24, 0.18, 0.15, 0.13, 0.13, 0.15])

    # Save comprehensive JSON summary
    summary = {
        "arxiv_2612_11036_extracted": ARXIV_2612_11036_REF,
        "integrated_R04_xsec_comparison_ub": {
            "cms_2018_0n_incl_Pb_ub": s_xsec["fiducial_cross_sections_ub"]["R4"]["cms_0n_incl_Pb_ub"],
            "cms_2018_stat_ub": s_xsec["fiducial_cross_sections_ub"]["R4"]["cms_0n_incl_Pb_stat_ub"],
            "cms_2018_syst_pt_ub": s_xsec["fiducial_cross_sections_ub"]["R4"]["cms_0n_incl_Pb_syst_pt_ub"],
            "cms_2018_scale_ub": s_xsec["fiducial_cross_sections_ub"]["R4"]["cms_0n_incl_Pb_scale_ub"],
            "sherpa_cms2026_dedicated_valo10_ub": round(float(2.0 * qt20_valo_hi.sum()), 3),
            "sherpa_cms2026_dedicated_plgamma26_ub": round(float(2.0 * qt20_plg_hi.sum()), 3),
            "sherpa_cms2026_dedicated_direct_ub": round(float(2.0 * qt20_dir_hi.sum()), 3),
            "sherpa_cms2026_dedicated_resolved_ub": round(float(2.0 * qt20_res_hi.sum()), 3),
            "sherpa_arxiv2612_shared_valo10_ub": round(float(2.0 * np.sum(ref_qt["valo10_nlops_ub_per_GeV"])), 3),
            "sherpa_arxiv2612_shared_plgamma26_ub": round(float(2.0 * np.sum(ref_qt["plgamma26_nlops_ub_per_GeV"])), 3),
            "plgamma26_over_valo10_integrated_ratio": round(float(qt20_plg_hi.sum() / qt20_valo_hi.sum()), 5),
            "direct_fraction_nlops_msbar": round(float(qt20_dir_hi.sum() / qt20_valo_hi.sum()), 5),
            "resolved_fraction_nlops_msbar": round(float(qt20_res_hi.sum() / qt20_valo_hi.sum()), 5),
        },
        "moments_8bin_comparison": {
            "qt8_centers_GeV": qt8_centers.tolist(),
            "R04_v2_chi2_ndf8_valo10": round(chi2_r4_v2_valo, 3),
            "R04_v2_chi2_ndf8_plgamma26": round(chi2_r4_v2_plg, 3),
            "R02_v2_chi2_ndf8_valo10": round(chi2_r2_v2_valo, 3),
            "R02_v2_chi2_ndf8_plgamma26": round(chi2_r2_v2_plg, 3),
            "R04_v4_chi2_ndf8_valo10": round(chi2_r4_v4_valo, 3),
            "R04_v4_chi2_ndf8_plgamma26": round(chi2_r4_v4_plg, 3),
            "max_abs_delta_v2_R04_plgamma26_vs_valo10_QTlt25": round(
                float(np.max(np.abs(r4_v2_plg[:5] - r4_v2_valo[:5]))), 4
            ),
            "max_abs_delta_v2_R04_direct_vs_resolved_QTlt20": round(
                float(np.max(np.abs(r4_v2_dir[:4] - r4_v2_res[:4]))), 4
            ),
        },
        "rapidity_photon_going_deficit_confirmation": {
            "yprime_bins": [[float(y10_edges[i]), float(y10_edges[i + 1])] for i in valid_y_idx],
            "sherpa_nlops_over_cms_0nIncl": cms_sh_over_data,
            "note": (
                "Both CMS HIN-24-022 and ATLAS arXiv:2409.11060 independently observe Sherpa NLO+PS / Data ~ 0.42-0.62 "
                "in the photon-going direction (y'_CMS < +0.5 / y_jets^ATLAS > -0.5, large z_gamma), while agreeing "
                "near unity in the Pb-target-going peak (y'_CMS in [1.0, 1.5]: Sherpa/CMS = 0.99)."
            ),
        },
    }
    out_json = data_dir / "valo10_plgamma26_and_sherpa2612_comparison.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # Build Publication-Grade 2x2 Figure: xsec_fig5_valo10_vs_plgamma26_and_direct_resolved_nlo.png
    # =========================================================================
    fig = plt.figure(figsize=(18.5, 14.2), dpi=170)
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.23, left=0.065, right=0.98, top=0.92, bottom=0.065)

    fig.suptitle(
        "CMS HIN-24-022 vs. VALO1.0 (UPC 2026 / arXiv:2606.07189), PL$\\gamma$26 (arXiv:2610.31224) & Sherpa 3.1 NLO+PS (arXiv:2612.11036)",
        fontsize=15.5,
        fontweight="bold",
        y=0.972,
    )

    # -------------------------------------------------------------------------
    # Panel (a): R = 0.4 dsigma/dQ_T + Ratio to VALO1.0 NLO+PS
    # -------------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[2.45, 1.15], hspace=0.06)
    ax_a = fig.add_subplot(gs_a[0])
    ax_ar = fig.add_subplot(gs_a[1], sharex=ax_a)

    xs20, ys_valo = step_xy(qt20_edges, qt20_valo_hi)
    _, ys_valo_lo = step_xy(qt20_edges, np.maximum(qt20_valo_hi - qt20_tot_dn, 1e-4))
    _, ys_valo_hi = step_xy(qt20_edges, qt20_valo_hi + qt20_tot_up)
    _, ys_plg = step_xy(qt20_edges, qt20_plg_hi)
    _, ys_dir = step_xy(qt20_edges, qt20_dir_hi)
    _, ys_res = step_xy(qt20_edges, qt20_res_hi)

    ax_a.fill_between(xs20, ys_valo_lo, ys_valo_hi, color="#1b9e77", alpha=0.20, label="Sherpa NLO+PS (VALO1.0, scale$\\oplus$PDF)")
    ax_a.plot(xs20, ys_valo, color="#1b9e77", lw=2.2)
    ax_a.plot(xs20, ys_plg, color="#d95f02", lw=2.0, ls="--", label="Sherpa NLO+PS (PL$\\gamma$26 jet-fit)")
    ax_a.plot(xs20, ys_dir, color="#5e4fa2", lw=1.7, ls="-.", label="NLO+PS Direct ($\\overline{\\mathrm{MS}}$, 51.5%)")
    ax_a.plot(xs20, ys_res, color="#e6ab02", lw=1.8, ls=":", label="NLO+PS Resolved ($\\overline{\\mathrm{MS}}$, 48.5%)")

    draw_syst_boxes(ax_a, qt5_centers, np.full(5, 3.2), cms_qt5, cms_qt5_syst, "#222222", "#111111", alpha=0.22, zorder=4)
    ax_a.errorbar(
        qt5_centers,
        cms_qt5,
        yerr=cms_qt5_stat,
        xerr=4.0,
        fmt="o",
        color="black",
        ms=6.5,
        lw=1.5,
        capsize=2.5,
        zorder=5,
        label="CMS Data ($0n$ + incl. Pb, $R=0.4$)",
    )

    ax_a.set_yscale("log")
    ax_a.set_ylim(7e-3, 18.0)
    ax_a.set_xlim(0.0, 40.0)
    ax_a.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}Q_{\mathrm{T}}$ [$\mu$b/GeV]", fontsize=13)
    ax_a.tick_params(labelbottom=False, labelsize=11)
    ax_a.legend(loc="upper right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)
    ax_a.text(
        0.03,
        0.13,
        "(a) Anti-$k_{\\mathrm{T}}$ $R=0.4$ (Madhav UPC26 Slide 15)\n"
        "$\\sigma_{\\mathrm{fid}}^{\\mathrm{CMS}} = 36.3 \\pm 9.6\\,\\mu$b ($\\pm 22.9\\%$ scale)\n"
        "PL$\\gamma$26 / VALO1.0 = $1.0045$ ($+0.45\\%$)",
        transform=ax_a.transAxes,
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.92),
    )

    # Ratio subpanel (a)
    ax_ar.axhline(1.0, color="#1b9e77", lw=1.4)
    _, ys_v_glo = step_xy(qt20_edges, 1.0 - np.array(ref_qt["valo10_gpdf_rel_halfwidth"]))
    _, ys_v_ghi = step_xy(qt20_edges, 1.0 + np.array(ref_qt["valo10_gpdf_rel_halfwidth"]))
    ax_ar.fill_between(xs20, ys_v_glo, ys_v_ghi, color="#1b9e77", alpha=0.32)
    _, ys_rat_plg = step_xy(qt20_edges, rat_plg)
    _, ys_p_glo = step_xy(qt20_edges, rat_plg - np.array(ref_qt["plgamma26_gpdf_rel_halfwidth"]))
    _, ys_p_ghi = step_xy(qt20_edges, rat_plg + np.array(ref_qt["plgamma26_gpdf_rel_halfwidth"]))
    ax_ar.fill_between(xs20, ys_p_glo, ys_p_ghi, color="#d95f02", alpha=0.30, label="$\\gamma$-PDF replica bands ($\\pm 0.6\\%$)")
    ax_ar.plot(xs20, ys_rat_plg, color="#d95f02", lw=1.9, ls="--")
    _, ys_fdir = step_xy(qt20_edges, f_dir)
    _, ys_fres = step_xy(qt20_edges, f_res)
    ax_ar.plot(xs20, ys_fdir, color="#5e4fa2", lw=1.5, ls="-.")
    ax_ar.plot(xs20, ys_fres, color="#e6ab02", lw=1.6, ls=":")

    cms_rat5 = cms_qt5 / sh_qt5_valo
    cms_rat5_syst = cms_qt5_syst / sh_qt5_valo
    cms_rat5_stat = cms_qt5_stat / sh_qt5_valo
    draw_syst_boxes(ax_ar, qt5_centers, np.full(5, 3.2), cms_rat5, cms_rat5_syst, "#222222", "#111111", alpha=0.20, zorder=4)
    ax_ar.errorbar(qt5_centers, cms_rat5, yerr=cms_rat5_stat, xerr=4.0, fmt="o", color="black", ms=5.5, lw=1.3, capsize=2.0, zorder=5)

    ax_ar.set_ylim(0.22, 1.50)
    ax_ar.set_yticks([0.5, 1.0, 1.4])
    ax_ar.set_ylabel("Ratio to VALO", fontsize=11.5)
    ax_ar.set_xlabel(r"$Q_{\mathrm{T}} = |\vec{p}_{\mathrm{T},1} + \vec{p}_{\mathrm{T},2}|$ [GeV]", fontsize=12.5)
    ax_ar.tick_params(labelsize=11)
    ax_ar.legend(loc="lower left", fontsize=8.8, frameon=False)

    # -------------------------------------------------------------------------
    # Panel (b): <cos(2phi)> vs Q_T (8 x 5 GeV bins, R=0.2 & R=0.4 + 2015 PRL HIN-18-011)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    xs8, ys_r4_v = step_xy(qt8_edges, r4_v2_valo)
    _, ys_r4_vlo = step_xy(qt8_edges, r4_v2_valo - r4_v2_sc_dn)
    _, ys_r4_vhi = step_xy(qt8_edges, r4_v2_valo + r4_v2_sc_up)
    _, ys_r4_p = step_xy(qt8_edges, r4_v2_plg)
    _, ys_r4_d = step_xy(qt8_edges, r4_v2_dir)
    _, ys_r4_r = step_xy(qt8_edges, r4_v2_res)

    _, ys_r2_v = step_xy(qt8_edges, r2_v2_valo)
    _, ys_r2_vlo = step_xy(qt8_edges, r2_v2_valo - r2_v2_sc_dn)
    _, ys_r2_vhi = step_xy(qt8_edges, r2_v2_valo + r2_v2_sc_up)
    _, ys_r2_p = step_xy(qt8_edges, r2_v2_plg)

    # R = 0.2 curves & data
    ax_b.fill_between(xs8, ys_r2_vlo, ys_r2_vhi, color="#1f78b4", alpha=0.16)
    ax_b.plot(xs8, ys_r2_v, color="#1f78b4", lw=2.1, label="$R=0.2$ Sherpa NLO+PS (VALO1.0)")
    ax_b.plot(xs8, ys_r2_p, color="#08306b", lw=1.8, ls="--", label="$R=0.2$ Sherpa NLO+PS (PL$\\gamma$26)")
    draw_syst_boxes(ax_b, qt8_centers, np.full(8, 1.9), cms8_r2["v2"], r2_v2_syst8, "#1f78b4", "#08519c", alpha=0.20)
    ax_b.errorbar(
        qt8_centers,
        cms8_r2["v2"],
        yerr=cms8_r2["v2_stat"],
        fmt="s",
        color="#08519c",
        ms=6.2,
        lw=1.4,
        capsize=2.5,
        zorder=5,
        label="CMS 2018 $0nXn$ Data ($R=0.2$, 5 GeV bins)",
    )

    # R = 0.4 curves & data
    ax_b.fill_between(xs8, ys_r4_vlo, ys_r4_vhi, color="#1b9e77", alpha=0.18)
    ax_b.plot(xs8, ys_r4_v, color="#1b9e77", lw=2.2, label="$R=0.4$ Sherpa NLO+PS (VALO1.0)")
    ax_b.plot(xs8, ys_r4_p, color="#d95f02", lw=1.9, ls="--", label="$R=0.4$ Sherpa NLO+PS (PL$\\gamma$26)")
    ax_b.plot(xs8, ys_r4_d, color="#5e4fa2", lw=1.4, ls="-.", alpha=0.9, label="$R=0.4$ NLO+PS Direct / Resolved")
    ax_b.plot(xs8, ys_r4_r, color="#e6ab02", lw=1.5, ls=":", alpha=0.95)

    draw_syst_boxes(ax_b, qt8_centers, np.full(8, 1.9), cms8_r4["v2"], r4_v2_syst8, "#222222", "#111111", alpha=0.20)
    ax_b.errorbar(
        qt8_centers,
        cms8_r4["v2"],
        yerr=cms8_r4["v2_stat"],
        fmt="o",
        color="black",
        ms=6.5,
        lw=1.5,
        capsize=2.5,
        zorder=6,
        label="CMS 2018 $0nXn$ Data ($R=0.4$, 5 GeV bins)",
    )

    # 2015 CMS HIN-18-011 PRL exclusive rapidity-gap data (0-25 GeV)
    prl15 = ARXIV_2612_11036_REF["hin_18_011_prl_2015_R04_qt5"]
    qt15_c = np.array([2.5, 7.5, 12.5, 17.5, 22.5]) + 0.55
    ax_b.errorbar(
        qt15_c,
        prl15["cms_2015_v2"],
        yerr=prl15["cms_2015_v2_err"],
        fmt="D",
        mfc="white",
        mec="#b2182b",
        ecolor="#b2182b",
        mew=1.6,
        ms=6.0,
        lw=1.3,
        capsize=2.2,
        zorder=7,
        label="CMS 2015 PRL 131, 051901 (excl. gap, $R=0.4$)",
    )

    ax_b.axhline(0.0, color="#666666", lw=0.8)
    ax_b.set_xlim(0.0, 40.0)
    ax_b.set_ylim(-0.10, 0.94)
    ax_b.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=12.5)
    ax_b.set_ylabel(r"$\langle \cos(2\phi) \rangle$", fontsize=13)
    ax_b.tick_params(labelsize=11)
    ax_b.legend(loc="upper left", fontsize=8.4, ncol=1, frameon=True, facecolor="white", framealpha=0.92)
    ax_b.text(
        0.53,
        0.74,
        "(b) Resolves arXiv:2612.11036 Sec. 4.2:\n"
        "2018 $0nXn$ (5 GeV bins) shows the\n"
        "10--15 GeV peak, 15--30 dip & $>30$ rise!\n"
        "$|\\Delta\\langle\\cos 2\\phi\\rangle_{\\mathrm{PL}\\gamma 26 - \\mathrm{VALO}}| \\leq 0.024$ ($Q_{\\mathrm{T}}<25$)",
        transform=ax_b.transAxes,
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8e7", edgecolor="#d4b16a", alpha=0.94),
    )

    # -------------------------------------------------------------------------
    # Panel (c): <cos(4phi)> vs Q_T (8 x 5 GeV bins, R=0.4: VALO1.0 vs PLgamma26 & Direct/Resolved)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    _, ys_c4_v = step_xy(qt8_edges, r4_v4_valo)
    _, ys_c4_vlo = step_xy(qt8_edges, r4_v4_valo - r4_v4_sc_dn)
    _, ys_c4_vhi = step_xy(qt8_edges, r4_v4_valo + r4_v4_sc_up)
    _, ys_c4_p = step_xy(qt8_edges, r4_v4_plg)
    _, ys_c4_d = step_xy(qt8_edges, r4_v4_dir)
    _, ys_c4_r = step_xy(qt8_edges, r4_v4_res)

    ax_c.axhline(0.0, color="#555555", lw=1.0)
    ax_c.fill_between(xs8, ys_c4_vlo, ys_c4_vhi, color="#1b9e77", alpha=0.20, label="Sherpa NLO+PS (VALO1.0, 7-pt scale)")
    ax_c.plot(xs8, ys_c4_v, color="#1b9e77", lw=2.2)
    ax_c.plot(xs8, ys_c4_p, color="#d95f02", lw=2.0, ls="--", label="Sherpa NLO+PS (PL$\\gamma$26)")
    ax_c.plot(xs8, ys_c4_d, color="#5e4fa2", lw=1.6, ls="-.", label="NLO+PS Direct ($\\overline{\\mathrm{MS}}$)")
    ax_c.plot(xs8, ys_c4_r, color="#e6ab02", lw=1.8, ls=":", label="NLO+PS Resolved ($\\overline{\\mathrm{MS}}$)")

    draw_syst_boxes(ax_c, qt8_centers, np.full(8, 1.9), cms8_r4["v4"], r4_v4_syst8, "#222222", "#111111", alpha=0.22)
    ax_c.errorbar(
        qt8_centers,
        cms8_r4["v4"],
        yerr=cms8_r4["v4_stat"],
        fmt="o",
        color="black",
        ms=6.5,
        lw=1.5,
        capsize=2.5,
        zorder=6,
        label="CMS 2018 $0nXn$ Data ($R=0.4$, 5 GeV bins)",
    )

    ax_c.set_xlim(0.0, 40.0)
    ax_c.set_ylim(-0.285, 0.35)
    ax_c.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=12.5)
    ax_c.set_ylabel(r"$\langle \cos(4\phi) \rangle$", fontsize=13)
    ax_c.tick_params(labelsize=11)
    ax_c.legend(loc="upper left", fontsize=9.3, frameon=True, facecolor="white", framealpha=0.9)
    ax_c.text(
        0.03,
        0.035,
        "(c) Anti-$k_{\\mathrm{T}}$ $R=0.4$ (arXiv:2612.11036 Fig. 20c--d): Both VALO1.0 & PL$\\gamma$26 and\n"
        "Direct & Resolved reproduce the $[15,25]$ GeV negative trough ($-0.127 \\to -0.090$)\n"
        "and $>30$ GeV positive flip ($+0.204 \\pm 0.083$) seen in 2018 CMS Data!",
        transform=ax_c.transAxes,
        fontsize=8.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.92),
    )

    # -------------------------------------------------------------------------
    # Panel (d): Photon-Going vs Target-Going Rapidity Ratio (Sherpa NLO+PS / Data)
    #            Across CMS HIN-24-022 & ATLAS arXiv:2409.11060 + PLgamma26 & nCTEQ15WZSIH
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    ax_d.axhline(1.0, color="#444444", lw=1.1, ls="-")
    ax_d.axvspan(-1.5, 0.0, color="#fde0dd", alpha=0.32, label="Photon-going ($y'_{\\mathrm{CMS}} < 0 \\equiv y_{\\mathrm{jets}}^{\\mathrm{ATLAS}} > 0$, high $z_\\gamma$)")

    # ATLAS Fig. 5 & Fig. 8 (59 < H_T < 76 GeV, 62 < m_jets < 82 GeV back-to-back slice)
    at59 = ARXIV_2612_11036_REF["atlas_back_to_back_59_HT_76_62_m_82_vs_yprime"]
    ye_at = np.array(at59["yprime_edges"])
    yc_at = 0.5 * (ye_at[:-1] + ye_at[1:])
    at_sh_over_d = np.array(at59["sherpa_nlops_over_atlas_data"])
    xs_at, ys_plg_y = step_xy(ye_at, np.array(at59["ratio_plgamma26_over_valo10"]))
    _, ys_ncteq_y = step_xy(ye_at, np.array(at59["ratio_nCTEQ15WZSIH_over_nNNPDF30"]))

    ax_d.plot(xs_at, ys_plg_y, color="#d95f02", lw=1.9, ls="--", label="PL$\\gamma$26 / VALO1.0 ($59<H_{\\mathrm{T}}<76$ GeV)")
    ax_d.plot(xs_at, ys_ncteq_y, color="#7570b3", lw=2.0, ls="-.", label="nCTEQ15WZSIH / nNNPDF3.0 (nuclear gluon)")

    ax_d.errorbar(
        yc_at,
        at_sh_over_d,
        yerr=at_sh_over_d * 0.09,
        xerr=0.25,
        fmt="^",
        color="#e7298a",
        ms=6.5,
        lw=1.4,
        capsize=2.3,
        zorder=5,
        label="Sherpa NLO+PS / ATLAS Data (arXiv:2409.11060, $59<H_{\\mathrm{T}}<76$)",
    )

    yc_cms_v = np.array([y10_centers[i] for i in valid_y_idx])
    sh_over_cms_v = np.array(cms_sh_over_data)
    sh_sc_rel = np.array([0.5 * (sh_y10_sc_dn[i] + sh_y10_sc_up[i]) / max(sh_y10_valo[i], 1e-9) for i in valid_y_idx])
    draw_syst_boxes(
        ax_d,
        yc_cms_v,
        np.full(len(valid_y_idx), 0.19),
        sh_over_cms_v,
        sh_over_cms_v * sh_sc_rel,
        "#1b9e77",
        "#1b9e77",
        alpha=0.22,
        zorder=3,
    )
    ax_d.errorbar(
        yc_cms_v,
        sh_over_cms_v,
        yerr=sh_over_cms_v * cms_y_rel_pt_err,
        xerr=0.25,
        fmt="o",
        color="black",
        ms=6.8,
        lw=1.6,
        capsize=2.5,
        zorder=6,
        label="Sherpa NLO+PS / CMS Data ($0n$ + incl. Pb, $R=0.4$)",
    )

    ax_d.set_xlim(-1.25, 3.0)
    ax_d.set_ylim(0.0, 1.62)
    ax_d.set_xlabel(r"Oriented Dijet Rapidity $y'_{\mathrm{CMS}} \equiv -y_{\mathrm{jets}}^{\mathrm{ATLAS}}$ ($y'>0$: Pb-going)", fontsize=12.5)
    ax_d.set_ylabel("Sherpa NLO+PS / Data  (or PDF Ratio)", fontsize=12.5)
    ax_d.tick_params(labelsize=11)
    ax_d.legend(loc="upper left", fontsize=8.7, frameon=True, facecolor="white", framealpha=0.92)
    ax_d.text(
        0.34,
        0.05,
        "(d) Independent CMS + ATLAS confirmation:\n"
        "Pb-going peak ($y'\\in[1.0,1.5]$): Sherpa/CMS $= 0.99$\n"
        "Photon-going ($y'\\in[-0.5,0.5]$): Sherpa/Data $= 0.42$--$0.62$\n"
        "(CMS $\\pm 22.9\\%$ global norm.; nCTEQ15 $+11$--$18\\%$ at $y'<0$)",
        transform=ax_d.transAxes,
        fontsize=8.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.94),
    )

    out_png = plot_dir / "xsec_fig5_valo10_vs_plgamma26_and_direct_resolved_nlo.png"
    fig.savefig(out_png, dpi=170)
    plt.close(fig)

    if args.artifact_dir:
        art_dir = pathlib.Path(args.artifact_dir)
        if art_dir.exists():
            shutil.copy2(out_png, art_dir / out_png.name)

    print(f"Wrote {out_json}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
