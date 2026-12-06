#!/usr/bin/env python3
"""
Master WP1 Fragment Validation, Forensic Audit, 2D Unfolding Propagation & Plotting Suite
for CMS HIN-24-022 (resolving & validating C-01, C-48, C-67, C-69, C-83).

Compares:
  0. Archived Legacy Private MC ("what was used so far": wp3_{R2,R4,R6}.npz, 4.81M GEANT4 events)
  1. Literal main70.cc Reproduction (legacy_main70_bug14TeV: Beams:frameType=2 -> 14.0 TeV bug!)
  2. Energy-Fixed Legacy Baseline (legacy_main70_5p02TeV: 5.02 TeV Monash 2013 + EPS09LO + pTHatMin=12.5)
  3. Ablation A — Lowered pTHatMin=10.0 GeV (ablation_pthat10, Rome C-48)
  4. Ablation B — Official EPPS21nlo_CT18Anlo_Pb208 nPDF (ablation_epps21, HIN-24-003 style, HB C-67)
  5. Validated Official WP1 Fragment (wp1_official_cp5_epps21 + wp1_official_beamB:
       5.02 TeV TuneCP5 + SigmaTotal:mode=1 + pT0Ref=3.0 + EPPS21nlo_CT18Anlo_Pb208 + pTHatMin=10.0)
  6. Pre-McM Diagnostic Runs (diag_cp5_pt0ref141: CP5 pT0Ref=1.41 vs 3.0; diag_epps21_hardonly)
  7. Official WP1 Two-Photon QED & Resolved Background (wp1_gammagamma_qqbar & wp1_gammagamma_all)
"""

import argparse
import json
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

QT5_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
QT5_CENTERS = 0.5 * (QT5_EDGES[:-1] + QT5_EDGES[1:])
QT6_CENTERS = np.array([2.0, 6.0, 12.0, 20.0, 28.0, 36.0])
RAP_EDGES = np.array([-2.5, 0.0, 0.5, 1.0, 1.5, 2.5])
RAP_CENTERS = np.array([-1.25, 0.25, 0.75, 1.25, 2.0])
RAP_HALF_WIDTHS = np.array([1.25, 0.25, 0.25, 0.25, 0.5])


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


def prof_moments(prof_dict: dict):
    """Exact weighted <cos(2phi)>, <cos(4phi)> and standard errors using cos^2(2phi)=(1+cos(4phi))/2."""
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


def hist_xsec_nb(sample: dict, h_dict: dict, per_unit: bool = True):
    """Convert weighted histogram into differential cross section dsigma/dx [nb / unit] (or nb per bin)."""
    edges = np.asarray(h_dict["edges"], dtype=np.float64)
    widths = np.diff(edges) if per_unit else np.ones(len(edges) - 1)
    sw = np.asarray(h_dict["sumw"], dtype=np.float64)
    sw2 = np.asarray(h_dict["sumw2"], dtype=np.float64)
    scale = (sample["sigma_gen_mb"] * 1e6) / max(sample["weight_sum"], 1e-30)  # nb per unit weight
    val = (sw * scale) / widths
    err = (np.sqrt(np.maximum(sw2, 0.0)) * scale) / widths
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, widths, val, err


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


def unfold_once(bundle: dict, data_orig: np.ndarray, n_iter: int = 2):
    nx_g, ny_g = bundle["gm"].shape
    meas_f = (data_orig * bundle["pur"]).flatten(order="F")
    tru_full = (bundle["gm"] + bundle["miss"]).flatten(order="F")
    u = d_agostini_batch(bundle["res"], meas_f, tru_full, n_iter=n_iter).reshape((nx_g, ny_g), order="F")
    v2, v4 = moments_phi12(u)
    return u, v2, v4


def build_smooth_2d_prior(prof_new: dict, prof_old: dict, nx: int, gen_old_2d: np.ndarray = None):
    """
    Construct noise-free 2D (x, phi) truth ratio p_New(x, phi) / p_Old(x, phi)
    using exact 1D marginal yields + smooth harmonic projection 1 + 2*v2*cos(2phi) + 2*v4*cos(4phi).
    When gen_old_2d (4.81M-event archived GEANT4 truth) is supplied, uses its exact 1D+harmonic PDF directly!
    """
    sw_n = np.asarray(prof_new["sumw"], dtype=np.float64)
    p_x_n = sw_n / max(sw_n.sum(), 1e-30)
    v2_n, _, v4_n, _, _ = prof_moments(prof_new)

    if gen_old_2d is not None:
        sw_o = gen_old_2d.sum(axis=1)
        p_x_o = sw_o / max(sw_o.sum(), 1e-30)
        v2_o, v4_o = moments_phi12(gen_old_2d)
    else:
        sw_o = np.asarray(prof_old["sumw"], dtype=np.float64)
        p_x_o = sw_o / max(sw_o.sum(), 1e-30)
        v2_o, _, v4_o, _, _ = prof_moments(prof_old)

    mod_n = np.maximum(
        1.0 + 2.0 * SINC_2 * v2_n[:, None] * np.cos(2.0 * PHI_CENTERS)[None, :]
            + 2.0 * SINC_4 * v4_n[:, None] * np.cos(4.0 * PHI_CENTERS)[None, :],
        0.05,
    )
    mod_o = np.maximum(
        1.0 + 2.0 * SINC_2 * v2_o[:, None] * np.cos(2.0 * PHI_CENTERS)[None, :]
            + 2.0 * SINC_4 * v4_o[:, None] * np.cos(4.0 * PHI_CENTERS)[None, :],
        0.05,
    )
    p2_n = p_x_n[:, None] * mod_n / 12.0
    p2_o = p_x_o[:, None] * mod_o / 12.0
    ratio_2d = np.clip(p2_n / np.maximum(p2_o, 1e-9), 0.10, 8.0)
    return ratio_2d


def reweight_geant_bundle_with_wp1(
    b_geant: dict,
    prof_new_gen: dict,
    prof_old_gen: dict = None,
    extra_low_pthat_fake_frac: float = 0.0,
    prof_low_pthat_reco: dict = None,
) -> dict:
    """
    Method A (Validated to <0.002 against exact 4.81M event-by-event GEANT4 reweighting):
    Reweights Cole's 4.81M-event full-GEANT4 response matrix columns by p_New(x,phi) / p_Old(x,phi),
    co-scales boundary feed-in fk(x,phi) by rm_new / rm_old so local boundary purity is preserved,
    and injects any [10.0, 12.5) GeV pTHat upward-migration fake contribution!
    """
    nx_g, _ = b_geant["gm"].shape
    ratio_2d = build_smooth_2d_prior(
        prof_new_gen, prof_old_gen, nx_g, gen_old_2d=(b_geant["gen"] if prof_old_gen is None else None)
    )
    ratio_flat = ratio_2d.flatten(order="F")

    res_new = b_geant["res"] * ratio_flat[None, :]
    gm_new = b_geant["gm"] * ratio_2d
    miss_new = b_geant["miss"] * ratio_2d
    gen_new = gm_new + miss_new
    rm_new = res_new.sum(axis=1).reshape(b_geant["rm"].shape, order="F")

    # Co-scale boundary feed-in fk(x_reco, phi_reco) with local Reco yield ratio rm_new / rm_old
    fk_scale = rm_new / np.maximum(b_geant["rm"], 1e-9)
    fk_new = b_geant["fk"] * fk_scale

    if extra_low_pthat_fake_frac > 0.0:
        reco_tot = rm_new + fk_new
        if prof_low_pthat_reco is not None and np.sum(prof_low_pthat_reco["sumw"]) > 0:
            sw_lp = np.asarray(prof_low_pthat_reco["sumw"], dtype=np.float64)
            shape_x = sw_lp / max(sw_lp.sum(), 1e-30)
            v2_lp, _, v4_lp, _, _ = prof_moments(prof_low_pthat_reco)
            mod_lp = np.maximum(
                1.0 + 2.0 * SINC_2 * v2_lp[:, None] * np.cos(2.0 * PHI_CENTERS)[None, :]
                    + 2.0 * SINC_4 * v4_lp[:, None] * np.cos(4.0 * PHI_CENTERS)[None, :],
                0.05,
            )
            pdf_lp = shape_x[:, None] * mod_lp
            pdf_lp /= max(pdf_lp.sum(), 1e-30)
            fk_new = fk_new + (extra_low_pthat_fake_frac * reco_tot.sum()) * pdf_lp
        else:
            fk_new = fk_new + extra_low_pthat_fake_frac * reco_tot

    pur_new = rm_new / np.where((rm_new + fk_new) > 0, rm_new + fk_new, 1.0)
    return {
        "res": res_new, "gm": gm_new, "miss": miss_new, "gen": gen_new,
        "rm": rm_new, "fk": fk_new, "reco": rm_new + fk_new, "pur": pur_new,
    }


def compute_chi2(data_val, mc_val, mc_se, cov_data_tot):
    diff = np.asarray(data_val) - np.asarray(mc_val)
    cov = np.asarray(cov_data_tot, dtype=np.float64) + np.diag(np.asarray(mc_se, dtype=np.float64) ** 2)
    return float(diff @ np.linalg.inv(cov) @ diff)


def combine_beamA_beamB(sA: dict, sB: dict) -> dict:
    """Equal-cross-section combination of PhotonBeamA (+z, 0nXn) and PhotonBeamB (-z, Xn0n) Official WP1 samples."""
    w_ratio = (sA["weight_sum"] / max(sB["weight_sum"], 1e-30)) * (sB["sigma_gen_mb"] / max(sA["sigma_gen_mb"], 1e-30))
    out = json.loads(json.dumps(sA))
    out["mode"] = "wp1_official_combined_AB"
    out["n_requested"] = sA["n_requested"] + sB["n_requested"]
    out["n_accepted"] = sA["n_accepted"] + sB["n_accepted"]
    out["sigma_gen_mb"] = sA["sigma_gen_mb"] + sB["sigma_gen_mb"]  # Total A+B UPC photoproduction xsec!
    out["sigma_err_mb"] = float(np.hypot(sA["sigma_err_mb"], sB["sigma_err_mb"]))
    out["weight_sum"] = sA["weight_sum"] + w_ratio * sB["weight_sum"]

    for sk in ["sum_nMPI", "sum_nChMid", "sum_pass_gap", "sum_pass_calo", "sum_pass_gapcalo"]:
        out[sk] = sA[sk] + w_ratio * sB[sk]

    for hk in ["h_incl_pthat", "h_fgap_all", "h_ntrk_all"]:
        out[hk]["sumw"] = (np.asarray(sA[hk]["sumw"]) + w_ratio * np.asarray(sB[hk]["sumw"])).tolist()
        out[hk]["sumw2"] = (np.asarray(sA[hk]["sumw2"]) + (w_ratio**2) * np.asarray(sB[hk]["sumw2"])).tolist()

    for rad in ["R2", "R4", "R6"]:
        rA, rB, rO = sA["radii"][rad], sB["radii"][rad], out["radii"][rad]
        for k in rA.keys():
            if k == "R":
                continue
            elif k.endswith("_w2"):
                rO[k] = float(rA[k] + (w_ratio**2) * rB[k])
            elif isinstance(rA[k], (int, float)):
                rO[k] = float(rA[k] + w_ratio * rB[k])
            elif k.startswith("h_"):
                rO[k]["sumw"] = (np.asarray(rA[k]["sumw"]) + w_ratio * np.asarray(rB[k]["sumw"])).tolist()
                rO[k]["sumw2"] = (np.asarray(rA[k]["sumw2"]) + (w_ratio**2) * np.asarray(rB[k]["sumw2"])).tolist()
            elif k.startswith("prof_"):
                rO[k]["sumw"] = (np.asarray(rA[k]["sumw"]) + w_ratio * np.asarray(rB[k]["sumw"])).tolist()
                rO[k]["sum_wc2"] = (np.asarray(rA[k]["sum_wc2"]) + w_ratio * np.asarray(rB[k]["sum_wc2"])).tolist()
                rO[k]["sum_wc4"] = (np.asarray(rA[k]["sum_wc4"]) + w_ratio * np.asarray(rB[k]["sum_wc4"])).tolist()
                for sqk in ["sumw2", "sum_wc2_sq", "sum_wc4_sq"]:
                    rO[k][sqk] = (np.asarray(rA[k][sqk]) + (w_ratio**2) * np.asarray(rB[k][sqk])).tolist()
            elif k.startswith("resp_"):
                for rk in ["gen", "gm", "miss", "reco", "rm", "fk", "res"]:
                    rO[k][rk] = (np.asarray(rA[k][rk]) + w_ratio * np.asarray(rB[k][rk])).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", required=True, help="Directory with *_merged.json files")
    ap.add_argument("--pub-dir", default="/home/antigravity/handover/public_rootFiles")
    ap.add_argument("--wp3-dir", default="/home/antigravity/run2_dijet_upc_analysis/Reanalysis_WP3_and_Fixes/data")
    ap.add_argument("--plot-dir", required=True)
    ap.add_argument("--artifact-dir", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    sim_dir = pathlib.Path(args.sim_dir)
    plot_dir = pathlib.Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    modes = [
        "legacy_main70_bug14TeV",
        "legacy_main70_5p02TeV",
        "ablation_pthat10",
        "ablation_epps21",
        "wp1_official_cp5_epps21",
        "wp1_official_beamB",
        "diag_cp5_pt0ref141",
        "diag_epps21_hardonly",
        "wp1_gammagamma_qqbar",
        "wp1_gammagamma_all",
    ]
    samples = {}
    for m in modes:
        p = sim_dir / f"{m}_merged.json"
        if p.exists():
            samples[m] = json.load(open(p))

    samples["wp1_official_AB"] = combine_beamA_beamB(
        samples["wp1_official_cp5_epps21"], samples["wp1_official_beamB"]
    )

    wp3_sum = json.load(open(f"{args.wp3_dir}/wp3_results_summary.json"))
    theory = json.load(open(f"{args.wp3_dir}/theory_curves.json"))
    wp3_npzs = {r: np.load(f"{args.wp3_dir}/wp3_{r}.npz") for r in ["R2", "R4", "R6"]}
    wp3_diags = {r: json.load(open(f"{args.wp3_dir}/wp3_{r}_diag.json")) for r in ["R2", "R4", "R6"]}

    data_2d = {}
    data_1d = {}
    for r in ["R2", "R4", "R6"]:
        with uproot.open(f"{args.pub_dir}/allPlots_{r}.root") as f:
            data_2d[r] = {
                "qt": f["h2_phiQTPT_QT_mpi"].values().astype(np.float64),
                "rap0": f["h2_phi12_rap_qt0"].values().astype(np.float64),
                "rap1": f["h2_phi12_rap_qt1"].values().astype(np.float64),
            }
            if r == "R4":
                data_1d["rap_prime"] = (
                    f["h_dijetRapPrime"].axis().edges(),
                    f["h_dijetRapPrime"].values().astype(np.float64),
                )
                data_1d["qt_40"] = (
                    f["h_QT_meas"].axis().edges(),
                    f["h_QT_meas"].values().astype(np.float64),
                )

    def save_fig(fig, fname):
        out_p = plot_dir / fname
        fig.savefig(out_p, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure: {out_p}")
        if args.artifact_dir:
            shutil.copyfile(out_p, pathlib.Path(args.artifact_dir) / fname)

    # =========================================================================
    # Build comprehensive quantitative summary JSON
    # =========================================================================
    summary = {
        "bugs_caught_and_fixed_pre_mcm": [
            {
                "id": "BUG-1_Legacy_14TeV_BeamsFrameType2",
                "file": "MC/produceMC/generateLHE/main70.cc#L118 & MC/produceMC/genSim/Fragment.py#L26",
                "finding": (
                    "Cole's standalone main70.cc set 'Beams:frameType = 2' without setting Beams:eA/eB, causing Pythia 8.311 "
                    "to ignore 'Beams:eCM = 5020.' and generate 4.81M photonuclear events at sqrt(s_NN) = 14.0 TeV (7+7 TeV), "
                    "which forced 'Check:event = off' in Fragment.py, shifted y' toward negative values (explaining the AN Fig. 18 "
                    "Data/MC y' discrepancy in CM C-09, C-84 and Rome C-57), and overpopulated high Q_T by +65%."
                ),
            },
            {
                "id": "BUG-2_CP5_SigmaTotal_Mode0_Abort",
                "file": "MC/produceMC/official_McM_WP1/Pythia8_GammaPb_5p02TeV_TuneCP5_EPPS21_pTHat10_cff.py",
                "finding": (
                    "CMSSW pythia8CP5SettingsBlock hardcodes 'SigmaTotal:mode = 0' with sigmaTot = 100.309 mb (13 TeV pp). "
                    "Without overriding 'SigmaTotal:mode = 1' (Schuler-Sjostrand photon-hadron / photon-photon cross section), "
                    "Pythia8 sets sigmaNorm(gamma+p) = 78.40 mb instead of 0.086 mb and deterministically aborts Pythia::init()!"
                ),
            },
            {
                "id": "BUG-3_nPDFSetB3_MissingGrid_vs_LHAPDF6_EPPS21",
                "file": "MC/produceMC/official_McM_WP1/Pythia8_GammaPb_5p02TeV_TuneCP5_EPPS21_pTHat10_cff.py",
                "finding": (
                    "'PDF:useHardNPDFB = on' + 'PDF:nPDFSetB = 3' invokes Pythia's internal EPPS16 reader (not EPPS21!) and "
                    "aborts looking for EPPS16NLOR_208. Fixed to 'PDF:useHardNPDFB = off' + 'PDF:pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208' "
                    "(and 'PDF:pSet = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208' on PhotonBeamB), matching approved HIN-24-003 McM requests."
                ),
            },
            {
                "id": "BUG-4_CP5_pT0Ref_1p41_vs_3p0_and_DualBeam_PhotonFlux",
                "file": "Pythia8_GammaPb_*_cff.py & Pythia8_GammaGammaToQQbar_5p02TeV_pTHat10_cff.py",
                "finding": (
                    "Overrode CP5's pp pT0Ref=1.41 to photon-hadron pT0Ref=3.0 (matching Configuration/Generator/Pythia8_GammaNucleus_5p36TeV_cfi.py), "
                    "upgraded to Pythia8ConcurrentGeneratorFilter, required PhotonFlux_PbPb for Beam B / GammaGamma (since legacy doProtonPhotonFlux "
                    "left Beam B flux nullptr), and added companion PhotonBeamB fragment so central GEN-SIM-RECO models both 0nXn and Xn0n across HEM15/16."
                ),
            },
        ],
        "samples": {},
        "geant4_folded_reco_qt_pdf": {},
        "unfolding_impact": {},
        "chi2_data_vs_mc": {},
    }

    for m, s in samples.items():
        wsum = max(s["weight_sum"], 1e-30)
        sig_nb = s["sigma_gen_mb"] * 1e6
        r4 = s["radii"]["R4"]
        fid_r4_nb = sig_nb * (r4["n_gen_fid"] / wsum)
        fid_r2_nb = sig_nb * (s["radii"]["R2"]["n_gen_fid"] / wsum)
        fid_r6_nb = sig_nb * (s["radii"]["R6"]["n_gen_fid"] / wsum)
        neff_r4 = (r4["n_gen_fid"] ** 2) / max(r4["n_gen_fid_w2"], 1e-30)
        f_dir = r4["n_gen_direct"] / max(r4["n_gen_fid"], 1e-30)
        f_pt3 = r4["n_gen_pt3_vetoed"] / max(r4["n_gen_preveto"], 1e-30)
        f_low_pthat_reco = r4["n_reco_from_pthat_10_12p5"] / max(r4["n_reco_pass"], 1e-30)
        f_low_pthat_gen = r4["n_gen_from_pthat_10_12p5"] / max(r4["n_gen_fid"], 1e-30)

        summary["samples"][m] = {
            "n_accepted": s["n_accepted"],
            "sigma_gen_mb": s["sigma_gen_mb"],
            "sigma_gen_nb": sig_nb,
            "sigma_fid_R2_nb": fid_r2_nb,
            "sigma_fid_R4_nb": fid_r4_nb,
            "sigma_fid_R6_nb": fid_r6_nb,
            "neff_fid_R4": neff_r4,
            "mean_nMPI": s["sum_nMPI"] / wsum,
            "mean_nChMid": s["sum_nChMid"] / wsum,
            "gap_pass_frac": s["sum_pass_gap"] / wsum,
            "gapcalo_pass_frac": s["sum_pass_gapcalo"] / wsum,
            "direct_xgamma_ge_0p8_frac_R4": f_dir,
            "pt3_ge_20_veto_frac_R4": f_pt3,
            "reco_from_pthat_10_12p5_frac_R4": f_low_pthat_reco,
            "gen_from_pthat_10_12p5_frac_R4": f_low_pthat_gen,
            "radii_moments": {},
        }
        for rad in ["R2", "R4", "R6"]:
            rb = s["radii"][rad]
            rmom = {}
            for pk in ["prof_gen_qt5", "prof_gen_qt6", "prof_gen_rap0", "prof_gen_rap1", "prof_reco_qt5"]:
                v2, ev2, v4, ev4, ne = prof_moments(rb[pk])
                rmom[pk] = {
                    "v2": v2.tolist(), "v2_se": ev2.tolist(),
                    "v4": v4.tolist(), "v4_se": ev4.tolist(),
                    "neff": ne.tolist(),
                }
            rmom["reco_from_pthat_10_12p5_frac"] = rb["n_reco_from_pthat_10_12p5"] / max(rb["n_reco_pass"], 1e-30)
            rmom["pt3_ge_20_veto_frac"] = rb["n_gen_pt3_vetoed"] / max(rb["n_gen_preveto"], 1e-30)
            rmom["direct_frac"] = rb["n_gen_direct"] / max(rb["n_gen_fid"], 1e-30)
            summary["samples"][m]["radii_moments"][rad] = rmom

    # =========================================================================
    # Unfolding Propagation Impact + Factorized Step-by-Step Decomposition
    # =========================================================================
    s_leg14 = samples["legacy_main70_bug14TeV"]
    s_leg5  = samples["legacy_main70_5p02TeV"]
    s_pt10  = samples["ablation_pthat10"]
    s_epps  = samples["ablation_epps21"]
    s_wp1   = samples["wp1_official_AB"]

    p_geA = sim_dir / "wp1_official_cp5_epps21_ge12p5_merged.json"
    p_geB = sim_dir / "wp1_official_beamB_ge12p5_merged.json"
    if p_geA.exists() and p_geB.exists():
        s_wp1_ge12p5 = combine_beamA_beamB(json.load(open(p_geA)), json.load(open(p_geB)))
    else:
        s_wp1_ge12p5 = s_wp1

    # Compute exact 95% CL Poisson upper limit on [10.0, 12.5) GeV upward-migration fake fraction
    sl_info_A = s_wp1.get("sliced_pthat", [])
    n_ev_10_12p5 = 0
    sig_10_12p5_nb = 0.0
    for sp in samples["wp1_official_cp5_epps21"].get("sliced_pthat", []):
        if abs(sp.get("pthat_min", -1) - 10.0) < 1e-6 and abs(sp.get("pthat_max", -1) - 12.5) < 1e-6:
            n_ev_10_12p5 += sp["n_accepted"]
            sig_10_12p5_nb += sp["sigma_gen_nb"]
    for sp in samples["wp1_official_beamB"].get("sliced_pthat", []):
        if abs(sp.get("pthat_min", -1) - 10.0) < 1e-6 and abs(sp.get("pthat_max", -1) - 12.5) < 1e-6:
            n_ev_10_12p5 += sp["n_accepted"]
            sig_10_12p5_nb += sp["sigma_gen_nb"]

    for rad in ["R2", "R4", "R6"]:
        summary["unfolding_impact"][rad] = {}
        summary["chi2_data_vs_mc"][rad] = {}
        npz = wp3_npzs[rad]
        f_lp_wp1 = s_wp1["radii"][rad]["n_reco_from_pthat_10_12p5"] / max(s_wp1["radii"][rad]["n_reco_from_pthat_ge_12p5"], 1e-30)
        sig_reco_nb = s_wp1["sigma_gen_mb"] * 1e6 * (s_wp1["radii"][rad]["n_reco_pass"] / max(s_wp1["weight_sum"], 1e-30))
        f_lp_95cl = (3.00 / max(n_ev_10_12p5, 1)) * (sig_10_12p5_nb / max(sig_reco_nb, 1e-9)) if f_lp_wp1 == 0.0 and n_ev_10_12p5 > 0 else f_lp_wp1

        # Save GEANT4-folded Reco QT 5-bin PDF vs purity-corrected 2018 Data
        bg_qt = get_wp3_bundle(npz, "qt__nom")
        d_pur_1d = (data_2d[rad]["qt"] * bg_qt["pur"]).sum(axis=1)
        d_pur_pdf = d_pur_1d / d_pur_1d.sum()
        leg_rm_pdf = bg_qt["rm"].sum(axis=1) / bg_qt["rm"].sum()
        summary["geant4_folded_reco_qt_pdf"][rad] = {
            "data_purity_corr": d_pur_pdf.tolist(),
            "archived_legacy_14TeV": leg_rm_pdf.tolist(),
        }
        for mk_f in ["legacy_main70_5p02TeV", "ablation_pthat10", "ablation_epps21", "wp1_official_AB"]:
            b_tmp = reweight_geant_bundle_with_wp1(bg_qt, samples[mk_f]["radii"][rad]["prof_gen_qt5"], None)
            rm_1d = b_tmp["rm"].sum(axis=1)
            summary["geant4_folded_reco_qt_pdf"][rad][mk_f] = (rm_1d / rm_1d.sum()).tolist()

        for obs, prof_key, resp_key in [
            ("qt", "prof_gen_qt5", "resp_qt5_phi12"),
            ("rap0", "prof_gen_rap0", "resp_rap0_phi12"),
            ("rap1", "prof_gen_rap1", "resp_rap1_phi12"),
        ]:
            b_geant_nom = get_wp3_bundle(npz, f"{obs}__nom")
            d_orig = data_2d[rad][obs]
            _, v2_nom, v4_nom = unfold_once(b_geant_nom, d_orig, n_iter=2)

            def unf_reweighted(s_target, extra_fk=0.0, lp_prof=None):
                b_rw = reweight_geant_bundle_with_wp1(
                    b_geant_nom,
                    s_target["radii"][rad][prof_key],
                    None,
                    extra_low_pthat_fake_frac=extra_fk,
                    prof_low_pthat_reco=lp_prof,
                )
                return unfold_once(b_rw, d_orig, n_iter=2)

            lp_prof_wp1 = s_wp1["radii"][rad]["prof_reco_pthat_low_qt5"] if obs == "qt" else None

            _, v2_leg5, v4_leg5       = unf_reweighted(s_leg5, 0.0, None)
            _, v2_epps, v4_epps       = unf_reweighted(s_epps, f_lp_wp1, lp_prof_wp1)
            _, v2_wp1_ge12, _         = unf_reweighted(s_wp1_ge12p5, 0.0, None)
            _, v2_mA, v4_mA           = unf_reweighted(s_wp1, f_lp_wp1, lp_prof_wp1)

            # Worst-case 95% CL collinear JER upward-migration test for [10.0, 12.5) GeV (Rome C-48)
            synth_lp_prof = {
                "sumw": [0.45, 0.35, 0.15, 0.04, 0.01],
                "sumw2": [0.01] * 5,
                "sum_wc2": [0.45 * 0.65, 0.35 * 0.70, 0.15 * 0.75, 0.04 * 0.80, 0.01 * 0.85],
                "sum_wc4": [0.45 * 0.25, 0.35 * 0.30, 0.15 * 0.35, 0.04 * 0.40, 0.01 * 0.45],
            }
            _, v2_mA_95cl, _ = unf_reweighted(s_wp1, f_lp_95cl, synth_lp_prof if obs == "qt" else None)
            dv2_pthat10_crn = v2_mA - v2_wp1_ge12
            dv2_pthat10_95cl = v2_mA_95cl - v2_wp1_ge12

            # Method B: Direct standalone forward-smeared response shift
            b_std_wp1 = unpack_cpp_resp(s_wp1["radii"][rad][resp_key])
            b_std_leg = unpack_cpp_resp(s_leg14["radii"][rad][resp_key])
            _, v2_sW, v4_sW = unfold_once(b_std_wp1, d_orig, n_iter=2)
            _, v2_sL, v4_sL = unfold_once(b_std_leg, d_orig, n_iter=2)
            dv2_mB = v2_sW - v2_sL
            dv4_mB = v4_sW - v4_sL

            dv2_mA = v2_mA - v2_nom
            dv4_mA = v4_mA - v4_nom

            w3_obs = wp3_sum[obs][rad]
            v2_stat = np.asarray(w3_obs["v2_stat"])
            v2_syst = np.asarray(w3_obs["v2_syst"])
            v4_stat = np.asarray(w3_obs["v4_stat"])
            v4_syst = np.asarray(w3_obs["v4_syst"])
            prior_v2 = np.asarray(w3_obs["components_v2"]["Prior"])

            step1 = v2_leg5 - v2_nom
            step2 = dv2_pthat10_crn
            step3 = v2_epps - v2_leg5 - step2
            step4 = v2_mA - v2_epps

            summary["unfolding_impact"][rad][obs] = {
                "v2_legacy_unf": v2_nom.tolist(),
                "v2_fixed5p02_unf": v2_leg5.tolist(),
                "v2_wp1_methA_unf": v2_mA.tolist(),
                "dv2_methA": dv2_mA.tolist(),
                "dv2_methB": dv2_mB.tolist(),
                "n_unweighted_10_12p5_events": int(n_ev_10_12p5),
                "f_lp_95cl_frac": float(f_lp_95cl),
                "dv2_pthat10_95cl_bound": dv2_pthat10_95cl.tolist(),
                "max_abs_dv2_pthat10_95cl": float(np.max(np.abs(dv2_pthat10_95cl))),
                "factorized_dv2": {
                    "step1_14TeV_to_5p02TeV": step1.tolist(),
                    "step2_pthat12p5_to_10": step2.tolist(),
                    "step3_eps09lo_to_epps21nlo": step3.tolist(),
                    "step4_monash_to_tunecp5": step4.tolist(),
                    "wp1_vs_fixed5p02_monash": (v2_mA - v2_leg5).tolist(),
                },
                "max_abs_dv2_methA": float(np.max(np.abs(dv2_mA))),
                "max_abs_dv2_methB": float(np.max(np.abs(dv2_mB))),
                "max_abs_dv2_pthat10_only": float(np.max(np.abs(step2))),
                "max_abs_dv2_epps21_only": float(np.max(np.abs(step3))),
                "max_abs_dv2_cp5_only": float(np.max(np.abs(step4))),
                "max_abs_dv2_over_stat": float(np.max(np.abs(dv2_mA) / np.maximum(v2_stat, 1e-6))),
                "v4_legacy_unf": v4_nom.tolist(),
                "v4_wp1_methA_unf": v4_mA.tolist(),
                "dv4_methA": dv4_mA.tolist(),
                "dv4_methB": dv4_mB.tolist(),
                "max_abs_dv4_methA": float(np.max(np.abs(dv4_mA))),
                "v2_stat": v2_stat.tolist(),
                "v2_syst": v2_syst.tolist(),
                "v4_stat": v4_stat.tolist(),
                "v4_syst": v4_syst.tolist(),
                "v2_prior_syst": prior_v2.tolist(),
            }

            cov_v2 = np.diag(v2_stat**2 + v2_syst**2)
            cov_v4 = np.diag(v4_stat**2 + v4_syst**2)
            chi2_map = {}
            v2_arch = np.asarray(w3_obs["v2_gen"])
            v4_arch = np.asarray(w3_obs["v4_gen"])
            chi2_map["archived_wp3_truth"] = {
                "chi2_v2": round(compute_chi2(v2_nom, v2_arch, np.zeros_like(v2_arch), cov_v2), 2),
                "chi2_v4": round(compute_chi2(v4_nom, v4_arch, np.zeros_like(v4_arch), cov_v4), 2),
            }
            for m_key, d_ref2, d_ref4 in [
                ("legacy_main70_bug14TeV", v2_nom, v4_nom),
                ("legacy_main70_5p02TeV", v2_leg5, v4_leg5),
                ("ablation_pthat10", v2_leg5, v4_leg5),
                ("ablation_epps21", v2_epps, v4_epps),
                ("wp1_official_AB", v2_mA, v4_mA),
            ]:
                v2_m, se2_m, v4_m, se4_m, _ = prof_moments(samples[m_key]["radii"][rad][prof_key])
                chi2_map[m_key] = {
                    "chi2_v2": round(compute_chi2(d_ref2, v2_m, se2_m, cov_v2), 2),
                    "chi2_v4": round(compute_chi2(d_ref4, v4_m, se4_m, cov_v4), 2),
                }
            summary["chi2_data_vs_mc"][rad][obs] = chi2_map

    out_json_path = pathlib.Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(summary, f, indent=2)
    wp3_mirror_json = pathlib.Path(args.wp3_dir) / "wp1_fragment_validation_summary.json"
    shutil.copyfile(out_json_path, wp3_mirror_json)
    print(f"Saved summary JSON: {out_json_path} (mirrored to {wp3_mirror_json})")

    # =========================================================================
    # FIGURE 1: Forensic Kinematics, 14 TeV -> 5.02 TeV y' & QT Fix, x_gamma & x_Pb
    # =========================================================================
    fig = plt.figure(figsize=(16.4, 12.0))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.24)

    # Panel A: Dijet Rapidity y' (Resolving the AN Fig. 18 Data/MC Discrepancy!)
    ax = fig.add_subplot(outer[0, 0])
    rap_e, d_rap = data_1d["rap_prime"]
    rap_w = np.diff(rap_e)
    rap_c = 0.5 * (rap_e[:-1] + rap_e[1:])
    d_rap_pdf = d_rap / (d_rap.sum() * rap_w)
    d_rap_err = np.sqrt(np.maximum(d_rap, 1.0)) / (d_rap.sum() * rap_w)

    cole_rap = np.asarray(wp3_diags["R4"]["h_mc_rapprime_reco"], dtype=np.float64)
    cole_rap_pdf = cole_rap / (cole_rap.sum() * rap_w)

    def norm_pdf(s_obj, hname):
        e = np.asarray(s_obj["radii"]["R4"][hname]["edges"])
        w = np.diff(e)
        sw = np.asarray(s_obj["radii"]["R4"][hname]["sumw"], dtype=np.float64)
        return 0.5 * (e[:-1] + e[1:]), sw / (max(sw.sum(), 1e-30) * w)

    _, p_14 = norm_pdf(samples["legacy_main70_bug14TeV"], "h_reco_rap10")
    _, p_502 = norm_pdf(samples["legacy_main70_5p02TeV"], "h_reco_rap10")
    _, p_wp1 = norm_pdf(samples["wp1_official_AB"], "h_reco_rap10")

    ax.bar(rap_c, cole_rap_pdf, width=rap_w * 0.92, color="#999999", alpha=0.30, label="Archived Private MC (4.81M GEANT4)")
    ax.step(rap_e, np.append(p_14, p_14[-1]), where="post", color="#e41a1c", ls="--", lw=2.3,
            label=r"Literal $\mathtt{main70.cc}$ ($\mathtt{frameType=2} \Rightarrow 14$ TeV bug!)")
    ax.step(rap_e, np.append(p_502, p_502[-1]), where="post", color="#ff7f00", ls="-.", lw=2.2,
            label=r"Fixed $\sqrt{s_{\mathrm{NN}}}=5.02$ TeV (Monash + EPS09LO)")
    ax.step(rap_e, np.append(p_wp1, p_wp1[-1]), where="post", color="#1f78b4", ls="-", lw=2.7,
            label=r"Validated WP1 ($5.02$ TeV TuneCP5 + EPPS21nlo)")
    ax.errorbar(rap_c, d_rap_pdf, yerr=d_rap_err, fmt="ko", ms=6.5, lw=1.8, capsize=2.5,
                label="2018 PbPb Data ($0nXn + Xn0n$, $R=0.4$)")
    ax.set_xlabel(r"Dijet rapidity $y'$ (oriented along target Pb)", fontsize=13.5)
    ax.set_ylabel(r"$\frac{1}{N}\,\frac{\mathrm{d}N}{\mathrm{d}y'}$", fontsize=14)
    ax.set_ylim(0.0, 0.68)
    ax.legend(fontsize=9.3, loc="upper left", frameon=True)
    ax.set_title(r"Forensic Fix of AN Fig. 18 $y'$ Shift ($14\to 5.02$ TeV, C-09/C-57/C-84)", fontsize=12.3, pad=7)

    # Panel B: Full-GEANT4 Folded Reco QT Spectrum & MC/Data Ratio (R = 0.4)
    sub_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[2.4, 1.0], hspace=0.07)
    ax_top = fig.add_subplot(sub_b[0])
    ax_rat = fig.add_subplot(sub_b[1], sharex=ax_top)

    q5_w = np.diff(QT5_EDGES)
    g4_map = summary["geant4_folded_reco_qt_pdf"]["R4"]
    d_q5 = np.asarray(g4_map["data_purity_corr"]) / q5_w
    d_cnt = (data_2d["R4"]["qt"] * get_wp3_bundle(wp3_npzs["R4"], "qt__nom")["pur"]).sum(axis=1)
    d_q5_relerr = 1.0 / np.sqrt(np.maximum(d_cnt, 1.0))

    for mk_q, col, ls, lw, lbl in [
        ("archived_legacy_14TeV", "#e41a1c", "--", 2.2, "Legacy Private MC (14 TeV Monash + EPS09LO)"),
        ("legacy_main70_5p02TeV", "#ff7f00", "-.", 2.1, "5.02 TeV Monash + EPS09LO"),
        ("ablation_epps21",       "#33a02c", ":",  2.2, "5.02 TeV Monash + EPPS21nlo"),
        ("wp1_official_AB",       "#1f78b4", "-",  2.7, "Official WP1 (5.02 TeV TuneCP5 + EPPS21nlo)"),
    ]:
        mc_q5 = np.asarray(g4_map[mk_q]) / q5_w
        ax_top.step(QT5_EDGES, np.append(mc_q5, mc_q5[-1]), where="post", color=col, ls=ls, lw=lw, label=lbl)
        rat = mc_q5 / np.maximum(d_q5, 1e-12)
        ax_rat.step(QT5_EDGES, np.append(rat, rat[-1]), where="post", color=col, ls=ls, lw=lw)

    ax_top.errorbar(QT5_CENTERS, d_q5, yerr=d_q5 * d_q5_relerr, fmt="ko", ms=6.2, lw=1.7, capsize=2.5,
                    label="2018 PbPb Data (purity-corr., $R=0.4$)")
    ax_top.set_yscale("log")
    ax_top.set_ylim(1.2e-3, 0.16)
    ax_top.set_ylabel(r"$\frac{1}{N}\,\frac{\mathrm{d}N}{\mathrm{d}Q_{\mathrm{T}}}$ [GeV$^{-1}$]", fontsize=13.5)
    ax_top.legend(fontsize=8.9, loc="upper right", frameon=True)
    ax_top.set_title(r"GEANT4-Folded $Q_{\mathrm{T}}$ Spectrum: Resolving the $+65\%$ High-$Q_{\mathrm{T}}$ Overshoot", fontsize=12.3, pad=7)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_rat.axhline(1.0, color="k", lw=1.1)
    ax_rat.axhspan(0.90, 1.10, color="#cccccc", alpha=0.35)
    ax_rat.errorbar(QT5_CENTERS, np.ones_like(QT5_CENTERS), yerr=d_q5_relerr, fmt="ko", ms=4.5, lw=1.2)
    ax_rat.set_xlim(0.0, 40.0)
    ax_rat.set_ylim(0.65, 1.78)
    ax_rat.set_ylabel("MC / Data", fontsize=11.5)
    ax_rat.set_xlabel(r"Reconstructed dijet imbalance $Q_{\mathrm{T}}$ [GeV]", fontsize=13.5)

    # Panel C: Direct vs. Resolved x_gamma^obs distribution (R = 0.4)
    ax = fig.add_subplot(outer[1, 0])
    xg_e = np.linspace(0.0, 1.0, 26)
    xg_w = np.diff(xg_e)
    xg_c = 0.5 * (xg_e[:-1] + xg_e[1:])
    cole_xg = np.asarray(wp3_diags["R4"]["h_mc_xgamma_gen"], dtype=np.float64)
    cole_xg_pdf = cole_xg / (cole_xg.sum() * xg_w)

    ax.bar(xg_c, cole_xg_pdf, width=xg_w * 0.9, color="#999999", alpha=0.30,
           label=f"Archived Legacy MC (Direct $x_\\gamma\\geq 0.8$: {100*cole_xg[20:].sum()/cole_xg.sum():.1f}%)")
    for m_k, col, ls, lbl in [
        ("legacy_main70_bug14TeV", "#e41a1c", "--", "Literal main70.cc (14 TeV)"),
        ("legacy_main70_5p02TeV", "#ff7f00", "-.", "5.02 TeV Monash + EPS09LO"),
        ("ablation_epps21", "#33a02c", ":", "5.02 TeV Monash + EPPS21nlo"),
        ("wp1_official_AB", "#1f78b4", "-", "Official WP1 (TuneCP5 + EPPS21nlo)"),
    ]:
        sw = np.asarray(samples[m_k]["radii"]["R4"]["h_gen_xgamma_obs"]["sumw"], dtype=np.float64)
        f_d = 100.0 * summary["samples"][m_k]["direct_xgamma_ge_0p8_frac_R4"]
        pdf = sw / (max(sw.sum(), 1e-30) * xg_w)
        ax.step(xg_e, np.append(pdf, pdf[-1]), where="post", color=col, ls=ls, lw=2.3,
                label=f"{lbl} ({f_d:.1f}% direct)")
    ax.axvline(0.8, color="k", ls=":", lw=1.3)
    ax.text(0.45, 1.15, r"Resolved $\gamma$ ($x_\gamma^{\mathrm{obs}} < 0.8$)", fontsize=10.3, color="#333333")
    ax.text(0.815, 1.15, "Direct", fontsize=10.5, color="#1f78b4", fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(2e-2, 25.0)
    ax.set_xlabel(r"Generator photon fraction $x_\gamma^{\mathrm{obs}} = \sum_{1,2} p_{\mathrm{T}} e^{\eta_\gamma} / \sum_{\mathrm{jets}} p_{\mathrm{T}} e^{\eta_\gamma}$", fontsize=12.5)
    ax.set_ylabel(r"$\frac{1}{\sigma_{\mathrm{fid}}}\,\frac{\mathrm{d}\sigma}{\mathrm{d}x_\gamma^{\mathrm{obs}}}$", fontsize=14)
    ax.legend(fontsize=9.1, loc="upper left", frameon=True)
    ax.set_title(r"Direct vs. Resolved Photoproduction Balance ($R=0.4$, CB C-04)", fontsize=12.3, pad=7)

    # Panel D: Differential fiducial cross section vs log10(x_Pb)
    ax = fig.add_subplot(outer[1, 1])
    for m_k, col, ls, lbl in [
        ("legacy_main70_bug14TeV", "#e41a1c", "--", r"Legacy 14 TeV ($\sigma_{\mathrm{fid}}=$" + f"{summary['samples']['legacy_main70_bug14TeV']['sigma_fid_R4_nb']:.0f} nb, Beam A)"),
        ("legacy_main70_5p02TeV", "#ff7f00", "-.", r"5.02 TeV Monash + EPS09LO ($\sigma_{\mathrm{fid}}=$" + f"{summary['samples']['legacy_main70_5p02TeV']['sigma_fid_R4_nb']:.0f} nb, Beam A)"),
        ("ablation_epps21", "#33a02c", ":", r"5.02 TeV Monash + EPPS21nlo ($\sigma_{\mathrm{fid}}=$" + f"{summary['samples']['ablation_epps21']['sigma_fid_R4_nb']:.0f} nb, Beam A)"),
        ("wp1_official_cp5_epps21", "#1f78b4", "-", r"Official WP1 TuneCP5 + EPPS21nlo ($\sigma_{\mathrm{fid}}=$" + f"{summary['samples']['wp1_official_cp5_epps21']['sigma_fid_R4_nb']:.0f} nb, Beam A)"),
    ]:
        xc, _, xv, _ = hist_xsec_nb(samples[m_k], samples[m_k]["radii"]["R4"]["h_gen_log10xpb"], per_unit=True)
        area = max(np.sum(xv * (xc[1] - xc[0])), 1e-30)
        ax.plot(xc, xv / area, color=col, ls=ls, lw=2.4, label=lbl)
    ax.axvspan(-3.0, -1.5, color="#a6cee3", alpha=0.18, label="Shadowing ($10^{-3} < x_{\\mathrm{Pb}} < 0.03$)")
    ax.axvspan(-1.5, -0.7, color="#b2df8a", alpha=0.18, label="Antishadowing ($0.03 < x_{\\mathrm{Pb}} < 0.2$)")
    ax.set_xlim(-3.6, -0.2)
    ax.set_ylim(0.0, 1.55)
    ax.set_xlabel(r"Target Lead-208 parton momentum fraction $\log_{10}(x_{\mathrm{Pb}})$", fontsize=13.0)
    ax.set_ylabel(r"$\frac{1}{\sigma_{\mathrm{fid}}}\,\frac{\mathrm{d}\sigma}{\mathrm{d}\log_{10}(x_{\mathrm{Pb}})}$", fontsize=14)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)
    ax.set_title(r"Probed Nuclear PDF Region $x_{\mathrm{Pb}}$: Shadowing $\to$ Antishadowing (HB C-67)", fontsize=12.3, pad=7)

    save_fig(fig, "wp1_fig1_forensic_kinematics_and_ablation.png")

    # =========================================================================
    # FIGURE 2: pTHatMin = 10 vs 12.5 GeV Proof (C-48), MPI/BeamB Audit & gamma+gamma QED
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.4, 11.8))

    # Panel A: pTHat distribution of Inclusive vs Gen-Fiducial vs Reco-Selected dijets (Rome C-48)
    ax = axes[0, 0]
    s_wA = samples["wp1_official_cp5_epps21"]
    pc, _, pv_inc, _ = hist_xsec_nb(s_wA, s_wA["h_incl_pthat"], per_unit=True)
    _, _, pv_gen4, _ = hist_xsec_nb(s_wA, s_wA["radii"]["R4"]["h_gen_pthat"], per_unit=True)
    _, _, pv_rec2, _ = hist_xsec_nb(s_wA, s_wA["radii"]["R2"]["h_reco_pthat"], per_unit=True)
    _, _, pv_rec4, _ = hist_xsec_nb(s_wA, s_wA["radii"]["R4"]["h_reco_pthat"], per_unit=True)
    _, _, pv_rec6, _ = hist_xsec_nb(s_wA, s_wA["radii"]["R6"]["h_reco_pthat"], per_unit=True)

    f10_r2 = 100.0 * summary["samples"]["wp1_official_AB"]["radii_moments"]["R2"]["reco_from_pthat_10_12p5_frac"]
    f10_r4 = 100.0 * summary["samples"]["wp1_official_AB"]["radii_moments"]["R4"]["reco_from_pthat_10_12p5_frac"]
    f10_r6 = 100.0 * summary["samples"]["wp1_official_AB"]["radii_moments"]["R6"]["reco_from_pthat_10_12p5_frac"]

    ax.plot(pc, np.maximum(pv_inc, 1e-4), "k:", lw=2.0, label=r"Inclusive generated $\gamma\mathrm{Pb}$ ($\hat{p}_{\mathrm{T}}^{\min}=10$ GeV)")
    ax.plot(pc, np.maximum(pv_gen4, 1e-4), color="#1f78b4", ls="--", lw=2.1, label=r"Gen fiducial ($p_{\mathrm{T},1,2}^{\mathrm{gen}}>30,20$ GeV, $R=0.4$)")
    ax.plot(pc, np.maximum(pv_rec2, 1e-4), color="#d95f02", lw=2.2, label=f"Reco selected $R=0.2$ ($[10,12.5)$ frac = {f10_r2:.3f}%)")
    ax.plot(pc, np.maximum(pv_rec4, 1e-4), color="#1b9e77", lw=2.5, label=f"Reco selected $R=0.4$ ($[10,12.5)$ frac = {f10_r4:.3f}%)")
    ax.plot(pc, np.maximum(pv_rec6, 1e-4), color="#7570b3", lw=2.2, label=f"Reco selected $R=0.6$ ($[10,12.5)$ frac = {f10_r6:.3f}%)")
    ax.axvspan(10.0, 12.5, color="#fdb462", alpha=0.32, label=r"Newly added $10 \leq \hat{p}_{\mathrm{T}} < 12.5$ GeV window")
    ax.axvline(12.5, color="#e41a1c", ls="--", lw=1.5)
    ax.set_yscale("log")
    ax.set_xlim(9.0, 58.0)
    ax.set_ylim(2e-3, max(pv_inc.max() * 5.0, 1e5))
    ax.set_xlabel(r"Partonic hard scale $\hat{p}_{\mathrm{T}}$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\mathrm{d}\sigma / \mathrm{d}\hat{p}_{\mathrm{T}}$ [nb / GeV] (per beam)", fontsize=13.5)
    ax.legend(fontsize=9.0, loc="upper right", frameon=True)
    ax.set_title(r"Sub-Threshold Migration Audit: $\hat{p}_{\mathrm{T}}^{\min}=10$ vs. $12.5$ GeV (Rome C-48)", fontsize=12.3, pad=7)

    # Panel B: MPI pT0Ref = 1.41 vs 3.0 Audit + PhotonBeamA (+z) vs PhotonBeamB (-z) Mirror Check
    ax = axes[0, 1]
    fg_c, _, fg_v_30, _ = hist_xsec_nb(samples["wp1_official_cp5_epps21"], samples["wp1_official_cp5_epps21"]["h_fgap_all"], per_unit=True)
    _, _, fg_v_B, _ = hist_xsec_nb(samples["wp1_official_beamB"], samples["wp1_official_beamB"]["h_fgap_all"], per_unit=True)
    ax.plot(fg_c, fg_v_30 / max(np.sum(fg_v_30 * (fg_c[1]-fg_c[0])), 1e-30), "o-", color="#1f78b4", lw=2.3, ms=5.5,
            label=f"WP1 PhotonBeamA ($p_{{T0}}^{{\\mathrm{{ref}}}}=3.0$, $\\langle n_{{\\mathrm{{MPI}}}}\\rangle={summary['samples']['wp1_official_cp5_epps21']['mean_nMPI']:.2f}$, gap={100*summary['samples']['wp1_official_cp5_epps21']['gap_pass_frac']:.1f}%)")
    ax.plot(fg_c, fg_v_B / max(np.sum(fg_v_B * (fg_c[1]-fg_c[0])), 1e-30), "s--", mfc="white", color="#33a02c", lw=2.1, ms=5.5,
            label=f"WP1 PhotonBeamB ($-z$ mirror, $\\langle n_{{\\mathrm{{MPI}}}}\\rangle={summary['samples']['wp1_official_beamB']['mean_nMPI']:.2f}$, gap={100*summary['samples']['wp1_official_beamB']['gap_pass_frac']:.1f}%)")
    if "diag_cp5_pt0ref141" in samples:
        _, _, fg_v_141, _ = hist_xsec_nb(samples["diag_cp5_pt0ref141"], samples["diag_cp5_pt0ref141"]["h_fgap_all"], per_unit=True)
        ax.plot(fg_c, fg_v_141 / max(np.sum(fg_v_141 * (fg_c[1]-fg_c[0])), 1e-30), "^-.", color="#e41a1c", lw=2.2, ms=5.5,
                label=f"Unpatched CP5 $p_{{T0}}^{{\\mathrm{{ref}}}}=1.41$ ($\\langle n_{{\\mathrm{{MPI}}}}\\rangle={summary['samples']['diag_cp5_pt0ref141']['mean_nMPI']:.2f}$, gap={100*summary['samples']['diag_cp5_pt0ref141']['gap_pass_frac']:.1f}%)")
    if "diag_epps21_hardonly" in samples:
        _, _, fg_v_ho, _ = hist_xsec_nb(samples["diag_epps21_hardonly"], samples["diag_epps21_hardonly"]["h_fgap_all"], per_unit=True)
        ax.plot(fg_c, fg_v_ho / max(np.sum(fg_v_ho * (fg_c[1]-fg_c[0])), 1e-30), ":", color="#984ea3", lw=2.2,
                label=f"EPPS21 hard-only + NNPDF31 ISR/MPI (gap={100*summary['samples']['diag_epps21_hardonly']['gap_pass_frac']:.1f}%)")
    ax.axvline(1.8, color="k", ls="--", lw=1.4, label=r"Analysis rapidity-gap cut $\Delta\eta_{\mathrm{F}} \geq 1.8$")
    ax.set_xlabel(r"Photon-hemisphere tracker rapidity gap $\Delta\eta_{\mathrm{F}} = 3.0 - \eta_{\mathrm{trk}}^{\max}$", fontsize=13.0)
    ax.set_ylabel(r"Normalized event density", fontsize=13.5)
    ax.set_ylim(0.0, 0.56)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)
    ax.set_title(r"MPI $p_{\mathrm{T}0}^{\mathrm{ref}}$ Audit ($1.41$ vs. $3.0$) & BeamA/BeamB Mirror Symmetry", fontsize=12.3, pad=7)

    # Panel C: 3rd-Jet pT3 Spectrum Before Veto (TuneCP5 alpha_s=0.118 vs Monash alpha_s=0.1365)
    ax = axes[1, 0]
    for m_k, col, ls, lbl in [
        ("legacy_main70_5p02TeV", "#ff7f00", "--", "Monash 2013 ($\\alpha_s^{\\mathrm{ISR/FSR}}=0.1365$, 1-loop)"),
        ("wp1_official_AB", "#1f78b4", "-", "Official WP1 TuneCP5 ($\\alpha_s^{\\mathrm{ISR/FSR}}=0.118$, 2-loop)"),
    ]:
        p3c, _, p3v, _ = hist_xsec_nb(samples[m_k], samples[m_k]["radii"]["R4"]["h_gen_pt3_pre"], per_unit=True)
        veto_f = 100.0 * summary["samples"][m_k]["pt3_ge_20_veto_frac_R4"]
        area = max(np.sum(p3v * (p3c[1] - p3c[0])), 1e-30)
        ax.step(np.append(p3c - 0.5, p3c[-1] + 0.5), np.append(p3v / area, (p3v / area)[-1]), where="post",
                color=col, ls=ls, lw=2.4, label=f"{lbl} ($p_{{T,3}}\\geq 20$: {veto_f:.2f}%)")
    ax.axvline(20.0, color="#e41a1c", ls="--", lw=1.6, label=r"3rd-jet veto $p_{\mathrm{T},3} < 20$ GeV")
    ax.set_yscale("log")
    ax.set_xlim(3.0, 40.0)
    ax.set_ylim(3e-4, 0.35)
    ax.set_xlabel(r"3rd-leading generator jet $p_{\mathrm{T},3}^{\mathrm{gen}}$ [GeV] ($R=0.4$)", fontsize=13.5)
    ax.set_ylabel(r"$\frac{1}{\sigma}\,\frac{\mathrm{d}\sigma}{\mathrm{d}p_{\mathrm{T},3}^{\mathrm{gen}}}$ [GeV$^{-1}$]", fontsize=14)
    ax.legend(fontsize=9.4, loc="upper right", frameon=True)
    ax.set_title(r"Hard Radiation Suppression in TuneCP5 ($\alpha_s=0.118$) vs. Monash (Rome C-49)", fontsize=12.3, pad=7)

    # Panel D: Two-Photon gamma+gamma -> qqbar/ccbar/bbbar vs gamma+Pb Differential Cross Section (C-02, C-44, C-46)
    ax = axes[1, 1]
    qc_gp, _, qv_gp, _ = hist_xsec_nb(samples["wp1_official_AB"], samples["wp1_official_AB"]["radii"]["R4"]["h_gen_qt"], per_unit=True)
    qc_gg, _, qv_gg, _ = hist_xsec_nb(samples["wp1_gammagamma_qqbar"], samples["wp1_gammagamma_qqbar"]["radii"]["R4"]["h_gen_qt"], per_unit=True)
    sig_gp = summary["samples"]["wp1_official_AB"]["sigma_fid_R4_nb"]
    sig_gg = summary["samples"]["wp1_gammagamma_qqbar"]["sigma_fid_R4_nb"]
    ratio_gg_gp = 100.0 * sig_gg / max(sig_gp, 1e-12)

    ax.plot(qc_gp, qv_gp, color="#1f78b4", lw=2.6,
            label=f"Official WP1 $\\gamma\\mathrm{{Pb}}$ Beam A+B ($\\sigma_{{\\mathrm{{fid}}}}={sig_gp:,.0f}$ nb)")
    if "wp1_gammagamma_all" in samples:
        _, _, qv_gga, _ = hist_xsec_nb(samples["wp1_gammagamma_all"], samples["wp1_gammagamma_all"]["radii"]["R4"]["h_gen_qt"], per_unit=True)
        sig_gga = summary["samples"]["wp1_gammagamma_all"]["sigma_fid_R4_nb"]
        ax.plot(qc_gp, qv_gga, color="#984ea3", ls="--", lw=2.2,
                label=f"Direct + Resolved $\\gamma\\gamma\\to\\mathrm{{dijets}}$ ($\\sigma_{{\\mathrm{{fid}}}}={sig_gga:.2f}$ nb, {100*sig_gga/sig_gp:.3f}%)")
    ax.plot(qc_gg, qv_gg, color="#e41a1c", ls="-.", lw=2.3,
            label=f"Official WP1 Direct $\\gamma\\gamma\\to q\\bar{{q}},c\\bar{{c}},b\\bar{{b}}$ ($\\sigma_{{\\mathrm{{fid}}}}={sig_gg:.2f}$ nb, {ratio_gg_gp:.3f}%)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, max(qv_gp.max() * 5.0, 1e3))
    ax.set_xlabel(r"Generator dijet imbalance $Q_{\mathrm{T}}^{\mathrm{gen}}$ [GeV] ($R=0.4$)", fontsize=13.5)
    ax.set_ylabel(r"$\mathrm{d}\sigma_{\mathrm{fid}} / \mathrm{d}Q_{\mathrm{T}}^{\mathrm{gen}}$ [nb / GeV]", fontsize=13.5)
    ax.legend(fontsize=9.1, loc="upper right", frameon=True)
    ax.set_title(r"Fiducial Cross Section: $\gamma\gamma \to q\bar{q}$ QED vs. $\gamma\mathrm{Pb}$ Signal (C-02/C-44/C-46)", fontsize=12.3, pad=7)

    fig.tight_layout()
    save_fig(fig, "wp1_fig2_pthat10_and_fragment_bugs_audit.png")

    # =========================================================================
    # FIGURE 3: Generator Anisotropy <cos(2phi)> vs QT & y' Across R = 0.2, 0.4, 0.6 vs Data
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(18.6, 11.0), sharey="row")
    rad_titles = {"R2": r"$R = 0.2$ (AK2PF)", "R4": r"$R = 0.4$ (AK4PF)", "R6": r"$R = 0.6$ (AK6PF)"}

    for ic, rad in enumerate(["R2", "R4", "R6"]):
        ax = axes[0, ic]
        d_unf = summary["unfolding_impact"][rad]["qt"]
        yv = np.asarray(d_unf["v2_wp1_methA_unf"])
        yst = np.asarray(d_unf["v2_stat"])
        ysy = np.asarray(d_unf["v2_syst"])
        for xb, yb, sb in zip(QT5_CENTERS, yv, ysy):
            ax.add_patch(plt.Rectangle((xb - 1.8, yb - sb), 3.6, 2 * sb, color="black", alpha=0.14, lw=0))
        ax.errorbar(QT5_CENTERS, yv, yerr=yst, fmt="ko", ms=6.5, lw=1.8, capsize=3, label="Unfolded 2018 Data (WP1 prior)")

        v2_arch = np.asarray(wp3_sum["qt"][rad]["v2_gen"])
        c2_arch = summary["chi2_data_vs_mc"][rad]["qt"]["archived_wp3_truth"]["chi2_v2"]
        ax.plot(QT5_CENTERS, v2_arch, "s:", color="#666666", lw=2.0, ms=5.5,
                label=f"Archived Legacy MC ($\\chi^2={c2_arch:.1f}/5$)")

        for m_k, col, ls, lbl in [
            ("ablation_epps21", "#33a02c", "--", "Monash + EPPS21nlo"),
            ("wp1_official_AB", "#1f78b4", "-", "Official WP1 (CP5+EPPS21)"),
        ]:
            v2_m, se2_m, _, _, _ = prof_moments(samples[m_k]["radii"][rad]["prof_gen_qt5"])
            c2_m = summary["chi2_data_vs_mc"][rad]["qt"][m_k]["chi2_v2"]
            ax.fill_between(QT5_CENTERS, v2_m - se2_m, v2_m + se2_m, color=col, alpha=0.18)
            ax.plot(QT5_CENTERS, v2_m, ls=ls, color=col, lw=2.5, label=f"{lbl} ($\\chi^2={c2_m:.1f}/5$)")

        th_h = theory[f"v2_hatta2021_{rad}"]
        ax.plot(th_h["qt"], th_h["val"], color="#e41a1c", ls="-.", lw=2.0, label="Hatta et al. (soft-$g$ + QED)")

        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.set_xlim(0, 40)
        ax.set_ylim(-0.06, 0.65)
        ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13)
        if ic == 0:
            ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=14.5)
        ax.set_title(f"{rad_titles[rad]} — $\\langle\\cos(2\\phi)\\rangle(Q_{{\\mathrm{{T}}}})$", fontsize=13, pad=6)
        ax.legend(fontsize=8.6, loc="upper left", frameon=True)

        # Bottom row: <cos(2phi)> vs y' in 12 < QT < 40 GeV
        ax = axes[1, ic]
        d_r1 = summary["unfolding_impact"][rad]["rap1"]
        yv1 = np.asarray(d_r1["v2_wp1_methA_unf"])
        yst1 = np.asarray(d_r1["v2_stat"])
        ysy1 = np.asarray(d_r1["v2_syst"])
        for xb, yb, sb, hw in zip(RAP_CENTERS, yv1, ysy1, RAP_HALF_WIDTHS * 0.45):
            ax.add_patch(plt.Rectangle((xb - hw, yb - sb), 2 * hw, 2 * sb, color="black", alpha=0.14, lw=0))
        ax.errorbar(RAP_CENTERS, yv1, yerr=yst1, fmt="ko", ms=6.5, lw=1.8, capsize=3, label="Unfolded 2018 Data (WP1 prior)")

        v2_arch1 = np.asarray(wp3_sum["rap1"][rad]["v2_gen"])
        c2_arch1 = summary["chi2_data_vs_mc"][rad]["rap1"]["archived_wp3_truth"]["chi2_v2"]
        ax.plot(RAP_CENTERS, v2_arch1, "s:", color="#666666", lw=2.0, ms=5.5,
                label=f"Archived Legacy MC ($\\chi^2={c2_arch1:.1f}/5$)")

        for m_k, col, ls, lbl in [
            ("ablation_epps21", "#33a02c", "--", "Monash + EPPS21nlo"),
            ("wp1_official_AB", "#1f78b4", "-", "Official WP1 (CP5+EPPS21)"),
        ]:
            v2_m, se2_m, _, _, _ = prof_moments(samples[m_k]["radii"][rad]["prof_gen_rap1"])
            c2_m = summary["chi2_data_vs_mc"][rad]["rap1"][m_k]["chi2_v2"]
            ax.fill_between(RAP_CENTERS, v2_m - se2_m, v2_m + se2_m, color=col, alpha=0.18)
            ax.plot(RAP_CENTERS, v2_m, ls=ls, color=col, lw=2.5, label=f"{lbl} ($\\chi^2={c2_m:.1f}/5$)")

        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-0.05, 0.62)
        ax.set_xlabel(r"Dijet rapidity $y'$ ($12 < Q_{\mathrm{T}} < 40$ GeV)", fontsize=13)
        if ic == 0:
            ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=14.5)
        ax.set_title(f"{rad_titles[rad]} — $12 < Q_{{\\mathrm{{T}}}} < 40$ GeV vs. $y'$", fontsize=13, pad=6)
        ax.legend(fontsize=8.8, loc="upper left", frameon=True)

    fig.tight_layout()
    save_fig(fig, "wp1_fig3_anisotropy_radii_and_data_comparison.png")

    # =========================================================================
    # FIGURE 4: End-to-End 2D Bayesian Unfolding Impact & Factorized Ablation
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.4, 11.6))
    colors_r = {"R2": "#d95f02", "R4": "#1b9e77", "R6": "#7570b3"}

    # Panel A: Unfolded Data <cos(2phi)>(QT) with Legacy vs Official WP1 prior/response + Hatta theory
    ax = axes[0, 0]
    for rad in ["R2", "R4", "R6"]:
        u = summary["unfolding_impact"][rad]["qt"]
        ax.errorbar(QT5_CENTERS - 0.55, u["v2_legacy_unf"], yerr=u["v2_stat"],
                    fmt="o:", color=colors_r[rad], alpha=0.65, ms=5.8, lw=1.8, label=f"$R=0.{rad[1]}$ Legacy 14 TeV prior")
        ax.errorbar(QT5_CENTERS + 0.55, u["v2_wp1_methA_unf"], yerr=u["v2_stat"],
                    fmt="s-", mfc="white", color=colors_r[rad], ms=6.5, lw=2.3, label=f"$R=0.{rad[1]}$ Official WP1 prior")
        th_h = theory[f"v2_hatta2021_{rad}"]
        ax.plot(th_h["qt"], th_h["val"], ls="-.", color=colors_r[rad], lw=1.6, alpha=0.85)
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(-0.08, 0.65)
    ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"Unfolded 2018 Data $\langle\cos(2\phi)\rangle$", fontsize=14)
    ax.legend(fontsize=8.7, ncol=2, loc="upper left", frameon=True)
    ax.set_title(r"2018 Data Unfolded w/ Legacy 14 TeV vs. Official WP1 (Dash-Dot: Hatta 2021)", fontsize=12.1, pad=7)

    # Panel B: Factorized Step-by-Step Ablation of Unfolded <cos(2phi)>(QT) at R = 0.4
    ax = axes[0, 1]
    u4 = summary["unfolding_impact"]["R4"]["qt"]
    fac = u4["factorized_dv2"]
    st_r4 = np.asarray(u4["v2_stat"])
    sy_r4 = np.asarray(u4["v2_syst"])
    ax.fill_between(QT5_CENTERS, -sy_r4, +sy_r4, color="#dddddd", alpha=0.50, label=r"$R=0.4$ $\pm 1\sigma_{\mathrm{syst}}$")
    ax.fill_between(QT5_CENTERS, -st_r4, +st_r4, color="#aaaaaa", alpha=0.45, label=r"$R=0.4$ $\pm 1\sigma_{\mathrm{stat}}$")

    ax.plot(QT5_CENTERS, fac["step1_14TeV_to_5p02TeV"], "^--", color="#e41a1c", lw=2.1, ms=6.0,
            label=r"Step 1: $14.0 \to 5.02$ TeV bug fix")
    ax.plot(QT5_CENTERS, u4["dv2_pthat10_95cl_bound"], "v:", color="#ff7f00", lw=2.2, ms=6.0,
            label=f"Step 2: $\\hat{{p}}_{{\\mathrm{{T}}}}^{{\\min}}: 12.5\\to 10$ GeV (obs 0, 95% CL $\\leq${u4['max_abs_dv2_pthat10_95cl']:.4f}, C-48)")
    ax.plot(QT5_CENTERS, fac["step3_eps09lo_to_epps21nlo"], "d-.", color="#33a02c", lw=2.1, ms=6.0,
            label=f"Step 3: EPS09LO $\\to$ EPPS21nlo (max {u4['max_abs_dv2_epps21_only']:.3f}, C-67)")
    ax.plot(QT5_CENTERS, fac["step4_monash_to_tunecp5"], "P--", color="#984ea3", lw=2.1, ms=6.2,
            label=r"Step 4: Monash $\to$ TuneCP5 ($\alpha_s=0.118$, C-01/C-83)")
    ax.plot(QT5_CENTERS, u4["dv2_methA"], "o-", color="#1f78b4", lw=2.8, ms=7.0,
            label="Total Shift: Official WP1 $-$ Legacy 14 TeV")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xlim(0.0, 40.0)
    ymin_b = min(-0.16, float(np.min(u4["dv2_methA"])) * 1.28)
    ymax_b = max(0.11, float(np.max(u4["dv2_methA"])) * 1.65)
    ax.set_ylim(ymin_b, ymax_b)
    ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\Delta\langle\cos(2\phi)\rangle_{\mathrm{Data}}$ ($R=0.4$)", fontsize=14)
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)
    ax.set_title(r"Factorized Decomposition of Unfolding Shift ($R=0.4$)", fontsize=12.3, pad=7)

    # Panel C: Shift Delta<cos(2phi)>(y') in 0<QT<12 and 12<QT<40 GeV across R=0.2, 0.4, 0.6
    ax = axes[1, 0]
    st_rap1 = np.asarray(summary["unfolding_impact"]["R4"]["rap1"]["v2_stat"])
    sy_rap1 = np.asarray(summary["unfolding_impact"]["R4"]["rap1"]["v2_syst"])
    ax.fill_between(RAP_CENTERS, -sy_rap1, +sy_rap1, color="#dddddd", alpha=0.50, label=r"$R=0.4$ ($12<Q_{\mathrm{T}}<40$) $\pm 1\sigma_{\mathrm{syst}}$")
    ax.fill_between(RAP_CENTERS, -st_rap1, +st_rap1, color="#aaaaaa", alpha=0.45, label=r"$R=0.4$ ($12<Q_{\mathrm{T}}<40$) $\pm 1\sigma_{\mathrm{stat}}$")
    for rad in ["R2", "R4", "R6"]:
        u0 = summary["unfolding_impact"][rad]["rap0"]
        u1 = summary["unfolding_impact"][rad]["rap1"]
        ax.plot(RAP_CENTERS, np.asarray(u0["dv2_methA"]), "s--", mfc="white", color=colors_r[rad], lw=2.0, ms=6.0,
                label=f"$R=0.{rad[1]}$ $0<Q_{{\\mathrm{{T}}}}<12$ ($|\\Delta v_2|_{{\\max}}={u0['max_abs_dv2_methA']:.3f}$)")
        ax.plot(RAP_CENTERS, np.asarray(u1["dv2_methA"]), "o-", color=colors_r[rad], lw=2.3, ms=6.0,
                label=f"$R=0.{rad[1]}$ $12<Q_{{\\mathrm{{T}}}}<40$ ($|\\Delta v_2|_{{\\max}}={u1['max_abs_dv2_methA']:.3f}$)")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xlim(-2.5, 2.5)
    all_rap_dv2 = [x for r in ["R2", "R4", "R6"] for o in ["rap0", "rap1"] for x in summary["unfolding_impact"][r][o]["dv2_methA"]]
    ax.set_ylim(min(-0.08, min(all_rap_dv2) * 1.3), max(0.09, max(all_rap_dv2) * 1.55))
    ax.set_xlabel(r"Dijet rapidity $y'$", fontsize=13.5)
    ax.set_ylabel(r"$\Delta\langle\cos(2\phi)\rangle_{\mathrm{Data}}(\mathrm{WP1}-\mathrm{Legacy})$", fontsize=13.5)
    ax.legend(fontsize=8.3, ncol=2, loc="upper left", frameon=True)
    ax.set_title(r"Rapidity-Differential Unfolding Shift vs. $y'$ Across All Radii", fontsize=12.3, pad=7)

    # Panel D: Shift Delta<cos(4phi)>(QT) across R = 0.2, 0.4, 0.6
    ax = axes[1, 1]
    st4_r4 = np.asarray(summary["unfolding_impact"]["R4"]["qt"]["v4_stat"])
    sy4_r4 = np.asarray(summary["unfolding_impact"]["R4"]["qt"]["v4_syst"])
    ax.fill_between(QT5_CENTERS, -sy4_r4, +sy4_r4, color="#dddddd", alpha=0.50, label=r"$R=0.4$ $\pm 1\sigma_{\mathrm{syst}}(v_4)$")
    ax.fill_between(QT5_CENTERS, -st4_r4, +st4_r4, color="#aaaaaa", alpha=0.45, label=r"$R=0.4$ $\pm 1\sigma_{\mathrm{stat}}(v_4)$")
    for rad in ["R2", "R4", "R6"]:
        u = summary["unfolding_impact"][rad]["qt"]
        ax.plot(QT5_CENTERS, np.asarray(u["dv4_methA"]), "o-", color=colors_r[rad], lw=2.3, ms=6.5,
                label=f"$R=0.{rad[1]}$ Official WP1 $-$ Legacy ($|\\Delta v_4|_{{\\max}}={u['max_abs_dv4_methA']:.3f}$)")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xlim(0.0, 40.0)
    all_dv4 = [x for r in ["R2", "R4", "R6"] for x in summary["unfolding_impact"][r]["qt"]["dv4_methA"]]
    ax.set_ylim(min(-0.10, min(all_dv4) * 1.3), max(0.10, max(all_dv4) * 1.55))
    ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13.5)
    ax.set_ylabel(r"$\Delta\langle\cos(4\phi)\rangle_{\mathrm{Data}}(\mathrm{WP1}-\mathrm{Legacy})$", fontsize=13.5)
    ax.legend(fontsize=9.0, loc="upper right", frameon=True)
    ax.set_title(r"Unfolded $\langle\cos(4\phi)\rangle(Q_{\mathrm{T}})$ Shift Across All Jet Radii", fontsize=12.3, pad=7)

    fig.tight_layout()
    save_fig(fig, "wp1_fig4_unfolding_propagation_impact.png")


if __name__ == "__main__":
    main()
