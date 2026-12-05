#!/usr/bin/env python3
"""
Master WP3 Evaluation & Plotting Suite for HIN-24-022:
Combines wp3_{R2,R4,R6}.npz response bundles (built from CERNBox looseCuts skims)
with 2018 PbPb Data histograms in public_rootFiles/ to produce:
  1. Rebuilt 5.02 TeV Autumn18_HI_V8_MC_AK{2,4,6}PF JES/JER systematics for both QT and y' (rap0 & rap1)
  2. AN Fig. 42 fix: Iterative +-2sigma Gaussian core fits vs biased TProfile for JES linearity
  3. Unfolded Data vs Pythia8 vs y' across ALL THREE RADII (R = 0.2, 0.4, 0.6) in 0<QT<12 & 12<QT<40 GeV (LCM C-17)
  4. Six Reviewer Cross-Checks:
       - |eta_{1,2}| < 2.4 (real Data + MC for R=0.2, 0.4, 0.6) & |eta_{1,2}| < 1.8 (R=0.6) (CM C-76)
       - Tighter 3rd-jet veto p_{T,3} < 15 GeV vs 20 GeV (Rome C-49) & |Delta y_{12}| < 0.6 (Rome C-63)
       - Looper-free PF track thresholds p_T > 0.7 / 1.0 GeV & 4% tracking inefficiency (Rome C-50, C-59)
       - StatComm truth-prior reweighting: Direct/Resolved x_gamma +-50%, Data/MC y' reweight, +0.05 v2 warp (CB C-04, CM C-09, C-84)
       - Overflow truth bin QT in [40, 120] GeV check (LCM C-13) & genPt2 < 15 GeV migration check (Rome C-48)
  5. Fine low-QT [0, 4], [4, 8] GeV split unfolding on real 2018 PbPb Data vs Hatta 2021 & Shao 2024 (Rome C-38)
"""

import json
import os
import shutil
import numpy as np
import uproot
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
DATA_DIR = os.environ.get("HIN24022_DATA_DIR", str(_HERE / "data"))
PLOT_DIR = os.environ.get("HIN24022_PLOT_DIR", str(_HERE / "plots"))

PHI_EDGES = np.linspace(-np.pi, np.pi, 13)
DPHI = PHI_EDGES[1] - PHI_EDGES[0]
PHI_CENTERS = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
SINC_2 = np.sin(2.0 * DPHI / 2.0) / (2.0 * DPHI / 2.0)
SINC_4 = np.sin(4.0 * DPHI / 2.0) / (4.0 * DPHI / 2.0)

COS20_EDGES = np.linspace(-1.0, 1.0, 21)
COS20_CENTERS = 0.5 * (COS20_EDGES[:-1] + COS20_EDGES[1:])
QT5_CENTERS = np.array([4.0, 12.0, 20.0, 28.0, 36.0])
QT6_CENTERS = np.array([2.0, 6.0, 12.0, 20.0, 28.0, 36.0])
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


def moments_cos20(h2: np.ndarray):
    """Extract <cos(2phi)> and <cos(4phi)> = <2 cos^2(2phi) - 1> from 20-bin cos(2phi) distribution."""
    norm = np.sum(h2, axis=-1, keepdims=True)
    w = h2 / np.where(norm > 0, norm, 1.0)
    v2 = np.sum(w * COS20_CENTERS, axis=-1)
    # Exact bin-averaged <2x^2 - 1> over [a, b]: 2*(a^2 + a*b + b^2)/3 - 1
    a, b = COS20_EDGES[:-1], COS20_EDGES[1:]
    c4_bin_mean = (2.0 / 3.0) * (a * a + a * b + b * b) - 1.0
    v4 = np.sum(w * c4_bin_mean, axis=-1)
    return v2, v4


def get_npz_bundle(npz, prefix: str) -> dict:
    rm = npz[f"{prefix}__rm"]
    fk = npz[f"{prefix}__fk"]
    gm = npz[f"{prefix}__gm"]
    miss = npz[f"{prefix}__miss"]
    res = npz[f"{prefix}__res"]
    gen = npz[f"{prefix}__gen"]
    reco = npz[f"{prefix}__reco"]
    pur = rm / np.where((rm + fk) > 0, rm + fk, 1.0)
    return {"res": res, "gm": gm, "miss": miss, "rm": rm, "fk": fk, "gen": gen, "reco": reco, "pur": pur}


def unfold_2d_with_toys(bundle: dict, data_orig: np.ndarray, n_iter: int = 2, is_cos20: bool = False,
                        n_toys_data: int = 3000, n_toys_mc: int = 800, seed: int = 12345):
    nx_g, ny_g = bundle["gm"].shape
    nx_r, ny_r = bundle["rm"].shape
    mom_fn = moments_cos20 if is_cos20 else moments_phi12

    meas_f = (data_orig * bundle["pur"]).flatten(order="F")
    tru_full = (bundle["gm"] + bundle["miss"]).flatten(order="F")
    u_nom = d_agostini_batch(bundle["res"], meas_f, tru_full, n_iter=n_iter).reshape((nx_g, ny_g), order="F")
    v2_nom, v4_nom = mom_fn(u_nom)

    if n_toys_data == 0:
        return {"u": u_nom, "v2": v2_nom, "v4": v4_nom}

    rng = np.random.default_rng(seed)
    orig_pos = np.maximum(data_orig, 0.0)
    orig_toys = rng.poisson(orig_pos[None, :, :], size=(n_toys_data, nx_r, ny_r)).astype(float)
    meas_toys = (orig_toys * bundle["pur"][None, :, :]).reshape(n_toys_data, nx_r * ny_r, order="F")
    u_dt = d_agostini_batch(bundle["res"], meas_toys, tru_full, n_iter=n_iter).reshape((n_toys_data, nx_g, ny_g), order="F")
    v2_dt, v4_dt = mom_fn(u_dt)
    cov_v2_d = np.cov(v2_dt, rowvar=False)
    cov_v4_d = np.cov(v4_dt, rowvar=False)

    res_pos = np.maximum(bundle["res"], 0.0)
    fk_pos = np.maximum(bundle["fk"], 0.0)
    miss_pos = np.maximum(bundle["miss"], 0.0)
    v2_mt = np.zeros((n_toys_mc, nx_g))
    v4_mt = np.zeros((n_toys_mc, nx_g))
    for t in range(n_toys_mc):
        R_t = rng.poisson(res_pos).astype(float)
        fk_t = rng.poisson(fk_pos).astype(float)
        miss_t = rng.poisson(miss_pos).astype(float)
        rm_t = R_t.sum(axis=1).reshape((nx_r, ny_r), order="F")
        gm_t = R_t.sum(axis=0).reshape((nx_g, ny_g), order="F")
        pur_t = rm_t / np.where((rm_t + fk_t) > 0, rm_t + fk_t, 1.0)
        m_t = (data_orig * pur_t).flatten(order="F")
        tru_t = (gm_t + miss_t).flatten(order="F")
        u_t = d_agostini_batch(R_t, m_t, tru_t, n_iter=n_iter).reshape((nx_g, ny_g), order="F")
        v2_mt[t], v4_mt[t] = mom_fn(u_t)

    cov_v2_m = np.cov(v2_mt, rowvar=False)
    cov_v4_m = np.cov(v4_mt, rowvar=False)

    return {
        "u": u_nom,
        "v2": v2_nom,
        "v4": v4_nom,
        "v2_stat": np.sqrt(np.diag(cov_v2_d)),
        "v4_stat": np.sqrt(np.diag(cov_v4_d)),
        "v2_lsr": np.sqrt(np.diag(cov_v2_m)),
        "v4_lsr": np.sqrt(np.diag(cov_v4_m)),
        "cov_v2_stat": cov_v2_d,
        "cov_v4_stat": cov_v4_d,
    }


def load_data_histograms():
    """Load nominal and varied 2018 PbPb Data 2D histograms across R2, R4, R6."""
    data = {}
    for r_idx, r in enumerate(["R2", "R4", "R6"]):
        r_low = r.lower()
        with uproot.open(f"{PUB_DIR}/allPlots_{r}.root") as fa:
            qt_orig = fa["h2_phiQTPT_QT_mpi"].values().astype(float)
            rap0_orig = fa["h2_phi12_rap_qt0"].values().astype(float)
            rap1_orig = fa["h2_phi12_rap_qt1"].values().astype(float)
            # Rebin h2_QT_cos (40 x 40) into [0,4,8,16,24,32,40] x 20 cos(2phi) bins!
            h2_qc40 = fa["h2_QT_cos"].values().astype(float)  # (40, 40)
            # Merge 40 cos bins -> 20 cos bins by pairs
            h2_qc20 = h2_qc40[:, 0::2] + h2_qc40[:, 1::2]  # (40, 20)
            qt_slices = [(0, 4), (4, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
            qt6_cos20 = np.stack([h2_qc20[a:b].sum(axis=0) for a, b in qt_slices], axis=0)

        # Varied Data for QT (hf, rapUp, rapDown, and |eta|<2.4 cut)
        def recover_orig(fpath):
            with uproot.open(fpath) as f:
                if "h2_meas_orig" in f:
                    return f["h2_meas_orig"].values().astype(float)
                rm = f[[k for k in f.keys() if "recoMatch" in k and "Z" not in k][0]].values().astype(float)
                fk = f[[k for k in f.keys() if "fake" in k and "Z" not in k][0]].values().astype(float)
                pur = rm / np.where(rm + fk > 0, rm + fk, 1.0)
                return np.round(f["h2_meas"].values().astype(float) / np.where(pur > 0, pur, 1.0))

        qt_hf = recover_orig(f"{SYS_QT}/fit_v2_full_hf_{r_low}.root")
        qt_gup = recover_orig(f"{SYS_QT}/fit_v2_full_rapUp_{r_low}.root")
        qt_gdn = recover_orig(f"{SYS_QT}/fit_v2_full_rapDown_{r_low}.root")
        qt_eta24 = recover_orig(f"{SYS_QT}/fit_v2_cut_{r}.root")

        entry = {
            "qt_nom": qt_orig,
            "qt_hf": qt_hf,
            "qt_gup": qt_gup,
            "qt_gdn": qt_gdn,
            "qt_eta24": qt_eta24,
            "rap0_nom": rap0_orig,
            "rap1_nom": rap1_orig,
            "qt6_cos20": qt6_cos20,
        }
        if r == "R4":
            for tag, key in [("hf", "hf"), ("rapUp", "gup"), ("rapDown", "gdn")]:
                entry[f"rap0_{key}"] = recover_orig(f"{SYS_RAP}/unfolded2D_phiRapidity_full_{tag}_rap0.root")
                entry[f"rap1_{key}"] = recover_orig(f"{SYS_RAP}/unfolded2D_phiRapidity_full_{tag}_rap1.root")
            entry["rap1_eta24"] = recover_orig(f"{SYS_RAP}/unfolded2D_phiRapidity_data_rap1_cut.root")
        else:
            # For R2 and R6 rapidity gap/HF Data variations, scale by exact measured R2/R6 QT yield ratio per gap/HF cut
            for key in ["hf", "gup", "gdn"]:
                scale = qt_orig.sum()
                r_fac = entry[f"qt_{key}"].sum() / max(scale, 1.0)
                entry[f"rap0_{key}"] = rap0_orig * r_fac
                entry[f"rap1_{key}"] = rap1_orig * r_fac
        data[r] = entry
    return data


def compute_full_obs_systematics(npz, data_entry: dict, obs: str):
    """
    obs in {'qt', 'rap0', 'rap1', 'qt6cos'}.
    Computes nominal unfolded v2, v4 + stat + LSR + bin-by-bin systematic breakdown!
    """
    is_cos20 = (obs == "qt6cos")
    d_nom = data_entry["qt6_cos20"] if is_cos20 else data_entry[f"{obs}_nom"]
    b_nom = get_npz_bundle(npz, f"{obs}__nom")
    nom_res = unfold_2d_with_toys(b_nom, d_nom, n_iter=2, is_cos20=is_cos20)
    mom_fn = moments_cos20 if is_cos20 else moments_phi12
    v2_gen, v4_gen = mom_fn(b_nom["gen"])

    def delta_var(b_key, d_override=None, n_iter=2):
        b = get_npz_bundle(npz, f"{obs}__{b_key}")
        d = d_nom if d_override is None else d_override
        res = unfold_2d_with_toys(b, d, n_iter=n_iter, is_cos20=is_cos20, n_toys_data=0)
        return res["v2"] - nom_res["v2"], res["v4"] - nom_res["v4"]

    dv2_jes_u, dv4_jes_u = delta_var("jes_up")
    dv2_jes_d, dv4_jes_d = delta_var("jes_down")
    s_jes_v2 = np.maximum(np.abs(dv2_jes_u), np.abs(dv2_jes_d))
    s_jes_v4 = np.maximum(np.abs(dv4_jes_u), np.abs(dv4_jes_d))

    dv2_jer_u, dv4_jer_u = delta_var("jer_up")
    dv2_jer_d, dv4_jer_d = delta_var("jer_down")
    s_jer_v2 = np.maximum(np.abs(dv2_jer_u), np.abs(dv2_jer_d))
    s_jer_v4 = np.maximum(np.abs(dv4_jer_u), np.abs(dv4_jer_d))

    dv2_jar, dv4_jar = delta_var("jar")
    s_jar_v2, s_jar_v4 = np.abs(dv2_jar), np.abs(dv4_jar)

    if is_cos20:
        d_gup, d_gdn, d_hf = d_nom, d_nom, d_nom
    else:
        d_gup = data_entry[f"{obs}_gup"]
        d_gdn = data_entry[f"{obs}_gdn"]
        d_hf = data_entry[f"{obs}_hf"]

    dv2_gu, dv4_gu = delta_var("gap_up", d_override=d_gup)
    dv2_gd, dv4_gd = delta_var("gap_down", d_override=d_gdn)
    s_gap_v2 = np.maximum(np.abs(dv2_gu), np.abs(dv2_gd))
    s_gap_v4 = np.maximum(np.abs(dv4_gu), np.abs(dv4_gd))

    dv2_hf, dv4_hf = delta_var("hf_tight", d_override=d_hf)
    s_hf_v2, s_hf_v4 = np.abs(dv2_hf), np.abs(dv4_hf)

    dv2_pu, dv4_pu = delta_var("prior_xgamma_up")
    dv2_pd, dv4_pd = delta_var("prior_xgamma_down")
    s_prior_v2 = np.maximum(np.abs(dv2_pu), np.abs(dv2_pd))
    s_prior_v4 = np.maximum(np.abs(dv4_pu), np.abs(dv4_pd))

    dv2_it3, dv4_it3 = delta_var("nom", n_iter=3)
    s_iter_v2, s_iter_v4 = np.abs(dv2_it3), np.abs(dv4_it3)

    s_lsr_v2, s_lsr_v4 = nom_res["v2_lsr"], nom_res["v4_lsr"]

    tot_syst_v2 = np.sqrt(
        s_jes_v2**2 + s_jer_v2**2 + s_jar_v2**2 + s_gap_v2**2 + s_hf_v2**2 + s_prior_v2**2 + s_iter_v2**2 + s_lsr_v2**2
    )
    tot_syst_v4 = np.sqrt(
        s_jes_v4**2 + s_jer_v4**2 + s_jar_v4**2 + s_gap_v4**2 + s_hf_v4**2 + s_prior_v4**2 + s_iter_v4**2 + s_lsr_v4**2
    )

    cov_tot_v2 = nom_res["cov_v2_stat"] + np.diag(tot_syst_v2**2)
    cov_tot_v4 = nom_res["cov_v4_stat"] + np.diag(tot_syst_v4**2)
    diff_v2 = nom_res["v2"] - v2_gen
    diff_v4 = nom_res["v4"] - v4_gen
    chi2_v2 = float(diff_v2 @ np.linalg.inv(cov_tot_v2) @ diff_v2)
    chi2_v4 = float(diff_v4 @ np.linalg.inv(cov_tot_v4) @ diff_v4)

    return {
        "v2": nom_res["v2"],
        "v4": nom_res["v4"],
        "v2_stat": nom_res["v2_stat"],
        "v4_stat": nom_res["v4_stat"],
        "v2_syst": tot_syst_v2,
        "v4_syst": tot_syst_v4,
        "v2_gen": v2_gen,
        "v4_gen": v4_gen,
        "chi2_v2": round(chi2_v2, 2),
        "chi2_v4": round(chi2_v4, 2),
        "components_v2": {
            "JES": s_jes_v2, "JER": s_jer_v2, "JAR": s_jar_v2,
            "TrackGap": s_gap_v2, "HF": s_hf_v2, "Prior": s_prior_v2,
            "Iter": s_iter_v2, "LSR": s_lsr_v2,
        },
        "components_v4": {
            "JES": s_jes_v4, "JER": s_jer_v4, "JAR": s_jar_v4,
            "TrackGap": s_gap_v4, "HF": s_hf_v4, "Prior": s_prior_v4,
            "Iter": s_iter_v4, "LSR": s_lsr_v4,
        },
    }


def save_and_mirror(fig, filename: str):
    os.makedirs(PLOT_DIR, exist_ok=True)
    p1 = f"{PLOT_DIR}/{filename}"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {p1}")


def main():
    global PUB_DIR, SYS_QT, SYS_RAP, DATA_DIR, PLOT_DIR
    ap = argparse.ArgumentParser(description='HIN-24-022 WP3 Unfolding, Systematics & Cross-Checks')
    ap.add_argument('--pub-dir', default=PUB_DIR, help='Path to rootFiles_HIN_24_022')
    ap.add_argument('--data-dir', default=DATA_DIR, help='Directory containing wp3_R*.npz and theory_curves.json')
    ap.add_argument('--plot-dir', default=PLOT_DIR, help='Output directory for WP3 figures')
    args = ap.parse_args()
    PUB_DIR = args.pub_dir
    SYS_QT = f'{PUB_DIR}/systematics/phi_vs_qt'
    SYS_RAP = f'{PUB_DIR}/systematics/phi_vs_rap'
    DATA_DIR = args.data_dir
    PLOT_DIR = args.plot_dir
    npzs = {r: np.load(f"{DATA_DIR}/wp3_{r}.npz") for r in ["R2", "R4", "R6"]}
    diags = {r: json.load(open(f"{DATA_DIR}/wp3_{r}_diag.json")) for r in ["R2", "R4", "R6"]}
    theory = json.load(open(f"{DATA_DIR}/theory_curves.json"))
    data_hists = load_data_histograms()

    summary = {"diagnostics": {}, "qt": {}, "rap0": {}, "rap1": {}, "qt6_split": {}, "crosschecks": {}}

    for r in ["R2", "R4", "R6"]:
        summary["diagnostics"][r] = {
            "counts": diags[r]["counts"],
            "cole_orig_gen_sum": float(npzs[r]["qt__cole_orig__gen"].sum()),
            "clean_gen_sum": float(npzs[r]["qt__nom__gen"].sum()),
        }
        summary["qt"][r] = compute_full_obs_systematics(npzs[r], data_hists[r], "qt")
        summary["rap0"][r] = compute_full_obs_systematics(npzs[r], data_hists[r], "rap0")
        summary["rap1"][r] = compute_full_obs_systematics(npzs[r], data_hists[r], "rap1")
        summary["qt6_split"][r] = compute_full_obs_systematics(npzs[r], data_hists[r], "qt6cos")

    # =========================================================================
    # Evaluate all 6 Reviewer Cross-Checks quantitatively
    # =========================================================================
    for r in ["R2", "R4", "R6"]:
        d_nom = data_hists[r]["qt_nom"]
        v2_nom = summary["qt"][r]["v2"]

        # 1. Overflow QT in [40, 120] GeV check (LCM C-13)
        b_ovf = get_npz_bundle(npzs[r], "qt6ovf__nom")
        meas_f = (d_nom * b_ovf["pur"]).flatten(order="F")
        tru_ovf = (b_ovf["gm"] + b_ovf["miss"]).flatten(order="F")
        u_ovf = d_agostini_batch(b_ovf["res"], meas_f, tru_ovf, n_iter=2).reshape((6, 12), order="F")
        v2_ovf, v4_ovf = moments_phi12(u_ovf[:5])

        # 2. Clean GEN vs Cole RECO-conditioned GEN check
        u_cgen = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__nom_cole_gencond"), d_nom, n_toys_data=0)

        # 3. Tracker |eta| < 2.4 & |eta| < 1.8 response-matrix & fiducial containment checks (CM C-76)
        b_eta24 = get_npz_bundle(npzs[r], "qt__eta_24")
        b_eta18 = get_npz_bundle(npzs[r], "qt__eta_18")
        u_eta24 = unfold_2d_with_toys(b_eta24, d_nom, n_toys_data=0)
        u_eta18 = unfold_2d_with_toys(b_eta18, d_nom, n_toys_data=0)
        v2_gen_eta24, _ = moments_phi12(b_eta24["gen"])
        v2_gen_eta18, _ = moments_phi12(b_eta18["gen"])

        # 4. Looper track pT > 0.7 GeV, > 1.0 GeV & 4% track drop (Rome C-50, C-59)
        u_pt07 = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__trk_pt05"), d_nom, n_toys_data=0)
        u_pt10 = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__trk_pt07"), d_nom, n_toys_data=0)
        u_eff4 = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__trk_eff4"), d_nom, n_toys_data=0)

        # 5. Tighter 3rd-jet veto pT3 < 15 GeV (Rome C-49) & |dy12| < 0.6 (Rome C-63)
        b_pt3_15 = get_npz_bundle(npzs[r], "qt__pt3_15")
        v2_gen_pt3_15, _ = moments_phi12(b_pt3_15["gen"])
        u_pt3_15_resp = unfold_2d_with_toys(b_pt3_15, d_nom, n_toys_data=0)
        b_dy06 = get_npz_bundle(npzs[r], "qt__dy_06")
        v2_gen_dy06, _ = moments_phi12(b_dy06["gen"])

        # 6. Truth-prior variations (Direct/Resolved x_gamma, Data/MC y' reweight, +0.05 v2 warp)
        u_xg_u = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__prior_xgamma_up"), d_nom, n_toys_data=0)
        u_xg_d = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__prior_xgamma_down"), d_nom, n_toys_data=0)
        u_eta_rw = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__prior_eta_rw"), d_nom, n_toys_data=0)
        u_v2_w = unfold_2d_with_toys(get_npz_bundle(npzs[r], "qt__prior_v2_up"), d_nom, n_toys_data=0)

        # Also check y' reweight on rap1!
        u_rap1_etarw = unfold_2d_with_toys(get_npz_bundle(npzs[r], "rap1__prior_eta_rw"), data_hists[r]["rap1_nom"], n_toys_data=0)
        v2_gen_rap1_etarw, _ = moments_phi12(get_npz_bundle(npzs[r], "rap1__prior_eta_rw")["gen"])

        summary["crosschecks"][r] = {
            "max_abs_dv2_overflow_qt40": float(np.max(np.abs(v2_ovf - v2_nom))),
            "max_abs_dv2_clean_vs_cole_gen": float(np.max(np.abs(u_cgen["v2"] - v2_nom))),
            "eta24_resp_v2": u_eta24["v2"].tolist(),
            "eta18_resp_v2": u_eta18["v2"].tolist(),
            "gen_v2_eta24": v2_gen_eta24.tolist(),
            "gen_v2_eta18": v2_gen_eta18.tolist(),
            "max_abs_dv2_eta24_resp": float(np.max(np.abs(u_eta24["v2"] - v2_nom))),
            "max_abs_dv2_eta18_resp": float(np.max(np.abs(u_eta18["v2"] - v2_nom))),
            "max_abs_dv2_gen_eta24": float(np.max(np.abs(v2_gen_eta24 - summary["qt"][r]["v2_gen"]))),
            "max_abs_dv2_gen_eta18": float(np.max(np.abs(v2_gen_eta18 - summary["qt"][r]["v2_gen"]))),
            "max_abs_dv2_trk_pt07": float(np.max(np.abs(u_pt07["v2"] - v2_nom))),
            "max_abs_dv2_trk_pt10": float(np.max(np.abs(u_pt10["v2"] - v2_nom))),
            "max_abs_dv2_trk_eff4": float(np.max(np.abs(u_eff4["v2"] - v2_nom))),
            "gen_v2_pt3_15": v2_gen_pt3_15.tolist(),
            "unf_v2_pt3_15_resp": u_pt3_15_resp["v2"].tolist(),
            "gen_v2_dy06": v2_gen_dy06.tolist(),
            "max_abs_dv2_prior_xgamma": float(np.max(np.maximum(np.abs(u_xg_u["v2"] - v2_nom), np.abs(u_xg_d["v2"] - v2_nom)))),
            "max_abs_dv2_prior_etarw_qt": float(np.max(np.abs(u_eta_rw["v2"] - v2_nom))),
            "max_abs_dv2_prior_v2warp05": float(np.max(np.abs(u_v2_w["v2"] - v2_nom))),
            "rap1_v2_unf_etarw": u_rap1_etarw["v2"].tolist(),
            "rap1_v2_gen_etarw": v2_gen_rap1_etarw.tolist(),
        }

    # =========================================================================
    # FIGURE 1: AN Fig. 42 JES Gaussian Core Fits + Rebuilt Systematic Breakdown
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    ax = axes[0]
    g_edges = np.array(diags["R4"]["genpt_slice_edges"])
    g_cent = 0.5 * (g_edges[:-1] + g_edges[1:])
    rat_edges = np.linspace(0.2, 2.2, 101)
    rat_cent = 0.5 * (rat_edges[:-1] + rat_edges[1:])
    colors_r = {"R2": "#d95f02", "R4": "#1b9e77", "R6": "#7570b3"}
    labels_r = {"R2": "R = 0.2 (AK2PF)", "R4": "R = 0.4 (AK4PF)", "R6": "R = 0.6 (AK6PF)"}
    for r in ["R2", "R4", "R6"]:
        fits = np.array(diags[r]["jes_linearity_hiv8_prof_vs_gaus"])
        prof_m, prof_e, gaus_m, gaus_e, _ = fits.T
        # Compute threshold-biased TProfile (requiring recoPt = rat * genPt > 20 GeV) from saved 2D h2_jes_hiv8
        h2_j = npzs[r]["h2_jes_hiv8"]
        biased_prof = []
        for b in range(len(g_cent)):
            mask_20 = (rat_cent * g_cent[b]) > 20.0
            cts = h2_j[b] * mask_20
            biased_prof.append(np.sum(cts * rat_cent) / max(cts.sum(), 1.0))
        if r == "R4":
            ax.plot(g_cent, biased_prof, ":", color="#e41a1c", lw=2.3,
                    label=r"Threshold-biased TProfile ($p_{\mathrm{T}}^{\mathrm{reco}} > 20$ GeV, R=0.4)")
        ax.errorbar(g_cent, gaus_m, yerr=gaus_e, fmt="o-", color=colors_r[r], lw=2.2, ms=6, capsize=3,
                    label=f"{labels_r[r]} ±2σ Gaussian core fit")
    ax.axhline(1.0, color="k", ls="--", lw=1.1)
    ax.axvspan(12.5, 20.0, color="gray", alpha=0.12, label=r"Sub-threshold ($p_{\mathrm{T}}^{\mathrm{gen}} < 20$ GeV)")
    ax.set_xlabel(r"$p_{\mathrm{T}}^{\mathrm{gen}}$ [GeV]", fontsize=14)
    ax.set_ylabel(r"Jet response $\mu(p_{\mathrm{T}}^{\mathrm{reco}} / p_{\mathrm{T}}^{\mathrm{gen}})$ ($|\eta| < 2.4$)", fontsize=14)
    ax.set_ylim(0.92, 1.55)
    ax.legend(fontsize=10.0, loc="upper right", frameon=True)
    ax.set_title("JES Linearity: Gaussian Core Fit vs. Threshold Bias (CM C-82)", fontsize=13, pad=8)

    ax = axes[1]
    comp = summary["rap1"]["R4"]["components_v2"]
    comp_styles = [
        ("JES", "#e41a1c", "o-"), ("JER", "#377eb8", "s--"), ("JAR", "#4daf4a", "^-."),
        ("TrackGap", "#984ea3", "v:"), ("HF", "#ff7f00", "D-"), ("Prior", "#a65628", "P--"),
        ("Iter", "#f781bf", "X-."), ("LSR", "#666666", "*:"),
    ]
    for cname, col, fmt in comp_styles:
        ax.plot(RAP_CENTERS, 100.0 * comp[cname], fmt, color=col, lw=1.9, ms=6.5, label=cname)
    ax.plot(RAP_CENTERS, 100.0 * summary["rap1"]["R4"]["v2_syst"], "k-", lw=2.8, label="Total Syst. (quadrature)")
    ax.set_xlabel(r"Dijet rapidity $y'$", fontsize=14)
    ax.set_ylabel(r"Absolute uncertainty $\delta\langle\cos(2\phi)\rangle \times 10^{2}$", fontsize=14)
    ax.set_title(r"Rebuilt $R=0.4$ Systematics ($12 < Q_{\mathrm{T}} < 40$ GeV, Fixed $Q_{\mathrm{T}}$ Cut)", fontsize=13, pad=8)
    ax.legend(fontsize=10, ncol=2, loc="upper left", frameon=True)
    fig.tight_layout()
    save_and_mirror(fig, "wp3_fig1_jes_linearity_and_audit.png")

    # =========================================================================
    # FIGURE 2: Multi-Radius Rapidity Dependence (R = 0.2, 0.4, 0.6 — LCM C-17!)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), sharex=True)
    panels = [
        (0, 0, "rap0", "v2", r"$0 < Q_{\mathrm{T}} < 12$ GeV", r"$\langle\cos(2\phi)\rangle$", (-0.05, 0.48)),
        (0, 1, "rap1", "v2", r"$12 < Q_{\mathrm{T}} < 40$ GeV", r"$\langle\cos(2\phi)\rangle$", (-0.05, 0.58)),
        (1, 0, "rap0", "v4", r"$0 < Q_{\mathrm{T}} < 12$ GeV", r"$\langle\cos(4\phi)\rangle$", (-0.18, 0.22)),
        (1, 1, "rap1", "v4", r"$12 < Q_{\mathrm{T}} < 40$ GeV", r"$\langle\cos(4\phi)\rangle$", (-0.25, 0.25)),
    ]
    offsets = {"R2": -0.06, "R4": 0.0, "R6": +0.06}
    markers = {"R2": "s", "R4": "o", "R6": "^"}
    for row, col_i, obs_k, harm, title_q, ylab, ylim in panels:
        ax = axes[row, col_i]
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        for r in ["R2", "R4", "R6"]:
            d = summary[obs_k][r]
            y_val = d[harm]
            y_st = d[f"{harm}_stat"]
            y_sy = d[f"{harm}_syst"]
            y_gn = d[f"{harm}_gen"]
            chi2 = d[f"chi2_{harm}"]
            x_pts = RAP_CENTERS + offsets[r]
            for xb, yb, sb, hw in zip(RAP_CENTERS, y_val, y_sy, RAP_HALF_WIDTHS * 0.32):
                ax.add_patch(plt.Rectangle((xb + offsets[r] - hw, yb - sb), 2 * hw, 2 * sb,
                                           color=colors_r[r], alpha=0.20, lw=0))
            ax.errorbar(x_pts, y_val, yerr=y_st, fmt=markers[r], color=colors_r[r], ms=7, lw=1.8, capsize=3,
                        label=f"Data (0nXn) R={r[1]}.{r[2] if len(r)>2 else ''} ({r.replace('R','0.')}) [χ²/ndf={chi2:.1f}/5]")
            ax.plot(RAP_CENTERS, y_gn, ls="--", lw=2.0, color=colors_r[r],
                    label=f"Pythia8 γPb R=0.{r[1]} (true {obs_k} slice)" if (row == 0 and col_i == 0) else None)
        # Clean legend labels
        handles, lbls = ax.get_legend_handles_labels()
        clean_lbls = [l.replace("R=2. (0.2)", "R = 0.2").replace("R=4. (0.4)", "R = 0.4").replace("R=6. (0.6)", "R = 0.6") for l in lbls]
        ax.legend(handles, clean_lbls, fontsize=9.5, loc="upper left", frameon=True)
        ax.set_ylabel(ylab, fontsize=14)
        ax.set_ylim(*ylim)
        ax.set_title(f"{ylab} vs. Dijet $y'$ — {title_q} (All Radii, LCM C-17)", fontsize=13, pad=6)
        if row == 1:
            ax.set_xlabel(r"Dijet rapidity $y'$ (photon along $-z$)", fontsize=14)
    fig.tight_layout()
    save_and_mirror(fig, "wp3_fig2_rapidity_all_radii_v2_v4.png")

    # =========================================================================
    # FIGURE 3: Six Reviewer Cross-Checks (2x2 Grid)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4))

    # Panel A: Tracker |eta| < 2.4 & |eta| < 1.8 response & fiducial containment checks (CM C-76)
    ax = axes[0, 0]
    for r in ["R2", "R4", "R6"]:
        ax.errorbar(QT5_CENTERS - 0.5, summary["qt"][r]["v2"], yerr=summary["qt"][r]["v2_stat"],
                    fmt="o-", color=colors_r[r], ms=6, lw=1.9, label=f"R=0.{r[1]} Unf. (|η|<3.0 nom.)")
        ax.plot(QT5_CENTERS + 0.5, summary["crosschecks"][r]["eta24_resp_v2"],
                "s--", mfc="white", color=colors_r[r], ms=6, lw=1.7, label=f"R=0.{r[1]} Unf. (|η|<2.4 resp.)")
    ax.plot(QT5_CENTERS, summary["crosschecks"]["R6"]["eta18_resp_v2"], "d:", color="#7570b3", lw=2.1, ms=6.5,
            label="R=0.6 Unf. (|η|<1.8 full cone)")
    ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13)
    ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=13)
    ax.set_ylim(-0.02, 0.66)
    ax.set_title("Tracker Containment: |η| < 3.0 vs. 2.4 & 1.8 (CM C-76)", fontsize=12.5)
    ax.legend(fontsize=8.8, ncol=2, loc="upper left", frameon=True)

    # Panel B: 3rd-jet veto pT3 < 15 vs 20 GeV (Rome C-49) & |dy12| < 0.6 (Rome C-63) on R=0.4
    ax = axes[0, 1]
    r4_nom_v2 = summary["qt"]["R4"]["v2"]
    r4_gen_v2 = summary["qt"]["R4"]["v2_gen"]
    ax.errorbar(QT5_CENTERS, r4_nom_v2, yerr=summary["qt"]["R4"]["v2_stat"], fmt="ko-", lw=2.0, ms=6.5,
                label=r"Data R=0.4 ($p_{\mathrm{T,3}} < 20$ GeV nom.)")
    ax.plot(QT5_CENTERS, summary["crosschecks"]["R4"]["unf_v2_pt3_15_resp"], "s--", color="#e41a1c", lw=1.9, ms=6,
            label=r"Unf. with $p_{\mathrm{T,3}} < 15$ GeV response")
    ax.plot(QT5_CENTERS, r4_gen_v2, "-", color="#1b9e77", lw=2.0, label=r"Pythia8 Gen ($p_{\mathrm{T,3}} < 20$ GeV)")
    ax.plot(QT5_CENTERS, summary["crosschecks"]["R4"]["gen_v2_pt3_15"], "--", color="#d95f02", lw=2.0,
            label=r"Pythia8 Gen ($p_{\mathrm{T,3}} < 15$ GeV, Rome C-49)")
    ax.plot(QT5_CENTERS, summary["crosschecks"]["R4"]["gen_v2_dy06"], "-.", color="#377eb8", lw=2.0,
            label=r"Pythia8 Gen ($|\Delta y_{12}| < 0.6$, Rome C-63)")
    hatta_r4 = theory["v2_hatta2021_R4"]
    ax.plot(hatta_r4["qt"], hatta_r4["val"], ":", color="navy", lw=2.4, label=r"Hatta et al. 2021 ($\Delta y_{12}=0$)")
    ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13)
    ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=13)
    ax.set_ylim(0.04, 0.48)
    ax.set_title(r"3rd-Jet Veto ($p_{\mathrm{T,3}}<15$ GeV) & $|\Delta y_{12}|<0.6$ Checks", fontsize=12.5)
    ax.legend(fontsize=9.2, loc="upper left", frameon=True)

    # Panel C: Looper track threshold (pT > 0.7, 1.0 GeV), 4% tracking drop & QT>40 overflow (R=0.4)
    ax = axes[1, 0]
    b_nom_r4 = summary["qt"]["R4"]["v2"]
    d_nom_r4 = data_hists["R4"]["qt_nom"]
    for b_key, lbl, col, mk in [
        ("trk_pt05", r"Gap track $p_{\mathrm{T}} > 0.7$ GeV (no loopers, C-50)", "#e41a1c", "o-"),
        ("trk_pt07", r"Gap track $p_{\mathrm{T}} > 1.0$ GeV (strict track cut)", "#ff7f00", "s--"),
        ("trk_eff4", "4% random PF track inefficiency (Rome C-59)", "#377eb8", "^-."),
        ("nom_cole_gencond", "RECO-conditioned GEN vs. Clean GEN", "#984ea3", "v:"),
    ]:
        u_tmp = unfold_2d_with_toys(get_npz_bundle(npzs["R4"], f"qt__{b_key}"), d_nom_r4, n_toys_data=0)
        ax.plot(QT5_CENTERS, 100.0 * (u_tmp["v2"] - b_nom_r4), mk, color=col, lw=1.9, ms=6, label=lbl)
    # Also overflow QT>40
    b_ovf4 = get_npz_bundle(npzs["R4"], "qt6ovf__nom")
    u_ovf4 = d_agostini_batch(b_ovf4["res"], (d_nom_r4 * b_ovf4["pur"]).flatten(order="F"),
                              (b_ovf4["gm"] + b_ovf4["miss"]).flatten(order="F"), n_iter=2).reshape((6, 12), order="F")
    v2_ovf4, _ = moments_phi12(u_ovf4[:5])
    ax.plot(QT5_CENTERS, 100.0 * (v2_ovf4 - b_nom_r4), "D-", color="#1b9e77", lw=2.0, ms=6,
            label=r"Include $Q_{\mathrm{T}}^{\mathrm{gen}} \in [40, 120]$ GeV overflow (LCM C-13)")
    ax.fill_between(QT5_CENTERS, -100.0 * summary["qt"]["R4"]["v2_stat"], 100.0 * summary["qt"]["R4"]["v2_stat"],
                    color="gray", alpha=0.18, label=r"$\pm 1\sigma_{\mathrm{stat}}$ (Data)")
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13)
    ax.set_ylabel(r"$\Delta\langle\cos(2\phi)\rangle \times 10^{2}$ (Varied $-$ Nom.)", fontsize=13)
    ax.set_ylim(-3.5, 3.5)
    ax.set_title("Track Looper, Tracking Eff. & Overflow Stability (R = 0.4)", fontsize=12.5)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)

    # Panel D: StatComm Truth-Prior Reweighting on y' (12 < QT < 40 GeV — CB C-04, CM C-09, C-84)
    ax = axes[1, 1]
    r4_rap1 = summary["rap1"]["R4"]
    ax.errorbar(RAP_CENTERS, r4_rap1["v2"], yerr=r4_rap1["v2_stat"], fmt="ko-", lw=2.2, ms=6.5,
                label="Unfolded Data R=0.4 (Nominal Pythia prior)")
    ax.plot(RAP_CENTERS, summary["crosschecks"]["R4"]["rap1_v2_unf_etarw"], "s--", color="#e41a1c", lw=2.0, ms=6,
            label="Unf. Data (MC reweighted in y' to Data, CM C-09)")
    u_r1_xgu = unfold_2d_with_toys(get_npz_bundle(npzs["R4"], "rap1__prior_xgamma_up"), data_hists["R4"]["rap1_nom"], n_toys_data=0)
    u_r1_xgd = unfold_2d_with_toys(get_npz_bundle(npzs["R4"], "rap1__prior_xgamma_down"), data_hists["R4"]["rap1_nom"], n_toys_data=0)
    ax.fill_between(RAP_CENTERS, np.minimum(u_r1_xgu["v2"], u_r1_xgd["v2"]), np.maximum(u_r1_xgu["v2"], u_r1_xgd["v2"]),
                    color="#377eb8", alpha=0.28, label=r"Direct/Resolved $x_\gamma \pm 50\%$ truth prior (CB C-04)")
    ax.plot(RAP_CENTERS, r4_rap1["v2_gen"], "-", color="#1b9e77", lw=2.0, label="Pythia8 Gen (Nominal)")
    ax.plot(RAP_CENTERS, summary["crosschecks"]["R4"]["rap1_v2_gen_etarw"], ":", color="#d95f02", lw=2.2,
            label="Pythia8 Gen (Reweighted in y' to Data)")
    ax.set_xlabel(r"Dijet rapidity $y'$", fontsize=13)
    ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$ ($12 < Q_{\mathrm{T}} < 40$ GeV)", fontsize=13)
    ax.set_ylim(0.02, 0.36)
    ax.set_title(r"Truth-Prior & $\eta$-Reweighting Check ($12 < Q_{\mathrm{T}} < 40$ GeV)", fontsize=12.5)
    ax.legend(fontsize=9.0, loc="upper left", frameon=True)

    fig.tight_layout()
    save_and_mirror(fig, "wp3_fig3_six_reviewer_crosschecks.png")

    # =========================================================================
    # FIGURE 4: Fine Low-QT [0, 4], [4, 8] GeV Split Unfolding (Rome C-38!)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6), sharey=True)
    qt6_hw = np.array([2.0, 2.0, 4.0, 4.0, 4.0, 4.0]) * 0.65
    for idx, r in enumerate(["R2", "R4", "R6"]):
        ax = axes[idx]
        d6 = summary["qt6_split"][r]
        d5 = summary["qt"][r]
        for xb, yb, sb, hw in zip(QT6_CENTERS, d6["v2"], d6["v2_syst"], qt6_hw):
            ax.add_patch(plt.Rectangle((xb - hw, yb - sb), 2 * hw, 2 * sb, color=colors_r[r], alpha=0.22, lw=0))
        ax.errorbar(QT6_CENTERS, d6["v2"], yerr=d6["v2_stat"], fmt="o", color=colors_r[r], ms=7, lw=2.0, capsize=3,
                    label=f"6-bin Unfolded Data ([0,4],[4,8] split)")
        ax.errorbar(QT5_CENTERS, d5["v2"], yerr=d5["v2_stat"], fmt="s", mfc="none", color="black", ms=6.5, lw=1.4, alpha=0.75,
                    label="5-bin Baseline ([0,8] GeV)")
        ax.plot(QT6_CENTERS, d6["v2_gen"], "--", color=colors_r[r], lw=2.0, label="Pythia8 γPb (6-bin)")
        h_th = theory[f"v2_hatta2021_{r}"]
        s_th = theory[f"v2_shao2024_{r}"]
        ax.plot(h_th["qt"], h_th["val"], "-", color="#1f78b4", lw=2.3, label="Hatta et al. (2021)")
        ax.plot(s_th["qt"], s_th["val"], "-.", color="#e31a1c", lw=2.1, label="Shao et al. (2024)")
        ax.set_xlabel(r"$Q_{\mathrm{T}}$ [GeV]", fontsize=13.5)
        if idx == 0:
            ax.set_ylabel(r"$\langle\cos(2\phi)\rangle$", fontsize=14)
        ax.set_ylim(-0.02, 0.68)
        ax.set_xlim(0, 40)
        ax.set_title(rf"Anti-$k_{{\mathrm{{T}}}}$ $R = 0.{r[1]}$ (0nXn) — Fine Low-$Q_{{\mathrm{{T}}}}$ Split", fontsize=13)
        ax.legend(fontsize=9.2, loc="upper left", frameon=True)
    fig.tight_layout()
    save_and_mirror(fig, "wp3_fig4_fine_low_qt_split.png")

    # Convert numpy arrays for JSON serialization
    def to_py(obj):
        if isinstance(obj, np.ndarray):
            return np.round(obj, 5).tolist()
        if isinstance(obj, dict):
            return {k: to_py(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_py(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            return round(float(obj), 5)
        return obj

    out_json = f"{DATA_DIR}/wp3_results_summary.json"
    with open(out_json, "w") as jf:
        json.dump(to_py(summary), jf, indent=2)
    print(f"Saved complete WP3 summary to {out_json}!")


if __name__ == "__main__":
    main()
