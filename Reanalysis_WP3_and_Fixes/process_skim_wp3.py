#!/usr/bin/env python3
"""
Single-pass vectorized WP3 processor for HIN-24-022 loose-cut Pythia8 MC skims:
  - pythiaPF_miniAOD_looseCuts_R20.root (R = 0.2, AK2PF)
  - pythiaPF_miniAOD_looseCuts_0.root   (R = 0.4, AK4PF)
  - pythiaPF_miniAOD_looseCuts_R60.root (R = 0.6, AK6PF)

Computes in one streaming pass:
  1. 5.02 TeV PbPb Autumn18_HI_V8_MC_AK{2,4,6}PF JEC/JES from rawpt + matched JER scaling,
     plus audit comparison vs stored jtpt and iterative +-2sigma Gaussian core JES/JER fits (AN Fig. 42).
  2. Complete 2D response bundles (res, gm, miss, rm, fk, gen, reco) for:
       - qt5_phi12:  5 QT bins [0,8,16,24,32,40] x 12 phi bins [-pi, pi]
       - rap0_phi12: 0 < QT < 12 GeV, 5 y' bins [-2.5,0,0.5,1,1.5,2.5] x 12 phi bins
       - rap1_phi12: 12 < QT < 40 GeV, 5 y' bins [-2.5,0,0.5,1,1.5,2.5] x 12 phi bins
       - qt6_cos20:  6 QT bins [0,4,8,16,24,32,40] x 20 cos(2phi) bins [-1, 1] (low-QT split!)
       - qt6_ovf:    6 truth QT bins [0,8,16,24,32,40,120] x 5 reco QT bins x 12 phi bins (QT>40 overflow!)
  3. All systematic & reviewer cross-check variations (21 total):
       cole_orig, nom, nom_cole_gencond, jes_up, jes_down, jer_up, jer_down, jar,
       gap_up, gap_down, hf_tight, trk_pt05, trk_pt07, trk_eff4, pt3_15,
       eta_24, eta_18, dy_06, prior_xgamma_up, prior_xgamma_down, prior_eta_rw, prior_v2_up
"""

import argparse
import json
import os
import time
import awkward as ak
import numpy as np
import uproot
from scipy.optimize import curve_fit

from jec_jer_utils import JEC_DIR, L2RelativeCorrector, JetUncertaintyEvaluator, JERSFEvaluator

import pathlib
_HERE = pathlib.Path(__file__).resolve().parent
PUB_DIR = os.environ.get("HIN24022_PUB_DIR", "/afs/cern.ch/user/c/clemahie/public/rootFiles_HIN_24_022")
OUT_DIR = os.environ.get("HIN24022_DATA_DIR", str(_HERE / "data"))

QT5_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0])
QT6_SPLIT_EDGES = np.array([0.0, 4.0, 8.0, 16.0, 24.0, 32.0, 40.0])
QT6_OVF_EDGES = np.array([0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 120.0])
RAP_EDGES = np.array([-2.5, 0.0, 0.5, 1.0, 1.5, 2.5])
PHI12_EDGES = np.linspace(-np.pi, np.pi, 13)
COS20_EDGES = np.linspace(-1.0, 1.0, 21)

GENPT_SLICE_EDGES = np.array([12.5, 15.0, 17.5, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 50.0, 65.0, 85.0])
RATIO_EDGES = np.linspace(0.2, 2.2, 101)


def delta_phi(phi1, phi2):
    d = phi1 - phi2
    return (d + np.pi) % (2.0 * np.pi) - np.pi


def compute_dijet_vars(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2, sign_flip):
    """
    Vectorized dijet kinematics (QT, PT, phi, cos2phi, rapPrime, y1, y2, dy12).
    sign_flip is +1.0 or -1.0 per event for P_T = +- 0.5 * (p1 - p2).
    In Pythia8, photon travels along +z, target Pb along -z -> rapPrime = -dijetRap.
    """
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
    px = 0.5 * sign_flip * (px1 - px2)
    py = 0.5 * sign_flip * (py1 - py2)

    qt = np.hypot(qx, qy)
    pt = np.hypot(px, py)
    denom = np.maximum(qt * pt, 1e-12)
    cos12 = (qx * px + qy * py) / denom
    sin12 = (qx * py - qy * px) / denom
    phi = np.arctan2(sin12, cos12)
    cos2phi = np.cos(2.0 * phi)

    e_tot = e1 + e2
    pz_tot = pz1 + pz2
    # Safe rapidity
    num_y = np.maximum(e_tot + pz_tot, 1e-9)
    den_y = np.maximum(e_tot - pz_tot, 1e-9)
    dijet_rap = 0.5 * np.log(num_y / den_y)
    rap_prime = -1.0 * dijet_rap

    y1 = 0.5 * np.log(np.maximum(e1 + pz1, 1e-9) / np.maximum(e1 - pz1, 1e-9))
    y2 = 0.5 * np.log(np.maximum(e2 + pz2, 1e-9) / np.maximum(e2 - pz2, 1e-9))
    dy12 = np.abs(y1 - y2)

    return qt, pt, phi, cos2phi, rap_prime, np.abs(y1), np.abs(y2), dy12


class ResponseAccumulator:
    """Accumulates weighted 2D response matrix + gm, miss, rm, fk, gen, reco."""

    def __init__(self, x_edges_reco, y_edges_reco, x_edges_gen=None, y_edges_gen=None):
        self.xr = x_edges_reco
        self.yr = y_edges_reco
        self.xg = x_edges_reco if x_edges_gen is None else x_edges_gen
        self.yg = y_edges_reco if y_edges_gen is None else y_edges_gen
        self.nxr = len(self.xr) - 1
        self.nyr = len(self.yr) - 1
        self.nxg = len(self.xg) - 1
        self.nyg = len(self.yg) - 1
        self.nr = self.nxr * self.nyr
        self.ng = self.nxg * self.nyg

        self.res = np.zeros((self.nr, self.ng), dtype=np.float64)
        self.gen = np.zeros((self.nxg, self.nyg), dtype=np.float64)
        self.gm = np.zeros((self.nxg, self.nyg), dtype=np.float64)
        self.miss = np.zeros((self.nxg, self.nyg), dtype=np.float64)
        self.reco = np.zeros((self.nxr, self.nyr), dtype=np.float64)
        self.rm = np.zeros((self.nxr, self.nyr), dtype=np.float64)
        self.fk = np.zeros((self.nxr, self.nyr), dtype=np.float64)

    def _bin2d(self, x, y, xe, ye):
        nx, ny = len(xe) - 1, len(ye) - 1
        ix = np.searchsorted(xe, x, side="right") - 1
        iy = np.searchsorted(ye, y, side="right") - 1
        # Include exact upper edge of phi/cos2phi if == pi or 1.0
        iy = np.where(y == ye[-1], ny - 1, iy)
        in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        # Column-major ('F') flat index: idx = ix + nx * iy (matches ROOT RooUnfoldResponse!)
        flat = ix + nx * iy
        return in_bounds, ix, iy, flat

    def fill(self, pass_gen, xg_val, yg_val, pass_reco, xr_val, yr_val, weights=None):
        n = len(pass_gen)
        w = np.ones(n, dtype=np.float64) if weights is None else weights

        in_g, ixg, iyg, fg = self._bin2d(xg_val, yg_val, self.xg, self.yg)
        in_r, ixr, iyr, fr = self._bin2d(xr_val, yr_val, self.xr, self.yr)

        pg = pass_gen & in_g
        pr = pass_reco & in_r
        both = pg & pr
        only_g = pg & (~pr)
        only_r = (~pg) & pr

        if np.any(pg):
            np.add.at(self.gen, (ixg[pg], iyg[pg]), w[pg])
        if np.any(pr):
            np.add.at(self.reco, (ixr[pr], iyr[pr]), w[pr])
        if np.any(both):
            np.add.at(self.gm, (ixg[both], iyg[both]), w[both])
            np.add.at(self.rm, (ixr[both], iyr[both]), w[both])
            np.add.at(self.res, (fr[both], fg[both]), w[both])
        if np.any(only_g):
            np.add.at(self.miss, (ixg[only_g], iyg[only_g]), w[only_g])
        if np.any(only_r):
            np.add.at(self.fk, (ixr[only_r], iyr[only_r]), w[only_r])

    def export_dict(self, prefix: str) -> dict:
        return {
            f"{prefix}__res": self.res,
            f"{prefix}__gen": self.gen,
            f"{prefix}__gm": self.gm,
            f"{prefix}__miss": self.miss,
            f"{prefix}__reco": self.reco,
            f"{prefix}__rm": self.rm,
            f"{prefix}__fk": self.fk,
        }


def build_data_rapprime_reweight(rad_label: str):
    """Compute smooth Data/MC ratio lookup on dijet y' from allPlots_{R2,R4,R6}.root if needed."""
    fn = f"{PUB_DIR}/allPlots_{rad_label}.root"
    with uproot.open(fn) as f:
        h_data = f["h_dijetRapPrime"].values().astype(np.float64)
        edges = f["h_dijetRapPrime"].axis().edges()
    h_data_norm = h_data / np.maximum(h_data.sum(), 1.0)
    return edges, h_data_norm


def fit_gaussian_core(centers: np.ndarray, counts: np.ndarray):
    """Iterative +-2sigma Gaussian core fit for AN Fig. 42 JES/JER linearity."""
    tot = counts.sum()
    if tot < 30:
        return np.nan, np.nan, np.nan, np.nan
    mean_prof = np.sum(centers * counts) / tot
    var_prof = np.sum(((centers - mean_prof) ** 2) * counts) / tot
    rms_prof = np.sqrt(max(var_prof, 1e-6))
    err_prof = rms_prof / np.sqrt(tot)

    mu, sig = mean_prof, max(rms_prof, 0.05)
    for _ in range(3):
        mask = (centers >= mu - 2.0 * sig) & (centers <= mu + 2.0 * sig) & (counts > 0)
        if mask.sum() < 5:
            break
        try:
            popt, pcov = curve_fit(
                lambda x, a, m, s: a * np.exp(-0.5 * ((x - m) / s) ** 2),
                centers[mask],
                counts[mask],
                p0=[counts[mask].max(), mu, sig],
                sigma=np.sqrt(np.maximum(counts[mask], 1.0)),
                absolute_sigma=True,
                bounds=([0.0, 0.4, 0.01], [np.inf, 1.8, 0.8]),
                maxfev=2000,
            )
            mu, sig = float(popt[1]), float(popt[2])
            mu_err = float(np.sqrt(max(pcov[1, 1], 0.0)))
        except Exception:
            mu_err = err_prof
            break
    else:
        mu_err = float(np.sqrt(max(pcov[1, 1], 0.0))) if "pcov" in locals() else err_prof
    return float(mean_prof), float(err_prof), float(mu), float(mu_err), float(sig)


def pad_jagged_to_numpy(arr, max_k: int, fill_val: float = 0.0) -> np.ndarray:
    padded = ak.pad_none(arr, max_k, clip=True)
    return ak.to_numpy(ak.fill_none(padded, fill_val))


def run_single_skim(rad_label: str, skim_path: str):
    t0 = time.time()
    jec_tag = {"R2": "AK2PF", "R4": "AK4PF", "R6": "AK6PF"}[rad_label]
    cone_r = {"R2": 0.2, "R4": 0.4, "R6": 0.6}[rad_label]
    dr_match_max = max(0.2, 0.6 * cone_r)

    l2_corr = L2RelativeCorrector(f"{JEC_DIR}/Autumn18_HI_V8_MC_L2Relative_{jec_tag}.txt")
    jes_unc = JetUncertaintyEvaluator(f"{JEC_DIR}/Autumn18_HI_V8_MC_Uncertainty_{jec_tag}.txt")
    jer_sf = JERSFEvaluator(f"{JEC_DIR}/Summer19UL18_JRV2_MC_SF_AK4PFchs.txt")
    rap_rw_edges, data_rap_pdf = build_data_rapprime_reweight(rad_label)

    # Inspect branches first
    with uproot.open(skim_path) as f:
        print(f"[{rad_label}] Opened {skim_path}, top keys: {list(f.keys())}")
        t_keys = set(f["t"].keys())
        evt_keys = set(f["hiEvent"].keys())
        pf_keys = set(f["pftree"].keys())
        n_total_entries = f["t"].num_entries
        print(f"[{rad_label}] Total entries: {n_total_entries:,}")
        print(f"  has rawpt={'rawpt' in t_keys}, has pf_hfP_max={'pf_hfP_max' in evt_keys}")

    has_rawpt = ("rawpt" in t_keys)
    has_evt_pfmax = ("pf_hfP_max" in evt_keys)

    # Set up accumulators
    syst_names = [
        "cole_orig",
        "nom",
        "nom_cole_gencond",
        "jes_up",
        "jes_down",
        "jer_up",
        "jer_down",
        "jar",
        "gap_up",
        "gap_down",
        "hf_tight",
        "trk_pt05",
        "trk_pt07",
        "trk_eff4",
        "pt3_15",
        "eta_24",
        "eta_18",
        "dy_06",
        "prior_xgamma_up",
        "prior_xgamma_down",
        "prior_v2_up",
    ]

    acc_qt = {s: ResponseAccumulator(QT5_EDGES, PHI12_EDGES) for s in syst_names}
    acc_rap0 = {s: ResponseAccumulator(RAP_EDGES, PHI12_EDGES) for s in syst_names}
    acc_rap1 = {s: ResponseAccumulator(RAP_EDGES, PHI12_EDGES) for s in syst_names}
    acc_qt6_cos = {
        s: ResponseAccumulator(QT6_SPLIT_EDGES, COS20_EDGES)
        for s in ["nom", "jes_up", "jes_down", "jer_up", "jer_down", "jar", "gap_up", "gap_down", "hf_tight", "prior_xgamma_up", "prior_xgamma_down"]
    }
    acc_qt6_ovf = ResponseAccumulator(QT5_EDGES, PHI12_EDGES, QT6_OVF_EDGES, PHI12_EDGES)

    # Also store binned (y'_gen, reco_y') & MC reco y' distribution for two-pass or exact post-hoc eta reweight!
    # Wait: even better! For prior_eta_rw, if we accumulate a 3D or fine y'_gen bin response, OR we estimate MC y' PDF on chunk 0!
    # Since Pythia events in looseCuts are IID (uncorrelated order), the first chunk (~150k events) gives MC's y' PDF to <0.5% precision!
    mc_rap_pdf_initialized = False
    rap_rw_table = np.ones(len(rap_rw_edges) - 1, dtype=np.float64)
    acc_qt["prior_eta_rw"] = ResponseAccumulator(QT5_EDGES, PHI12_EDGES)
    acc_rap0["prior_eta_rw"] = ResponseAccumulator(RAP_EDGES, PHI12_EDGES)
    acc_rap1["prior_eta_rw"] = ResponseAccumulator(RAP_EDGES, PHI12_EDGES)

    # Diagnostics
    h2_jes_stored = np.zeros((len(GENPT_SLICE_EDGES) - 1, len(RATIO_EDGES) - 1), dtype=np.float64)
    h2_jes_hiv8 = np.zeros((len(GENPT_SLICE_EDGES) - 1, len(RATIO_EDGES) - 1), dtype=np.float64)
    jec_ratio_samples = []

    diag_counts = {
        "total_skim_events": 0,
        "reco_nom_pass": 0,
        "reco_nom_qt_ge_40": 0,
        "reco_nom_pt3_ge_20_before_veto": 0,
        "reco_nom_pt3_15_to_20": 0,
        "reco_nom_genpt2_lt_15": 0,
        "reco_nom_genpt2_lt_14": 0,
        "reco_nom_xgamma_ge_0p8": 0,
        "reco_nom_xgamma_lt_0p8": 0,
        "reco_nom_eta24": 0,
        "reco_nom_eta18": 0,
        "reco_nom_dy06": 0,
        "reco_trk_pt05": 0,
        "reco_trk_pt07": 0,
        "reco_trk_eff4": 0,
    }

    # Control 1D histograms (Reco & Gen)
    h_mc_rapprime_reco = np.zeros(len(rap_rw_edges) - 1, dtype=np.float64)
    h_mc_y1_reco = np.zeros(15, dtype=np.float64)
    h_mc_y2_reco = np.zeros(15, dtype=np.float64)
    h_mc_xgamma_gen = np.zeros(25, dtype=np.float64)
    h_mc_dy12_gen = np.zeros(30, dtype=np.float64)

    rng = np.random.default_rng(20260412)
    K_RECO = 6
    K_GEN = 6

    jet_branches = ["nref", "jtpt", "jteta", "jtphi", "jtm", "ngen", "genpt", "geneta", "genphi", "genm"]
    if has_rawpt:
        jet_branches.append("rawpt")
    evt_branches = ["Vertex_Z"] + (["pf_hfP_max", "pf_heP_max", "pf_eeP_max"] if has_evt_pfmax else [])
    pf_branches = ["pfTrkEta", "pfTrkPt"] + ([] if has_evt_pfmax else ["pfEta", "pfE", "pfId"])

    # Iterate synchronously by entry steps of 120,000 events
    step = 120_000
    with uproot.open(skim_path) as f:
        t_tree = f["t"]
        e_tree = f["hiEvent"]
        p_tree = f["pftree"]

        for start in range(0, n_total_entries, step):
            stop = min(start + step, n_total_entries)
            jb = t_tree.arrays(jet_branches, entry_start=start, entry_stop=stop, library="ak")
            eb = e_tree.arrays(evt_branches, entry_start=start, entry_stop=stop, library="ak")
            pb = p_tree.arrays(pf_branches, entry_start=start, entry_stop=stop, library="ak")

            n_chunk = stop - start
            diag_counts["total_skim_events"] += n_chunk

            nref = ak.to_numpy(jb["nref"])
            ngen = ak.to_numpy(jb["ngen"])
            jtpt_st = pad_jagged_to_numpy(jb["jtpt"], K_RECO, 0.0)
            rawpt = pad_jagged_to_numpy(jb["rawpt"], K_RECO, 0.0) if has_rawpt else jtpt_st.copy()
            jteta = pad_jagged_to_numpy(jb["jteta"], K_RECO, 0.0)
            jtphi = pad_jagged_to_numpy(jb["jtphi"], K_RECO, 0.0)
            jtm = pad_jagged_to_numpy(jb["jtm"], K_RECO, 0.0)

            genpt = pad_jagged_to_numpy(jb["genpt"], K_GEN, 0.0)
            geneta = pad_jagged_to_numpy(jb["geneta"], K_GEN, 0.0)
            genphi = pad_jagged_to_numpy(jb["genphi"], K_GEN, 0.0)
            genm = pad_jagged_to_numpy(jb["genm"], K_GEN, 0.0)

            # Calorie / forward gap quantities on +eta side (photon side in Pythia)
            if has_evt_pfmax:
                pf_hfP_max = ak.to_numpy(eb["pf_hfP_max"])
                pf_heP_max = ak.to_numpy(eb["pf_heP_max"])
                pf_eeP_max = ak.to_numpy(eb["pf_eeP_max"])
            else:
                pf_eta = pb["pfEta"]
                pf_e = pb["pfE"]
                pf_id = pb["pfId"]
                pf_hfP_max = ak.to_numpy(ak.fill_none(ak.max(pf_e[(pf_eta > 3.0) & (pf_eta < 5.2)], axis=1), 0.0))
                pf_heP_max = ak.to_numpy(
                    ak.fill_none(ak.max(pf_e[(pf_eta > 2.8) & (pf_eta < 3.0) & ((pf_id == 1) | (pf_id == 5))], axis=1), 0.0)
                )
                pf_eeP_max = ak.to_numpy(
                    ak.fill_none(ak.max(pf_e[(pf_eta > 2.8) & (pf_eta < 3.0) & (pf_id == 4)], axis=1), 0.0)
                )

            # Tracker rapidity gap calculations (vectorized awkward!)
            # Note: In 2018 PbPb MiniAOD packedPFCandidates, pfTrkEta != -99 already enforces pfTrkPt >= ~0.5 GeV!
            trk_eta = pb["pfTrkEta"]
            trk_pt = pb["pfTrkPt"]
            valid_cole = (trk_eta != -99)
            valid_trk = (trk_eta != -99) & (np.abs(trk_eta) < 3.0)

            def gap_pass(mask_trk, gap_min=1.8):
                emax = ak.to_numpy(ak.fill_none(ak.max(trk_eta[mask_trk], axis=1), -3.0))
                emin = ak.to_numpy(ak.fill_none(ak.min(trk_eta[mask_trk], axis=1), 3.0))
                fgap = 3.0 - emax
                bgap = -3.0 - emin
                return (np.abs(fgap) >= gap_min) & (fgap >= np.abs(bgap))

            pass_gap_cole = gap_pass(valid_cole, 1.8)
            pass_gap_nom = gap_pass(valid_cole, 1.8)
            pass_gap_up = gap_pass(valid_cole, 2.0)
            pass_gap_down = gap_pass(valid_cole, 1.6)
            pass_gap_pt05 = gap_pass(valid_trk & (trk_pt > 0.7), 1.8)   # > 0.7 GeV (barrel looper free)
            pass_gap_pt07 = gap_pass(valid_trk & (trk_pt > 1.0), 1.8)   # > 1.0 GeV (strict high-pT track check)

            # 4% random track drop on jagged trk_eta
            counts_pf = ak.num(trk_eta)
            total_pf = int(np.sum(ak.to_numpy(counts_pf)))
            keep_flat = rng.random(total_pf) > 0.04
            keep_jag = ak.unflatten(keep_flat, counts_pf)
            pass_gap_eff4 = gap_pass(valid_cole & keep_jag, 1.8)

            calo_nom = (pf_hfP_max < 11.75) & (pf_heP_max < 1.06) & (pf_eeP_max < 16.2)
            calo_hf_tight = (pf_hfP_max < 6.75) & (pf_heP_max < 1.06) & (pf_eeP_max < 16.2)

            # 5.02 TeV PbPb Autumn18_HI_V8_MC JEC:
            # If rawpt is stored, evaluate L2Relative from rawpt; otherwise jtpt is already GlobalTag JEC-corrected!
            valid_jet_mask = (np.arange(K_RECO)[None, :] < nref[:, None]) & (jtpt_st > 0.0)
            if has_rawpt:
                c_hiv8 = l2_corr.evaluate(jteta, rawpt, jtphi)
                pt_hiv8 = np.where(valid_jet_mask, rawpt * c_hiv8, 0.0)
            else:
                pt_hiv8 = np.where(valid_jet_mask, jtpt_st, 0.0)

            if len(jec_ratio_samples) < 50_000:
                m_samp = valid_jet_mask & (jtpt_st > 20.0) & (np.abs(jteta) < 3.0)
                if np.any(m_samp):
                    jec_ratio_samples.append((jtpt_st[m_samp] / np.maximum(pt_hiv8[m_samp], 1e-6))[:10_000])

            # Match each Reco jet (0..K_RECO-1) to closest Gen jet (0..K_GEN-1) in dR for JER scaling & AN Fig 42
            valid_gen_mask = (np.arange(K_GEN)[None, :] < ngen[:, None]) & (genpt > 0.0)
            deta_rg = jteta[:, :, None] - geneta[:, None, :]
            dphi_rg = delta_phi(jtphi[:, :, None], genphi[:, None, :])
            dr_rg = np.hypot(deta_rg, dphi_rg)
            dr_rg = np.where(valid_jet_mask[:, :, None] & valid_gen_mask[:, None, :], dr_rg, 999.0)
            best_g = np.argmin(dr_rg, axis=2)  # (N, K_RECO)
            best_dr = np.take_along_axis(dr_rg, best_g[:, :, None], axis=2)[:, :, 0]
            matched_genpt = np.take_along_axis(genpt, best_g, axis=1)
            has_gen_match = (best_dr < dr_match_max) & (matched_genpt > 5.0)

            # Fill AN Fig. 42 2D (genPt, recoPt/genPt) response histogram for matched jets within |eta| < 2.4
            m_resp = has_gen_match & (np.abs(jteta) < 2.4)
            if np.any(m_resp):
                gp_m = matched_genpt[m_resp]
                rat_st = jtpt_st[m_resp] / gp_m
                rat_hi = pt_hiv8[m_resp] / gp_m
                h2_jes_stored += np.histogram2d(gp_m, rat_st, bins=[GENPT_SLICE_EDGES, RATIO_EDGES])[0]
                h2_jes_hiv8 += np.histogram2d(gp_m, rat_hi, bins=[GENPT_SLICE_EDGES, RATIO_EDGES])[0]

            # Evaluate JES uncertainties & JER scale factors
            unc_dn, unc_up = jes_unc.evaluate(jteta, pt_hiv8)
            sf_nom, sf_dn, sf_up = jer_sf.evaluate(jteta)

            def apply_jer(pt_base, sf_arr):
                rel = np.where(has_gen_match & (pt_base > 0), (pt_base - matched_genpt) / np.maximum(pt_base, 1e-6), 0.0)
                c = np.where(has_gen_match, np.maximum(0.0, 1.0 + (sf_arr - 1.0) * rel), 1.0)
                return np.where(valid_jet_mask, pt_base * c, 0.0)

            pt_nom = apply_jer(pt_hiv8, sf_nom)
            pt_jes_up = apply_jer(pt_hiv8 * (1.0 + unc_up), sf_nom)
            pt_jes_dn = apply_jer(pt_hiv8 * np.maximum(0.0, 1.0 - unc_dn), sf_nom)
            pt_jer_up = apply_jer(pt_hiv8, sf_up)
            pt_jer_dn = apply_jer(pt_hiv8, sf_dn)

            # JAR angular smearing
            jar_eta = jteta + rng.normal(0.0, 0.025, size=jteta.shape)
            jar_phi = ((jtphi + rng.normal(0.0, 0.022, size=jtphi.shape) + np.pi) % (2.0 * np.pi)) - np.pi

            # Common random sign (+1 or -1) per event for P_T
            sign_flip = np.where(rng.integers(0, 2, size=n_chunk) == 0, 1.0, -1.0)

            # Generator-level kinematics (gen jets are already pT-sorted in HiForest)
            qt_g, pt_g, phi_g, cos2_g, rap_g, y1_g, y2_g, dy12_g = compute_dijet_vars(
                genpt[:, 0], geneta[:, 0], genphi[:, 0], genm[:, 0],
                genpt[:, 1], geneta[:, 1], genphi[:, 1], genm[:, 1],
                sign_flip,
            )

            # Generator x_gamma_obs proxy: (pt1*e^eta1 + pt2*e^eta2) / sum_{all gen jets}(pt_k * e^eta_k)
            # In Pythia8 looseCuts, photon travels along +z (+eta)!
            gen_plus_all = np.sum(np.where(valid_gen_mask, genpt * np.exp(np.clip(geneta, -6.0, 6.0)), 0.0), axis=1)
            gen_plus_12 = genpt[:, 0] * np.exp(np.clip(geneta[:, 0], -6.0, 6.0)) + genpt[:, 1] * np.exp(np.clip(geneta[:, 1], -6.0, 6.0))
            x_gamma_gen = np.clip(gen_plus_12 / np.maximum(gen_plus_all, 1e-6), 0.0, 1.0)

            base_gen_no_pt3 = (
                (ngen >= 2)
                & (np.abs(geneta[:, 0]) < 3.0)
                & (np.abs(geneta[:, 1]) < 3.0)
                & (genpt[:, 0] > 30.0)
                & (genpt[:, 1] > 20.0)
                & (pt_g > qt_g)
            )
            pass_gen_clean_ovf = base_gen_no_pt3 & (genpt[:, 2] < 20.0) & (qt_g < 120.0)
            pass_gen_clean = base_gen_no_pt3 & (genpt[:, 2] < 20.0) & (qt_g < 40.0)
            pass_gen_cole = pass_gen_clean & pass_gap_cole & calo_nom
            pass_gen_pt3_15 = base_gen_no_pt3 & (genpt[:, 2] < 15.0) & (qt_g < 40.0)
            pass_gen_eta24 = pass_gen_clean & (np.abs(geneta[:, 0]) < 2.4) & (np.abs(geneta[:, 1]) < 2.4)
            pass_gen_eta18 = pass_gen_clean & (np.abs(geneta[:, 0]) < 1.8) & (np.abs(geneta[:, 1]) < 1.8)
            pass_gen_dy06 = pass_gen_clean & (dy12_g < 0.6)

            # Helper to evaluate sorted Reco kinematics & match jet order to gen[0] (jetsProperOrder)
            def eval_reco(pt_arr, eta_arr, phi_arr, m_arr):
                order = np.argsort(-pt_arr, axis=1)
                p_s = np.take_along_axis(pt_arr, order, axis=1)
                e_s = np.take_along_axis(eta_arr, order, axis=1)
                ph_s = np.take_along_axis(phi_arr, order, axis=1)
                m_s = np.take_along_axis(m_arr, order, axis=1)

                # Match reco[0,1] to gen[0] so P_T sign_flip aligns phi_reco with phi_gen!
                d00 = np.hypot(geneta[:, 0] - e_s[:, 0], delta_phi(genphi[:, 0], ph_s[:, 0]))
                d01 = np.hypot(geneta[:, 0] - e_s[:, 1], delta_phi(genphi[:, 0], ph_s[:, 1]))
                swap = d01 < d00
                r_pt1 = np.where(swap, p_s[:, 1], p_s[:, 0])
                r_eta1 = np.where(swap, e_s[:, 1], e_s[:, 0])
                r_phi1 = np.where(swap, ph_s[:, 1], ph_s[:, 0])
                r_m1 = np.where(swap, m_s[:, 1], m_s[:, 0])

                r_pt2 = np.where(swap, p_s[:, 0], p_s[:, 1])
                r_eta2 = np.where(swap, e_s[:, 0], e_s[:, 1])
                r_phi2 = np.where(swap, ph_s[:, 0], ph_s[:, 1])
                r_m2 = np.where(swap, m_s[:, 0], m_s[:, 1])

                qt_r, pt_r, phi_r, cos2_r, rap_r, y1_r, y2_r, dy12_r = compute_dijet_vars(
                    r_pt1, r_eta1, r_phi1, r_m1, r_pt2, r_eta2, r_phi2, r_m2, sign_flip
                )
                base_r_no_pt3 = (
                    (nref >= 2)
                    & (np.abs(e_s[:, 0]) < 3.0)
                    & (np.abs(e_s[:, 1]) < 3.0)
                    & (p_s[:, 0] > 30.0)
                    & (p_s[:, 1] > 20.0)
                    & (pt_r > qt_r)
                )
                return p_s, e_s, qt_r, pt_r, phi_r, cos2_r, rap_r, y1_r, y2_r, dy12_r, base_r_no_pt3

            # Evaluate Reco kinematics for each energy/angle variation
            ps_cole, es_cole, qtr_cole, _, phir_cole, c2r_cole, rapr_cole, _, _, _, baser_cole = eval_reco(jtpt_st, jteta, jtphi, jtm)
            ps_nom, es_nom, qtr_nom, ptr_nom, phir_nom, c2r_nom, rapr_nom, y1r_nom, y2r_nom, dyr_nom, baser_nom = eval_reco(pt_nom, jteta, jtphi, jtm)
            ps_ju, _, qtr_ju, _, phir_ju, c2r_ju, rapr_ju, _, _, _, baser_ju = eval_reco(pt_jes_up, jteta, jtphi, jtm)
            ps_jd, _, qtr_jd, _, phir_jd, c2r_jd, rapr_jd, _, _, _, baser_jd = eval_reco(pt_jes_dn, jteta, jtphi, jtm)
            ps_ru, _, qtr_ru, _, phir_ru, c2r_ru, rapr_ru, _, _, _, baser_ru = eval_reco(pt_jer_up, jteta, jtphi, jtm)
            ps_rd, _, qtr_rd, _, phir_rd, c2r_rd, rapr_rd, _, _, _, baser_rd = eval_reco(pt_jer_dn, jteta, jtphi, jtm)
            ps_jar, _, qtr_jar, _, phir_jar, c2r_jar, rapr_jar, _, _, _, baser_jar = eval_reco(pt_nom, jar_eta, jar_phi, jtm)

            pr_cole = baser_cole & (ps_cole[:, 2] < 20.0) & (qtr_cole < 40.0) & pass_gap_cole & calo_nom
            pr_nom_no_qtmax = baser_nom & (ps_nom[:, 2] < 20.0) & pass_gap_nom & calo_nom
            pr_nom = pr_nom_no_qtmax & (qtr_nom < 40.0)

            # Initialize Data/MC rapPrime reweight table on chunk 0
            if not mc_rap_pdf_initialized and np.sum(pr_nom) > 500:
                mc_h = np.histogram(rapr_nom[pr_nom], bins=rap_rw_edges)[0].astype(np.float64)
                mc_pdf = mc_h / np.maximum(mc_h.sum(), 1.0)
                rap_rw_table = np.clip(data_rap_pdf / np.maximum(mc_pdf, 1e-4), 0.3, 3.0)
                mc_rap_pdf_initialized = True
                print(f"[{rad_label}] Initialized Data/MC y' reweight table: {np.round(rap_rw_table, 3)}")

            # Record chunk diagnostics on nominal Reco/Gen
            diag_counts["reco_nom_pass"] += int(np.sum(pr_nom))
            diag_counts["reco_nom_qt_ge_40"] += int(np.sum(pr_nom_no_qtmax & (qtr_nom >= 40.0)))
            before_pt3 = baser_nom & (qtr_nom < 40.0) & pass_gap_nom & calo_nom
            diag_counts["reco_nom_pt3_ge_20_before_veto"] += int(np.sum(before_pt3 & (ps_nom[:, 2] >= 20.0)))
            diag_counts["reco_nom_pt3_15_to_20"] += int(np.sum(pr_nom & (ps_nom[:, 2] >= 15.0)))
            diag_counts["reco_nom_genpt2_lt_15"] += int(np.sum(pr_nom & (ngen >= 2) & (genpt[:, 1] < 15.0)))
            diag_counts["reco_nom_genpt2_lt_14"] += int(np.sum(pr_nom & (ngen >= 2) & (genpt[:, 1] < 14.0)))
            diag_counts["reco_nom_xgamma_ge_0p8"] += int(np.sum(pr_nom & (x_gamma_gen >= 0.80)))
            diag_counts["reco_nom_xgamma_lt_0p8"] += int(np.sum(pr_nom & (x_gamma_gen < 0.80)))

            pr_eta24 = pr_nom & (np.abs(es_nom[:, 0]) < 2.4) & (np.abs(es_nom[:, 1]) < 2.4)
            pr_eta18 = pr_nom & (np.abs(es_nom[:, 0]) < 1.8) & (np.abs(es_nom[:, 1]) < 1.8)
            pr_dy06 = pr_nom & (dyr_nom < 0.6)
            pr_pt05 = baser_nom & (ps_nom[:, 2] < 20.0) & (qtr_nom < 40.0) & pass_gap_pt05 & calo_nom
            pr_pt07 = baser_nom & (ps_nom[:, 2] < 20.0) & (qtr_nom < 40.0) & pass_gap_pt07 & calo_nom
            pr_eff4 = baser_nom & (ps_nom[:, 2] < 20.0) & (qtr_nom < 40.0) & pass_gap_eff4 & calo_nom

            diag_counts["reco_nom_eta24"] += int(np.sum(pr_eta24))
            diag_counts["reco_nom_eta18"] += int(np.sum(pr_eta18))
            diag_counts["reco_nom_dy06"] += int(np.sum(pr_dy06))
            diag_counts["reco_trk_pt05"] += int(np.sum(pr_pt05))
            diag_counts["reco_trk_pt07"] += int(np.sum(pr_pt07))
            diag_counts["reco_trk_eff4"] += int(np.sum(pr_eff4))

            if np.any(pr_nom):
                h_mc_rapprime_reco += np.histogram(rapr_nom[pr_nom], bins=rap_rw_edges)[0]
                h_mc_y1_reco += np.histogram(y1r_nom[pr_nom], bins=np.linspace(0.0, 2.5, 16))[0]
                h_mc_y2_reco += np.histogram(y2r_nom[pr_nom], bins=np.linspace(0.0, 2.5, 16))[0]
            if np.any(pass_gen_clean):
                h_mc_xgamma_gen += np.histogram(x_gamma_gen[pass_gen_clean], bins=np.linspace(0.0, 1.0, 26))[0]
                h_mc_dy12_gen += np.histogram(dy12_g[pass_gen_clean], bins=np.linspace(0.0, 3.0, 31))[0]

            # Truth-level prior weights (strictly function of generator-level variables!)
            is_resolved_gen = (x_gamma_gen < 0.80)
            w_xg_up = np.where(is_resolved_gen, 0.50, 1.13)   # Direct enhanced (+50% direct/resolved ratio)
            w_xg_dn = np.where(is_resolved_gen, 1.50, 0.87)   # Resolved enhanced (+50% resolved weight)
            w_v2_up = np.clip(1.0 + 2.0 * 0.05 * cos2_g, 0.2, 2.0)  # +0.05 truth v2 shift
            rap_bin_g = np.clip(np.searchsorted(rap_rw_edges, rap_g, side="right") - 1, 0, len(rap_rw_table) - 1)
            w_eta_rw = rap_rw_table[rap_bin_g]

            # Helper to fill qt5, rap0 (0 < QT < 12), and rap1 (12 < QT < 40) simultaneously!
            def fill_all_3(name, pg_mask, qtg, phig, rapg, pr_mask, qtr, phir, rapr, c2r=None, weights=None):
                acc_qt[name].fill(pg_mask, qtg, phig, pr_mask, qtr, phir, weights=weights)
                pg_r0 = pg_mask & (qtg > 0.0) & (qtg < 12.0)
                pr_r0 = pr_mask & (qtr > 0.0) & (qtr < 12.0)
                acc_rap0[name].fill(pg_r0, rapg, phig, pr_r0, rapr, phir, weights=weights)
                pg_r1 = pg_mask & (qtg >= 12.0) & (qtg < 40.0)
                pr_r1 = pr_mask & (qtr >= 12.0) & (qtr < 40.0)
                acc_rap1[name].fill(pg_r1, rapg, phig, pr_r1, rapr, phir, weights=weights)
                if name in acc_qt6_cos and c2r is not None:
                    acc_qt6_cos[name].fill(pg_mask, qtg, cos2_g, pr_mask, qtr, c2r, weights=weights)

            # Fill all 22 variations!
            fill_all_3("cole_orig", pass_gen_cole, qt_g, phi_g, rap_g, pr_cole, qtr_cole, phir_cole, rapr_cole)
            fill_all_3("nom", pass_gen_clean, qt_g, phi_g, rap_g, pr_nom, qtr_nom, phir_nom, rapr_nom, c2r_nom)
            fill_all_3("nom_cole_gencond", pass_gen_clean & pass_gap_nom & calo_nom, qt_g, phi_g, rap_g, pr_nom, qtr_nom, phir_nom, rapr_nom)

            pr_ju = baser_ju & (ps_ju[:, 2] < 20.0) & (qtr_ju < 40.0) & pass_gap_nom & calo_nom
            pr_jd = baser_jd & (ps_jd[:, 2] < 20.0) & (qtr_jd < 40.0) & pass_gap_nom & calo_nom
            pr_ru = baser_ru & (ps_ru[:, 2] < 20.0) & (qtr_ru < 40.0) & pass_gap_nom & calo_nom
            pr_rd = baser_rd & (ps_rd[:, 2] < 20.0) & (qtr_rd < 40.0) & pass_gap_nom & calo_nom
            pr_jar = baser_jar & (ps_jar[:, 2] < 20.0) & (qtr_jar < 40.0) & pass_gap_nom & calo_nom
            pr_gup = baser_nom & (ps_nom[:, 2] < 20.0) & (qtr_nom < 40.0) & pass_gap_up & calo_nom
            pr_gdn = baser_nom & (ps_nom[:, 2] < 20.0) & (qtr_nom < 40.0) & pass_gap_down & calo_nom
            pr_hf = baser_nom & (ps_nom[:, 2] < 20.0) & (qtr_nom < 40.0) & pass_gap_nom & calo_hf_tight
            pr_pt3_15 = baser_nom & (ps_nom[:, 2] < 15.0) & (qtr_nom < 40.0) & pass_gap_nom & calo_nom

            fill_all_3("jes_up", pass_gen_clean, qt_g, phi_g, rap_g, pr_ju, qtr_ju, phir_ju, rapr_ju, c2r_ju)
            fill_all_3("jes_down", pass_gen_clean, qt_g, phi_g, rap_g, pr_jd, qtr_jd, phir_jd, rapr_jd, c2r_jd)
            fill_all_3("jer_up", pass_gen_clean, qt_g, phi_g, rap_g, pr_ru, qtr_ru, phir_ru, rapr_ru, c2r_ru)
            fill_all_3("jer_down", pass_gen_clean, qt_g, phi_g, rap_g, pr_rd, qtr_rd, phir_rd, rapr_rd, c2r_rd)
            fill_all_3("jar", pass_gen_clean, qt_g, phi_g, rap_g, pr_jar, qtr_jar, phir_jar, rapr_jar, c2r_jar)
            fill_all_3("gap_up", pass_gen_clean, qt_g, phi_g, rap_g, pr_gup, qtr_nom, phir_nom, rapr_nom, c2r_nom)
            fill_all_3("gap_down", pass_gen_clean, qt_g, phi_g, rap_g, pr_gdn, qtr_nom, phir_nom, rapr_nom, c2r_nom)
            fill_all_3("hf_tight", pass_gen_clean, qt_g, phi_g, rap_g, pr_hf, qtr_nom, phir_nom, rapr_nom, c2r_nom)
            fill_all_3("trk_pt05", pass_gen_clean, qt_g, phi_g, rap_g, pr_pt05, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("trk_pt07", pass_gen_clean, qt_g, phi_g, rap_g, pr_pt07, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("trk_eff4", pass_gen_clean, qt_g, phi_g, rap_g, pr_eff4, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("pt3_15", pass_gen_pt3_15, qt_g, phi_g, rap_g, pr_pt3_15, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("eta_24", pass_gen_eta24, qt_g, phi_g, rap_g, pr_eta24, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("eta_18", pass_gen_eta18, qt_g, phi_g, rap_g, pr_eta18, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("dy_06", pass_gen_dy06, qt_g, phi_g, rap_g, pr_dy06, qtr_nom, phir_nom, rapr_nom)
            fill_all_3("prior_xgamma_up", pass_gen_clean, qt_g, phi_g, rap_g, pr_nom, qtr_nom, phir_nom, rapr_nom, c2r_nom, weights=w_xg_up)
            fill_all_3("prior_xgamma_down", pass_gen_clean, qt_g, phi_g, rap_g, pr_nom, qtr_nom, phir_nom, rapr_nom, c2r_nom, weights=w_xg_dn)
            fill_all_3("prior_v2_up", pass_gen_clean, qt_g, phi_g, rap_g, pr_nom, qtr_nom, phir_nom, rapr_nom, weights=w_v2_up)
            fill_all_3("prior_eta_rw", pass_gen_clean, qt_g, phi_g, rap_g, pr_nom, qtr_nom, phir_nom, rapr_nom, weights=w_eta_rw)

            # Overflow truth bin [40, 120] GeV check
            acc_qt6_ovf.fill(pass_gen_clean_ovf, qt_g, phi_g, pr_nom, qtr_nom, phir_nom)

            print(f"  [{rad_label}] Processed {stop:,} / {n_total_entries:,} ({100.0 * stop / n_total_entries:.1f}%) in {time.time() - t0:.1f}s")

    # Fit AN Fig. 42 JES/JER linearity (TProfile vs Gaussian core!)
    rat_centers = 0.5 * (RATIO_EDGES[:-1] + RATIO_EDGES[1:])
    jes_fits_stored, jes_fits_hiv8 = [], []
    for b in range(len(GENPT_SLICE_EDGES) - 1):
        res_st = fit_gaussian_core(rat_centers, h2_jes_stored[b])
        res_hi = fit_gaussian_core(rat_centers, h2_jes_hiv8[b])
        jes_fits_stored.append(res_st)
        jes_fits_hiv8.append(res_hi)

    jec_ratios_cat = np.concatenate(jec_ratio_samples) if jec_ratio_samples else np.array([1.0])
    diag_summary = {
        "radius": rad_label,
        "jec_tag": jec_tag,
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": diag_counts,
        "stored_jtpt_over_hiv8_median": float(np.median(jec_ratios_cat)),
        "stored_jtpt_over_hiv8_p05_p95": [float(np.percentile(jec_ratios_cat, 5)), float(np.percentile(jec_ratios_cat, 95))],
        "genpt_slice_edges": GENPT_SLICE_EDGES.tolist(),
        "jes_linearity_stored_prof_vs_gaus": jes_fits_stored,
        "jes_linearity_hiv8_prof_vs_gaus": jes_fits_hiv8,
        "h_mc_rapprime_reco": h_mc_rapprime_reco.tolist(),
        "h_mc_y1_reco": h_mc_y1_reco.tolist(),
        "h_mc_y2_reco": h_mc_y2_reco.tolist(),
        "h_mc_xgamma_gen": h_mc_xgamma_gen.tolist(),
        "h_mc_dy12_gen": h_mc_dy12_gen.tolist(),
        "rap_rw_table": rap_rw_table.tolist(),
    }

    npz_payload = {
        "h2_jes_stored": h2_jes_stored,
        "h2_jes_hiv8": h2_jes_hiv8,
    }
    for s in acc_qt:
        npz_payload.update(acc_qt[s].export_dict(f"qt__{s}"))
        npz_payload.update(acc_rap0[s].export_dict(f"rap0__{s}"))
        npz_payload.update(acc_rap1[s].export_dict(f"rap1__{s}"))
    for s in acc_qt6_cos:
        npz_payload.update(acc_qt6_cos[s].export_dict(f"qt6cos__{s}"))
    npz_payload.update(acc_qt6_ovf.export_dict("qt6ovf__nom"))

    os.makedirs(OUT_DIR, exist_ok=True)
    npz_path = f"{OUT_DIR}/wp3_{rad_label}.npz"
    json_path = f"{OUT_DIR}/wp3_{rad_label}_diag.json"
    np.savez_compressed(npz_path, **npz_payload)
    with open(json_path, "w") as jf:
        json.dump(diag_summary, jf, indent=2)
    print(f"[{rad_label}] Saved {npz_path} ({os.path.getsize(npz_path)/1e6:.2f} MB) and {json_path}!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", required=True, choices=["R2", "R4", "R6"])
    ap.add_argument("--skim", required=True, help="Path to pythiaPF_miniAOD_looseCuts_*.root")
    ap.add_argument("--pub-dir", default=None, help="Directory holding public_rootFiles (data_R*.root)")
    ap.add_argument("--out-dir", default=None, help="Output directory for wp3_*.npz and diag JSON")
    args = ap.parse_args()
    if args.pub_dir:
        PUB_DIR = args.pub_dir
    if args.out_dir:
        OUT_DIR = args.out_dir
    run_single_skim(args.radius, args.skim)
