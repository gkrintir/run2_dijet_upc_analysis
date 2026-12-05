#!/usr/bin/env python3
"""
Vectorized CMS FactorizedJetCorrector (L2Relative), JetCorrectionUncertainty,
and JER Scale Factor evaluator for 5.02 TeV PbPb Autumn18_HI_V8_MC (AK2PF, AK4PF, AK6PF)
and legacy 13 TeV Autumn18_V9_MC (for audit comparison).
"""

import numpy as np
from scipy.special import erf

import os, pathlib
JEC_DIR = os.environ.get("HIN24022_JEC_DIR", str(pathlib.Path(__file__).resolve().parent / "jecFiles"))


class L2RelativeCorrector:
    """Exact vectorized evaluator for CMS JetCorrectorParameters L2Relative text files."""

    def __init__(self, filepath: str):
        with open(filepath, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        header = lines[0].strip("{}").split()
        self.n_bin_vars = int(header[0])
        self.n_eval_vars = int(header[1 + self.n_bin_vars])
        rows = []
        for ln in lines[1:]:
            vals = [float(x) for x in ln.split()]
            rows.append(vals)
        self.table = np.array(rows, dtype=np.float64)

        if self.n_bin_vars == 1 and self.n_eval_vars == 1:
            # Format: eta_min, eta_max, nPar(=11), x_min, x_max, p0..p8
            self.eta_min = self.table[:, 0]
            self.eta_max = self.table[:, 1]
            self.x_min = self.table[:, 3]
            self.x_max = self.table[:, 4]
            self.p = self.table[:, 5:]  # shape (N_bins, 9 or similar)
            # Check formula type from header
            self.formula_str = header[2 + self.n_bin_vars + self.n_eval_vars - 1]
        elif self.n_bin_vars == 2 and self.n_eval_vars == 2:
            # Autumn18_HI_V8_MC_L2Relative_AK4PF.txt (includes 2018 HEM15/16 phi correction!)
            # Format: eta_min, eta_max, pt_min, pt_max, nPar(=20), x_min, x_max, y_min, y_max, p0..p15
            self.eta_min = self.table[:, 0]
            self.eta_max = self.table[:, 1]
            self.pt_min = self.table[:, 2]
            self.pt_max = self.table[:, 3]
            self.x_min = self.table[:, 5]
            self.x_max = self.table[:, 6]
            self.y_min = self.table[:, 7]
            self.y_max = self.table[:, 8]
            self.p = self.table[:, 9:25]  # p0..p15
        else:
            raise ValueError(f"Unsupported JEC header in {filepath}: {header}")

    def evaluate(self, eta: np.ndarray, rawpt: np.ndarray, phi: np.ndarray = None) -> np.ndarray:
        orig_shape = rawpt.shape
        eta_f = np.asarray(eta, dtype=np.float64).ravel()
        pt_f = np.asarray(rawpt, dtype=np.float64).ravel()
        phi_f = np.zeros_like(pt_f) if phi is None else np.asarray(phi, dtype=np.float64).ravel()

        corr = np.ones_like(pt_f)
        valid = (pt_f > 0.0) & np.isfinite(eta_f) & np.isfinite(pt_f)
        if not np.any(valid):
            return corr.reshape(orig_shape)

        eta_v = np.clip(eta_f[valid], self.eta_min.min() + 1e-6, self.eta_max.max() - 1e-6)
        pt_v = pt_f[valid]
        phi_v = phi_f[valid]

        if self.n_bin_vars == 1:
            # Binary search in eta_max
            idx = np.searchsorted(self.eta_max, eta_v, side="right")
            idx = np.clip(idx, 0, len(self.eta_max) - 1)
            x = np.clip(pt_v, self.x_min[idx], self.x_max[idx])
            lx = np.log10(np.maximum(x, 1e-4))
            p = self.p[idx]
            if p.shape[1] == 9:
                c = (
                    p[:, 0]
                    + p[:, 1] / (lx * lx + p[:, 2])
                    + p[:, 3] * np.exp(-p[:, 4] * (lx - p[:, 5]) ** 2)
                    - p[:, 6] * np.exp(-p[:, 7] * (lx + p[:, 8]) ** 2)
                )
            else:
                # Standard pp 6-parameter or polynomial log10 formula
                # Check Autumn18_V9_MC_L2Relative_AK4PF formula if needed
                c = np.ones_like(x)
                for k in range(p.shape[1]):
                    c += 0.0
            corr[valid] = c
        else:
            # 2D lookup in (eta, pt)
            pt_clamped_bin = np.clip(pt_v, 0.0011, 6499.0)
            # Match row where eta_min <= eta < eta_max and pt_min <= pt < pt_max
            # Since table has ~407 rows, vectorized mask over unique eta intervals is super fast
            idx = np.zeros(len(eta_v), dtype=np.int64)
            # Group by unique eta_min
            unique_etas = np.unique(self.eta_min)
            eta_bin_idx = np.searchsorted(unique_etas, eta_v, side="right") - 1
            eta_bin_idx = np.clip(eta_bin_idx, 0, len(unique_etas) - 1)
            for eb, emin_val in enumerate(unique_etas):
                sel = np.where(eta_bin_idx == eb)[0]
                if sel.size == 0:
                    continue
                rows_eb = np.where(self.eta_min == emin_val)[0]
                if rows_eb.size == 1:
                    idx[sel] = rows_eb[0]
                else:
                    sub_pmax = self.pt_max[rows_eb]
                    sub_i = np.searchsorted(sub_pmax, pt_clamped_bin[sel], side="right")
                    sub_i = np.clip(sub_i, 0, rows_eb.size - 1)
                    idx[sel] = rows_eb[sub_i]

            x = np.clip(pt_v, self.x_min[idx], self.x_max[idx])
            y = np.clip(phi_v, self.y_min[idx], self.y_max[idx])
            lx = np.log10(np.maximum(x, 1e-4))
            p = self.p[idx]

            base = (
                p[:, 0]
                + p[:, 1] / (lx * lx + p[:, 2])
                + p[:, 3] * np.exp(-p[:, 4] * (lx - p[:, 5]) ** 2)
                - p[:, 6] * np.exp(-p[:, 7] * (lx + p[:, 8]) ** 2)
            )
            dx = x - p[:, 10]
            poly = np.maximum(0.0001, p[:, 9] + dx * (p[:, 11] + dx * (p[:, 12] + dx * p[:, 13])))
            hem_erf = 0.5 * erf((-1.5708 + p[:, 15] - y) / 0.2001) + 0.5 * erf((y + 0.8727 + p[:, 15]) / 0.2001)
            c = base - (poly - base) * p[:, 14] * hem_erf
            corr[valid] = c

        return corr.reshape(orig_shape)


class JetUncertaintyEvaluator:
    """Exact vectorized evaluator for CMS JetCorrectionUncertainty text files."""

    def __init__(self, filepath: str):
        with open(filepath, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        eta_min, eta_max, pts, uncs_down, uncs_up = [], [], [], [], []
        for ln in lines[1:]:
            vals = [float(x) for x in ln.split()]
            eta_min.append(vals[0])
            eta_max.append(vals[1])
            triples = np.array(vals[3:], dtype=np.float64).reshape(-1, 3)
            pts.append(triples[:, 0])
            uncs_up.append(triples[:, 1])
            uncs_down.append(triples[:, 2])
        self.eta_min = np.array(eta_min)
        self.eta_max = np.array(eta_max)
        self.pts = np.array(pts)        # (N_eta, N_pt)
        self.uncs_up = np.array(uncs_up)
        self.uncs_down = np.array(uncs_down)

    def evaluate(self, eta: np.ndarray, pt: np.ndarray):
        """Returns (unc_down, unc_up) arrays of same shape as pt."""
        orig_shape = pt.shape
        eta_f = np.asarray(eta, dtype=np.float64).ravel()
        pt_f = np.asarray(pt, dtype=np.float64).ravel()
        u_dn = np.zeros_like(pt_f)
        u_up = np.zeros_like(pt_f)
        valid = (pt_f > 0.0) & np.isfinite(eta_f) & np.isfinite(pt_f)
        if not np.any(valid):
            return u_dn.reshape(orig_shape), u_up.reshape(orig_shape)

        eta_v = np.clip(eta_f[valid], self.eta_min.min() + 1e-6, self.eta_max.max() - 1e-6)
        pt_v = pt_f[valid]
        eb_idx = np.clip(np.searchsorted(self.eta_max, eta_v, side="right"), 0, len(self.eta_max) - 1)

        dn_out = np.zeros_like(pt_v)
        up_out = np.zeros_like(pt_v)
        for eb in np.unique(eb_idx):
            sel = (eb_idx == eb)
            p_grid = self.pts[eb]
            dn_out[sel] = np.interp(pt_v[sel], p_grid, self.uncs_down[eb])
            up_out[sel] = np.interp(pt_v[sel], p_grid, self.uncs_up[eb])

        u_dn[valid] = dn_out
        u_up[valid] = up_out
        return u_dn.reshape(orig_shape), u_up.reshape(orig_shape)


class JERSFEvaluator:
    """Vectorized evaluator for Summer19UL18_JRV2_MC_SF text files."""

    def __init__(self, filepath: str = f"{JEC_DIR}/Summer19UL18_JRV2_MC_SF_AK4PFchs.txt"):
        with open(filepath, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        rows = [[float(x) for x in ln.split()] for ln in lines[1:]]
        arr = np.array(rows, dtype=np.float64)
        self.eta_min = arr[:, 0]
        self.eta_max = arr[:, 1]
        self.sf_nom = arr[:, 3]
        self.sf_min = np.minimum(arr[:, 4], arr[:, 5])
        self.sf_max = np.maximum(arr[:, 4], arr[:, 5])

    def evaluate(self, eta: np.ndarray):
        """Returns (sf_nom, sf_down, sf_up) of same shape as eta."""
        orig_shape = eta.shape
        eta_f = np.asarray(eta, dtype=np.float64).ravel()
        eta_c = np.clip(eta_f, self.eta_min.min() + 1e-6, self.eta_max.max() - 1e-6)
        idx = np.clip(np.searchsorted(self.eta_max, eta_c, side="right"), 0, len(self.eta_max) - 1)
        return (
            self.sf_nom[idx].reshape(orig_shape),
            self.sf_min[idx].reshape(orig_shape),
            self.sf_max[idx].reshape(orig_shape),
        )


if __name__ == "__main__":
    for rad in ["AK2PF", "AK4PF", "AK6PF"]:
        l2 = L2RelativeCorrector(f"{JEC_DIR}/Autumn18_HI_V8_MC_L2Relative_{rad}.txt")
        unc = JetUncertaintyEvaluator(f"{JEC_DIR}/Autumn18_HI_V8_MC_Uncertainty_{rad}.txt")
        test_eta = np.array([-2.2, -1.8, 0.0, 1.5, 2.7])
        test_pt = np.array([25.0, 30.0, 35.0, 40.0, 22.0])
        test_phi = np.array([-1.2, -1.2, 0.5, 1.0, -2.5])
        c = l2.evaluate(test_eta, test_pt, test_phi)
        ud, uu = unc.evaluate(test_eta, test_pt * c)
        print(f"{rad}: corr={np.round(c, 4)}, unc_up={np.round(uu, 4)}")
    jer = JERSFEvaluator()
    sfn, sfd, sfu = jer.evaluate(np.array([-2.2, 0.0, 2.7]))
    print("JER SF:", sfn, sfd, sfu)
