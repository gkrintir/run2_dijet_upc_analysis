# HIN-24-022 Re-Analysis, Closure Fix & WP3 Loose-Skim Cross-Checks

This directory provides a self-contained, vectorized Python (`uproot` + `awkward` + `numpy` + `scipy` + `mplhep`) pipeline reproducing the legacy C++/ROOT results and resolving **29 technical approval comments** across unfolding, statistical/MC covariance, bin-by-bin 5.02 TeV PbPb systematics, multi-radius rapidity unfolding (`R = 0.2, 0.4, 0.6`), fine low-`Q_T` `[0, 4], [4, 8] GeV` unfolding, and all six reviewer cross-checks.

## Scripts & Contents

- **[`run_full_reproduction_and_fixes.py`](run_full_reproduction_and_fixes.py)** — Reproduces the baseline `Paper v29` / `AN v18` results and applies:
  1. Acceptance-denominator fix (`genMatch / [genMatch + miss]` instead of `recoMatch / [recoMatch + miss]`), reducing 2D `(Q_T, φ)` MC non-closure from `43.4%` to `4.9 × 10⁻¹⁶` (`C-79`).
  2. Exact matrix refolding `m_refold = P_cond · (u ⊙ ε) + f` and StatComm `N_iter = 1..10` detector-space `χ²/N_bins` scan + unregularized inversion proof (`C-14, C-35, C-80, C-85`).
  3. Unbiased discrete Fourier moments (`⟨cos(2φ)⟩`, `⟨cos(4φ)⟩`), `4,000` Poisson data toys + `1,500` response-matrix `LSR` toys (`C-37, C-43, C-56`).
  4. Bin-by-bin quadrature systematics, correlated `0nXn - 0n0n` propagation (`χ²/ndf = 1.95 / 5`), and true `Q_T`-sliced Pythia 8 rapidity curves (`C-03, C-10, C-16, C-36, C-55, C-87`).
- **[`jec_jer_utils.py`](jec_jer_utils.py) & [`jecFiles/`](jecFiles/)** — Vectorized evaluators and official CMS `Autumn18_HI_V8_MC_AK{2,3,4,5,6}PF` 5.02 TeV PbPb JEC/JES uncertainty and JER scale-factor tables.
- **[`process_skim_wp3.py`](process_skim_wp3.py)** — Single-pass streaming processor over the `~9.9 GB` loose-cut Pythia 8.311 skims (`pythiaPF_miniAOD_looseCuts_{R20,0,R60}.root`, `14.44M` events total), producing the compact response bundles in `data/wp3_R{2,4,6}.npz` (`~0.5 MB` each) across 22 systematic and cross-check variations.
- **[`evaluate_wp3_unfolding_and_plots.py`](evaluate_wp3_unfolding_and_plots.py)** — Unfolds `R = 0.2, 0.4, 0.6` data against the precomputed `data/wp3_R{2,4,6}.npz` bundles in ~5 seconds (no 30 GB skims required to re-run!) and generates all WP3 tables (`data/wp3_results_summary.json`) and publication figures:
  - Multi-radius rapidity unfolding (`R = 0.2, 0.4, 0.6` in `0 < Q_T < 12` and `12 < Q_T < 40 GeV`, proving `R = 0.6` agrees with Pythia 8 at `v₂ χ²/ndf = 0.98 / 5`, `C-17`).
  - Iterative `±2σ` Gaussian core JES linearity fits vs. threshold-truncated `TProfile` (`C-82`).
  - 6-bin fine low-`Q_T` `[0, 4, 8, 16, 24, 32, 40] GeV` unfolding (`C-38`).
  - Tracker containment `|η₁,₂| < 2.4 / 1.8` (`C-76`), `p_{T,3} < 15 GeV` (`C-49`), looper `p_{T,trk} > 0.7 / 1.0 GeV` + `4%` tracking drop (`C-50, C-59`), `x_γ^obs ± 50%` direct/resolved & `y'` truth-prior reweighting (`C-04, C-09, C-84`), `[40, 120] GeV` overflow (`C-13`), `genPt₂ < 15 GeV` migration (`C-48`), and `|Δy₁₂| < 0.6` (`C-63`).
- **[`extract_theory.py`](extract_theory.py)** — Extracts the exact Hatta et al. (2021) and Shao et al. (2024) resummation curves into `data/theory_curves.json`.
- **[`evaluate_wp2_results_and_plots.py`](evaluate_wp2_results_and_plots.py)** — Evaluates the 2018 PbPb `HIForward` data-driven trigger efficiency (`L1_SingleEG5_BptxAND` & `HLT_HIUPCSingleEG5NotHF2Pixel_SingleTrack_v1`) and propagates `1/ε(Q_T)` and `1/ε(Q_T, φ)` through 2D Bayesian unfolding (`C-22, C-70`).
- **[`evaluate_atlas2604_0n0n_improvements.py`](evaluate_atlas2604_0n0n_improvements.py)** — Applies the `arXiv:2604.24435` `0n0n` upgrades: coherent nuclear `γ + ℙ → dijets` (`B_0 = 200 GeV⁻²`) response, 3-component `0n0n` template decomposition (`γ + Pb` peripheral `88.2%`, `γ + ℙ` `11.1%`, `γ + γ` `0.7%`), `γA → γℙ` transfer systematic, and bug-fixed `|y_dijet|` unfolding revealing the `3.0σ` forward nuclear-skin suppression (`data/atlas2604_0n0n_improvements_summary.json`).
- **[`extract_cms_xsec_vs_theory_and_atlas.py`](extract_cms_xsec_vs_theory_and_atlas.py)** — Extracts unfolded absolute fiducial and differential cross sections (`R = 0.2, 0.4, 0.6` `0nXn` & `0n + incl. Pb`, plus `R = 0.4` `0n0n` coherent `γ + ℙ` and `0n0n / 0nXn` peripheral `γ + A` vs. `x_+`) and compares against Sherpa `NLO+PS` / `LO+PS`, WP1 `Pythia 8.311`, Guzey–Klasen NLO, and all three 5.02 TeV ATLAS UPC jet papers (`arXiv:2409.11060`, `arXiv:2604.24435`, `arXiv:2604.20559`) using `data/atlas_reference_xsecs.json` and `data/atlas_cms_phase_space_bridge.json`.
- **[`evaluate_valo10_plgamma26_and_sherpa2612.py`](evaluate_valo10_plgamma26_and_sherpa2612.py)** — Compares unfolded 2018 CMS `HIN-24-022` Data (plus 2015 CMS `HIN-18-011` PRL and 2025 ATLAS `arXiv:2409.11060`) against `VALO1.0` (`arXiv:2606.07189`, UPC 2026) vs. `PLγ26` (`arXiv:2610.31224`) photon PDFs, Sherpa 3.1 `NLO+PS` `MSbar` Direct (`51.5%`) vs. Resolved (`48.5%`) decomposition, and `nCTEQ15WZSIH` vs. `nNNPDF3.0` rapidity ratios (`arXiv:2612.11036`), writing `data/valo10_plgamma26_and_sherpa2612_comparison.json` and `plots/xsec_fig5_valo10_vs_plgamma26_and_direct_resolved_nlo.png`.
- **[`evaluate_atlas_upc26_bdepnpdf_refinements.py`](evaluate_atlas_upc26_bdepnpdf_refinements.py)** — Implements the five methodological and physics refinements from the UPC 2026 ATLAS photoproduction presentation (`Slides_UPC_bDepNPDF.pdf`, `Phys. Rev. Lett. 137 (2026) 232301` [`arXiv:2604.20559`] & `arXiv:2604.24435`): exact dilepton- & Starlight-calibrated mutual-EMD factor `c_EMD^m(f_EMD^{γ,0n0n})` and same-event-EMD / `z_-` debiasing of `σ_{0n0n}^{γA} / σ_{0nXn}^{γA}` vs. `x_+`, full `6×6` covariance-aware Anchor-vs.-Signal slope significance `S`, in-situ 2018 CMS `HIForward` data-driven wrong-way (`rev. 0nXn`) measurement of `⟨f_EMD^{γ,0n0n}⟩_CMS`, resolved-photon wounded-nucleon (`ν ≥ 2`, *Alvioli et al. 2024*) veto mechanism for the `3.0σ` forward `|y_jj| > 1.5` `⟨cos(2φ)⟩` suppression, and 2nd-particle gap `Δη_2` forward-noise resilience (`data/atlas_upc26_bdepnpdf_refinements.json`, `plots/xsec_fig6_upc26_mutual_emd_zfrozen_and_significance.png`, and `plots/atlas2604_fig4_upc26_rev0nXn_wounded_nucleon_and_gap2.png`).

## Quick Reproduction Commands

```bash
# 1. Re-run WP3 unfolding, cross-checks, JSON summary & 4 figures in ~5 s (uses precomputed data/wp3_R*.npz)
python3 evaluate_wp3_unfolding_and_plots.py \
  --pub-dir /path/to/rootFiles_HIN_24_022 \
  --plot-dir ./plots

# 2. Re-run full baseline reproduction, closure/iteration diagnostics & 6 main figures
python3 run_full_reproduction_and_fixes.py \
  --pub-dir /path/to/rootFiles_HIN_24_022 \
  --plot-dir ./plots

# 3. Re-run ATLAS arXiv:2604.24435 / PRL 2604.20559 0n0n upgrades, CMS cross-section extraction, VALO1.0/PLgamma26 & UPC 2026 refinements
python3 evaluate_atlas2604_0n0n_improvements.py \
  --sim-dir /path/to/wp1_sim_merged \
  --pub-dir /path/to/rootFiles_HIN_24_022
python3 extract_cms_xsec_vs_theory_and_atlas.py \
  --sherpa-dir ../Theory_Predictions/Sherpa_cms2026 \
  --wp1-sherpa-dir /path/to/wp1_sim_merged \
  --wp1-2604-dir /path/to/wp1_sim_merged \
  --pub-dir /path/to/rootFiles_HIN_24_022
python3 evaluate_valo10_plgamma26_and_sherpa2612.py
python3 evaluate_atlas_upc26_bdepnpdf_refinements.py \
  --pub-dir /path/to/rootFiles_HIN_24_022

# 4. (Optional) Rebuild wp3_R{2,4,6}.npz from raw 9.9 GB CERNBox/EOS looseCuts skims
python3 process_skim_wp3.py --radius R2 --skim /path/to/pythiaPF_miniAOD_looseCuts_R20.root --pub-dir /path/to/rootFiles_HIN_24_022
python3 process_skim_wp3.py --radius R4 --skim /path/to/pythiaPF_miniAOD_looseCuts_0.root   --pub-dir /path/to/rootFiles_HIN_24_022
python3 process_skim_wp3.py --radius R6 --skim /path/to/pythiaPF_miniAOD_looseCuts_R60.root --pub-dir /path/to/rootFiles_HIN_24_022
```

