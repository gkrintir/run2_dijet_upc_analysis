# CMS HIN-24-022 Comparison Against Sherpa LO+PS & NLO+PS (`MC@NLO`) + Updated WP1 Pythia 8.311 & Full `Δφ` / `ΔΦ₁₂` Suite

This directory archives the **Sherpa LO+PS** (`lops/`) and **Sherpa NLO+PS (`MC@NLO`)** (`nlops/`) photoproduction predictions (`γ + Pb → 2 jets + X` at `√s_NN = 5.02 TeV`, `0nXn` topology) together with [`evaluate_sherpa_and_deltaphi.py`](evaluate_sherpa_and_deltaphi.py), which benchmarks them against:
1. **Unfolded `1.67 nb⁻¹` 2018 CMS PbPb `HIForward` Data** across `R = 0.2, 0.4, 0.6` (with full `WP3` systematic covariance and 4 truth priors: `Official WP1 Pythia`, `Legacy Pythia`, `Sherpa LO+PS`, and `Sherpa NLO+PS`),
2. **Validated Official CMS WP1 Pythia 8.311 (`TuneCP5 + EPPS21nlo_CT18Anlo_Pb208`, `pTHatMin = 10 GeV`, `PhotonBeamA + PhotonBeamB`)**, evaluated both for inclusive EPA and weighted event-by-event with the exact ATLAS `0n` Coulomb no-breakup probability fit `f_noBU(z_γ)` (`arXiv:2409.11060` Fig. 15), and
3. **Analytical small-`Q_T / P_T` resummation** (`Hatta et al., PRD 104 (2021) 054037`; `Shao et al., JHEP 07 (2024) 189`).

## Key Quantitative Takeaways

1. **Exact NLO `2 → 3` Matrix Elements (`MC@NLO`) Dramatically Improve Agreement with CMS Data Across All Radii:**
   - Rebinned onto the 5 CMS `Q_T` bins (`[0, 8, 16, 24, 32, 40] GeV` using exact `dσ/dQ_T` weighting):
     - **`R = 0.2` `⟨cos 2φ⟩`:** `Sherpa LO+PS` strongly overpredicts Data (`χ²/ndf = 41.4 / 5`), whereas **`Sherpa NLO+PS` drops to `χ²/ndf = 4.45 / 5` (`p = 0.49`)** vs. WP1-unfolded Data (`2.88 / 5` vs. Legacy-unfolded Data)!
     - **`R = 0.4` `⟨cos 2φ⟩` & `⟨cos 4φ⟩`:** `Sherpa LO+PS` gives `χ²/ndf = 51.0 / 5` (`v_2`) and `24.9 / 5` (`v_4`), whereas **`Sherpa NLO+PS` improves by >4× to `11.85 / 5` (`v_2`, `1.39 / 5` vs. Legacy-unfolded Data) and `11.06 / 5` (`v_4`, `2.52 / 5` vs. Legacy-unfolded)**, reproducing the negative `⟨cos 4φ⟩ ≈ −0.095` dip in `Q_T ∈ [15, 25] GeV` (`Data: −0.083`).
     - **`R = 0.6` `⟨cos 2φ⟩` & `⟨cos 4φ⟩`:** `Sherpa LO+PS` gives `47.2 / 5`, whereas **`Sherpa NLO+PS` improves to `11.07 / 5` (`2.57 / 5` vs. Legacy-unfolded)** and **goes negative (`⟨cos 2φ⟩ = −0.0254`) in `Q_T ∈ [20, 25] GeV`** (with `⟨cos 4φ⟩ = −0.150`), explaining from first-principles NLO `2 → 3` recoil the dip below zero seen in `R = 0.6` Data!
2. **Full Azimuthal `Δφ_{Q_T, P_T}`, `cos(2φ)`, `cos(4φ)`, and Dijet `ΔΦ₁₂` Suite (`sherpa_fig2`):**
   - Unfolded 12-bin `1/σ dσ/dΔφ_{Q_T, P_T}` (`[-π, π]`) agrees closely with `Sherpa NLO+PS` across all three radii (`χ²/ndf = 7.2/11, 10.0/11, 10.9/11` for `R = 0.2, 0.4, 0.6`, vs. `13.0/11, 17.9/11, 21.1/11` for `WP1 Pythia8`).
   - Direct 20-bin `1/σ dσ/dcos(2φ)` (`[-1, 1]`, zero rebinning!) gives **`χ²/ndf = 10.2/19, 6.1/19, 4.4/19`** for `Sherpa NLO+PS` vs. `32.4/19, 22.5/19, 15.3/19` for `WP1 Pythia8`.
   - Updated `Official WP1 Pythia8` narrows the dijet acoplanarity tail (`⟨π − ΔΦ₁₂⟩ = 0.160 rad` at `R = 0.4` vs. `0.207 rad` in the legacy `14 TeV` private MC).
3. **Fiducial `0nXn` Cross Sections, `K`-Factors, Uncertainties & Alternative-Generator Unfolding Check (`sherpa_fig3`, `sherpa_fig4`):**
   - Fiducial `0nXn` cross sections rise from `LO+PS = 17.42, 31.43, 40.30 µb` to **`NLO+PS = 22.30, 40.88, 53.37 µb`** (`K_NLO = 1.28, 1.30, 1.32` for `R = 0.2, 0.4, 0.6`), consistent with `Official WP1 Pythia8 × 208 × P_0n(z_γ) = 24.36, 45.50, 59.37 µb` and predicting `~8,300` reconstructed events in `1.67 nb⁻¹` (`8,262` observed in 2018 Data!).
   - In `⟨cos nφ⟩`, `7-pt scale`, `nNNPDF3.0` (`195` outlier-cleaned replicas), and `VALO10 γ-PDF` (`99` replicas, `< 10⁻³`) normalization uncertainties cancel to `δ⟨cos 2φ⟩ ≈ 0.004–0.035`.

## Reproducing All Plots & Summary Metrics

```bash
python3 Theory_Predictions/Sherpa_cms2026/evaluate_sherpa_and_deltaphi.py \
  --sim-dir /path/to/wp1_sim_sherpa
```
