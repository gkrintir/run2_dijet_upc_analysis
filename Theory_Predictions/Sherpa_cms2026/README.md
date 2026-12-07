# Sherpa predictions for UPC dijet azimuthal correlations in Pb+Pb at 5.02 TeV

Sherpa LO+PS and NLO+PS (MC@NLO) predictions for photoproduction of dijets,
γ + Pb → 2 jets + X, in the selection below. Every observable comes at the jet
radii R = 0.2, 0.4 and 0.6, with all uncertainties kept separate.

## Contents

| | |
|---|---|
| `lops/`, `nlops/` | YODA files of the LO+PS and NLO+PS predictions |
| `cms2026_plots.py` | standalone plotting script |
| `plots/` | its output: one PDF per observable and radius |

Each prediction directory has `nominal.yoda.gz`, with the central values and
MC statistical errors, and one file per uncertainty band. These are
`scale.yoda.gz`, `npdf.yoda.gz` and, for NLO+PS only, `gpdf.yoda.gz`. The band
files hold the nominal as central value, with the band as y-errors.

Objects are named `/CMS_2026_UPC_DIJETS/<observable>_R0<2|4|6>`:

| observable | quantity | binning |
|---|---|---|
| `cos2phi_vs_QT`, `cos4phi_vs_QT` | ⟨cos 2φ⟩, ⟨cos 4φ⟩ against Q_T | 8 × 5 GeV, 0–40 GeV |
| `QT`, `PT` | dσ/dQ_T, dσ/dP_T [μb/GeV] | 2 GeV |
| `mjj`, `yjj` | dσ/dm_jj [μb/GeV], dσ/dy_jj [μb] | 10 GeV, 0.25 |
| `cos2phi`, `cos4phi` | dσ/dcos 2φ, dσ/dcos 4φ [μb] | 0.1 |

## Making the plots

Requires Python 3, numpy, matplotlib and the YODA 2 Python bindings (as shipped
with Rivet 4; YODA 1.x cannot read these files).

    python3 cms2026_plots.py                     # all 24 figures into plots/
    python3 cms2026_plots.py --match R04 --format pdf png
    python3 cms2026_plots.py -h

## Selection

- Anti-k_T jets with R = 0.2, 0.4, 0.6, clustered from all visible final-state
  particles with |η| < 4.9.
- Leading two jets with |η| < 3, p_T,1 > 30 GeV and p_T,2 > 20 GeV.
- No third jet with p_T ≥ 20 GeV and |η| < 3.
- Q_T = |p_T,1 + p_T,2| and P_T = |p_T,1 − p_T,2| / 2, with P_T > Q_T and
  Q_T < 40 GeV.
- φ is the angle between the Q_T and P_T vectors.

All observables, including the cross sections, are filled only within this
region.

## Physics setup

- The photon flux is the equivalent-photon approximation with a Woods–Saxon
  charge form factor for ²⁰⁸Pb (R = 6.624 fm, d = 0.549 fm). Events with
  hadronic overlap of the nuclei are rejected in an optical Glauber model.
- Direct and resolved photons are both included. The resolved photon uses the
  VALO10_NLO_MSbar photon PDF.
- The nucleus uses the nNNPDF3.0 nuclear PDF (`nNNPDF30_nlo_as_0118_A208_Z82`),
  with α_s(m_Z) = 0.118.
- Scales: μ_R = μ_F = μ_Q = H_T/2.
- Hadron level, with no multiple parton interactions.
- Either nucleus can emit the photon. The cross sections are summed over both
  beam assignments.
- 0nXn: each event is weighted by the probability that the photon emitter
  stays intact (0n). This uses the ATLAS no-breakup fit in
  z_γ = (m_jj / √s_NN) e^(y_jj) (arXiv:2409.11060), with the photon travelling
  in +z. The struck nucleus is left inclusive (Xn).

## Uncertainties

- **MC statistics:** thin bars on each curve. NLO+PS has negative weights, so
  its MC errors are larger than those of LO+PS.
- **Scale:** envelope of the 7-point variation of μ_R and μ_F by factors of 2.
  The shower starting scale is kept fixed.
- **Nuclear PDF:** standard deviation over 195 of the 200 nNNPDF3.0 replicas.
  Replicas 2, 46, 47, 116 and 117 are left out. Each gives a single NLO+PS
  event an outlying weight: about −7000 for replica 2, which widens the band
  about 1000-fold in one bin of every cross section, and about five times the
  bin's nominal for the others, which widens it 3–10-fold in a few bins at high
  P_T, Q_T and m_jj.
- **Photon PDF** (NLO+PS only): standard deviation over the 99
  VALO10_NLO_MSbar replicas. It comes from a separate, smaller run of the
  resolved part and is placed around the nominal.

For the moments, every variation is evaluated as a moment of its own, so
uncertainties in the normalisation cancel. The photon-PDF band of ⟨cos nφ⟩ is
below 10⁻³, too narrow to see.
