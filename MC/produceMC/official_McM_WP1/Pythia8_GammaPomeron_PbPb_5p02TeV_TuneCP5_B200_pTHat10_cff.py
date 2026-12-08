import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock

# Official CMS central McM fragment for HIN-24-022 WP1 — Coherent Nuclear Photon-Pomeron Dijet Production
# Process: gamma(Beam A, 208Pb EPA) + IP(Beam B, coherent 208Pb Pomeron) -> dijets + X at sqrt(s_NN) = 5.02 TeV
# Motivated by approval comments C-01, C-04, C-05, C-84 and ATLAS 0n0n UPC jet methodology (arXiv:2604.24435):
#   - Uses Pythia 8.308+/8.311 configurable H1/Streng-Berger Pomeron flux (SigmaDiffractive:PomFlux = 8)
#     with nuclear t-slope B_0 = 200 GeV^-2 matched to the 208Pb nuclear form factor (softening x_IP so E_IP ~ E_gamma),
#     alpha'(0) = 0.06 GeV^-2, alpha_IP(0) = 1 + epsilon = 1.1182 (epsilon = 0.1182), and H1 2006 Fit B NLO dPDFs (PDF:PomSet = 4).
#   - Includes both direct and resolved photoproduction (HardQCD:all + PhotonParton:all, Photon:ProcessType = 0)
#     with PhaseSpace:pTHatMin = 10.0 GeV and CMS TuneCP5 (MultipartonInteractions:pT0Ref = 3.0, SigmaTotal:mode = 1).
#   - Note Pythia8 PartonLevel.cc L401-421 convention: Diffraction:hardDiffSide = 1 (checkSideA) selects
#     diffractive system A excited by a Pomeron emitted from hadron Beam B (gamma_A + IP_B -> X_A, filling xPomeronB);
#     for the mirror Beam-B photon orientation (beamB2gamma = on), set Diffraction:hardDiffSide = 2 (xPomeronA).
try:
    from Configuration.Generator.Pythia8PhotonFluxSettings_cfi import PhotonFlux_PbPb
    _flux_kwargs = {"PhotonFlux": PhotonFlux_PbPb}
except ImportError:
    _flux_kwargs = {"doProtonPhotonFlux": cms.untracked.bool(True)}

generator = cms.EDFilter(
    "Pythia8ConcurrentGeneratorFilter",
    maxEventsToPrint=cms.untracked.int32(1),
    pythiaPylistVerbosity=cms.untracked.int32(1),
    filterEfficiency=cms.untracked.double(1.0),
    pythiaHepMCVerbosity=cms.untracked.bool(False),
    comEnergy=cms.double(5020.0),
    **_flux_kwargs,
    PythiaParameters=cms.PSet(
        pythia8CommonSettingsBlock,
        pythia8CP5SettingsBlock,
        pythia8GammaPomeronPbSettings=cms.vstring(
            "HardQCD:all = on",
            "PhotonParton:all = on",
            "PhaseSpace:pTHatMin = 10.0",
            "SigmaTotal:mode = 1",
            "MultipartonInteractions:pT0Ref = 3.0",
            "PDF:beamA2gamma = on",
            "PDF:proton2gammaSet = 0",
            "PDF:beam2gammaApprox = 2",
            "PDF:gammaFluxApprox2bMin = 13.272",
            "Photon:sampleQ2 = off",
            "Photon:ProcessType = 0",
            "Diffraction:doHard = on",
            "Diffraction:hardDiffSide = 1",
            "Diffraction:sampleType = 3",
            "SigmaDiffractive:PomFlux = 8",
            "SigmaDiffractive:PomFluxEpsilon = 0.1182",
            "SigmaDiffractive:PomFluxAlphaPrime = 0.06",
            "SigmaDiffractive:PomFluxB0 = 200.0",
            "PDF:PomSet = 4",
        ),
        parameterSets=cms.vstring(
            "pythia8CommonSettings",
            "pythia8CP5Settings",
            "pythia8GammaPomeronPbSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
