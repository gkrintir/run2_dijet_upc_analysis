import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock

# Official CMS central McM fragment for HIN-24-022 WP1 — Full Direct + Single-Resolved + Double-Resolved Two-Photon Dijets
# Process: gamma(Beam A, 208Pb EPA) + gamma(Beam B, 208Pb EPA) -> dijets + X at sqrt(s_NN) = 5.02 TeV
# Upgrades direct-only gamma+gamma -> q qbar by enabling single- and double-resolved photon-parton & parton-parton
# channels (Photon:ProcessType = 0 with HardQCD:all + PhotonParton:all + PhotonCollision:gmgm2{qq,cc,bb}bar),
# following ATLAS 0n0n UPC jet background modeling (arXiv:2604.24435 Sec. 3).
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
        pythia8GammaGammaAllSettings=cms.vstring(
            "HardQCD:all = on",
            "PhotonParton:all = on",
            "PhotonCollision:gmgm2qqbar = on",
            "PhotonCollision:gmgm2ccbar = on",
            "PhotonCollision:gmgm2bbbar = on",
            "PhaseSpace:pTHatMin = 10.0",
            "SigmaTotal:mode = 1",
            "MultipartonInteractions:pT0Ref = 3.0",
            "PDF:beamA2gamma = on",
            "PDF:beamB2gamma = on",
            "PDF:proton2gammaSet = 0",
            "PDF:beam2gammaApprox = 2",
            "PDF:gammaFluxApprox2bMin = 13.272",
            "Photon:sampleQ2 = off",
            "Photon:ProcessType = 0",
        ),
        parameterSets=cms.vstring(
            "pythia8CommonSettings",
            "pythia8CP5Settings",
            "pythia8GammaGammaAllSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
