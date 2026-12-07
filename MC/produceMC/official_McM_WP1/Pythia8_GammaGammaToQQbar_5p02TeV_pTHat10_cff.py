import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock
from Configuration.Generator.Pythia8PhotonFluxSettings_cfi import PhotonFlux_PbPb

# Official CMS central McM fragment for HIN-24-022 WP1 (0n0n QED / two-photon background sample):
# Exclusive/quasi-real two-photon gamma + gamma -> q qbar, c cbar, b bbar dijets at sqrt(s_NN) = 5.02 TeV
# with TuneCP5 and PhaseSpace:pTHatMin = 10.0 GeV (no ExternalLHEProducer).
# Requires CMSSW_13_0_20_HeavyIon+ or CMSSW_14_1_X+ (PhotonFlux_PbPb is required so both Beam A and Beam B
# receive the Z=82, R=6.636 fm Nucleus2gamma2 photon flux; earlier doProtonPhotonFlux left Beam B nullptr).
generator = cms.EDFilter(
    "Pythia8ConcurrentGeneratorFilter",
    maxEventsToPrint=cms.untracked.int32(1),
    pythiaPylistVerbosity=cms.untracked.int32(1),
    filterEfficiency=cms.untracked.double(1.0),
    pythiaHepMCVerbosity=cms.untracked.bool(False),
    comEnergy=cms.double(5020.0),
    PhotonFlux=PhotonFlux_PbPb,
    PythiaParameters=cms.PSet(
        pythia8CommonSettingsBlock,
        pythia8CP5SettingsBlock,
        pythia8GammaGammaSettings=cms.vstring(
            "PhotonCollision:gmgm2qqbar = on",
            "PhotonCollision:gmgm2ccbar = on",
            "PhotonCollision:gmgm2bbbar = on",
            "PhaseSpace:pTHatMin = 10.0",
            "SigmaTotal:mode = 1",  # Required override of CP5 SigmaTotal:mode=0 (100.3 mb pp) for gamma+gamma total cross section
            "MultipartonInteractions:pT0Ref = 3.0",
            "PDF:beamA2gamma = on",
            "PDF:beamB2gamma = on",
            "PDF:proton2gammaSet = 0",
            "PDF:beam2gammaApprox = 2",
            "PDF:gammaFluxApprox2bMin = 13.272",
            "Photon:sampleQ2 = off",
            "Photon:ProcessType = 4",  # 4 = direct (unresolved) gamma + gamma -> q qbar
        ),
        parameterSets=cms.vstring(
            "pythia8CommonSettings",
            "pythia8CP5Settings",
            "pythia8GammaGammaSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
