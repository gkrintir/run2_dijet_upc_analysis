import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock
from Configuration.Generator.Pythia8PhotonFluxSettings_cfi import PhotonFlux_PbPb

# Official CMS central McM fragment for HIN-24-022 WP1 — PhotonBeamB (-z photon, Xn0n orientation)
# Companion to Pythia8_GammaPb_5p02TeV_TuneCP5_EPPS21_pTHat10_cff.py so central GEN-SIM-RECO simulates both
# 0nXn (+z photon) and Xn0n (-z photon) topologies through the asymmetric 2018 CMS detector (HEM15/16, ZDC+/-, HF+/-).
# Requires CMSSW_13_0_20_HeavyIon+ or CMSSW_14_1_X+ (where PhotonFlux_PbPb configures Beam B Nucleus2gamma2).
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
        pythia8GammaPbBeamBSettings=cms.vstring(
            "HardQCD:all = on",
            "PhotonParton:all = on",
            "PhaseSpace:pTHatMin = 10.0",
            "SigmaTotal:mode = 1",  # Required override of CP5 SigmaTotal:mode=0 (100.3 mb pp) for Schuler-Sjostrand gamma+hadron cross section
            "MultipartonInteractions:pT0Ref = 3.0",
            "PDF:beamB2gamma = on",
            "PDF:proton2gammaSet = 0",
            "PDF:beam2gammaApprox = 2",
            "PDF:gammaFluxApprox2bMin = 13.272",
            "Photon:sampleQ2 = off",
            "Photon:ProcessType = 0",  # 0 = full direct + resolved photoproduction
            "PDF:useHardNPDFA = off",
            "PDF:pSet = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208",  # Beam A is the Pb208 target when Beam B emits the photon
        ),
        parameterSets=cms.vstring(
            "pythia8CommonSettings",
            "pythia8CP5Settings",
            "pythia8GammaPbBeamBSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
