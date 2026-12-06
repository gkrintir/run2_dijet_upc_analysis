import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock

# Official CMS central McM fragment for HIN-24-022 WP1 — PhotonBeamA (+z photon, 0nXn orientation)
# Resolves approval comments C-01, C-48, C-67, C-69, C-83:
#   - Native Pythia 8.311+ concurrent photonuclear dijet generation (gamma + Pb -> dijets + X) at sqrt(s_NN) = 5.02 TeV
#   - CMS TuneCP5 (with photon-hadron MultipartonInteractions:pT0Ref = 3.0 matching Configuration/Generator/Pythia8_GammaNucleus_5p36TeV_cfi.py)
#   - Official LHAPDF6:EPPS21nlo_CT18Anlo_Pb208 nuclear PDFs on target Beam B (PDF:useHardNPDFB = off to prevent double nuclear modification, matching HIN-24-003 McM HIN-HINPbPbSpring23GS-00021/00055)
#   - Lowered PhaseSpace:pTHatMin = 10.0 GeV (no ExternalLHEProducer required)
# Automatically uses PhotonFlux_PbPb in CMSSW_13_0_20_HeavyIon+ and CMSSW_14_1_X+, falling back to doProtonPhotonFlux (Beam A Pb208) in earlier 13_0_X..14_0_X releases.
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
        pythia8GammaPbSettings=cms.vstring(
            "HardQCD:all = on",
            "PhotonParton:all = on",
            "PhaseSpace:pTHatMin = 10.0",
            "SigmaTotal:mode = 1",  # Required override of CP5 SigmaTotal:mode=0 (100.3 mb pp) for Schuler-Sjostrand gamma+hadron cross section
            "MultipartonInteractions:pT0Ref = 3.0",
            "PDF:beamA2gamma = on",
            "PDF:proton2gammaSet = 0",
            "PDF:beam2gammaApprox = 2",
            "PDF:gammaFluxApprox2bMin = 13.272",
            "Photon:sampleQ2 = off",
            "Photon:ProcessType = 0",  # 0 = full direct + resolved photoproduction
            "PDF:useHardNPDFB = off",
            "PDF:pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208",
        ),
        parameterSets=cms.vstring(
            "pythia8CommonSettings",
            "pythia8CP5Settings",
            "pythia8GammaPbSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
