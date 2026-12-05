import os
import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock

# Official CMS central McM fragment for HIN-24-022 WP1 (resolves C-01, C-48, C-67, C-69, C-83):
# Native Pythia 8.311+ photoproduced dijet generation (gamma + Pb -> dijets + X) at sqrt(s_NN) = 5.02 TeV
# with TuneCP5, EPPS21nlo_CT18Anlo_Pb208 nuclear PDFs, and PhaseSpace:pTHatMin = 10.0 GeV (no ExternalLHEProducer).
# Automatically adapts photon-flux syntax between CMSSW_13_0_X..14_0_X (doProtonPhotonFlux)
# and CMSSW_14_1_X+ (PhotonFlux = PhotonFlux_PbPb).
_cmssw_ver = os.environ.get("CMSSW_VERSION", "CMSSW_14_1_0")
_parts = [int(x) for x in _cmssw_ver.replace("CMSSW_", "").split("_")[:2] if x.isdigit()]
_use_photon_flux_pset = (_parts >= [14, 1]) if len(_parts) == 2 else True

_flux_kwargs = {}
if _use_photon_flux_pset:
    _flux_kwargs["PhotonFlux"] = cms.PSet(
        beamTypeA=cms.int32(1000822080),
        beamTypeB=cms.int32(1000822080),
        radiusA=cms.untracked.double(6.636),
        radiusB=cms.untracked.double(6.636),
        zA=cms.untracked.int32(82),
        zB=cms.untracked.int32(82),
    )
else:
    _flux_kwargs["doProtonPhotonFlux"] = cms.untracked.bool(True)

generator = cms.EDFilter(
    "Pythia8GeneratorFilter",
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
            "PDF:beamA2gamma = on",
            "PDF:proton2gammaSet = 0",
            "PDF:beam2gammaApprox = 2",
            "PDF:gammaFluxApprox2bMin = 13.272",
            "Photon:sampleQ2 = off",
            "Photon:ProcessType = 0",  # 0 = full direct + resolved photoproduction
            "PDF:useHardNPDFB = on",
            "PDF:nPDFSetB = 3",        # EPPS21nlo_CT18Anlo_Pb208 (or pSetB = LHAPDF6:EPPS21nlo_CT18Anlo_Pb208)
        ),
        parameterSets=cms.vstring(
            "pythia8CommonSettings",
            "pythia8CP5Settings",
            "pythia8GammaPbSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
