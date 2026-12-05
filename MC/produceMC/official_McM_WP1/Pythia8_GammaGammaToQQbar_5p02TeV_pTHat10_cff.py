import os
import FWCore.ParameterSet.Config as cms
from Configuration.Generator.Pythia8CommonSettings_cfi import pythia8CommonSettingsBlock
from Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi import pythia8CP5SettingsBlock

# Official CMS central McM fragment for HIN-24-022 WP1 (0n0n QED background sample):
# Exclusive two-photon gamma + gamma -> q qbar dijets at sqrt(s_NN) = 5.02 TeV with TuneCP5
# and PhaseSpace:pTHatMin = 10.0 GeV (no ExternalLHEProducer).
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
        pythia8GammaGammaSettings=cms.vstring(
            "PhotonCollision:gmgm2qqbar = on",
            "PhotonCollision:gmgm2ccbar = on",
            "PhotonCollision:gmgm2bbbar = on",
            "PhaseSpace:pTHatMin = 10.0",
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
            "pythia8GammaGammaSettings",
        ),
    ),
)

ProductionFilterSequence = cms.Sequence(generator)
