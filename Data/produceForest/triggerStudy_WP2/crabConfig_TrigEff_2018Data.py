# Turnkey CRAB3 configuration for HIN-24-022 WP2 Data Trigger Efficiency Study
# Dataset: /HIForward/HIRun2018A-PbPb18_MiniAODv1-v1/MINIAOD (1.67 nb^-1, 2018 PbPb 5.02 TeV)
#
# Usage (inside CMSSW_13_2_X + CRAB3 environment on lxplus):
#   export HIN24022_STORAGE_SITE="T3_CH_CERNBOX"   # or "T2_CH_CERN"
#   # Optional if using T2_CH_CERN group EOS:
#   # export HIN24022_OUT_LFN="/store/group/phys_heavyions/<username>/HIN24022_WP2_TrigStudy"
#   crab submit -c crabConfig_TrigEff_2018Data.py --dryrun
#   crab submit -c crabConfig_TrigEff_2018Data.py

import os
from CRABClient.UserUtilities import config as CrabConfig

config = CrabConfig()

storage_site = os.environ.get("HIN24022_STORAGE_SITE", "T3_CH_CERNBOX")
out_lfn = os.environ.get("HIN24022_OUT_LFN", "")
request_tag = os.environ.get("HIN24022_REQ_TAG", "v1")

config.General.requestName = f"HIN24022_HIForward2018_TrigEff_{request_tag}"
config.General.workArea = "crab_projects"
config.General.transferOutputs = True
config.General.transferLogs = False

config.JobType.pluginName = "Analysis"
config.JobType.psetName = "forest_miniAOD_run2_DATA_TrigEff.py"
config.JobType.outputFiles = ["HiForestMiniAOD.root"]
config.JobType.pyCfgParams = [
    "applyTriggerFilter=1",
    "includeSignalInFilter=0",
    "applyLooseDijetFilter=1",
    "minJetPt=12.0",
    "maxJetEta=3.5",
    "nThreads=4",
]
config.JobType.numCores = 4
config.JobType.maxMemoryMB = 8000
config.JobType.maxJobRuntimeMin = 240
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = "/HIForward/HIRun2018A-PbPb18_MiniAODv1-v1/MINIAOD"
config.Data.inputDBS = "global"
config.Data.splitting = "LumiBased"
config.Data.unitsPerJob = 25
# Note: verified identical to Golden JSON Cert_326381-327564_HI_PromptReco_Collisions18_JSON.txt for 2018 PbPb (C-68)
config.Data.lumiMask = (
    "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions18/HI/"
    "PromptReco/Cert_326381-327564_HI_PromptReco_Collisions18_JSON_HF_and_MuonPhys.txt"
)
config.Data.publication = False
config.Data.outputDatasetTag = f"HIN24022_TrigEff_ak246_{request_tag}"
if out_lfn:
    config.Data.outLFNDirBase = out_lfn

config.Site.storageSite = storage_site
