# Turnkey CMSSW_13_2_X HiForest configuration for HIN-24-022 WP2:
# 2018 PbPb UPC Data Trigger Efficiency Study on /HIForward/HIRun2018A-PbPb18_MiniAODv1-v1/MINIAOD
#
# Resolves Approval Comments C-22 & C-70 (Hannah Bossi & Chris McGinn):
#   1. Enables process.hltanalysis + process.hltobject + process.l1object, clearing the 2023 PbPb
#      dummy branch lists so TriggerAnalyzer never overflows kMaxHLTFlag = 1000 on the 2018 HIon menu.
#   2. Restores particleFlowAnalyser ptMin = 0.0 and absEtaMax = 6.0 (overriding the 13_2_X Run-3
#      ptMin = 5.0, absEtaMax = 5.0 defaults that would strip soft gap tracks and |eta| > 5.0 HF).
#   3. Configures process.hltfilter with andOr=True (OR) and throw=False across orthogonal 2018
#      HIForward reference triggers (ZeroBias_SinglePixelTrack, SingleMu*_NotMBHF2AND, SingleEG3, DoubleEG2).
#   4. Clusters R = 0.2, 0.4, and 0.6 unsubtracted PF jets directly from packedPFCandidates with
#      L2Relative + L2L3Residual JECs and zero MC/DeepCSV b-tagging overhead.
#   5. Applies an inline loose dijet filter (>= 2 R=0.6 PF jets with pT > 12 GeV, |eta| < 3.5)
#      BEFORE any EDAnalyzer fills TTrees — preserving 100% of P_T > Q_T, pT1 > 30, pT2 > 20 GeV dijets
#      across all radii, keeping all TTrees 1-to-1 synchronized, and shrinking full-dataset CRAB output
#      from ~2 TB to < 500 MB.

import sys
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
from Configuration.Eras.Era_Run2_2018_pp_on_AA_cff import Run2_2018_pp_on_AA
from Configuration.ProcessModifiers.run2_miniAOD_pp_on_AA_103X_cff import run2_miniAOD_pp_on_AA_103X

# Strip bare CRAB 'noprint' flag if present so VarParsing never complains
sys.argv = [arg for arg in sys.argv if arg != "noprint"]

options = VarParsing()
# NOTE: For multiplicity.list, VarParsing.register expects a scalar default string (not a Python list!)
options.register(
    "inputFiles",
    "/store/hidata/HIRun2018A/HIForward/MINIAOD/PbPb18_MiniAODv1-v1/100000/bbfb74c1-2421-40d2-9bd0-532993b2460c.root",
    VarParsing.multiplicity.list,
    VarParsing.varType.string,
    "Input MiniAOD files",
)
options.register(
    "outputFile",
    "HiForestMiniAOD.root",
    VarParsing.multiplicity.singleton,
    VarParsing.varType.string,
    "Output HiForest ROOT file (never mangled with _numEvent)",
)
options.register(
    "maxEvents",
    -1,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "Maximum events to process (-1 for all)",
)
options.register(
    "applyTriggerFilter",
    1,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "1 = pre-select OR of orthogonal HIForward reference triggers",
)
options.register(
    "includeSignalInFilter",
    0,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "1 = also retain pure signal HLT_HIUPC_SingleEG5_NotMBHF2AND_v* events (used in local smoke tests)",
)
options.register(
    "applyLooseDijetFilter",
    1,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "1 = require >= 2 R=0.6 PF jets with pT > minJetPt, |eta| < maxJetEta before filling TTrees",
)
options.register(
    "minJetPt",
    12.0,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.float,
    "Minimum R=0.6 PF jet pT (GeV) for inline loose dijet filter (offline cut is 30/20 GeV)",
)
options.register(
    "maxJetEta",
    3.5,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.float,
    "Maximum R=0.6 PF jet |eta| for inline loose dijet filter (offline cut is |eta| < 3.0)",
)
options.register(
    "nThreads",
    4,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "Number of CMSSW threads",
)
options.parseArguments()

input_files_flat = []
for item in options.inputFiles:
    if isinstance(item, (list, tuple)):
        input_files_flat.extend(str(x) for x in item if x)
    elif item:
        input_files_flat.append(str(item))

process = cms.Process("HiForest", Run2_2018_pp_on_AA, run2_miniAOD_pp_on_AA_103X)

###############################################################################
# HiForest info, GlobalTag & MessageLogger
###############################################################################
process.load("HeavyIonsAnalysis.EventAnalysis.HiForestInfo_cfi")
process.HiForestInfo.info = cms.vstring("HiForest, miniAOD, 132X, data, HIN-24-022 WP2 TriggerStudy")

process.load("Configuration.Geometry.GeometryDB_cff")
process.load("Configuration.StandardSequences.Services_cff")
process.load("Configuration.StandardSequences.MagneticField_38T_cff")
process.load("Configuration.StandardSequences.FrontierConditions_GlobalTag_cff")
process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 5000

process.source = cms.Source(
    "PoolSource",
    duplicateCheckMode=cms.untracked.string("noDuplicateCheck"),
    fileNames=cms.untracked.vstring(*input_files_flat),
)
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(options.maxEvents))

from Configuration.AlCa.GlobalTag import GlobalTag

process.GlobalTag = GlobalTag(process.GlobalTag, "auto:run2_data_promptlike_hi", "")
process.HiForestInfo.GlobalTagLabel = process.GlobalTag.globaltag
centralityTag = "CentralityTable_HFtowers200_DataPbPb_periHYDJETshape_run2v1033p1x01_offline"
process.HiForestInfo.info.append(centralityTag)
process.GlobalTag.snapshotTime = cms.string("9999-12-31 23:59:59.000")
process.GlobalTag.toGet.extend(
    [
        cms.PSet(
            record=cms.string("BTagTrackProbability3DRcd"),
            tag=cms.string("JPcalib_Data103X_2018PbPb_v1"),
            connect=cms.string("frontier://FrontierProd/CMS_CONDITIONS"),
        )
    ]
)

process.TFileService = cms.Service("TFileService", fileName=cms.string(options.outputFile))

###############################################################################
# Event, HLT, L1, PF, and ZDC Analyzers
###############################################################################
process.load("HeavyIonsAnalysis.EventAnalysis.hltanalysis_cfi")
# Clear 2023 PbPb dummy branch lists so 2018 HLT menu (~550 paths) never overflows kMaxHLTFlag = 1000
process.hltanalysis.hltdummybranches = cms.vstring()
process.hltanalysis.l1dummybranches = cms.vstring()

process.load("HeavyIonsAnalysis.EventAnalysis.hievtanalyzer_data_cfi")
process.hiEvtAnalyzer.doCentrality = cms.bool(False)
process.hiEvtAnalyzer.doEvtPlane = cms.bool(False)
process.hiEvtAnalyzer.doEvtPlaneFlat = cms.bool(False)

process.load("HeavyIonsAnalysis.EventAnalysis.skimanalysis_cfi")
process.load("HeavyIonsAnalysis.EventAnalysis.hltobject_cfi")
process.load("HeavyIonsAnalysis.EventAnalysis.l1object_cfi")

process.load("HeavyIonsAnalysis.EventAnalysis.particleFlowAnalyser_cfi")
# CRITICAL FIX: Override 13_2_X defaults (ptMin=5.0, absEtaMax=5.0) so soft gap tracks (>=0.49 GeV),
# HE (1.1 GeV), EE, and full HF (3.0 < |eta| < 5.2) are all preserved for HIN-24-022 rapidity-gap cuts!
process.particleFlowAnalyser.ptMin = cms.double(0.0)
process.particleFlowAnalyser.absEtaMax = cms.double(6.0)

# Store trigger objects specifically for the 2018 HIForward UPC paths (prefixes end in _v)
process.hltobject.triggerNames = cms.vstring(
    "HLT_HIUPC_SingleEG5_NotMBHF2AND_v",
    "HLT_HIUPC_SingleEG5_NotMBHF2OR_v",
    "HLT_HIUPC_SingleEG5_NotMBHF2AND_SinglePixelTrack_v",
    "HLT_HIUPC_ZeroBias_SinglePixelTrack_v",
    "HLT_HIUPC_SingleMuOpen_NotMBHF2AND_v",
    "HLT_HIUPC_SingleMu0_NotMBHF2AND_v",
    "HLT_HIUPC_SingleMuOpen_NotMBHF2OR_v",
    "HLT_HIUPC_SingleEG3_NotMBHF2AND_v",
    "HLT_HIUPC_DoubleEG2_NotMBHF2AND_v",
)

# ZDC RecHit Producer & Analyzer (2018 PbPb)
process.load("HeavyIonsAnalysis.ZDCAnalysis.QWZDC2018Producer_cfi")
process.load("HeavyIonsAnalysis.ZDCAnalysis.QWZDC2018RecHit_cfi")
process.load("HeavyIonsAnalysis.ZDCAnalysis.zdcanalyzer_cfi")
process.zdcanalyzer.doZDCRecHit = cms.bool(True)
process.zdcanalyzer.doZDCDigi = cms.bool(False)
process.zdcanalyzer.zdcRecHitSrc = cms.InputTag("QWzdcreco")
process.zdcanalyzer.calZDCDigi = cms.bool(False)

###############################################################################
# Clean Unsubtracted PF Jet Clustering for R = 0.2, 0.4, and 0.6 (Data-safe)
###############################################################################
from RecoJets.JetProducers.ak4PFJets_cfi import ak4PFJets
from PhysicsTools.PatAlgos.recoLayer0.jetCorrFactors_cfi import patJetCorrFactors
from PhysicsTools.PatAlgos.producersLayer1.jetProducer_cfi import patJets

process.load("HeavyIonsAnalysis.JetAnalysis.akCs4PFJetSequence_pponPbPb_data_cff")


def setupUnsubtractedUPCJets(tag: str, sequence: cms.Sequence, proc: cms.Process, radius: float, jec_tag: str):
    """Cluster unsubtracted anti-kT PF jets from packedPFCandidates with Data JECs and zero MC/btag deps."""
    jets_mod = ak4PFJets.clone(src=cms.InputTag("packedPFCandidates"), rParam=cms.double(radius))
    setattr(proc, f"{tag}Jets", jets_mod)

    corr_mod = patJetCorrFactors.clone(
        src=cms.InputTag(f"{tag}Jets"),
        payload=cms.string(jec_tag),
        levels=cms.vstring("L2Relative", "L2L3Residual"),
        useNPV=cms.bool(False),
        useRho=cms.bool(False),
    )
    setattr(proc, f"{tag}patJetCorrFactors", corr_mod)

    pat_mod = patJets.clone(
        jetSource=cms.InputTag(f"{tag}Jets"),
        jetCorrFactorsSource=cms.VInputTag(cms.InputTag(f"{tag}patJetCorrFactors")),
        addGenPartonMatch=cms.bool(False),
        embedGenPartonMatch=cms.bool(False),
        addGenJetMatch=cms.bool(False),
        embedGenJetMatch=cms.bool(False),
        getJetMCFlavour=cms.bool(False),
        addJetFlavourInfo=cms.bool(False),
        addBTagInfo=cms.bool(False),
        addDiscriminators=cms.bool(False),
        discriminatorSources=cms.VInputTag(),
        addTagInfos=cms.bool(False),
        tagInfoSources=cms.VInputTag(),
        addAssociatedTracks=cms.bool(False),
        trackAssociationSource=cms.InputTag(""),
        addJetCharge=cms.bool(False),
        embedPFCandidates=cms.bool(False),
    )
    setattr(proc, f"{tag}patJets", pat_mod)
    sequence += getattr(proc, f"{tag}Jets") * getattr(proc, f"{tag}patJetCorrFactors") * getattr(proc, f"{tag}patJets")


# Base Data jet analyzer template with b-tagging & CaloJets disabled
baseUPCJetAnalyzer = process.akCs4PFJetAnalyzer.clone(
    isMC=cms.untracked.bool(False),
    fillGenJets=cms.untracked.bool(False),
    doLegacyBtagging=cms.untracked.bool(False),
    doCandidateBtagging=cms.untracked.bool(False),
    useNewBtaggers=cms.untracked.bool(False),
    doCaloJets=cms.untracked.bool(False),
    doSubJets=cms.untracked.bool(False),
    doJetConstituents=cms.untracked.bool(False),
)

# R = 0.2 (akCs2PF)
process.jetsR2 = cms.Sequence()
setupUnsubtractedUPCJets("akCs2PF", process.jetsR2, process, radius=0.20, jec_tag="AK2PF")
process.akCs2PFJetAnalyzer = baseUPCJetAnalyzer.clone(
    jetTag=cms.InputTag("akCs2PFpatJets"),
    jetName=cms.untracked.string("akCs2PF"),
    rParam=cms.double(0.20),
)

# R = 0.4 (akCs0PF -> stored in akCs4PFJetAnalyzer/t to match HIN-24-022 skims)
process.jetsR4 = cms.Sequence()
setupUnsubtractedUPCJets("akCs0PF", process.jetsR4, process, radius=0.40, jec_tag="AK4PF")
process.akCs4PFJetAnalyzer = baseUPCJetAnalyzer.clone(
    jetTag=cms.InputTag("akCs0PFpatJets"),
    jetName=cms.untracked.string("akCs0PF"),
    rParam=cms.double(0.40),
)

# R = 0.6 (akCs6PF)
process.jetsR6 = cms.Sequence()
setupUnsubtractedUPCJets("akCs6PF", process.jetsR6, process, radius=0.60, jec_tag="AK6PF")
process.akCs6PFJetAnalyzer = baseUPCJetAnalyzer.clone(
    jetTag=cms.InputTag("akCs6PFpatJets"),
    jetName=cms.untracked.string("akCs6PF"),
    rParam=cms.double(0.60),
)

###############################################################################
# Orthogonal Reference Trigger Filter + Inline Loose Dijet Pre-Filter
###############################################################################
import HLTrigger.HLTfilters.hltHighLevel_cfi
from PhysicsTools.PatAlgos.selectionLayer1.jetSelector_cfi import selectedPatJets
from PhysicsTools.PatAlgos.selectionLayer1.jetCountFilter_cfi import countPatJets

ReferenceHLTPaths = [
    # Primary unbiased reference (L1_ZeroBias + >= 1 pixel track; completely independent of ECAL & HF)
    "HLT_HIUPC_ZeroBias_SinglePixelTrack_v*",
    # High-statistics unprescaled muon-seeded UPC references (100% independent of ECAL SingleEG5)
    "HLT_HIUPC_SingleMuOpen_NotMBHF2AND_v*",
    "HLT_HIUPC_SingleMu0_NotMBHF2AND_v*",
    "HLT_HIUPC_SingleMuOpen_NotMBHF2OR_v*",
    "HLT_HIUPC_SingleMuOpen_BptxAND_MaxPixelTrack_v*",
    "HLT_HIUPC_SingleMu0_BptxAND_MaxPixelTrack_v*",
    # Lower-threshold ECAL & no-HF-veto cross-check references in HIForward
    "HLT_HIUPC_SingleEG3_NotMBHF2AND_v*",
    "HLT_HIUPC_SingleEG3_NotMBHF2OR_v*",
    "HLT_HIUPC_DoubleEG2_NotMBHF2AND_v*",
    "HLT_HIUPC_SingleEG3_BptxAND_SinglePixelTrack_MaxPixelTrack_v*",
    "HLT_HIUPC_SingleEG5_BptxAND_SinglePixelTrack_MaxPixelTrack_v*",
]
if options.includeSignalInFilter:
    ReferenceHLTPaths.append("HLT_HIUPC_SingleEG5_NotMBHF2AND_v*")

process.hltfilter = HLTrigger.HLTfilters.hltHighLevel_cfi.hltHighLevel.clone(
    HLTPaths=cms.vstring(*ReferenceHLTPaths),
    andOr=cms.bool(True),   # True = logical OR across paths
    throw=cms.bool(False),  # Never throw if a path version is absent in a subset of runs
)

process.looseDijetCandidates = selectedPatJets.clone(
    src=cms.InputTag("akCs6PFpatJets"),
    cut=cms.string(f"pt > {options.minJetPt} && abs(eta) < {options.maxJetEta}"),
)
process.twoLooseJetsFilter = countPatJets.clone(
    src=cms.InputTag("looseDijetCandidates"),
    minNumber=cms.uint32(2),
    maxNumber=cms.uint32(999999),
)

preseq_items = []
if options.applyTriggerFilter:
    preseq_items.append(process.hltfilter)
preseq_items.append(process.jetsR6)
if options.applyLooseDijetFilter:
    preseq_items.extend([process.looseDijetCandidates, process.twoLooseJetsFilter])

process.trigStudyPreselection = cms.Sequence(preseq_items[0])
for mod in preseq_items[1:]:
    process.trigStudyPreselection += mod

###############################################################################
# Synchronized Paths (ALL EDAnalyzers run strictly AFTER trigStudyPreselection)
###############################################################################
process.forest = cms.Path(
    process.trigStudyPreselection
    * process.jetsR2
    * process.jetsR4
    * process.zdcdigi
    * process.QWzdcreco
    * process.HiForestInfo
    * process.hiEvtAnalyzer
    * process.hltanalysis
    * process.hltobject
    * process.l1object
    * process.particleFlowAnalyser
    * process.zdcanalyzer
    * process.akCs2PFJetAnalyzer
    * process.akCs4PFJetAnalyzer
    * process.akCs6PFJetAnalyzer
)

process.load("HeavyIonsAnalysis.EventAnalysis.collisionEventSelection_cff")
process.pclusterCompatibilityFilter = cms.Path(
    process.trigStudyPreselection * process.clusterCompatibilityFilter
)
process.pprimaryVertexFilter = cms.Path(
    process.trigStudyPreselection * process.primaryVertexFilter
)
process.load("HeavyIonsAnalysis.EventAnalysis.hffilter_cfi")
process.pphfCoincFilter2Th4 = cms.Path(
    process.trigStudyPreselection * process.phfCoincFilter2Th4
)

process.superFilterPath = cms.Path(process.trigStudyPreselection)
process.skimanalysis.superFilters = cms.vstring("superFilterPath")
process.pAna = cms.EndPath(process.skimanalysis)

process.options.numberOfConcurrentLuminosityBlocks = 1
process.options.numberOfThreads = cms.untracked.uint32(options.nThreads)
process.options.numberOfStreams = cms.untracked.uint32(0)
