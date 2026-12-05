#!/usr/bin/env bash
# Turnkey setup, local XRootD smoke-test, and CRAB submission helper for HIN-24-022 WP2
# Run on lxplus (EL8 or EL9; automatically enters cmssw-el8 when needed for CMSSW_13_2_X).
#
# Usage:
#   ./setup_and_submit_wp2_lxplus.sh --setup          # Build CMSSW_13_2_11 + CmsHI HiForest
#   ./setup_and_submit_wp2_lxplus.sh --local-test     # Run 2,000-event local cmsRun verification
#   ./setup_and_submit_wp2_lxplus.sh --crab-dryrun    # Validate CRAB config & quota
#   ./setup_and_submit_wp2_lxplus.sh --crab-submit    # Submit full 2018 HIForward CRAB task

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMSSW_REL="${HIN24022_CMSSW_REL:-CMSSW_13_2_11}"
SCRAM_ARCH_TARGET="${HIN24022_SCRAM_ARCH:-el8_amd64_gcc11}"
WORK_BASE="${HIN24022_CMSSW_WORKDIR:-$PWD/wp2_cmssw_area}"
ACTION="${1:---help}"

run_in_el8_if_needed() {
  local cmd="$1"
  if [[ -f /etc/os-release ]] && grep -qE 'PLATFORM_ID="platform:el9"' /etc/os-release; then
    echo "[WP2] Detected EL9 host -> launching inside cmssw-el8 apptainer..."
    /cvmfs/cms.cern.ch/common/cmssw-el8 -- /bin/bash -lc "$cmd"
  else
    /bin/bash -lc "$cmd"
  fi
}

case "$ACTION" in
  --setup)
    mkdir -p "$WORK_BASE"
    run_in_el8_if_needed "
      set -euo pipefail
      source /cvmfs/cms.cern.ch/cmsset_default.sh
      export SCRAM_ARCH=${SCRAM_ARCH_TARGET}
      cd '${WORK_BASE}'
      if [[ ! -d '${CMSSW_REL}' ]]; then
        scram project CMSSW '${CMSSW_REL}'
      fi
      cd '${CMSSW_REL}/src'
      eval \$(scramv1 runtime -sh)
      if [[ ! -d HeavyIonsAnalysis ]]; then
        git cms-init
        git cms-merge-topic CmsHI:forest_CMSSW_13_2_X
      fi
      scram b -j 8
      mkdir -p HeavyIonsAnalysis/Configuration/test/wp2_trig_eff
      cp '${SCRIPT_DIR}/forest_miniAOD_run2_DATA_TrigEff.py' HeavyIonsAnalysis/Configuration/test/wp2_trig_eff/
      cp '${SCRIPT_DIR}/crabConfig_TrigEff_2018Data.py' HeavyIonsAnalysis/Configuration/test/wp2_trig_eff/
      echo '[WP2] Setup complete in ${WORK_BASE}/${CMSSW_REL}/src/HeavyIonsAnalysis/Configuration/test/wp2_trig_eff'
    "
    ;;

  --local-test)
    TEST_FILE="${HIN24022_TEST_MINIAOD:-root://cms-xrd-global.cern.ch//store/hidata/HIRun2018A/HIForward/MINIAOD/PbPb18_MiniAODv1-v1/100000/bbfb74c1-2421-40d2-9bd0-532993b2460c.root}"
    run_in_el8_if_needed "
      set -euo pipefail
      source /cvmfs/cms.cern.ch/cmsset_default.sh
      export SCRAM_ARCH=${SCRAM_ARCH_TARGET}
      cd '${WORK_BASE}/${CMSSW_REL}/src/HeavyIonsAnalysis/Configuration/test/wp2_trig_eff'
      eval \$(scramv1 runtime -sh)
      cp '${SCRIPT_DIR}/forest_miniAOD_run2_DATA_TrigEff.py' .
      python3 forest_miniAOD_run2_DATA_TrigEff.py
      cmsRun forest_miniAOD_run2_DATA_TrigEff.py \
        inputFiles='${TEST_FILE}' \
        outputFile='HiForestMiniAOD_wp2_smoketest.root' \
        includeSignalInFilter=1 \
        maxEvents=5000 \
        nThreads=4
      python3 - <<'PY'
import ROOT
f = ROOT.TFile.Open('HiForestMiniAOD_wp2_smoketest.root')
trees = [
    'hiEvtAnalyzer/HiTree',
    'hltanalysis/HltTree',
    'skimanalysis/HltTree',
    'particleFlowAnalyser/pftree',
    'zdcanalyzer/zdcrechit',
    'akCs2PFJetAnalyzer/t',
    'akCs4PFJetAnalyzer/t',
    'akCs6PFJetAnalyzer/t',
]
counts = {}
for tname in trees:
    t = f.Get(tname)
    assert t, f'Missing tree {tname}'
    counts[tname] = t.GetEntries()
    print(f'  {tname:30s}: {counts[tname]} entries')
assert len(set(counts.values())) == 1, f'Entry mismatch across trees: {counts}'
assert counts['hltanalysis/HltTree'] > 0, 'Zero entries written in smoke test!'
hlt = f.Get('hltanalysis/HltTree')
upc_branches = [b.GetName() for b in hlt.GetListOfBranches() if 'HIUPC' in b.GetName() and 'Prescale' not in b.GetName()]
print(f'Verified {len(upc_branches)} HLT_HIUPC_* branches in HltTree (sample: {upc_branches[:6]})')
PY
    "
    ;;

  --crab-dryrun|--crab-submit)
    CRAB_FLAG=""
    [[ "$ACTION" == "--crab-dryrun" ]] && CRAB_FLAG="--dryrun"
    run_in_el8_if_needed "
      set -euo pipefail
      source /cvmfs/cms.cern.ch/cmsset_default.sh
      source /cvmfs/cms.cern.ch/common/crab-setup.sh
      export SCRAM_ARCH=${SCRAM_ARCH_TARGET}
      cd '${WORK_BASE}/${CMSSW_REL}/src/HeavyIonsAnalysis/Configuration/test/wp2_trig_eff'
      eval \$(scramv1 runtime -sh)
      cp '${SCRIPT_DIR}/forest_miniAOD_run2_DATA_TrigEff.py' .
      cp '${SCRIPT_DIR}/crabConfig_TrigEff_2018Data.py' .
      voms-proxy-info -exists -valid 1:00 || voms-proxy-init -rfc -voms cms -valid 192:00
      crab submit -c crabConfig_TrigEff_2018Data.py ${CRAB_FLAG}
    "
    ;;

  *)
    echo "Usage: $0 [--setup | --local-test | --crab-dryrun | --crab-submit]"
    exit 1
    ;;
esac
