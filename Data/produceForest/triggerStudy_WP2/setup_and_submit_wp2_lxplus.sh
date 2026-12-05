#!/usr/bin/env bash
# Turnkey setup, local XRootD smoke-test, and CRAB submission helper for HIN-24-022 WP2
# Works out-of-the-box on lxplus8 and lxplus9 (uses native el9_amd64_gcc* build when
# available on CVMFS, or re-execs cleanly inside cmssw-el8 with zero multi-line quoting bugs).
#
# Usage:
#   ./setup_and_submit_wp2_lxplus.sh --setup          # Build CMSSW_13_2_X + CmsHI HiForest
#   ./setup_and_submit_wp2_lxplus.sh --local-test     # Run 5,000-event local cmsRun verification
#   ./setup_and_submit_wp2_lxplus.sh --crab-dryrun    # Validate CRAB config & quota
#   ./setup_and_submit_wp2_lxplus.sh --crab-submit    # Submit full 2018 HIForward CRAB task

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
WORK_BASE="${HIN24022_CMSSW_WORKDIR:-$PWD/wp2_cmssw_area}"
ACTION="${1:---help}"

export PYTHONNOUSERSITE=1

if [[ ! -d /cvmfs/cms.cern.ch ]]; then
  echo "[WP2 ERROR] /cvmfs/cms.cern.ch is not mounted on this machine. Run on lxplus." >&2
  exit 1
fi

HOST_OS="$(/cvmfs/cms.cern.ch/common/cmsos 2>/dev/null || echo el9_amd64)"

# Resolve CMSSW_13_2_X release & SCRAM_ARCH directly from /cvmfs/cms.cern.ch
pick_release_and_arch() {
  local pref_rel="${HIN24022_CMSSW_REL:-CMSSW_13_2_16}"
  local chosen_rel=""
  local chosen_arch=""

  # 1. Check if preferred release exists (prefer native host OS build first, else el8)
  local cand_archs
  cand_archs=$(ls -d /cvmfs/cms.cern.ch/*_amd64_gcc*/cms/cmssw*/"${pref_rel}" 2>/dev/null | awk -F/ '{print $4}' | sort -uV || true)
  if [[ -n "$cand_archs" ]]; then
    chosen_rel="$pref_rel"
  else
    # Fallback: newest production CMSSW_13_2_<N> installed on CVMFS (excluding pre/cand/patch if base exists)
    chosen_rel=$(ls -d /cvmfs/cms.cern.ch/*_amd64_gcc*/cms/cmssw/CMSSW_13_2_[0-9]* 2>/dev/null \
      | awk -F/ '{print $NF}' | grep -E '^CMSSW_13_2_[0-9]+$' | sort -uV | tail -n 1 || true)
    if [[ -z "$chosen_rel" ]]; then
      echo "[WP2 ERROR] Could not find any CMSSW_13_2_* release on /cvmfs/cms.cern.ch" >&2
      exit 1
    fi
    cand_archs=$(ls -d /cvmfs/cms.cern.ch/*_amd64_gcc*/cms/cmssw*/"${chosen_rel}" 2>/dev/null | awk -F/ '{print $4}' | sort -uV || true)
  fi

  if [[ -n "${HIN24022_SCRAM_ARCH:-}" ]]; then
    chosen_arch="${HIN24022_SCRAM_ARCH}"
  else
    # Prefer native host OS arch (e.g. el9_amd64_gcc11 on lxplus9 -> no container needed!)
    chosen_arch=$(printf '%s\n' "$cand_archs" | grep "^${HOST_OS}_" | tail -n 1 || true)
    if [[ -z "$chosen_arch" ]]; then
      chosen_arch=$(printf '%s\n' "$cand_archs" | grep "^el8_amd64_" | tail -n 1 || true)
    fi
    if [[ -z "$chosen_arch" ]]; then
      chosen_arch=$(printf '%s\n' "$cand_archs" | tail -n 1)
    fi
  fi

  CMSSW_REL="$chosen_rel"
  SCRAM_ARCH_TARGET="$chosen_arch"
}

pick_release_and_arch

# If the selected SCRAM_ARCH is el8_* while we are on an el9_* host outside apptainer,
# re-exec this script file directly inside cmssw-el8 as a single-line command (no -c / newline mangling!).
ARCH_OS="${SCRAM_ARCH_TARGET%%_*}"
HOST_OS_PREFIX="${HOST_OS%%_*}"
if [[ "$ARCH_OS" == "el8" && "$HOST_OS_PREFIX" != "el8" && "${HIN24022_IN_EL8:-0}" != "1" ]]; then
  echo "[WP2] ${CMSSW_REL} (${SCRAM_ARCH_TARGET}) requires EL8 container on ${HOST_OS} -> re-launching inside cmssw-el8..."
  exec /cvmfs/cms.cern.ch/common/cmssw-el8 -- \
    "export HIN24022_IN_EL8=1 HIN24022_CMSSW_REL='${CMSSW_REL}' HIN24022_SCRAM_ARCH='${SCRAM_ARCH_TARGET}' HIN24022_CMSSW_WORKDIR='${WORK_BASE}' && '${SCRIPT_PATH}' $*"
fi

echo "[WP2] Using RELEASE=${CMSSW_REL}, SCRAM_ARCH=${SCRAM_ARCH_TARGET} on HOST_OS=${HOST_OS}"

source_cms_env() {
  set +u
  source /cvmfs/cms.cern.ch/cmsset_default.sh
  export SCRAM_ARCH="${SCRAM_ARCH_TARGET}"
  set -u
}

enter_cmssw_runtime() {
  set +u
  eval "$(scramv1 runtime -sh)"
  set -u
}

case "$ACTION" in
  --setup)
    source_cms_env
    mkdir -p "$WORK_BASE"
    cd "$WORK_BASE"
    if [[ ! -d "$CMSSW_REL" ]]; then
      scram -a "$SCRAM_ARCH_TARGET" project CMSSW "$CMSSW_REL"
    fi
    cd "${CMSSW_REL}/src"
    enter_cmssw_runtime

    if [[ ! -d HeavyIonsAnalysis ]]; then
      # Use --upstream-only so git cms-init uses anonymous HTTPS and never requires a GitHub SSH key on lxplus
      git cms-init --upstream-only
      git config user.name  >/dev/null 2>&1 || git config user.name  "${USER:-hin24022}"
      git config user.email >/dev/null 2>&1 || git config user.email "${USER:-hin24022}@cern.ch"
      git config user.github >/dev/null 2>&1 || git config user.github "${USER:-gkrintir}"
      git cms-merge-topic CmsHI:forest_CMSSW_13_2_X
    fi

    scram b -j 8
    mkdir -p HeavyIonsAnalysis/Configuration/test/wp2_trig_eff
    cp "${SCRIPT_DIR}/forest_miniAOD_run2_DATA_TrigEff.py" HeavyIonsAnalysis/Configuration/test/wp2_trig_eff/
    cp "${SCRIPT_DIR}/crabConfig_TrigEff_2018Data.py" HeavyIonsAnalysis/Configuration/test/wp2_trig_eff/
    echo "[WP2] Setup complete: ${WORK_BASE}/${CMSSW_REL}/src/HeavyIonsAnalysis/Configuration/test/wp2_trig_eff"
    ;;

  --local-test)
    TEST_FILE="${HIN24022_TEST_MINIAOD:-root://cms-xrd-global.cern.ch//store/hidata/HIRun2018A/HIForward/MINIAOD/PbPb18_MiniAODv1-v1/100000/bbfb74c1-2421-40d2-9bd0-532993b2460c.root}"
    source_cms_env
    cd "${WORK_BASE}/${CMSSW_REL}/src/HeavyIonsAnalysis/Configuration/test/wp2_trig_eff"
    enter_cmssw_runtime
    cp "${SCRIPT_DIR}/forest_miniAOD_run2_DATA_TrigEff.py" .

    echo "[WP2] Syntax-checking forest_miniAOD_run2_DATA_TrigEff.py..."
    python3 forest_miniAOD_run2_DATA_TrigEff.py

    echo "[WP2] Running 5,000-event XRootD smoke test on ${TEST_FILE}..."
    cmsRun forest_miniAOD_run2_DATA_TrigEff.py \
      inputFiles="${TEST_FILE}" \
      outputFile="HiForestMiniAOD_wp2_smoketest.root" \
      includeSignalInFilter=1 \
      maxEvents=5000 \
      nThreads=4

    python3 - <<'PY'
import ROOT
f = ROOT.TFile.Open("HiForestMiniAOD_wp2_smoketest.root")
trees = [
    "hiEvtAnalyzer/HiTree",
    "hltanalysis/HltTree",
    "skimanalysis/HltTree",
    "particleFlowAnalyser/pftree",
    "zdcanalyzer/zdcrechit",
    "akCs2PFJetAnalyzer/t",
    "akCs4PFJetAnalyzer/t",
    "akCs6PFJetAnalyzer/t",
]
counts = {}
for tname in trees:
    t = f.Get(tname)
    assert t, f"Missing tree {tname}"
    counts[tname] = t.GetEntries()
    print(f"  {tname:30s}: {counts[tname]} entries")
assert len(set(counts.values())) == 1, f"Entry mismatch across trees: {counts}"
assert counts["hltanalysis/HltTree"] > 0, "Zero entries written in smoke test!"
hlt = f.Get("hltanalysis/HltTree")
upc_branches = [b.GetName() for b in hlt.GetListOfBranches() if "HIUPC" in b.GetName() and "Prescale" not in b.GetName()]
print(f"[WP2 OK] Verified {len(upc_branches)} HLT_HIUPC_* branches in HltTree (sample: {upc_branches[:6]})")
PY
    ;;

  --crab-dryrun|--crab-submit)
    CRAB_FLAG=""
    [[ "$ACTION" == "--crab-dryrun" ]] && CRAB_FLAG="--dryrun"
    source_cms_env
    set +u
    source /cvmfs/cms.cern.ch/common/crab-setup.sh
    set -u
    cd "${WORK_BASE}/${CMSSW_REL}/src/HeavyIonsAnalysis/Configuration/test/wp2_trig_eff"
    enter_cmssw_runtime
    cp "${SCRIPT_DIR}/forest_miniAOD_run2_DATA_TrigEff.py" .
    cp "${SCRIPT_DIR}/crabConfig_TrigEff_2018Data.py" .
    voms-proxy-info -exists -valid 1:00 || voms-proxy-init -rfc -voms cms -valid 192:00
    crab submit -c crabConfig_TrigEff_2018Data.py ${CRAB_FLAG}
    ;;

  *)
    echo "Usage: $0 [--setup | --local-test | --crab-dryrun | --crab-submit]"
    exit 1
    ;;
esac
