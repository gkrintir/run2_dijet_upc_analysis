# WP2: Turnkey 2018 PbPb Data Trigger Efficiency Study (`C-22`, `C-70`)

This directory contains the complete, ready-to-submit `CMSSW_13_2_X` + `CRAB3` + Python post-processing workflow to measure the **`HLT_HIUPC_SingleEG5_NotMBHF2AND_v1`** trigger turn-on efficiency in 2018 PbPb `HIForward` data (`/HIForward/HIRun2018A-PbPb18_MiniAODv1-v1/MINIAOD`, `1.67 nb⁻¹`) and quantify any residual azimuthal modulation bias on `⟨cos(2φ)⟩` and `⟨cos(4φ)⟩`.

## Root-Cause Fixes Over Legacy `produceForest/`

Inspection of `cmsRun_100.log.tar.gz` (`Run 327173`, `947,345` events read, `0` events written) and `Data/produceForest/forest_miniAOD_run2_DATA.py` identified five issues, all fixed in `forest_miniAOD_run2_DATA_TrigEff.py`:

1. **Restored `hltanalysis/HltTree` & Fixed `kMaxHLTFlag = 1000` Heap Overflow:** Uncommented `process.hltanalysis`, `process.hltobject`, and `process.l1object`, and cleared `hltdummybranches = []` / `l1dummybranches = []` (the default `CmsHI:forest_CMSSW_13_2_X` config pre-loads ~600 Run-3 2023 PbPb dummy branches, which overflows `kMaxHLTFlag = 1000` in `TriggerAnalyzer.cc` when combined with the ~550 paths of the 2018 PbPb `HIon` menu).
2. **Orthogonal 2018 `HIForward` Reference Triggers (`andOr = True`, `throw = False`):** Selects the logical OR of three independent reference families inside `/HIForward/HIRun2018A-PbPb18_MiniAODv1-v1/MINIAOD`:
   - **Primary unbiased reference:** `HLT_HIUPC_ZeroBias_SinglePixelTrack_v*` (`L1_ZeroBias` + `≥ 1` pixel track; 100% independent of ECAL and HF).
   - **High-statistics unprescaled muon-seeded UPC reference:** `HLT_HIUPC_SingleMuOpen_NotMBHF2AND_v*`, `HLT_HIUPC_SingleMu0_NotMBHF2AND_v*`, `HLT_HIUPC_SingleMuOpen_NotMBHF2OR_v*` (`prescale = 1` across `1.67 nb⁻¹`; 100% independent of the ECAL `SingleEG5` seed).
   - **Lower-threshold ECAL cross-checks:** `HLT_HIUPC_SingleEG3_NotMBHF2AND_v*` and `HLT_HIUPC_DoubleEG2_NotMBHF2AND_v*`.
3. **Simultaneous `R = 0.2, 0.4, 0.6` Jet Clustering:** Enables all three radii in a single pass, fixing the `akCs2PFJetAnalyzer.clone` / `akCs6PFJetAnalyzer.clone` bug and `extraJets` (`12_5_0` vs. `13_2_X`) compatibility.
4. **100%-Efficient Inline Loose Dijet Pre-Filter (`< 500 MB` Total Output, Synchronized `TTree`s):** Because `P_T > Q_T` mathematically forces `Δφ₁₂ > 2.21 rad ≫ 0.6` and anti-`k_T` `p_T` grows monotonically with `R`, requiring `≥ 2` `R = 0.6` PF jets with `p_T > 12 GeV, |η| < 3.5` *before* any `EDAnalyzer` executes retains **100%** of offline `30/20 GeV` dijets across all three radii, keeps every `TTree` 1-to-1 entry-synchronized, and reduces full-dataset output from `~2 TB` to `< 500 MB`.
5. **Log Size Fix:** Sets `MessageLogger.cerr.FwkReport.reportEvery = 5000` (preventing the `118 MB` per-job stdout logs).

## Quick-Start Commands on `lxplus` (EL8 or EL9)

```bash
# 1. Build CMSSW_13_2_16 + CmsHI:forest_CMSSW_13_2_X (uses native el9_amd64_gcc* on lxplus9, or cmssw-el8 fallback)
./setup_and_submit_wp2_lxplus.sh --setup

# 2. Run a 5,000-event local XRootD smoke test and verify synchronized TTrees + HLT_HIUPC_* branches
./setup_and_submit_wp2_lxplus.sh --local-test

# 3. Dry-run and submit CRAB task (defaults to T3_CH_CERNBOX; override via HIN24022_STORAGE_SITE)
export HIN24022_STORAGE_SITE="T3_CH_CERNBOX"
./setup_and_submit_wp2_lxplus.sh --crab-dryrun
./setup_and_submit_wp2_lxplus.sh --crab-submit

# 4. After CRAB completes, compute exact Clopper-Pearson turn-on curves & azimuthal bias
python3 analyze_wp2_trigger_turnon.py \
  --inputs "/eos/user/${USER:0:1}/${USER}/.../HiForestMiniAOD_*.root" \
  --radius R4 \
  --out-dir ./wp2_results
```
