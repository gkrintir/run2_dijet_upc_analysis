# HIN-24-022 Analysis documentation

### Links
- [CADI](https://cmsfence.cern.ch/alcm/cmsanalysis/details/ancode=HIN-24-022)
- [Twiki](https://twiki.cern.ch/twiki/bin/viewauth/CMS/ReviewPbPb2018UPCDijets?extralog=-%20caching%20topic)
- [PubTalk](https://cms-pub-talk.web.cern.ch/c/hin/hin-24-022/709)
- [Google Doc Approval Document](https://docs.google.com/document/d/1ONnxC_hpBWyAXRdlPLtoRCERCwto8VxcuF4oUGW-TkE/edit?tab=t.0#heading=h.kmrxuwz216y0)

### Overview
This repository is organized into the following stages:

**1. Produce Forest files**
   - **Data:** `Data/produceForest/`
   - **MC:** `MC/produceMC/`

**2. Skim Forest files**
   - **Data:** `Data/skimForest/`
   - **MC:** `MC/skimMC/`

**3. Create analysis histograms**
   - **Data:** `Data/getData_hists/`
   - **MC:** `MC/getMC_hists/`

   This step:
   - applies additional event selections,
   - calculates `v₂ = ⟨cos(2φ)⟩`,
   - saves the output histograms.

**4. Produce plots:** `Plots`
   - makes resolution plots, general AN plots, and comparison plots

**5. Unfolding:**
   - **2D unfolding, phi vs QT:** `Unfolding/unfold_qt/`
   - **2D unfolding, phi vs rapidity:** `Unfolding/unfold_rap/`
   - These directories contain examples of scripts used for 2D unfolding with RooUnfold.

**6. Produce systematic and result plots**
   - **v₂ and v₄ vs QT:** `Systematics_and_Results/phi_vs_qt/`
   - **v₂ and v₄ vs rapidity:** `Systematics_and_Results/phi_vs_rap/`

   This step:
   - calculates average bin systematics and adds them in quadrature
   - makes systematic plots and final result plots
   - makes plots summarizing systematic contributions


### ROOT files
ROOT files created by Steps 1-3 have been uploaded to `/afs/cern.ch/user/c/clemahie/public/rootFiles_HIN_24_022/`

---

### Handover Re-Analysis & Approval Follow-Up (`WP1`–`WP3`)

To address the CMS HIN/UPC institutional and ARC approval review comments for `Paper v30` and `AN-2023/118 v19`, three self-contained workflows have been added:

- **`MC/produceMC/official_McM_WP1/` (`WP1` — Official Central CMS MC):** Native `Pythia8GeneratorFilter` (`ExternalLHEProducer`-free) CMSSW fragments for `γ + Pb → dijets` and `γγ → qq̄` at `√s_NN = 5.02 TeV` using **CMS `TuneCP5`**, **`EPPS21nlo_CT18Anlo_Pb208`**, and `p̂_{T,min} = 10.0 GeV`.
- **`Data/produceForest/triggerStudy_WP2/` (`WP2` — 2018 PbPb Data Trigger Efficiency):** Turnkey `CMSSW_13_2_X` HiForest config (`forest_miniAOD_run2_DATA_TrigEff.py`), CRAB3 config (`crabConfig_TrigEff_2018Data.py`), `lxplus` setup/smoke-test wrapper (`setup_and_submit_wp2_lxplus.sh`), and Clopper-Pearson post-processor (`analyze_wp2_trigger_turnon.py`) measuring `HLT_HIUPC_SingleEG5_NotMBHF2AND_v1` efficiency across orthogonal `HIForward` reference triggers (`ZeroBias_SinglePixelTrack`, `SingleMu*_NotMBHF2`, `SingleEG3` / `DoubleEG2`) for `R = 0.2, 0.4, 0.6`.
- **`Reanalysis_WP3_and_Fixes/` (`WP3` & Unfolding/Systematics Re-Analysis):** Vectorized Python unfolding, acceptance-closure fix (`43.4% → 0.000%`), Poisson/Multinomial toy covariances, official 5.02 TeV `Autumn18_HI_V8_MC_AK{2,4,6}PF` JES/JER systematics, multi-radius `R = 0.2, 0.4, 0.6` rapidity unfolding, `[0, 4], [4, 8] GeV` low-`Q_T` split, and all six reviewer cross-checks.

