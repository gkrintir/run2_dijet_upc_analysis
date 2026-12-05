# WP1: Official CMS Central McM Generator Fragments (`C-01`, `C-48`, `C-67`, `C-69`, `C-83`)

These fragments replace private standalone LHE generation (`cms-gen/mccm#844`) with **native `Pythia8GeneratorFilter` (`ExternalLHEProducer`-free)** generation inside CMSSW:

- **`Pythia8_GammaPb_5p02TeV_TuneCP5_EPPS21_pTHat10_cff.py`**: Photonuclear (`γ + Pb → dijets + X`, direct + resolved `Photon:ProcessType = 0`), **CMS `TuneCP5`**, **`EPPS21nlo_CT18Anlo_Pb208`**, `p̂_{T,min} = 10.0 GeV` (recommended request size: `5,000,000` events; generate both `+z` and `-z` photon directions or symmetrize via `η → -η`).
- **`Pythia8_GammaGammaToQQbar_5p02TeV_pTHat10_cff.py`**: Exclusive two-photon (`γγ → qq̄, cc̄, bb̄`) QED background sample with **CMS `TuneCP5`** and `p̂_{T,min} = 10.0 GeV` (recommended request size: `500,000` events).

## Local `cmsDriver.py` Validation (`CMSSW_14_1_X` or `CMSSW_13_0_X+`)

```bash
mkdir -p Configuration/GenProduction/python
cp Pythia8_GammaPb_5p02TeV_TuneCP5_EPPS21_pTHat10_cff.py Configuration/GenProduction/python/
scram b -j 4

cmsDriver.py Configuration/GenProduction/python/Pythia8_GammaPb_5p02TeV_TuneCP5_EPPS21_pTHat10_cff.py \
  --fileout file:gensim_gammaPb_test.root \
  --mc --eventcontent RAWSIM --datatier GEN-SIM \
  --conditions 103X_upgrade2018_realistic_HI_v11 \
  --beamspot RealisticPbPbCollision2018 \
  --step GEN,SIM --scenario HeavyIons \
  --geometry DB:Extended --era Run2_2018_pp_on_AA \
  -n 100
```
