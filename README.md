# When Synthetic Traffic Misleads: Pitfalls in Evaluating Network Intrusion Detectors

Code for the paper *When Synthetic Traffic Misleads: Pitfalls in Evaluating Network Intrusion Detectors* (under submission).
The repository contains the generators, detectors, evaluation protocols, and analysis scripts used in the paper.
Generated test sets and trained models will be released upon publication.

## Overview

Detectors are trained only on labelled real flows and evaluated, without retraining, on synthetic flows from five
tabular generators fitted to five public DDoS datasets. The study examines whether fidelity checks can establish a
synthetic dataset as a valid test set, and identifies six pitfalls:

| Pitfall | Code |
|---|---|
| P1: Fidelity checks saturate | `extended/fix_generation/fidelity/`, `extended/experiments/weak_discriminator/` |
| P2: The informative fidelity metric depends on the dataset | `extended/experiments/fidelity_gradient/` |
| P3: Synthetic labels can be wrong | `extended/experiments/xgb/`, `extended/experiments/consensus/` |
| P4: Provenance filtering does not clean the test set | `0508/pilot_shared/`, `extended/fix_generation/pilot/` |
| P5: Detector rankings depend on the generator | `0508/_shared_detector_src/`, `extended/fix_generation/run_trts_reeval.sbatch` |
| P6: Per-sample normalization fails on extreme values | `extended/experiments/featnorm_mechanism/`, `extended/ablation/` |

## Repository layout

```
0508/
  _shared_generator_src/      generators (CTGAN via SDV; TabDDPM, TabDiff, TabSyn, TabbyFlow re-implementations),
                              per-class runner, per-class quantile matching
  _shared_detector_src/       detectors (D2Former, MLP, TabTransformer, XGBoost, DistilBERT, TinySEED),
                              training and frozen TRTR/TRTS evaluation
  _shared_split_src/          canonical splits (59.5/10.5/30, seed 42) and common-budget test-set construction
  generation_verification/    fidelity metrics (normalized Wasserstein-1, PCD, discriminator AUROC) and figures
  pilot_shared/               cross-generator provenance filtering (leave-one-generator-out)
  <DATASET>/Detector, Generator   per-dataset SLURM job scripts
extended/
  fix_generation/             regeneration of all synthetic sets, fixed evaluation subsets, fidelity, provenance
  ablation/                   D2Former component ablation
  experiments/
    ablation_seeds/           three-seed ablation
    xgb/                      tuned XGBoost baseline (also the label reference for P3)
    consensus/                label validity by consensus of three real-trained detectors
    fidelity_gradient/        fidelity vs. accuracy across generator training budgets
    weak_discriminator/       logistic-regression vs. XGBoost discriminator
    featnorm_mechanism/       analysis of per-sample normalization under generated data
    qpl_clip/                 test-time clipping ablation
    official_gen/             official TabSyn / TabDDPM code as a reference (see below)
    audit/, baseline_recipe/, bert_fix/, gen_seed/   memorization audit and additional controls
  figures/                    scripts for the paper figures
```

## Data

The experiments use five public datasets: APA-DDoS, SDN, CICDDoS2019, CRCDDoS2022, and BCCC. Download them from
their original sources and place them under `0508/<DATASET>/data/`. Each dataset is split once into stratified
training, validation, and test partitions (seed 42); all preprocessing is fitted on the real training partition only.

## Pipeline

1. **Splits:** `0508/_shared_split_src/split_manifest.py`
2. **Generators:** fit each generator per class on each dataset and sample
   (`extended/fix_generation/run_regen_nocopy.sbatch`, `0508/_shared_generator_src/perclass_runner.py`).
   For BCCC, generated values are mapped onto the per-class empirical quantiles of the real data
   (`--quantile_match`).
3. **Evaluation subsets:** `extended/fix_generation/build_subsets_fixed.py` (class-proportional, common per-class budget).
4. **Detectors:** train on real data only (`0508/<DATASET>/Detector/*/run_train_*_standardized.sbatch`), then evaluate
   the frozen checkpoints on real and synthetic test sets (`run_final_eval_*_standardized.sbatch`).
5. **Fidelity, provenance, and analyses:** scripts under `extended/`.

## Official generator code

`extended/experiments/official_gen/` runs the official TabSyn and TabDDPM implementations
(https://github.com/amazon-science/tabsyn, commit `cb5ac0f`) with default hyperparameters as a reference.
Clone that repository into `extended/experiments/official_gen/tabsyn/` and apply
`patches/official_tabsyn_local_changes.patch`. The patch only changes memory use (batched VAE encoding and chunked
sampling) and removes a deprecated scheduler argument; the computation is otherwise unchanged.

## Environment

Python 3.10, PyTorch, scikit-learn, XGBoost, SDV, pandas, NumPy, SciPy, and HuggingFace Transformers.
The job scripts target a SLURM cluster; replace `<ACCOUNT>`, `<PARTITION>`, `/path/to/repo`, `/path/to/env`,
and `/path/to/storage` with local values before running.

## License

Released for research purposes. Third-party code (SDV/CTGAN, the official TabSyn/TabDDPM repository) remains under
its own license.
