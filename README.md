# When Synthetic Traffic Misleads: Pitfalls in Evaluating Network Intrusion Detectors

This repository contains the code for the paper *When Synthetic Traffic Misleads: Pitfalls in Evaluating Network
Intrusion Detectors* (under submission). It includes the generators, the detectors, the evaluation protocols, and the
scripts used for the analyses and figures. Datasets, generated test sets, and trained models are not included.

## Study

Detectors are trained only on labelled real flows and tested, without retraining, on synthetic flows produced by
five tabular generators (CTGAN, TabDDPM, TabDiff, TabSyn, TabbyFlow) fitted to five public DDoS datasets
(APA-DDoS, SDN, CICDDoS2019, CRCDDoS2022, BCCC). The paper examines whether fidelity checks can establish that a
synthetic dataset is a valid test set. The code for each part of the analysis is located as follows.

| Analysis | Location |
|---|---|
| Fidelity (normalized Wasserstein-1, PCD, discriminator AUROC) | `extended/fix_generation/fidelity/`, `core/generation_verification/` |
| Discriminator strength (logistic regression vs. XGBoost) | `extended/experiments/weak_discriminator/` |
| Fidelity versus detector accuracy across training budgets | `extended/experiments/fidelity_gradient/` |
| Label validity (single reference and three-detector consensus) | `extended/experiments/xgb/`, `extended/experiments/consensus/` |
| Cross-generator provenance filtering | `core/pilot_shared/`, `extended/fix_generation/pilot/` |
| Detector transfer (TRTR/TRTS) and rankings | `core/_shared_detector_src/`, `extended/fix_generation/` |
| Per-sample normalization and D2Former ablation | `extended/experiments/featnorm_mechanism/`, `extended/ablation/`, `extended/experiments/ablation_seeds/` |
| DistilBERT and TinySEED on the features shared by all generators | `extended/experiments/bert_noid/` |
| Official TabSyn and TabDDPM code as a reference | `extended/experiments/official_gen/` |

## Repository structure

- `core/_shared_generator_src/`: generator implementations, the per-class runner, and per-class quantile matching.
  CTGAN uses the SDV implementation; TabDDPM, TabDiff, TabSyn, and TabbyFlow are re-implementations of the
  published designs.
- `core/_shared_detector_src/`: D2Former, MLP, TabTransformer, XGBoost, DistilBERT, and TinySEED, with training
  scripts and the evaluation of frozen checkpoints on real and synthetic test sets.
- `core/_shared_split_src/`: the fixed data splits and the construction of the evaluation subsets.
- `core/<dataset>/`: SLURM job scripts for each dataset.
- `extended/`: regeneration of the synthetic data, evaluation subsets, fidelity and provenance experiments,
  additional analyses, and figure scripts.

## Usage

1. Download the five datasets from their original sources and place them under `core/<dataset>/data/`.
2. Create the splits with `core/_shared_split_src/split_manifest.py`. Each dataset is divided into stratified
   training, validation, and test partitions (59.5%, 10.5%, and 30%, seed 42). All preprocessing is fitted on the
   real training partition only.
3. Generate the synthetic data with `extended/fix_generation/run_regen_nocopy.sbatch`, which calls
   `core/_shared_generator_src/perclass_runner.py`. For BCCC, the generated values are mapped onto the per-class
   quantiles of the real data (`--quantile_match`).
4. Build the evaluation subsets with `extended/fix_generation/build_subsets_fixed.py`.
5. Train the detectors on real data (`core/<dataset>/Detector/*/run_train_*_standardized.sbatch`) and evaluate the
   frozen checkpoints (`run_final_eval_*_standardized.sbatch`).
6. Run the analyses in `extended/`.

The job scripts are written for a SLURM cluster. Replace `<ACCOUNT>`, `<PARTITION>`, `/path/to/repo`,
`/path/to/env`, and `/path/to/storage` with local values before running them.

## Official generator code

The reference runs in `extended/experiments/official_gen/` use the official TabSyn and TabDDPM implementations from
https://github.com/amazon-science/tabsyn (commit `cb5ac0f`) with default hyperparameters. Clone that repository into
`extended/experiments/official_gen/tabsyn/` and apply `patches/official_tabsyn_local_changes.patch`. The patch
encodes and samples in batches to reduce memory use and removes a scheduler argument that recent PyTorch versions no
longer accept. It does not change the computation.

## Requirements

Python 3.10 with PyTorch, scikit-learn, XGBoost, SDV, pandas, NumPy, SciPy, and HuggingFace Transformers.

## License

The code is provided for research use. Third-party components, including SDV and the official TabSyn and TabDDPM
code, are subject to their own licenses.
