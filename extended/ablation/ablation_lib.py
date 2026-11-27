# -*- coding: utf-8 -*-
"""Single source of truth for the D2Former standardized 2x2 (+2 control) ablation.

Nothing in this package modifies the production training / evaluation scripts
(0508/_shared_detector_src/train_ft_transformer.py,
 0508/_shared_detector_src/final_eval_ft_transformer_standardized.py) or any
existing standardized result. All ablation artefacts live under this directory.

Ablation factors isolated:
  1. numerical tokenization : standard linear (``--tokenizer efficient``)  vs  QPL (``--tokenizer qpl --n_qpl_bins 128``)
  2. aggregation            : CLS-only (``--no_pooled_head``)               vs  statistical aggregation with fusion (pooled head, ``--pool stats``)

"Statistical aggregation with fusion" (option (i), user-approved) is the
as-shipped D2Former module:

    z_stat = [h_CLS ; mu_H ; m_H ; sigma_H]  in R^{4d}   (mu/m/sigma over the
             F contextualised feature tokens ONLY, CLS excluded)
    z_fused = Dropout(GELU(Linear(4d -> d)(LayerNorm(z_stat))))  in R^d
    logits  = head(z_fused)                     head input dim = d

Six variants:
  base_transformer        standard + CLS-only                       (NEW, train)
  qpl_only                QPL      + CLS-only                        (NEW, train)
  stats_only              standard + stat-agg-with-fusion           (NEW, train)
  full_d2former           QPL      + stat-agg-with-fusion           (REUSED seed-42 checkpoint)
  featnorm_ctrl_cls_only  standard + CLS-only            + --no_feat_norm   (NEW, train; FeatureNorm sensitivity)
  featnorm_ctrl_stats     standard + stat-agg-with-fusion + --no_feat_norm  (NEW, train; FeatureNorm sensitivity)

Primary 2x2 table  = {base_transformer, qpl_only, stats_only, full_d2former}
FeatureNorm controls (reported separately) = {featnorm_ctrl_cls_only, featnorm_ctrl_stats}
"""

from __future__ import annotations
import os
import shlex

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
REPO = "/path/to/repo"
SHARED_SRC = os.path.join(REPO, "0508", "_shared_detector_src")
SPLIT_SRC = os.path.join(REPO, "0508", "_shared_split_src")
TRTS_ROOT = os.path.join(SPLIT_SRC, "trts_eval_subsets")
ABL_ROOT = os.path.join(REPO, "extended/ablation")
CONDA_BIN = "/path/to/env/bin"

TRAIN_SCRIPT = os.path.join(SHARED_SRC, "train_ft_transformer.py")
EVAL_SCRIPT = os.path.join(SHARED_SRC, "final_eval_ft_transformer_standardized.py")

DATASETS = ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]

# order matters: array index = dataset_i * len(NEW_VARIANTS) + variant_i
NEW_VARIANTS = [
    "base_transformer",
    "qpl_only",
    "stats_only",
    "featnorm_ctrl_cls_only",
    "featnorm_ctrl_stats",
]
REUSED_VARIANT = "full_d2former"
ALL_VARIANTS = NEW_VARIANTS[:3] + [REUSED_VARIANT] + NEW_VARIANTS[3:]

# --------------------------------------------------------------------------- #
# Per-dataset settings — copied VERBATIM from each dataset's existing
# run_train_ft_transformer_standardized.sbatch. config_guard.py re-parses that
# sbatch at submit time and fails if any of these drift.
# --------------------------------------------------------------------------- #
DATASET_CFG = {
    "APA": {
        "class_recall_weights": "1.0,2.0,2.0",
        "per_class_caps": "75000,37000,37000",
        "label_col": None,
        "n_classes": 3,
    },
    "SDN": {
        "class_recall_weights": "1.0,2.0",
        "per_class_caps": "60000,40000",
        "label_col": None,
        "n_classes": 2,
    },
    "CICDDoS2019": {
        "class_recall_weights": "2.0,1.0,1.0,1.0,1.0,1.0,1.0,3.0",
        "per_class_caps": "30000,30000,30000,30000,30000,30000,30000,1873",
        "label_col": None,
        "n_classes": 8,
    },
    "CRCDDoS2022": {
        "class_recall_weights": "1.0,4.0",
        "per_class_caps": "3000,678",
        "label_col": "Label",
        "n_classes": 2,
    },
    "BCCC": {
        "class_recall_weights": "1.0,1.0,2.0",
        "per_class_caps": "50000,50000,50000",
        "label_col": None,
        "n_classes": 3,
    },
}

# Shared (dataset-independent) training flags — identical across all five
# existing standardized sbatches. Held fixed for every ablation cell.
COMMON_FLAGS = [
    "--epochs", "300",
    "--patience", "30",
    "--batch_size", "256",
    "--lr", "2e-4",
    "--weight_decay", "3e-4",
    "--d_model", "512",
    "--n_heads", "8",
    "--n_layers", "8",
    "--d_ff", "1024",
    "--focal_gamma", "0.0",
    "--loss_type", "macro_recall",
    "--loss_alpha", "0.9",
    "--dropout", "0.15",
    "--feat_dropout", "0.0",
    "--oversample_minority",
    "--oversample_reshuffle",
    "--drop_nan_thresh", "0.5",
    "--drop_const_thresh", "0.99",
    "--mixup_alpha", "0.1",
    "--label_smoothing", "0.0",
    "--lr_schedule", "cosine",
    "--seed", "42",
]

# Variant-specific flag deltas + the metadata each variant is expected to write.
VARIANT_SPEC = {
    "base_transformer": {
        "flags": ["--tokenizer", "efficient", "--no_pooled_head"],
        "meta": {"tokenizer": "efficient", "use_pooled_head": False,
                 "pool_type": "stats", "use_feat_norm": True},
        "factor_tokenizer": "standard",
        "factor_pooling": "cls_only",
        "feat_norm_effective": "active",
        "primary_2x2": True,
    },
    "qpl_only": {
        "flags": ["--tokenizer", "qpl", "--n_qpl_bins", "128", "--no_pooled_head"],
        "meta": {"tokenizer": "qpl", "use_pooled_head": False,
                 "pool_type": "stats", "use_feat_norm": True, "n_qpl_bins": 128},
        "factor_tokenizer": "qpl",
        "factor_pooling": "cls_only",
        "feat_norm_effective": "bypassed_by_qpl_tokenizer",
        "primary_2x2": True,
    },
    "stats_only": {
        "flags": ["--tokenizer", "efficient", "--pool", "stats"],
        "meta": {"tokenizer": "efficient", "use_pooled_head": True,
                 "pool_type": "stats", "use_feat_norm": True},
        "factor_tokenizer": "standard",
        "factor_pooling": "stats_fusion",
        "feat_norm_effective": "active",
        "primary_2x2": True,
    },
    "full_d2former": {
        "flags": ["--tokenizer", "qpl", "--n_qpl_bins", "128", "--pool", "stats"],
        "meta": {"tokenizer": "qpl", "use_pooled_head": True,
                 "pool_type": "stats", "use_feat_norm": True, "n_qpl_bins": 128},
        "factor_tokenizer": "qpl",
        "factor_pooling": "stats_fusion",
        "feat_norm_effective": "bypassed_by_qpl_tokenizer",
        "primary_2x2": True,
    },
    "featnorm_ctrl_cls_only": {
        "flags": ["--tokenizer", "efficient", "--no_pooled_head", "--no_feat_norm"],
        "meta": {"tokenizer": "efficient", "use_pooled_head": False,
                 "pool_type": "stats", "use_feat_norm": False},
        "factor_tokenizer": "standard",
        "factor_pooling": "cls_only",
        "feat_norm_effective": "disabled_by_flag",
        "primary_2x2": False,
    },
    "featnorm_ctrl_stats": {
        "flags": ["--tokenizer", "efficient", "--pool", "stats", "--no_feat_norm"],
        "meta": {"tokenizer": "efficient", "use_pooled_head": True,
                 "pool_type": "stats", "use_feat_norm": False},
        "factor_tokenizer": "standard",
        "factor_pooling": "stats_fusion",
        "feat_norm_effective": "disabled_by_flag",
        "primary_2x2": False,
    },
}

D_MODEL = 512
STAT_REPR_DIM = 4 * D_MODEL      # 2048  (concat [hCLS; mu; m; sigma] before fusion)
FUSED_REPR_DIM = D_MODEL         # 512   (after Linear(4d->d)+GELU+Dropout)
HEAD_INPUT_DIM = D_MODEL         # 512   (classifier head always sees R^d)


# --------------------------------------------------------------------------- #
# Cell <-> array-index mapping (25 NEW training cells)
# --------------------------------------------------------------------------- #
def n_cells() -> int:
    return len(DATASETS) * len(NEW_VARIANTS)  # 25


def index_to_cell(idx: int):
    if not (0 <= idx < n_cells()):
        raise IndexError(f"array index {idx} out of range 0..{n_cells() - 1}")
    d_i, v_i = divmod(idx, len(NEW_VARIANTS))
    return DATASETS[d_i], NEW_VARIANTS[v_i]


def cell_to_index(dataset: str, variant: str) -> int:
    return DATASETS.index(dataset) * len(NEW_VARIANTS) + NEW_VARIANTS.index(variant)


def all_new_cells():
    return [index_to_cell(i) for i in range(n_cells())]


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #
# When ABLATION_ATTEMPT_DIR is set (e.g. "attempt2"), output/eval/log dirs are
# nested one level deeper: <variant>/<dataset>/attempt2/{output,final_eval,logs}.
# This keeps a retrain isolated from the canonical (promoted) cell result and
# from the preserved timed-out attempt-1 evidence. Unset -> canonical layout.
_ATTEMPT = os.environ.get("ABLATION_ATTEMPT_DIR", "").strip().strip("/")


def _cell_base(dataset: str, variant: str) -> str:
    base = os.path.join(ABL_ROOT, variant, dataset)
    return os.path.join(base, _ATTEMPT) if _ATTEMPT else base


def output_dir(dataset: str, variant: str) -> str:
    return os.path.join(_cell_base(dataset, variant), "output")


def eval_dir(dataset: str, variant: str) -> str:
    return os.path.join(_cell_base(dataset, variant), "final_eval")


def log_dir(dataset: str, variant: str) -> str:
    return os.path.join(_cell_base(dataset, variant), "logs")


def canonical_output_dir(dataset: str, variant: str) -> str:
    """Canonical (promoted) location, ignoring ABLATION_ATTEMPT_DIR."""
    return os.path.join(ABL_ROOT, variant, dataset, "output")


def canonical_eval_dir(dataset: str, variant: str) -> str:
    return os.path.join(ABL_ROOT, variant, dataset, "final_eval")


def existing_full_output_dir(dataset: str) -> str:
    return os.path.join(REPO, "0508", dataset, "Detector", "FT-Transformer",
                        "output_ft_transformer_standardized")


def existing_full_eval_dir(dataset: str) -> str:
    return os.path.join(REPO, "0508", dataset, "Detector", "FT-Transformer",
                        "final_eval_ft_transformer_standardized")


def existing_full_sbatch(dataset: str) -> str:
    return os.path.join(REPO, "0508", dataset, "Detector", "FT-Transformer",
                        "run_train_ft_transformer_standardized.sbatch")


def trts_csvs(dataset: str):
    d = os.path.join(TRTS_ROOT, dataset)
    out = sorted(os.path.join(d, f) for f in os.listdir(d)
                 if f.endswith(".csv") and f != "manifest.json")
    return out


# --------------------------------------------------------------------------- #
# Command construction
# --------------------------------------------------------------------------- #
def train_argv(dataset: str, variant: str) -> list:
    """Full argv (after the python script path) for one NEW training cell."""
    if variant == REUSED_VARIANT:
        raise ValueError("full_d2former is reused, never retrained by the ablation")
    cfg = DATASET_CFG[dataset]
    argv = ["--split_manifest_dataset", dataset,
            "--output", output_dir(dataset, variant)]
    argv += list(COMMON_FLAGS)
    argv += ["--class_recall_weights", cfg["class_recall_weights"],
             "--per_class_caps", cfg["per_class_caps"]]
    if cfg["label_col"] is not None:
        argv += ["--label_col", cfg["label_col"]]
    argv += list(VARIANT_SPEC[variant]["flags"])
    return argv


def train_cmd_str(dataset: str, variant: str) -> str:
    return " ".join(shlex.quote(a) for a in train_argv(dataset, variant))


def analytical_param_count(n_features: int, n_classes: int, tokenizer: str,
                           pooled: bool, n_qpl_bins: int = 128,
                           d: int = 512, n_layers: int = 8, d_ff: int = 1024) -> dict:
    """Closed-form trainable-parameter count for an ablation variant.

    Validated against every committed full_d2former model.pt (<0.2% of file/4).
    FeatureNorm affine (2*F) is included for the standard tokenizer and omitted
    for --no_feat_norm / QPL (QPL has no FeatureNorm).
    """
    # encoder: 8x pre-norm TransformerEncoderLayer(d, d_ff), gelu
    per_layer = 4 * d * d + 4 * d + 2 * (d * d_ff) + d_ff + d + 4 * d
    encoder = n_layers * per_layer
    cls_tok = d
    common = encoder + cls_tok

    if tokenizer == "qpl":
        tok = n_features * n_qpl_bins * d + n_features * d + 2 * d          # W + b + LayerNorm
    else:  # efficient (standard linear)
        tok = 2 * n_features * d + 2 * d                                    # weight+bias + LayerNorm
        # + FeatureNorm affine when active (approx; --no_feat_norm removes it)
        tok += 2 * n_features
    fusion = (4 * d) * 2 + (4 * d) * d + d if pooled else 0                 # LN(4d) + Linear(4d->d)
    head = 2 * d + (d * 256 + 256) + (256 * n_classes + n_classes)          # LN(d)+Linear(d,256)+Linear(256,C)
    total = common + tok + fusion + head
    return {"total": total, "encoder": encoder, "tokenizer": tok,
            "fusion": fusion, "head": head}


# resource profile per dataset (walltime minutes lo/hi, GPU GB, CPU mem GB)
RESOURCE = {
    "APA":         {"walltime": "06:00:00", "mem": "32G", "gpu_gb": 6,  "est_min": (20, 45)},
    "SDN":         {"walltime": "06:00:00", "mem": "32G", "gpu_gb": 8,  "est_min": (40, 80)},
    "CICDDoS2019": {"walltime": "12:00:00", "mem": "64G", "gpu_gb": 12, "est_min": (90, 160)},
    "CRCDDoS2022": {"walltime": "06:00:00", "mem": "48G", "gpu_gb": 10, "est_min": (20, 50)},
    "BCCC":        {"walltime": "12:00:00", "mem": "64G", "gpu_gb": 16, "est_min": (150, 260)},
}
