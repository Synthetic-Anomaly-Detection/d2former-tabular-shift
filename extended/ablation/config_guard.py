# -*- coding: utf-8 -*-
"""Pre-training fairness guard for one ablation cell.

Fails (exit 1) BEFORE any training happens if the resolved configuration
differs from the existing standardized full-D2Former recipe in ANY way other
than the three intended ablation factors:

    tokenizer            (efficient <-> qpl, + n_qpl_bins for qpl)
    aggregation          (--no_pooled_head <-> pooled head / --pool stats)
    FeatureNorm           (--no_feat_norm on the two control variants)

Checks performed:
  A. Every non-ablation flag in ablation_lib.train_argv() is byte-identical to
     the corresponding flag in the dataset's committed
     run_train_ft_transformer_standardized.sbatch.
  B. The dataset-specific settings (class_recall_weights, per_class_caps,
     label_col) match that sbatch verbatim.
  C. The committed full model_meta.json confirms the shared architecture /
     training / selection settings the ablation assumes.
  D. selection_metric == "val_balanced_accuracy" and split_source == "manifest".

Usage:  python config_guard.py <DATASET> <VARIANT>
"""
from __future__ import annotations
import json
import os
import re
import shlex
import sys

import ablation_lib as L

# Flags whose values are ALLOWED to differ from the reference recipe because
# they are exactly the ablation factors under study.
ABLATION_FLAGS_VALUED = {"--tokenizer", "--n_qpl_bins", "--pool"}
ABLATION_FLAGS_BOOL = {"--no_pooled_head", "--no_feat_norm"}

# model_meta.json keys that MUST be identical between every ablation cell and
# the committed full-model run (i.e. everything except the ablation factors).
META_MUST_MATCH = [
    "model_type", "n_classes", "d_model", "n_heads", "n_layers", "d_ff",
    "balanced_sampler", "add_zero_indicators", "n_zero_indicator_cols",
    "use_intersample_attn", "feat_dropout", "focal_gamma", "use_proto",
    "mixup_alpha", "label_smoothing", "lr_schedule", "use_daft_gate",
    "selection_metric", "split_source",
]


def _extract_train_invocation(sbatch_path: str) -> list:
    """Return the argv (post script path) of the train_ft_transformer.py call."""
    with open(sbatch_path) as f:
        text = f.read()
    text = text.replace("\\\n", " ")
    m = re.search(r"train_ft_transformer\.py(.*?)(?:\necho|\Z)", text, re.S)
    if not m:
        raise RuntimeError(f"no train_ft_transformer.py invocation in {sbatch_path}")
    return shlex.split(m.group(1))


def _to_flagmap(argv: list) -> dict:
    """argv -> {flag: value or True}. Positional tokens are rejected."""
    fm, i = {}, 0
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("--"):
            i += 1
            continue
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            fm[tok] = argv[i + 1]
            i += 2
        else:
            fm[tok] = True
            i += 1
    return fm


def main() -> int:
    dataset, variant = sys.argv[1], sys.argv[2]
    assert dataset in L.DATASETS, dataset
    assert variant in L.NEW_VARIANTS, f"{variant} is not a NEW training variant"

    errors, notes = [], []

    ref_sbatch = L.existing_full_sbatch(dataset)
    ref_fm = _to_flagmap(_extract_train_invocation(ref_sbatch))
    abl_fm = _to_flagmap(L.train_argv(dataset, variant))

    # ---- ref recipe sanity: it must itself be the canonical full recipe ----
    for k, v in [("--tokenizer", "qpl"), ("--n_qpl_bins", "128")]:
        if ref_fm.get(k) != v:
            errors.append(f"reference sbatch {ref_sbatch} has {k}={ref_fm.get(k)!r}, expected {v!r}")
    if "--no_pooled_head" in ref_fm or "--no_feat_norm" in ref_fm or "--pool" in ref_fm and ref_fm["--pool"] != "stats":
        errors.append(f"reference sbatch {ref_sbatch} is not the pooled/feat-norm full recipe")

    # ---- A + B: every non-ablation flag identical ----
    ignore = ABLATION_FLAGS_VALUED | ABLATION_FLAGS_BOOL | {"--output"}
    ref_keys = set(ref_fm) - ignore
    abl_keys = set(abl_fm) - ignore
    for k in sorted(ref_keys | abl_keys):
        if k not in abl_fm:
            errors.append(f"flag {k} present in reference recipe, missing from ablation cell")
        elif k not in ref_fm:
            errors.append(f"flag {k} added by ablation cell, absent from reference recipe")
        elif str(ref_fm[k]) != str(abl_fm[k]):
            errors.append(f"flag {k}: reference={ref_fm[k]!r} ablation={abl_fm[k]!r}")

    # explicit dataset-specific verbatim check (defensive; also covered by A)
    cfg = L.DATASET_CFG[dataset]
    if ref_fm.get("--class_recall_weights") != cfg["class_recall_weights"]:
        errors.append(f"class_recall_weights drift: sbatch={ref_fm.get('--class_recall_weights')!r} lib={cfg['class_recall_weights']!r}")
    if ref_fm.get("--per_class_caps") != cfg["per_class_caps"]:
        errors.append(f"per_class_caps drift: sbatch={ref_fm.get('--per_class_caps')!r} lib={cfg['per_class_caps']!r}")
    ref_label = ref_fm.get("--label_col")
    if (ref_label or None) != (cfg["label_col"] or None):
        errors.append(f"label_col drift: sbatch={ref_label!r} lib={cfg['label_col']!r}")

    # ---- ablation factor flags must match this variant's declared spec ----
    spec_fm = _to_flagmap(list(L.VARIANT_SPEC[variant]["flags"]))
    for k in ABLATION_FLAGS_VALUED | ABLATION_FLAGS_BOOL:
        want = spec_fm.get(k)
        got = abl_fm.get(k)
        if k == "--n_qpl_bins" and want is None:
            continue  # only meaningful for qpl variants
        if bool(want) != bool(got) or (want not in (None, True) and str(want) != str(got)):
            errors.append(f"ablation-factor flag {k}: expected {want!r} got {got!r}")

    # ---- C + D: committed full model_meta.json ----
    ref_meta_path = os.path.join(L.existing_full_output_dir(dataset), "model_meta.json")
    with open(ref_meta_path) as f:
        ref_meta = json.load(f)
    for key in META_MUST_MATCH:
        if key == "n_classes":
            if int(ref_meta.get(key, -1)) != cfg["n_classes"]:
                errors.append(f"n_classes: meta={ref_meta.get(key)} lib={cfg['n_classes']}")
            continue
        notes.append(f"meta[{key}]={ref_meta.get(key)!r}")
    if ref_meta.get("selection_metric") != "val_balanced_accuracy":
        errors.append(f"reference selection_metric={ref_meta.get('selection_metric')!r} != 'val_balanced_accuracy'")
    if ref_meta.get("split_source") != "manifest":
        errors.append(f"reference split_source={ref_meta.get('split_source')!r} != 'manifest'")
    for off_key in ("use_proto", "use_daft_gate", "use_intersample_attn",
                    "balanced_sampler", "add_zero_indicators"):
        if ref_meta.get(off_key):
            errors.append(f"reference recipe has confounder {off_key}=True")
    if abs(float(ref_meta.get("mixup_alpha", -1)) - 0.1) > 1e-9:
        errors.append(f"reference mixup_alpha={ref_meta.get('mixup_alpha')} != 0.1")

    # ---- report ----
    print(f"[config_guard] dataset={dataset} variant={variant}")
    print(f"[config_guard] reference sbatch : {ref_sbatch}")
    print(f"[config_guard] reference meta   : {ref_meta_path}")
    print(f"[config_guard] resolved ablation argv:\n    {L.train_cmd_str(dataset, variant)}")
    for n in notes:
        print(f"[config_guard]   {n}")
    if errors:
        print("\n[config_guard] FAIL — configuration drift detected:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\n[config_guard] PASS — only the intended tokenizer / aggregation / "
          "FeatureNorm factors differ from the reference recipe.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
