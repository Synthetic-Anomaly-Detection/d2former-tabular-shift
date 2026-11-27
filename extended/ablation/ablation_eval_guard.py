# -*- coding: utf-8 -*-
"""Pre-evaluation guard for one ablation cell. The eval sbatch runs this BEFORE
final_eval_ft_transformer_standardized.py and aborts (exit 1) on any problem, so
a failed / incomplete / metadata-incompatible run is never evaluated.

Checks:
  * model_meta.json exists, training_complete == True, ablation_tagged == True
    (the latter means tag_variant_meta.py already verified selection metric,
     checkpoint<->epoch correspondence, feature-list identity, FeatureNorm
     behaviour);
  * variant_name + tokenizer + use_pooled_head + pool_type + use_feat_norm
    match this variant's declared spec;
  * required artefacts present (model_best.pt, scaler.pkl, feature_names.pkl,
    classes.pkl, thresholds.npy, and qpl_boundaries.pt for qpl variants);
  * the model actually reconstructs and load_state_dict(strict=True) succeeds;
  * the eval output dir does not collide with ANY existing standardized result
    directory.

On success prints two lines the sbatch consumes:
  EVAL_OUTPUT_DIR=<path>
  SYN_CSVS=<space-separated absolute paths>     (ctgan omitted for CICDDoS2019)

Usage:  python ablation_eval_guard.py <DATASET> <VARIANT>
"""
from __future__ import annotations
import json
import os
import sys

import ablation_lib as L

sys.path.insert(0, L.SHARED_SRC)
sys.path.insert(0, L.SPLIT_SRC)


def _forbidden_prefixes():
    p = []
    for ds in L.DATASETS:
        p.append(os.path.realpath(L.existing_full_output_dir(ds)))
        p.append(os.path.realpath(L.existing_full_eval_dir(ds)))
        p.append(os.path.realpath(os.path.join(
            L.REPO, "0508", ds, "Detector", "FT-Transformer")))
        for fam in ("MLP", "TabTransformer"):
            p.append(os.path.realpath(os.path.join(
                L.REPO, "0508", ds, "Detector", fam)))
    return p


def main() -> int:
    dataset, variant = sys.argv[1], sys.argv[2]
    assert dataset in L.DATASETS and variant in L.NEW_VARIANTS
    spec = L.VARIANT_SPEC[variant]
    out = L.output_dir(dataset, variant)
    ev = L.eval_dir(dataset, variant)
    errors = []

    mpath = os.path.join(out, "model_meta.json")
    if not os.path.exists(mpath):
        print(f"[eval_guard] FAIL: {mpath} missing"); return 1
    with open(mpath) as f:
        meta = json.load(f)

    if not meta.get("training_complete"):
        errors.append("training_complete != True")
    if not meta.get("ablation_tagged"):
        errors.append("ablation_tagged != True (tag_variant_meta.py did not pass)")
    if meta.get("selection_metric") != "val_balanced_accuracy":
        errors.append(f"selection_metric={meta.get('selection_metric')!r}")
    if meta.get("variant_name") != variant:
        errors.append(f"variant_name={meta.get('variant_name')!r} != {variant!r}")
    for k, v in spec["meta"].items():
        if k == "n_qpl_bins" and spec["factor_tokenizer"] != "qpl":
            continue
        if meta.get(k) != v:
            errors.append(f"model_meta[{k}]={meta.get(k)!r} != spec {v!r}")
    if meta.get("feat_norm_effective") != spec["feat_norm_effective"]:
        errors.append(f"feat_norm_effective={meta.get('feat_norm_effective')!r} "
                      f"!= {spec['feat_norm_effective']!r}")

    req = ["model_best.pt", "scaler.pkl", "feature_names.pkl", "classes.pkl", "thresholds.npy"]
    if spec["factor_tokenizer"] == "qpl":
        req.append("qpl_boundaries.pt")
    for r in req:
        if not os.path.exists(os.path.join(out, r)):
            errors.append(f"missing artefact {r}")

    # output-collision check
    ev_real = os.path.realpath(ev)
    if not ev_real.startswith(os.path.realpath(L.ABL_ROOT) + os.sep):
        errors.append(f"eval dir {ev_real} escapes ablation root")
    for pref in _forbidden_prefixes():
        if ev_real == pref or ev_real.startswith(pref + os.sep):
            errors.append(f"eval dir {ev_real} collides with existing result tree {pref}")

    # actual reconstruction + strict load
    if not errors:
        try:
            import torch
            import joblib
            import train_ft_transformer as TFT
            classes = list(joblib.load(os.path.join(out, "classes.pkl")))
            feats = list(joblib.load(os.path.join(out, "feature_names.pkl")))
            model = TFT.FTTransformer(
                len(feats), len(classes),
                d_model=meta["d_model"], n_heads=meta["n_heads"],
                n_layers=meta["n_layers"], d_ff=meta["d_ff"],
                use_feat_norm=meta.get("use_feat_norm", True),
                feat_dropout=meta.get("feat_dropout", 0.0),
                use_proto=meta.get("use_proto", False),
                use_pooled_head=meta.get("use_pooled_head", True),
                pool_type=meta.get("pool_type", "stats"),
                tokenizer=meta.get("tokenizer", "efficient"),
                n_qpl_bins=meta.get("n_qpl_bins", 32),
                use_intersample_attn=meta.get("use_intersample_attn", False),
                use_daft_gate=meta.get("use_daft_gate", False),
            )
            state = torch.load(os.path.join(out, "model_best.pt"), map_location="cpu")
            model.load_state_dict(state)  # strict=True
        except Exception as e:  # noqa: BLE001
            errors.append(f"checkpoint reconstruction/load failed: {type(e).__name__}: {e}")

    if errors:
        print(f"[eval_guard] FAIL {dataset}/{variant}:")
        for e in errors:
            print(f"  - {e}")
        return 1

    os.makedirs(ev, exist_ok=True)
    print(f"[eval_guard] PASS {dataset}/{variant} "
          f"(variant={meta['variant_name']} tokenizer={meta['tokenizer']} "
          f"pooled={meta['use_pooled_head']} feat_norm={meta['feat_norm_effective']})")
    print(f"EVAL_OUTPUT_DIR={ev}")
    print("SYN_CSVS=" + " ".join(L.trts_csvs(dataset)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
