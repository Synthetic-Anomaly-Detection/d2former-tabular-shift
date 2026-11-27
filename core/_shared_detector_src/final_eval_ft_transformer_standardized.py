# -*- coding: utf-8 -*-
"""Final evaluation of a standardized-protocol D2Former/FT-Transformer
checkpoint: TRTR on the manifest's real 30% test partition + TRTS on each
synthetic CSV.

Manifest-driven counterpart to final_eval_ft_transformer.py. Rather than
duplicating that file's ~380-line FTTransformer architecture (with its
v1/v2/v3 tokenizer variants, PLR/QPL embeddings, DAFT gate, intersample
attention, etc.), this script IMPORTS it as a module and reuses its
FTTransformer class, threshold-calibration helpers, and weight-loading
utilities verbatim -- only the real-test-partition reconstruction differs
(manifest row-ids instead of a freshly re-derived train_test_split; see
final_eval_mlp_standardized.py / detector_common.preprocess_eval_from_manifest()
for why that matters under the standardized protocol).
"""

import argparse
import json
import os
import sys

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)
SPLIT_SRC = os.path.join(os.path.dirname(SHARED_SRC), "_shared_split_src")
if SPLIT_SRC not in sys.path:
    sys.path.insert(0, SPLIT_SRC)

import joblib
import numpy as np
import pandas as pd
import torch
import warnings

warnings.filterwarnings("ignore")

import final_eval_ft_transformer as _orig
from detector_common import (
    preprocess_eval_from_manifest, compute_metrics,
    save_json, save_confusion, save_summary_csv,
    require_files, resolve_torch_weights, apply_zero_indicators,
)
from split_manifest import load_canonical, load_manifest_ids

FTTransformer = _orig.FTTransformer
predict_with_thresholds = _orig.predict_with_thresholds
get_probs_batch = _orig.get_probs_batch
calibrate_class_thresholds = _orig.calibrate_class_thresholds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--dataset", required=True,
                         choices=["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"])
    parser.add_argument("--synthetic", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--max_syn_rows", type=int, default=None,
                        help="Cap synthetic CSV rows (avoids OOM on huge files like CIC ctgan).")
    parser.add_argument("--clip_nonneg", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_files(list(args.synthetic), description="final evaluation input data")

    feature_names = joblib.load(os.path.join(args.model_dir, "feature_names.pkl"))
    scaler = joblib.load(os.path.join(args.model_dir, "scaler.pkl"))
    classes = joblib.load(os.path.join(args.model_dir, "classes.pkl"))
    with open(os.path.join(args.model_dir, "model_meta.json")) as f:
        model_meta = json.load(f)

    zi_mask = None
    zi_mask_path = os.path.join(args.model_dir, "zero_indicator_mask.pkl")
    if os.path.exists(zi_mask_path):
        zi_mask = joblib.load(zi_mask_path)
        n_zi = int(zi_mask.sum())
        print(f"Loaded zero-indicator mask: {n_zi} binary columns appended to features")
    else:
        n_zi = 0
    n_features_model = len(feature_names) + n_zi

    use_feat_norm       = model_meta.get("use_feat_norm",       False)
    feat_dropout        = model_meta.get("feat_dropout",        0.0)
    use_proto           = model_meta.get("use_proto",           False)
    use_pooled_head     = model_meta.get("use_pooled_head",     False)
    pool_type           = model_meta.get("pool_type",           "stats")
    tokenizer_type      = model_meta.get("tokenizer",           "original")
    n_plr_freqs         = model_meta.get("n_plr_freqs",         16)
    n_qpl_bins          = model_meta.get("n_qpl_bins",          32)
    use_intersample     = model_meta.get("use_intersample_attn", False)
    use_daft_gate       = model_meta.get("use_daft_gate",        False)

    model = FTTransformer(
        n_features_model, len(classes),
        d_model=model_meta["d_model"], n_heads=model_meta["n_heads"],
        n_layers=model_meta["n_layers"], d_ff=model_meta["d_ff"],
        use_feat_norm=use_feat_norm, feat_dropout=feat_dropout,
        use_proto=use_proto, use_pooled_head=use_pooled_head, pool_type=pool_type,
        tokenizer=tokenizer_type, n_plr_freqs=n_plr_freqs, n_qpl_bins=n_qpl_bins,
        use_intersample_attn=use_intersample,
        use_daft_gate=use_daft_gate,
    )
    weights_path = resolve_torch_weights(args.model_dir)
    print(f"Loading best FT-Transformer checkpoint: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    if tokenizer_type == "qpl":
        qpl_path = os.path.join(args.model_dir, "qpl_boundaries.pt")
        if os.path.exists(qpl_path):
            model.tokenizer.boundaries = torch.load(qpl_path, map_location=device)
            print(f"Loaded QPL boundaries from {qpl_path}")
    model = model.to(device)

    thresholds_path = os.path.join(args.model_dir, "thresholds.npy")
    thresholds = np.load(thresholds_path) if os.path.exists(thresholds_path) else None
    if thresholds is not None:
        print(f"Loaded calibrated thresholds: {thresholds.round(4).tolist()}")

    print(f"Loading canonical dataset {args.dataset} (manifest-indexed) ...")
    real_df = load_canonical(args.dataset)
    train_ids = load_manifest_ids(args.dataset, "train")
    test_ids = load_manifest_ids(args.dataset, "test")
    print(f"[split_manifest] {args.dataset}: train={len(train_ids)} test={len(test_ids)}")

    rows = []
    real_done = False

    for syn_path in args.synthetic:
        syn_df = pd.read_csv(syn_path, low_memory=False, on_bad_lines="skip",
                             nrows=args.max_syn_rows)
        X_test, y_test, Xs, ys, le = preprocess_eval_from_manifest(
            real_df, syn_df, feature_names, scaler, classes,
            train_ids, test_ids, label_col_override=args.label_col,
            clip_nonneg=args.clip_nonneg,
        )

        if zi_mask is not None:
            X_test = apply_zero_indicators(X_test, zi_mask)
            Xs     = apply_zero_indicators(Xs,     zi_mask)

        pred_real = predict_with_thresholds(model, X_test, thresholds, batch_size=1024, device=device)
        pred_syn  = predict_with_thresholds(model, Xs,     thresholds, batch_size=1024, device=device)

        if not real_done:
            metrics_real = compute_metrics(y_test, pred_real, le)
            save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
            save_confusion(metrics_real["confusion_matrix"], le.classes_, "D2Former (standardized): Real 30% test",
                           os.path.join(args.output, "cm_real.png"))
            rows.append({"generator": "REAL_TEST_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})
            real_done = True

        gen_name = os.path.splitext(os.path.basename(syn_path))[0]
        metrics_syn = compute_metrics(ys, pred_syn, le)
        save_json(metrics_syn, os.path.join(args.output, f"metrics_{gen_name}.json"))
        save_confusion(metrics_syn["confusion_matrix"], le.classes_, f"D2Former (standardized): {gen_name}",
                       os.path.join(args.output, f"cm_{gen_name}.png"))
        rows.append({"generator": gen_name, **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})

    save_summary_csv(rows, os.path.join(args.output, "final_eval_summary.csv"))
    print(f"Saved standardized D2Former final eval outputs to {args.output}")


if __name__ == "__main__":
    main()
