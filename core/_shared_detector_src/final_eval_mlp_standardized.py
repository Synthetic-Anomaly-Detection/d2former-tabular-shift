# -*- coding: utf-8 -*-
"""Final evaluation of a standardized-protocol MLP checkpoint: TRTR on the
manifest's real 30% test partition + TRTS on each synthetic CSV.

Manifest-driven counterpart to final_eval_mlp.py: instead of re-deriving a
"real 30% test" split internally via train_test_split(seed=...) (which does
NOT match the standardized protocol's row-id-based manifest split -- see
_shared_split_src/split_manifest.py), this loads the dataset's canonical
CSV + manifest test_row_ids and evaluates on that EXACT partition, using
the checkpoint's own fitted scaler (never refit). See
detector_common.preprocess_eval_from_manifest() for details.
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
import torch.nn as nn
import warnings

warnings.filterwarnings("ignore")

from detector_common import (
    preprocess_eval_from_manifest, compute_metrics,
    save_json, save_confusion, save_summary_csv,
    predict_torch, require_files, resolve_torch_weights,
)
from split_manifest import load_canonical, load_manifest_ids


class MLP(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--dataset", required=True,
                         choices=["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"])
    parser.add_argument("--synthetic", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--max_syn_rows", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_files(list(args.synthetic), description="final evaluation input data")

    feature_names = joblib.load(os.path.join(args.model_dir, "feature_names.pkl"))
    scaler = joblib.load(os.path.join(args.model_dir, "scaler.pkl"))
    classes = joblib.load(os.path.join(args.model_dir, "classes.pkl"))

    model = MLP(len(feature_names), len(classes))
    weights_path = resolve_torch_weights(args.model_dir)
    print(f"Loading best MLP checkpoint: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)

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
        )

        pred_real = predict_torch(model, X_test, batch_size=1024, device=device)
        pred_syn = predict_torch(model, Xs, batch_size=1024, device=device)

        if not real_done:
            metrics_real = compute_metrics(y_test, pred_real, le)
            save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
            save_confusion(metrics_real["confusion_matrix"], le.classes_, "MLP (standardized): Real 30% test",
                           os.path.join(args.output, "cm_real.png"))
            rows.append({"generator": "REAL_TEST_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})
            real_done = True

        gen_name = os.path.splitext(os.path.basename(syn_path))[0]
        metrics_syn = compute_metrics(ys, pred_syn, le)
        save_json(metrics_syn, os.path.join(args.output, f"metrics_{gen_name}.json"))
        save_confusion(metrics_syn["confusion_matrix"], le.classes_, f"MLP (standardized): {gen_name}",
                       os.path.join(args.output, f"cm_{gen_name}.png"))
        rows.append({"generator": gen_name, **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})

    save_summary_csv(rows, os.path.join(args.output, "final_eval_summary.csv"))
    print(f"Saved standardized MLP final eval outputs to {args.output}")


if __name__ == "__main__":
    main()
