# -*- coding: utf-8 -*-
"""Final evaluation of MLP detector on real 30% test + each synthetic CSV."""

import argparse
import json
import os
import sys

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import warnings

warnings.filterwarnings("ignore")

from detector_common import (
    preprocess_eval, compute_metrics,
    save_json, save_confusion, save_summary_csv,
    predict_torch, require_files, resolve_torch_weights,
)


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
    parser.add_argument("--real", required=True)
    parser.add_argument("--synthetic", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--max_real_rows", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_files([args.real, *args.synthetic], description="final evaluation input data")

    feature_names = joblib.load(os.path.join(args.model_dir, "feature_names.pkl"))
    scaler = joblib.load(os.path.join(args.model_dir, "scaler.pkl"))
    classes = joblib.load(os.path.join(args.model_dir, "classes.pkl"))
    with open(os.path.join(args.model_dir, "split_info.json")) as f:
        meta = json.load(f)
    seed = int(meta["seed"])

    model = MLP(len(feature_names), len(classes))
    weights_path = resolve_torch_weights(args.model_dir)
    print(f"Loading best MLP checkpoint: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)

    real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_real_rows)
    rows = []
    real_done = False

    for syn_path in args.synthetic:
        syn_df = pd.read_csv(syn_path, low_memory=False)
        X_test, y_test, Xs, ys, le = preprocess_eval(
            real_df, syn_df, feature_names, scaler, classes, seed=seed, label_col_override=args.label_col
        )

        pred_real = predict_torch(model, X_test, batch_size=1024, device=device)
        pred_syn = predict_torch(model, Xs, batch_size=1024, device=device)

        if not real_done:
            metrics_real = compute_metrics(y_test, pred_real, le)
            save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
            save_confusion(metrics_real["confusion_matrix"], le.classes_, "MLP: Real 30% test",
                           os.path.join(args.output, "cm_real.png"))
            rows.append({"generator": "REAL_TEST_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})
            real_done = True

        gen_name = os.path.splitext(os.path.basename(syn_path))[0]
        metrics_syn = compute_metrics(ys, pred_syn, le)
        save_json(metrics_syn, os.path.join(args.output, f"metrics_{gen_name}.json"))
        save_confusion(metrics_syn["confusion_matrix"], le.classes_, f"MLP: {gen_name}",
                       os.path.join(args.output, f"cm_{gen_name}.png"))
        rows.append({"generator": gen_name, **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})

    save_summary_csv(rows, os.path.join(args.output, "final_eval_summary.csv"))
    print(f"Saved MLP final eval outputs to {args.output}")


if __name__ == "__main__":
    main()
