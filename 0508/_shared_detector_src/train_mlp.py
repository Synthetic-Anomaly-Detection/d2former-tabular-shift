# -*- coding: utf-8 -*-
"""Train MLP detector on real data only (70% train / 30% test split)."""

import argparse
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
    set_seed, preprocess_train, compute_metrics,
    save_json, save_confusion, save_summary_csv, save_training_curve,
    make_loader, predict_torch, train_torch_model,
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
    parser.add_argument("--real", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_train_rows", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_train_rows)
    X_train, X_test, y_train, y_test, le, scaler, feature_names, meta = preprocess_train(
        real_df, seed=args.seed, label_col_override=args.label_col
    )

    model = MLP(X_train.shape[1], len(le.classes_))
    model, history = train_torch_model(
        model, X_train, y_train, seed=args.seed, batch_size=args.batch_size,
        max_epochs=args.epochs, patience=10, lr=args.lr, weight_decay=args.weight_decay, device=device
    )

    pred_real = predict_torch(model, X_test, batch_size=1024, device=device)
    metrics_real = compute_metrics(y_test, pred_real, le)

    state_dict = model.state_dict()
    torch.save(state_dict, os.path.join(args.output, "model.pt"))
    torch.save(state_dict, os.path.join(args.output, "model_best.pt"))
    save_training_curve(history, os.path.join(args.output, "training_curve.png"), "MLP training curve")
    save_json(history, os.path.join(args.output, "training_history.json"))
    save_json({
        "model_type": "mlp",
        "n_features": X_train.shape[1],
        "n_classes": len(le.classes_),
        "selection_metric": "train_loss",
        "train_fraction": 0.7,
        "uses_internal_validation_split": False,
        "best_artifact": "model_best.pt",
    },
              os.path.join(args.output, "model_meta.json"))
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta, os.path.join(args.output, "split_info.json"))
    save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
    save_confusion(metrics_real["confusion_matrix"], le.classes_, "MLP: Real 30% test",
                   os.path.join(args.output, "cm_real.png"))
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}}],
        os.path.join(args.output, "summary_metrics.csv")
    )
    print(f"Saved MLP outputs to {args.output}")


if __name__ == "__main__":
    main()
