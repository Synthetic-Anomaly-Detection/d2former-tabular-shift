# -*- coding: utf-8 -*-
"""Train TabTransformer detector on real data only (70% train / 30% test split)."""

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
    predict_torch, train_torch_model,
)


class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_model):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_features)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        toks = [p(x[:, i:i+1]) for i, p in enumerate(self.proj)]
        return self.norm(torch.stack(toks, dim=1))


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, n_features, d_model):
        super().__init__()
        self.pos = nn.Embedding(n_features, d_model)

    def forward(self, x):
        idx = torch.arange(x.size(1), device=x.device)
        return x + self.pos(idx)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.ff(self.norm2(x))
        return x


class TabTransformer(nn.Module):
    def __init__(self, n_features, n_classes, d_model=128, n_heads=8, n_layers=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_model)
        self.pos_enc = LearnedPositionalEncoding(n_features, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        t = self.tokenizer(x)
        t = self.pos_enc(t)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        t = torch.cat([cls, t], dim=1)
        for block in self.blocks:
            t = block(t)
        return self.head(self.norm(t[:, 0]))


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
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--max_train_rows", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_train_rows)
    X_train, X_test, y_train, y_test, le, scaler, feature_names, meta = preprocess_train(
        real_df, seed=args.seed, label_col_override=args.label_col
    )

    model = TabTransformer(
        X_train.shape[1], len(le.classes_),
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff
    )
    model, history = train_torch_model(
        model, X_train, y_train, seed=args.seed, batch_size=args.batch_size,
        max_epochs=args.epochs, patience=10, lr=args.lr, weight_decay=args.weight_decay, device=device
    )

    pred_real = predict_torch(model, X_test, batch_size=1024, device=device)
    metrics_real = compute_metrics(y_test, pred_real, le)

    state_dict = model.state_dict()
    torch.save(state_dict, os.path.join(args.output, "model.pt"))
    torch.save(state_dict, os.path.join(args.output, "model_best.pt"))
    save_training_curve(history, os.path.join(args.output, "training_curve.png"), "TabTransformer training curve")
    save_json(history, os.path.join(args.output, "training_history.json"))
    save_json({
        "model_type": "tabtransformer", "n_features": X_train.shape[1], "n_classes": len(le.classes_),
        "d_model": args.d_model, "n_heads": args.n_heads, "n_layers": args.n_layers, "d_ff": args.d_ff,
        "selection_metric": "train_loss", "train_fraction": 0.7,
        "uses_internal_validation_split": False, "best_artifact": "model_best.pt"
    }, os.path.join(args.output, "model_meta.json"))
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta, os.path.join(args.output, "split_info.json"))
    save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
    save_confusion(metrics_real["confusion_matrix"], le.classes_, "TabTransformer: Real 30% test",
                   os.path.join(args.output, "cm_real.png"))
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}}],
        os.path.join(args.output, "summary_metrics.csv")
    )
    print(f"Saved TabTransformer outputs to {args.output}")


if __name__ == "__main__":
    main()
