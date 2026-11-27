# -*- coding: utf-8 -*-
"""Final evaluation of a standardized-protocol TabTransformer checkpoint:
TRTR on the manifest's real 30% test partition + TRTS on each synthetic CSV.

Manifest-driven counterpart to final_eval_tabtransformer.py -- see
final_eval_mlp_standardized.py / detector_common.preprocess_eval_from_manifest()
for why the real-test reconstruction differs from the original script.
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
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--dataset", required=True,
                         choices=["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"])
    parser.add_argument("--synthetic", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--max_syn_rows", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    rows = []
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        require_files(list(args.synthetic), description="final evaluation input data")

        feature_names = joblib.load(os.path.join(args.model_dir, "feature_names.pkl"))
        scaler = joblib.load(os.path.join(args.model_dir, "scaler.pkl"))
        classes = joblib.load(os.path.join(args.model_dir, "classes.pkl"))
        with open(os.path.join(args.model_dir, "model_meta.json")) as f:
            model_meta = json.load(f)

        model = TabTransformer(
            len(feature_names), len(classes),
            d_model=model_meta["d_model"], n_heads=model_meta["n_heads"],
            n_layers=model_meta["n_layers"], d_ff=model_meta["d_ff"]
        )
        weights_path = resolve_torch_weights(args.model_dir)
        print(f"Loading best TabTransformer checkpoint: {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device)

        print(f"Loading canonical dataset {args.dataset} (manifest-indexed) ...")
        real_df = load_canonical(args.dataset)
        train_ids = load_manifest_ids(args.dataset, "train")
        test_ids = load_manifest_ids(args.dataset, "test")
        print(f"[split_manifest] {args.dataset}: train={len(train_ids)} test={len(test_ids)}")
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
                save_confusion(metrics_real["confusion_matrix"], le.classes_, "TabTransformer (standardized): Real 30% test",
                               os.path.join(args.output, "cm_real.png"))
                rows.append({"generator": "REAL_TEST_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})
                real_done = True

            gen_name = os.path.splitext(os.path.basename(syn_path))[0]
            metrics_syn = compute_metrics(ys, pred_syn, le)
            save_json(metrics_syn, os.path.join(args.output, f"metrics_{gen_name}.json"))
            save_confusion(metrics_syn["confusion_matrix"], le.classes_, f"TabTransformer (standardized): {gen_name}",
                           os.path.join(args.output, f"cm_{gen_name}.png"))
            rows.append({"generator": gen_name, **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})

        save_summary_csv(rows, os.path.join(args.output, "final_eval_summary.csv"))
        print(f"Saved standardized TabTransformer final eval outputs to {args.output}")
    except Exception:
        import traceback
        tb = traceback.format_exc()
        err_path = os.path.join(args.output, "error_traceback.txt")
        try:
            with open(err_path, "w") as ef:
                ef.write(tb)
        except Exception:
            pass
        try:
            if rows:
                save_summary_csv(rows, os.path.join(args.output, "final_eval_summary_partial.csv"))
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
