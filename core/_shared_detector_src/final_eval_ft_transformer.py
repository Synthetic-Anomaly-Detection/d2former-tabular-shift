# -*- coding: utf-8 -*-
"""Final evaluation of FT-Transformer detector on real 30% test + each synthetic CSV.

Supports all model versions:
  - v1/v2 : original FeatureTokenizer (sequential ModuleList)
  - v3     : EfficientFeatureTokenizer (vectorised), PLRFeatureTokenizer, optional IntersampleAttention
The correct tokenizer is selected automatically from model_meta.json.
"""

import argparse
import json
import math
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
import torch.nn.functional as F
import warnings

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from detector_common import (
    preprocess_eval, compute_metrics,
    save_json, save_confusion, save_summary_csv,
    predict_torch, require_files, resolve_torch_weights,
    apply_zero_indicators, clean_df,
)


def predict_with_thresholds(model, X, thresholds, batch_size=1024, device="cpu"):
    """Run inference and apply per-class threshold offsets if provided."""
    model.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32, device=device)
            probs_list.append(F.softmax(model(xb), dim=-1).cpu().numpy())
    probs = np.vstack(probs_list)
    if thresholds is not None:
        return (probs + thresholds).argmax(axis=1)
    return probs.argmax(axis=1)


def get_probs_batch(model, X, batch_size=4096, device="cpu"):
    """Return softmax probabilities (N, C) without argmax."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32, device=device)
            out.append(F.softmax(model(xb), dim=-1).cpu().numpy())
    return np.vstack(out)


def calibrate_class_thresholds(probs, y_cal, n_classes):
    """Find additive offsets b such that argmax(probs+b) maximises balanced accuracy.

    Optimised with Nelder-Mead on the 70% train portion of real data
    (original class distribution).  Offsets should be applied ONLY to
    real-test evaluation; synthetic perclass CSVs are already balanced so
    uniform offsets (b=0) leave synthetic BA unchanged.
    """
    from scipy.optimize import minimize

    def neg_ba(b):
        preds = (probs + b).argmax(axis=1)
        recalls = []
        for c in range(n_classes):
            mask = y_cal == c
            if mask.sum() > 0:
                recalls.append(float((preds[mask] == c).mean()))
        return -np.mean(recalls) if recalls else 0.0

    ba_before = -neg_ba(np.zeros(n_classes))
    result = minimize(
        neg_ba, x0=np.zeros(n_classes), method="Nelder-Mead",
        options={"maxiter": 20000, "xatol": 1e-5, "fatol": 1e-6, "adaptive": True},
    )
    ba_after = -result.fun
    print(f"  Threshold calibration: BA {ba_before:.4f} -> {ba_after:.4f}")
    print(f"  Offsets: {result.x.round(4).tolist()}")
    return result.x


# ---------------------------------------------------------------------------
# Shared building blocks — must mirror train_ft_transformer.py exactly
# ---------------------------------------------------------------------------
class FeatureNorm(nn.Module):
    def __init__(self, n_features: int, affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.scale = nn.Parameter(torch.ones(n_features))
            self.bias  = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu  = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=self.eps)
        xn  = (x - mu) / std
        if self.affine:
            xn = xn * self.scale + self.bias
        return xn


# --- v1/v2 tokenizer (sequential ModuleList) ---
class FeatureTokenizer(nn.Module):
    def __init__(self, n_features: int, d_model: int,
                 use_feat_norm: bool = True, feat_dropout: float = 0.05):
        super().__init__()
        self.feat_norm = FeatureNorm(n_features) if use_feat_norm else nn.Identity()
        self.feat_drop = nn.Dropout(p=feat_dropout)
        self.proj = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_features)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_norm(x)
        if self.training:
            x = self.feat_drop(x)
        toks = [p(x[:, i:i+1]) for i, p in enumerate(self.proj)]
        return self.norm(torch.stack(toks, dim=1))


# --- v3 vectorised tokenizer ---
class EfficientFeatureTokenizer(nn.Module):
    """Vectorised broadcast: replaces O(n_features) Linear loop with single matmul."""
    def __init__(self, n_features: int, d_model: int,
                 use_feat_norm: bool = True, feat_dropout: float = 0.05):
        super().__init__()
        self.feat_norm = FeatureNorm(n_features) if use_feat_norm else nn.Identity()
        self.feat_drop = nn.Dropout(p=feat_dropout)
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias   = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_norm(x)
        if self.training:
            x = self.feat_drop(x)
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        return self.norm(tokens)


# --- v4 QPL tokenizer ---
class QPLFeatureTokenizer(nn.Module):
    """Quantile Piecewise Linear tokenizer (mirror of train_ft_transformer.py)."""
    def __init__(self, n_features: int, d_model: int, n_bins: int = 32,
                 feat_dropout: float = 0.05):
        super().__init__()
        self.n_bins = n_bins
        self.W = nn.Parameter(torch.empty(n_features, n_bins, d_model))
        self.b = nn.Parameter(torch.zeros(n_features, d_model))
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        self.register_buffer('boundaries', torch.zeros(n_features, n_bins + 1))
        self.feat_drop = nn.Dropout(p=feat_dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = self.boundaries[:, :-1].unsqueeze(0)
        R = self.boundaries[:, 1:].unsqueeze(0)
        x_exp = x.unsqueeze(-1)
        below  = (R <= x_exp).float()
        in_bin = ((x_exp >= L) & (x_exp < R)).float()
        frac   = ((x_exp - L) / (R - L).clamp(min=1e-8)).clamp(0., 1.)
        v = below + in_bin * frac
        tokens = torch.einsum('bft,ftd->bfd', v, self.W) + self.b.unsqueeze(0)
        return self.norm(tokens)


# --- v3 PLR tokenizer ---
class PLRFeatureTokenizer(nn.Module):
    """Periodic + Linear + ReLU embeddings (Gorishniy NeurIPS 2022)."""
    def __init__(self, n_features: int, d_model: int, n_frequencies: int = 16,
                 use_feat_norm: bool = True, feat_dropout: float = 0.05):
        super().__init__()
        self.feat_norm = FeatureNorm(n_features) if use_feat_norm else nn.Identity()
        self.feat_drop = nn.Dropout(p=feat_dropout)
        self.log_freqs = nn.Parameter(torch.randn(n_features, n_frequencies) * 0.1)
        self.linear    = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_model))
        self.bias      = nn.Parameter(torch.zeros(n_features, d_model))
        nn.init.kaiming_uniform_(self.linear, a=math.sqrt(5))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_norm(x)
        if self.training:
            x = self.feat_drop(x)
        freqs   = F.softplus(self.log_freqs)
        angles  = 2.0 * math.pi * x.unsqueeze(-1) * freqs.unsqueeze(0)
        periodic = torch.cat([angles.sin(), angles.cos()], dim=-1)
        tokens  = torch.einsum('bfk,fkd->bfd', periodic, self.linear) + self.bias.unsqueeze(0)
        return self.norm(F.relu(tokens))


# --- DAFT-Gate ---
class DAFTGate(nn.Module):
    """Distribution-Aware Feature Token Gating — must mirror train_ft_transformer.py."""

    def __init__(self, d_model: int, reduction: int = 8):
        super().__init__()
        r = max(4, d_model // reduction)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2, r),
            nn.ReLU(),
            nn.Linear(r, 1),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        mu    = H.mean(dim=-1, keepdim=True)
        sigma = H.std(dim=-1, keepdim=True).clamp(min=1e-6)
        stats = torch.cat([mu, sigma], dim=-1)
        gate  = torch.sigmoid(self.gate_mlp(stats))
        return self.norm(gate * H)


# --- v3 intersample attention ---
class IntersampleAttentionBlock(nn.Module):
    """SAINT-style cross-batch attention; no-op at inference with B=1."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=False)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        if B == 1:
            return x
        xT = x.permute(1, 0, 2)                              # (L, B, d)
        attn_out, _ = self.attn(self.norm1(xT), self.norm1(xT), self.norm1(xT))
        xT = xT + attn_out
        xT = xT + self.ffn(self.norm2(xT))
        return xT.permute(1, 0, 2)


class PrototypicalHead(nn.Module):
    def __init__(self, d_model: int, n_classes: int, temperature: float = 0.07):
        super().__init__()
        self.norm       = nn.LayerNorm(d_model)
        self.prototypes = nn.Parameter(torch.randn(n_classes, d_model) * 0.02)
        self.temperature = temperature

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.norm(cls_token), dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        return (z @ p.T) / self.temperature


class TokenStatsPool(nn.Module):
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        content = tokens[:, 1:]
        mean = content.mean(dim=1)
        max_ = content.max(dim=1).values
        std = content.std(dim=1).clamp(min=1e-6)
        return torch.cat([mean, max_, std], dim=-1)


class AttentivePool(nn.Module):
    def __init__(self, d_model: int, hidden: int = None):
        super().__init__()
        if hidden is None:
            hidden = max(32, d_model // 2)
        self.scorer = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        content = tokens[:, 1:]
        scores = self.scorer(content).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (weights * content).sum(dim=1)
        return pooled


class FTTransformer(nn.Module):
    """FT-Transformer with backward-compatible multi-version tokenizer support."""

    def __init__(self, n_features, n_classes, d_model=128, n_heads=8, n_layers=4,
                 d_ff=256, dropout=0.1, use_feat_norm=True, feat_dropout=0.05,
                 use_proto=False, use_pooled_head=False, pool_type="stats",
                 tokenizer: str = "original", n_plr_freqs: int = 16,
                 n_qpl_bins: int = 32,
                 use_intersample_attn: bool = False,
                 use_daft_gate: bool = False):
        super().__init__()
        self.use_pooled_head = use_pooled_head
        self.pool_type = pool_type

        # Select tokenizer based on version
        tok = tokenizer.lower()
        if tok == "efficient":
            self.tokenizer = EfficientFeatureTokenizer(
                n_features, d_model, use_feat_norm=use_feat_norm, feat_dropout=feat_dropout)
        elif tok == "plr":
            self.tokenizer = PLRFeatureTokenizer(
                n_features, d_model, n_frequencies=n_plr_freqs,
                use_feat_norm=use_feat_norm, feat_dropout=feat_dropout)
        elif tok == "qpl":
            self.tokenizer = QPLFeatureTokenizer(
                n_features, d_model, n_bins=n_qpl_bins, feat_dropout=feat_dropout)
        else:  # "original" / any legacy value
            self.tokenizer = FeatureTokenizer(
                n_features, d_model, use_feat_norm=use_feat_norm, feat_dropout=feat_dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder   = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.use_daft_gate = use_daft_gate
        if use_daft_gate:
            self.daft_gate = DAFTGate(d_model)

        self.use_intersample_attn = use_intersample_attn
        if use_intersample_attn:
            self.intersample_attn = IntersampleAttentionBlock(d_model, n_heads, d_ff, dropout)

        if self.use_pooled_head:
            if self.pool_type == "attn":
                self.pool = AttentivePool(d_model)
                pooled_dim = d_model
            else:
                self.pool = TokenStatsPool()
                pooled_dim = d_model * 3
            fusion_in = d_model + pooled_dim
            self.fusion = nn.Sequential(
                nn.LayerNorm(fusion_in),
                nn.Linear(fusion_in, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if use_proto:
            self.head = PrototypicalHead(d_model, n_classes)
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, n_classes),
            )

    def forward(self, x):
        t   = self.tokenizer(x)
        if self.use_daft_gate:
            t = self.daft_gate(t)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        t   = torch.cat([cls, t], dim=1)
        t   = self.encoder(t)
        if self.use_intersample_attn:
            t = self.intersample_attn(t)
        if self.use_pooled_head:
            pooled = self.pool(t)
            cls = self.fusion(torch.cat([t[:, 0], pooled], dim=-1))
        else:
            cls = t[:, 0]
        return self.head(cls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--real", required=True)
    parser.add_argument("--synthetic", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--max_real_rows", type=int, default=None)
    parser.add_argument("--max_syn_rows", type=int, default=None,
                        help="Cap synthetic CSV rows (avoids OOM on huge files like CIC ctgan 10M).")
    parser.add_argument("--clip_nonneg", action="store_true", default=False,
                        help="Clip synthetic features to [0, inf) before scaling. "
                             "Corrects physically-invalid negative values from some generators.")
    parser.add_argument("--calibrate_real", action="store_true", default=False,
                        help="Fit per-class probability offsets on the 70%% train portion of "
                             "real data to maximise real-test balanced accuracy. Offsets are "
                             "applied only to real-test predictions; synthetic CSVs use the "
                             "original thresholds (if any).  Saves thresholds_real_calibrated.npy "
                             "to --output directory.")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_files([args.real, *args.synthetic], description="final evaluation input data")

    feature_names = joblib.load(os.path.join(args.model_dir, "feature_names.pkl"))
    scaler = joblib.load(os.path.join(args.model_dir, "scaler.pkl"))
    classes = joblib.load(os.path.join(args.model_dir, "classes.pkl"))
    with open(os.path.join(args.model_dir, "model_meta.json")) as f:
        model_meta = json.load(f)
    with open(os.path.join(args.model_dir, "split_info.json")) as f:
        meta = json.load(f)
    seed = int(meta["seed"])

    # ── Zero-indicator mask (v4d+) ───────────────────────────────────────────
    # If the model was trained with --add_zero_indicators, the actual feature
    # dimension is len(feature_names) + n_zero_inflated_cols.  Load the mask
    # so we can (a) build the model with the correct n_features and (b) apply
    # the same augmentation to both real-test and synthetic data at eval time.
    zi_mask = None
    zi_mask_path = os.path.join(args.model_dir, "zero_indicator_mask.pkl")
    if os.path.exists(zi_mask_path):
        zi_mask = joblib.load(zi_mask_path)
        n_zi = int(zi_mask.sum())
        print(f"Loaded zero-indicator mask: {n_zi} binary columns appended to features")
    else:
        n_zi = 0

    n_features_model = len(feature_names) + n_zi

    # Backward-compatible defaults:
    # Old models (v1/v2) lack robustness and tokenizer keys → use originals.
    use_feat_norm       = model_meta.get("use_feat_norm",       False)
    feat_dropout        = model_meta.get("feat_dropout",        0.0)
    use_proto           = model_meta.get("use_proto",           False)
    use_pooled_head     = model_meta.get("use_pooled_head",     False)
    pool_type           = model_meta.get("pool_type",           "stats")
    # v3/v4 keys (default to "original" so old weights load unchanged)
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
    # QPL: boundaries are stored in state_dict as a buffer (loaded above).
    # Optionally also load from explicit file if present (redundant but safe).
    if tokenizer_type == "qpl":
        qpl_path = os.path.join(args.model_dir, "qpl_boundaries.pt")
        if os.path.exists(qpl_path):
            model.tokenizer.boundaries = torch.load(qpl_path, map_location=device)
            print(f"Loaded QPL boundaries from {qpl_path}")
    model = model.to(device)

    # Load calibrated thresholds if saved during training (v6+)
    thresholds_path = os.path.join(args.model_dir, "thresholds.npy")
    thresholds = np.load(thresholds_path) if os.path.exists(thresholds_path) else None
    if thresholds is not None:
        print(f"Loaded calibrated thresholds: {thresholds.round(4).tolist()}")

    # ── Per-class threshold calibration for real eval ───────────────────────
    # When --calibrate_real is set, fit additive offsets on the 70% train
    # portion of the real CSV (original class distribution) so that real-test
    # BA improves without touching synthetic eval.
    real_thresholds = thresholds  # default: use saved global thresholds (or None)
    if args.calibrate_real:
        print("=== Calibrating per-class real thresholds from 70% train portion ===")
        cal_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_real_rows)
        xr_df, yr_raw, _ = clean_df(cal_df, label_override=args.label_col)

        le_cal = LabelEncoder()
        le_cal.fit(list(classes))
        known = set(str(c) for c in classes)
        yr_str = yr_raw.astype(str).map(lambda v: v if v in known else str(classes[0]))
        y_cal_all = le_cal.transform(yr_str)

        Xr_cal = xr_df[feature_names].values

        try:
            X_cal, _, y_cal, _ = train_test_split(
                Xr_cal, y_cal_all, test_size=0.3, stratify=y_cal_all, random_state=seed
            )
        except ValueError:
            X_cal, _, y_cal, _ = train_test_split(
                Xr_cal, y_cal_all, test_size=0.3, random_state=seed
            )

        # Subsample to 300K for efficiency
        rng = np.random.RandomState(seed)
        if len(X_cal) > 300000:
            idx = rng.choice(len(X_cal), 300000, replace=False)
            X_cal = X_cal[idx]
            y_cal = y_cal[idx]

        X_cal_s = scaler.transform(X_cal).astype(np.float32)
        if zi_mask is not None:
            X_cal_s = apply_zero_indicators(X_cal_s, zi_mask)

        cls_counts = dict(zip(*np.unique(y_cal, return_counts=True)))
        print(f"  Calibration set: {len(X_cal_s):,} rows  class counts: {cls_counts}")
        probs_cal = get_probs_batch(model, X_cal_s, batch_size=4096, device=device)
        real_thresholds = calibrate_class_thresholds(probs_cal, y_cal, len(classes))
        np.save(os.path.join(args.output, "thresholds_real_calibrated.npy"), real_thresholds)

    real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_real_rows)
    rows = []
    real_done = False

    for syn_path in args.synthetic:
        syn_df = pd.read_csv(syn_path, low_memory=False, on_bad_lines="skip",
                             nrows=args.max_syn_rows)
        X_test, y_test, Xs, ys, le = preprocess_eval(
            real_df, syn_df, feature_names, scaler, classes, seed=seed, label_col_override=args.label_col,
            clip_nonneg=args.clip_nonneg
        )

        # Apply zero-indicator augmentation (v4d+) — must match training
        if zi_mask is not None:
            X_test = apply_zero_indicators(X_test, zi_mask)
            Xs     = apply_zero_indicators(Xs,     zi_mask)

        pred_real = predict_with_thresholds(model, X_test, real_thresholds, batch_size=1024, device=device)
        pred_syn  = predict_with_thresholds(model, Xs,     thresholds,      batch_size=1024, device=device)

        if not real_done:
            metrics_real = compute_metrics(y_test, pred_real, le)
            save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
            save_confusion(metrics_real["confusion_matrix"], le.classes_, "FT-Transformer: Real 30% test",
                           os.path.join(args.output, "cm_real.png"))
            rows.append({"generator": "REAL_TEST_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})
            real_done = True

        gen_name = os.path.splitext(os.path.basename(syn_path))[0]
        metrics_syn = compute_metrics(ys, pred_syn, le)
        save_json(metrics_syn, os.path.join(args.output, f"metrics_{gen_name}.json"))
        save_confusion(metrics_syn["confusion_matrix"], le.classes_, f"FT-Transformer: {gen_name}",
                       os.path.join(args.output, f"cm_{gen_name}.png"))
        rows.append({"generator": gen_name, **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})

    save_summary_csv(rows, os.path.join(args.output, "final_eval_summary.csv"))
    print(f"Saved FT-Transformer final eval outputs to {args.output}")


if __name__ == "__main__":
    main()
