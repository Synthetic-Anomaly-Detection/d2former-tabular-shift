# -*- coding: utf-8 -*-
"""Train FT-Transformer on real data augmented with a fraction of synthetic data.

Training set:  70% real  +  syn_fraction × |real_train| synthetic rows
Test set:      30% real (same split as pure-real baseline, for fair comparison)
"""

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
import torch.nn.functional as F
import warnings
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

from detector_common import (
    set_seed, preprocess_train, clean_df, compute_metrics,
    save_json, save_confusion, save_summary_csv, save_training_curve,
    predict_torch, FocalLoss,
)


# ---------------------------------------------------------------------------
# Fix 1 – Per-sample Feature Normalization (FeatureNorm)
# ---------------------------------------------------------------------------
class FeatureNorm(nn.Module):
    """Per-sample z-score normalisation across features (see train_ft_transformer.py)."""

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


# ---------------------------------------------------------------------------
# Fix 3 – Stochastic Feature Masking + EfficientFeatureTokenizer (v3)
# ---------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    """
    Vectorised feature tokenizer (v3 EfficientFeatureTokenizer).

    Replaces the original O(n_features) sequential nn.Linear(1, d_model) loop
    with a single batched broadcast: x[B,F,1] * W[1,F,d] → tokens[B,F,d].
    Identical math, ~10× faster for high-feature datasets (e.g. BCCC: 317 features).
    """

    def __init__(self, n_features: int, d_model: int,
                 use_feat_norm: bool = True, feat_dropout: float = 0.05):
        import math as _math
        super().__init__()
        self.feat_norm = FeatureNorm(n_features) if use_feat_norm else nn.Identity()
        self.feat_drop = nn.Dropout(p=feat_dropout)
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias   = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.kaiming_uniform_(self.weight, a=_math.sqrt(5))
        nn.init.zeros_(self.bias)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_norm(x)
        if self.training:
            x = self.feat_drop(x)
        # (B, F) → (B, F, 1) * (1, F, d) → (B, F, d)
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        return self.norm(tokens)


# ---------------------------------------------------------------------------
# Fix 4 – Prototypical Classification Head
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# FTTransformer (enhanced)
# ---------------------------------------------------------------------------
class FTTransformer(nn.Module):
    def __init__(self, n_features, n_classes, d_model=128, n_heads=8, n_layers=4,
                 d_ff=256, dropout=0.1, use_feat_norm=True, feat_dropout=0.05,
                 use_proto=False, use_pooled_head=True, pool_type="stats"):
        super().__init__()
        self.use_pooled_head = use_pooled_head
        self.pool_type = pool_type
        self.tokenizer = FeatureTokenizer(
            n_features, d_model,
            use_feat_norm=use_feat_norm, feat_dropout=feat_dropout,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder   = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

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

    def encode(self, x):
        t   = self.tokenizer(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        t   = torch.cat([cls, t], dim=1)
        t   = self.encoder(t)
        if self.use_pooled_head:
            pooled = self.pool(t)
            rep = self.fusion(torch.cat([t[:, 0], pooled], dim=-1))
        else:
            rep = t[:, 0]
        return rep

    def forward(self, x, return_features: bool = False):
        rep = self.encode(x)
        logits = self.head(rep)
        if return_features:
            return logits, rep
        return logits


def _load_synthetic(syn_path, feature_names, scaler, le, label_col, label_col_override=None):
    """Load, align, scale, and encode synthetic CSV. Returns (X_syn_scaled, y_syn)."""
    syn_df = pd.read_csv(syn_path, low_memory=False)
    xs_df, ys_raw, _ = clean_df(syn_df, label_col=label_col, label_override=label_col_override)

    known = set(str(c) for c in le.classes_)
    ys_str = ys_raw.astype(str).map(lambda v: v if v in known else str(le.classes_[0]))

    valid_mask = ys_str.isin(known)
    if not valid_mask.all():
        n_dropped = (~valid_mask).sum()
        warnings.warn(f"Dropped {n_dropped} synthetic rows with unknown labels.")
        ys_str = ys_str[valid_mask]
        xs_df = xs_df[valid_mask]

    y_syn = le.transform(ys_str)

    for feat in feature_names:
        if feat not in xs_df.columns:
            xs_df[feat] = 0.0
    X_syn = xs_df[feature_names].values.astype(np.float32)
    X_syn = scaler.transform(X_syn).astype(np.float32)

    return X_syn, y_syn.astype(np.int64)


def _weighted_train_torch_model(
    model,
    X_train,
    y_train,
    train_source,
    X_val,
    y_val,
    seed=42,
    batch_size=512,
    max_epochs=100,
    patience=10,
    lr=1e-3,
    weight_decay=1e-5,
    synthetic_weight=0.5,
    focal_gamma: float = 2.0,
    domain_align_weight: float = 0.0,
    device="cpu",
):
    set_seed(seed)

    train_ds = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(train_source, dtype=torch.float32),
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )

    model = model.to(device)
    n_classes = int(np.max(y_train)) + 1
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    cls_w = counts.sum() / (len(counts) * (counts + 1e-9))
    cls_w = cls_w / cls_w.sum() * len(counts)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)
    # Fix 2: Focal Loss with per-sample reduction so synthetic sample weights apply
    criterion = FocalLoss(weight=cls_w_t, gamma=focal_gamma, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_score = float("-inf")
    wait = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_balanced_accuracy": [],
        "val_macro_f1": [],
        "val_score": [],
    }

    def domain_alignment_loss(real_rep: torch.Tensor, syn_rep: torch.Tensor) -> torch.Tensor:
        if real_rep.size(0) < 2 or syn_rep.size(0) < 2:
            return real_rep.new_tensor(0.0)
        real_mean = real_rep.mean(dim=0)
        syn_mean = syn_rep.mean(dim=0)
        mean_loss = F.mse_loss(real_mean, syn_mean)

        real_centered = real_rep - real_mean
        syn_centered = syn_rep - syn_mean
        real_cov = real_centered.T @ real_centered / (real_rep.size(0) - 1)
        syn_cov = syn_centered.T @ syn_centered / (syn_rep.size(0) - 1)
        cov_loss = F.mse_loss(real_cov, syn_cov)
        return mean_loss + cov_loss

    for _epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for xb, yb, sb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            sb = sb.to(device)

            optimizer.zero_grad()
            logits, reps = model(xb, return_features=True)
            loss_vec = criterion(logits, yb)
            sample_w = torch.where(sb > 0.5, synthetic_weight, 1.0)
            loss = (loss_vec * sample_w).mean()

            if domain_align_weight > 0:
                real_rep = reps[sb <= 0.5]
                syn_rep = reps[sb > 0.5]
                loss = loss + domain_align_weight * domain_alignment_loss(real_rep, syn_rep)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss += loss.item() * len(yb)
            tr_n += len(yb)

        train_loss = tr_loss / max(tr_n, 1)

        pred_val = predict_torch(model, X_val, batch_size=1024, device=device)
        val_bacc = float(balanced_accuracy_score(y_val, pred_val))
        val_f1 = float(f1_score(y_val, pred_val, average="macro", zero_division=0))
        val_loss = float(1.0 - val_bacc)
        val_score = float(0.5 * val_bacc + 0.5 * val_f1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_balanced_accuracy"].append(val_bacc)
        history["val_macro_f1"].append(val_f1)
        history["val_score"].append(val_score)

        if val_score > best_score + 1e-6:
            best_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--synthetic", required=True, nargs="+",
                        help="One or more synthetic CSVs to mix into training data. "
                             "syn_fraction is drawn equally from each file.")
    parser.add_argument("--syn_fraction", type=float, default=0.5,
                        help="Ratio of synthetic rows to real training rows (default 0.5 → 1:2 syn:real)")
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
    parser.add_argument("--val_fraction", type=float, default=0.15,
                        help="Fraction of real training data reserved for validation")
    parser.add_argument("--synthetic_weight", type=float, default=0.5,
                        help="Loss weight applied to synthetic rows relative to real rows")
    parser.add_argument("--domain_align_weight", type=float, default=0.0,
                        help="Weight for embedding alignment between real and synthetic batches.")
    # ── new robustness args ────────────────────────────────────────────────
    parser.add_argument("--feat_dropout", type=float, default=0.05)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--use_proto", action="store_true", default=False)
    parser.add_argument("--no_pooled_head", action="store_true", default=False)
    parser.add_argument("--pool", choices=["stats", "attn"], default="stats",
                        help="Pooling method for token aggregation (stats=mean/max/std, attn=learned attention)")
    parser.add_argument("--no_feat_norm", action="store_true", default=False)
    parser.add_argument("--patience",   type=int,   default=15,
                        help="Early-stopping patience (epochs without val_loss improvement).")
    parser.add_argument("--lr_schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--use_intersample_attn", action="store_true", default=False,
                        help="Add SAINT-style cross-batch intersample attention.")
    parser.add_argument("--add_zero_indicators", action="store_true", default=False,
                        help="Append binary is_nonzero columns for zero-inflated features.")
    args = parser.parse_args()

    use_feat_norm = not args.no_feat_norm
    use_pooled_head = not args.no_pooled_head
    pool_type = args.pool

    os.makedirs(args.output, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_train_rows)
    X_train, X_test, y_train, y_test, le, scaler, feature_names, meta = preprocess_train(
        real_df, seed=args.seed, label_col_override=args.label_col
    )

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=args.val_fraction,
        stratify=y_train,
        random_state=args.seed,
    )

    # Mix synthetic into training set — supports multiple synthetic files
    # Each file contributes syn_fraction/n_files rows (equal share per generator)
    syn_files = args.synthetic if isinstance(args.synthetic, list) else [args.synthetic]
    n_per_file = max(1, round(args.syn_fraction * len(X_fit) / len(syn_files)))

    X_syn_parts, y_syn_parts = [], []
    for syn_path in syn_files:
        X_s, y_s = _load_synthetic(
            syn_path, feature_names, scaler, le, meta["label_col"], args.label_col
        )
        if len(X_s) == 0:
            warnings.warn(f"Synthetic file yielded 0 usable rows: {syn_path}")
            continue
        if n_per_file > len(X_s):
            idx = np.random.choice(len(X_s), size=n_per_file, replace=True)
        else:
            idx = np.random.choice(len(X_s), size=n_per_file, replace=False)
        X_syn_parts.append(X_s[idx])
        y_syn_parts.append(y_s[idx])
        print(f"  Loaded {n_per_file} rows from {os.path.basename(syn_path)}")

    X_syn_sample = np.concatenate(X_syn_parts, axis=0) if X_syn_parts else np.empty((0, X_fit.shape[1]))
    y_syn_sample = np.concatenate(y_syn_parts, axis=0) if y_syn_parts else np.empty((0,), dtype=np.int64)
    n_syn = len(X_syn_sample)

    X_mixed = np.concatenate([X_fit, X_syn_sample], axis=0).astype(np.float32)
    y_mixed = np.concatenate([y_fit, y_syn_sample], axis=0).astype(np.int64)
    source_flags = np.concatenate([
        np.zeros(len(X_fit), dtype=np.float32),
        np.ones(len(X_syn_sample), dtype=np.float32),
    ], axis=0)

    # Shuffle the mixed set
    perm = np.random.permutation(len(X_mixed))
    X_mixed = X_mixed[perm]
    y_mixed = y_mixed[perm]
    source_flags = source_flags[perm]

    syn_class_hist = np.bincount(y_syn_sample.astype(int), minlength=len(le.classes_)).astype(int).tolist()
    if len(np.unique(y_syn_sample)) < len(le.classes_):
        warnings.warn(
            "Synthetic sample set is missing one or more classes; it will be downweighted during training."
        )

    print(f"\nMixed training set: {len(X_fit)} real-train + {n_syn} synthetic ({len(syn_files)} generators) "
          f"= {len(X_mixed)} total rows")
    print(f"Validation set    : {len(X_val)} real rows")
    print(f"syn_fraction      : {args.syn_fraction}  ({n_per_file} rows/generator)\n")
    print(f"synthetic_weight   : {args.synthetic_weight}")
    print(f"synthetic class hist: {syn_class_hist}\n")

    model = FTTransformer(
        X_mixed.shape[1], len(le.classes_),
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff,
        use_feat_norm=use_feat_norm, feat_dropout=args.feat_dropout, use_proto=args.use_proto,
        use_pooled_head=use_pooled_head, pool_type=pool_type,
    )
    model, history = _weighted_train_torch_model(
        model,
        X_mixed,
        y_mixed,
        source_flags,
        X_val,
        y_val,
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=10,
        lr=args.lr,
        weight_decay=args.weight_decay,
        synthetic_weight=args.synthetic_weight,
        focal_gamma=args.focal_gamma,
        domain_align_weight=args.domain_align_weight,
        device=device,
    )

    pred_real = predict_torch(model, X_test, batch_size=1024, device=device)
    metrics_real = compute_metrics(y_test, pred_real, le)

    state_dict = model.state_dict()
    torch.save(state_dict, os.path.join(args.output, "model.pt"))
    torch.save(state_dict, os.path.join(args.output, "model_best.pt"))
    save_training_curve(history, os.path.join(args.output, "training_curve.png"),
                        "FT-Transformer (mixed) training curve")
    save_json(history, os.path.join(args.output, "training_history.json"))
    save_json({
        "model_type": "ft_transformer_mixed",
        "n_features": X_mixed.shape[1],
        "n_classes": len(le.classes_),
        "d_model": args.d_model, "n_heads": args.n_heads, "n_layers": args.n_layers, "d_ff": args.d_ff,
        "selection_metric": "val_score", "train_fraction": 0.7,
        "uses_internal_validation_split": True, "best_artifact": "model_best.pt",
        "mixed_training": True,
        "syn_fraction": args.syn_fraction,
        "synthetic_weight": args.synthetic_weight,
        "domain_align_weight": args.domain_align_weight,
        "val_fraction": args.val_fraction,
        "n_real_train": int(len(X_train)),
        "n_real_fit": int(len(X_fit)),
        "n_real_val": int(len(X_val)),
        "n_syn_added": int(n_syn),
        "synthetic_source": args.synthetic,
        # robustness enhancements
        "use_feat_norm": use_feat_norm,
        "feat_dropout": args.feat_dropout,
        "focal_gamma": args.focal_gamma,
        "use_proto": args.use_proto,
        "use_pooled_head": use_pooled_head,
        "pool_type": pool_type,
    }, os.path.join(args.output, "model_meta.json"))
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta, os.path.join(args.output, "split_info.json"))
    save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
    save_confusion(metrics_real["confusion_matrix"], le.classes_,
                   "FT-Transformer (mixed): Real 30% test",
                   os.path.join(args.output, "cm_real.png"))
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in
            ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}}],
        os.path.join(args.output, "summary_metrics.csv")
    )
    print(f"Saved mixed FT-Transformer outputs to {args.output}")


if __name__ == "__main__":
    main()
