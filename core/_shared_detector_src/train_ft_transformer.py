# -*- coding: utf-8 -*-
"""Train FT-Transformer detector on real data only (70% train / 30% test split).

Architecture optimisations added in v3 (2025-05):
  • EfficientFeatureTokenizer  – replaces the O(n_features) sequential Linear loop
    with a single vectorised broadcast operation → same math, one GPU kernel.
    Fixes BCCC training bottleneck (317 features × sequential ops ≈ 7.5 h → < 1 h).
  • PLR Numerical Embeddings   – Periodic + Linear + ReLU tokenisation following
    Gorishniy et al., "On Embeddings for Numerical Features in Tabular Deep
    Learning", NeurIPS 2022.  --tokenizer plr  to enable.
  • Intersample Attention       – SAINT-style cross-batch attention block inserted
    after the feature-wise transformer (Somepalli et al., 2021).
    --use_intersample_attn  to enable.
  • MixUp training              – feature-space linear interpolation of (x, y) pairs
    with soft cross-entropy.  --mixup_alpha 0.2  to enable.
  • Internal Validation Split   – 10% of training data reserved for true val-loss
    early stopping (previously early-stopped on train loss only).
    --val_fraction 0.1  (default) or 0.0 to disable.
  • Label Smoothing             – --label_smoothing 0.05
  • Cosine LR Schedule          – --lr_schedule cosine
  • Cosine Warm Restarts        – --lr_schedule warmrestart (T0=60, Tmult=2)
  • SWA                         – --swa_start N  (start weight-averaging from epoch N)
"""

import argparse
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

from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split as sk_split
from scipy.optimize import minimize

from detector_common import (
    set_seed, preprocess_train, compute_metrics,
    save_json, save_confusion, save_summary_csv, save_training_curve,
    predict_torch, FocalLoss, make_loader,
    compute_zero_indicator_mask, apply_zero_indicators,
)


# ===========================================================================
# Fix 1 – Per-sample Feature Normalization (FeatureNorm)
# ===========================================================================
class FeatureNorm(nn.Module):
    """
    Per-sample (instance-level) normalisation across the feature dimension.

    Removes absolute-scale and offset variation between real and synthetic
    samples — a key source of distribution shift in tabular detectors trained
    on MinMax-scaled real data.
    """

    def __init__(self, n_features: int, affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.scale = nn.Parameter(torch.ones(n_features))
            self.bias  = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, F)
        mu  = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=self.eps)
        xn  = (x - mu) / std
        if self.affine:
            xn = xn * self.scale + self.bias
        return xn


# ===========================================================================
# v3 – Efficient (vectorised) Feature Tokenizer
# ===========================================================================
class EfficientFeatureTokenizer(nn.Module):
    """
    Projects each scalar feature into a d_model-dimensional token using a
    *single* batched broadcast operation instead of n_features sequential
    nn.Linear(1, d_model) calls.

    Math is identical to the original FeatureTokenizer:
        token_i = x_i * weight_i + bias_i
    but is executed as one GPU kernel:
        tokens = x.unsqueeze(-1) * weight.unsqueeze(0) + bias.unsqueeze(0)
    i.e., x:[B,F,1] * weight:[1,F,d] → [B,F,d].

    Speed-up on BCCC (317 features): ~10× vs. the Python loop.
    """

    def __init__(self, n_features: int, d_model: int,
                 use_feat_norm: bool = True, feat_dropout: float = 0.05):
        super().__init__()
        self.feat_norm = FeatureNorm(n_features) if use_feat_norm else nn.Identity()
        self.feat_drop = nn.Dropout(p=feat_dropout)
        # Stacked per-feature weights – equivalent to n_features * Linear(1, d_model)
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias   = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, F)
        x = self.feat_norm(x)
        if self.training:
            x = self.feat_drop(x)
        # (B,F) → (B,F,1) * (1,F,d) → (B,F,d)
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        return self.norm(tokens)


# ===========================================================================
# v3 – PLR Periodic Numerical Embeddings
# ===========================================================================
class PLRFeatureTokenizer(nn.Module):
    """
    Periodic + Linear + ReLU tokenisation for numerical tabular features.

    Reference: Gorishniy et al., "On Embeddings for Numerical Features in
    Tabular Deep Learning", NeurIPS 2022 (arXiv 2203.05556).

    Each scalar x_i is first encoded via sinusoidal projections at K learned
    frequencies:
        periodic_i = [sin(2π f_k x_i), cos(2π f_k x_i)]  k=1..K  →  R^{2K}
    Then projected to d_model via a learned linear + ReLU:
        token_i = ReLU(W_i @ periodic_i + b_i)

    The sinusoidal encoding captures non-linear relationships in the feature
    values that a simple linear projection misses, significantly improving
    accuracy on heterogeneous tabular datasets.

    The entire operation is vectorised: no Python loops.
    """

    def __init__(self, n_features: int, d_model: int, n_frequencies: int = 16,
                 use_feat_norm: bool = True, feat_dropout: float = 0.05):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.feat_norm = FeatureNorm(n_features) if use_feat_norm else nn.Identity()
        self.feat_drop = nn.Dropout(p=feat_dropout)
        # Learned frequencies: each feature gets its own K frequencies
        self.log_freqs = nn.Parameter(torch.randn(n_features, n_frequencies) * 0.1)
        # Linear projection from periodic space (2K) → d_model
        self.linear = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_model))
        self.bias   = nn.Parameter(torch.zeros(n_features, d_model))
        nn.init.kaiming_uniform_(self.linear, a=math.sqrt(5))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, F)
        x = self.feat_norm(x)
        if self.training:
            x = self.feat_drop(x)
        # Frequencies: scale via softplus to keep positive and stable
        freqs = F.softplus(self.log_freqs)  # (F, K), positive
        # Periodic features: x is (B,F), freqs (F,K) → (B,F,K)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * freqs.unsqueeze(0)
        periodic = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, F, 2K)
        # Project: (B,F,2K) × (F,2K,d) → (B,F,d)
        tokens = torch.einsum('bfk,fkd->bfd', periodic, self.linear) + self.bias.unsqueeze(0)
        tokens = F.relu(tokens)
        return self.norm(tokens)


# ===========================================================================
# v4 – Quantile Piecewise Linear (QPL) Tokenizer
# ===========================================================================
class QPLFeatureTokenizer(nn.Module):
    """
    Quantile Piecewise Linear (QPL) tokenizer – Gorishniy et al., NeurIPS 2022.

    Motivation (BCCC):  Many features are zero-inflated — 60-90% of Attack/Suspicious
    rows have exactly x=0.  A linear tokenizer maps all zeros to the same embedding
    vector (w·0 + b = b), losing discriminative power.  QPL divides the training
    range into T quantile bins; collapsed bins at x=0 act as a natural binary
    "is_nonzero" indicator — exactly the split XGBoost finds at x=0.

    Encoding per feature i:
        v[k] = 1.0              if bin k is fully below x  (R_k ≤ x)
        v[k] = (x-L_k)/(R_k-L_k)  if x is in bin k        (L_k ≤ x < R_k)
        v[k] = 0.0              if bin k is fully above x  (x < L_k)
    Token: W_i @ v + b_i   (W_i ∈ R^{T×d})

    boundaries (buffer, [n_features, n_bins+1]): computed from X_train via
        set_boundaries(X_train) during training, then saved as qpl_boundaries.pt.
    """

    def __init__(self, n_features: int, d_model: int, n_bins: int = 32,
                 feat_dropout: float = 0.05):
        super().__init__()
        self.n_bins = n_bins
        # W: [n_features, n_bins, d_model]
        self.W = nn.Parameter(torch.empty(n_features, n_bins, d_model))
        self.b = nn.Parameter(torch.zeros(n_features, d_model))
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        # boundaries set from training data; [n_features, n_bins+1]
        self.register_buffer('boundaries', torch.zeros(n_features, n_bins + 1))
        self.feat_drop = nn.Dropout(p=feat_dropout)
        self.norm = nn.LayerNorm(d_model)

    @torch.no_grad()
    def set_boundaries(self, X_train: np.ndarray):
        """Compute and store quantile bin boundaries from training data."""
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        # bounds: [n_bins+1, n_features] → [n_features, n_bins+1]
        bounds = np.quantile(X_train, quantiles, axis=0).T.astype(np.float32)
        # Ensure strictly increasing: add tiny eps where tied
        for i in range(bounds.shape[0]):
            for k in range(1, bounds.shape[1]):
                if bounds[i, k] <= bounds[i, k - 1]:
                    bounds[i, k] = bounds[i, k - 1] + 1e-8
        self.boundaries = torch.tensor(bounds, dtype=torch.float32,
                                       device=self.W.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, F)
        if self.training:
            x = self.feat_drop(x)
        # boundaries: [F, T+1] (on same device)
        L = self.boundaries[:, :-1].unsqueeze(0)   # [1, F, T]
        R = self.boundaries[:, 1:].unsqueeze(0)    # [1, F, T]
        x_exp = x.unsqueeze(-1)                    # [B, F, 1]

        below  = (R <= x_exp).float()              # [B, F, T]  bins fully below
        in_bin = ((x_exp >= L) & (x_exp < R)).float()          # [B, F, T]
        frac   = ((x_exp - L) / (R - L).clamp(min=1e-8)).clamp(0., 1.)  # [B, F, T]

        v = below + in_bin * frac                  # QPL encoding [B, F, T]
        tokens = torch.einsum('bft,ftd->bfd', v, self.W) + self.b.unsqueeze(0)
        return self.norm(tokens)


# ===========================================================================
# DAFT-Gate – Distribution-Aware Feature Token Gating
# ===========================================================================
class DAFTGate(nn.Module):
    """
    Distribution-Aware Feature Token Gating (DAFT-Gate).

    Placed between the feature tokenizer and transformer encoder.  For each
    feature token h_f ∈ R^d, estimates reliability under distribution shift by
    computing two per-token statistics:
      mu_f    = mean(h_f)   — mean activation (signal strength)
      sigma_f = std(h_f)    — intra-token variability (instability indicator)

    A 2→r→1 MLP maps [mu_f, sigma_f] to a scalar gate in (0, 1):
      gate_f = sigmoid(MLP([mu_f, sigma_f]))

    The gate suppresses tokens whose statistics are anomalous before the
    self-attention sees them, emphasising robust traffic indicators.

    Ref: motivated by SE-Net (Hu et al., CVPR 2018) but operates on per-token
    statistics rather than a global channel squeeze.
    """

    def __init__(self, d_model: int, reduction: int = 8):
        super().__init__()
        r = max(4, d_model // reduction)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2, r),
            nn.ReLU(),
            nn.Linear(r, 1),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: torch.Tensor) -> torch.Tensor:   # H: (B, F, d)
        mu    = H.mean(dim=-1, keepdim=True)                     # (B, F, 1)
        sigma = H.std(dim=-1, keepdim=True).clamp(min=1e-6)     # (B, F, 1)
        stats = torch.cat([mu, sigma], dim=-1)                   # (B, F, 2)
        gate  = torch.sigmoid(self.gate_mlp(stats))              # (B, F, 1)
        return self.norm(gate * H)                               # (B, F, d)


# ===========================================================================
# Fix 3 – Stochastic Feature Masking + FeatureTokenizer (legacy, kept for compat)
# ===========================================================================
class FeatureTokenizer(nn.Module):
    """Original sequential tokenizer kept for backwards compatibility."""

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


# ===========================================================================
# Fix 4 – Prototypical Classification Head
# ===========================================================================
class PrototypicalHead(nn.Module):
    """
    Cosine-similarity-based classification head.

    Classifies via distance to learned per-class prototype vectors rather than
    via a linear hyperplane.  Scale-invariant → more robust to embedding drift
    caused by distribution shift (real→synthetic covariate shift).

    Reference: Snell et al., "Prototypical Networks for Few-shot Learning",
    NeurIPS 2017.
    """

    def __init__(self, d_model: int, n_classes: int, temperature: float = 0.07):
        super().__init__()
        self.norm       = nn.LayerNorm(d_model)
        self.prototypes = nn.Parameter(torch.randn(n_classes, d_model) * 0.02)
        self.temperature = temperature

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.norm(cls_token), dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        return (z @ p.T) / self.temperature


# ===========================================================================
# Pooling helpers
# ===========================================================================
class TokenStatsPool(nn.Module):
    """Summarize encoder tokens with concatenated mean / max / std."""

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        content = tokens[:, 1:]          # exclude CLS
        mean = content.mean(dim=1)
        max_ = content.max(dim=1).values
        std  = content.std(dim=1).clamp(min=1e-6)
        return torch.cat([mean, max_, std], dim=-1)


class AttentivePool(nn.Module):
    """Learned attention pooling over token embeddings (excludes CLS)."""

    def __init__(self, d_model: int, hidden: int = None):
        super().__init__()
        if hidden is None:
            hidden = max(32, d_model // 2)
        self.scorer = nn.Sequential(
            nn.Linear(d_model, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        content = tokens[:, 1:]
        weights = torch.softmax(self.scorer(content).squeeze(-1), dim=1).unsqueeze(-1)
        return (weights * content).sum(dim=1)


# ===========================================================================
# v3 – Intersample Attention Block (SAINT-style)
# ===========================================================================
class IntersampleAttentionBlock(nn.Module):
    """
    SAINT-style intersample attention: attends across the *batch* dimension
    independently for each feature position.

    After the standard feature-wise transformer, each token at position i
    (feature i) attends to the same feature i across all samples in the
    mini-batch.  This lets the model condition its prediction on how similar
    training samples would look — effectively a differentiable k-NN step.

    Reference: Somepalli et al., "SAINT: Improved Neural Networks for Tabular
    Data via Row Attention and Contrastive Pre-Training", arXiv 2106.01342.

    Complexity: O(B² × L × d) — manageable for typical batch sizes (≤1024).
    At inference with batch_size=1 this reduces to a no-op identity.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=False
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d) — L feature tokens (including CLS)
        B, L, d = x.shape
        if B == 1:
            return x  # trivially identity for single samples
        # Transpose to (L, B, d): for each feature position, attend across batch
        xT = x.permute(1, 0, 2)                          # (L, B, d)
        normed = self.norm1(xT)
        attn_out, _ = self.attn(normed, normed, normed)  # (L, B, d)
        xT = xT + attn_out                               # residual
        xT = xT + self.ffn(self.norm2(xT))               # FFN + residual
        return xT.permute(1, 0, 2)                       # (B, L, d)


# ===========================================================================
# FTTransformer (v3 — fully parameterised)
# ===========================================================================
class FTTransformer(nn.Module):
    """
    FT-Transformer with all v1–v3 enhancements.

    Tokenizer options (--tokenizer):
      "efficient"  [default] – vectorised per-feature linear, same as original
                               but ~10× faster for high-dimensional datasets.
      "plr"        – Periodic + Linear + ReLU numerical embeddings (NeurIPS 2022).
      "legacy"     – original sequential nn.ModuleList (kept for ablations).

    New v3 flags:
      use_intersample_attn – insert one IntersampleAttentionBlock after the
                              feature-wise transformer encoder.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_model: int         = 128,
        n_heads: int         = 8,
        n_layers: int        = 4,
        d_ff: int            = 256,
        dropout: float       = 0.1,
        # Fix 1 / v3
        use_feat_norm: bool  = True,
        feat_dropout: float  = 0.05,
        # Fix 4
        use_proto: bool      = False,
        # Pooling
        use_pooled_head: bool = True,
        pool_type: str       = "stats",
        # v3/v4 new options
        tokenizer: str       = "efficient",   # "efficient" | "plr" | "qpl" | "legacy"
        n_plr_freqs: int     = 16,            # PLR frequency count
        n_qpl_bins: int      = 32,            # QPL quantile bins (v4)
        use_intersample_attn: bool = False,
        # DAFT-Gate
        use_daft_gate: bool  = False,
    ):
        super().__init__()
        self.use_pooled_head = use_pooled_head
        self.pool_type = pool_type

        # ── Tokenizer ───────────────────────────────────────────────────────
        if tokenizer == "plr":
            self.tokenizer = PLRFeatureTokenizer(
                n_features, d_model,
                n_frequencies=n_plr_freqs,
                use_feat_norm=use_feat_norm,
                feat_dropout=feat_dropout,
            )
        elif tokenizer == "qpl":
            # QPL: call model.tokenizer.set_boundaries(X_train) after construction
            self.tokenizer = QPLFeatureTokenizer(
                n_features, d_model,
                n_bins=n_qpl_bins,
                feat_dropout=feat_dropout,
            )
        elif tokenizer == "legacy":
            self.tokenizer = FeatureTokenizer(
                n_features, d_model,
                use_feat_norm=use_feat_norm,
                feat_dropout=feat_dropout,
            )
        else:  # "efficient" (default)
            self.tokenizer = EfficientFeatureTokenizer(
                n_features, d_model,
                use_feat_norm=use_feat_norm,
                feat_dropout=feat_dropout,
            )

        # ── Feature-wise Transformer Encoder ────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # ── CLS token ───────────────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # ── DAFT-Gate ────────────────────────────────────────────────────────
        self.use_daft_gate = use_daft_gate
        if use_daft_gate:
            self.daft_gate = DAFTGate(d_model)

        # ── v3: Intersample Attention (SAINT) ────────────────────────────────
        self.use_intersample_attn = use_intersample_attn
        if use_intersample_attn:
            self.intersample_attn = IntersampleAttentionBlock(
                d_model, n_heads, d_ff, dropout
            )

        # ── Pooling + Fusion head ─────────────────────────────────────────────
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

        # ── Classifier Head ──────────────────────────────────────────────────
        if use_proto:
            self.head = PrototypicalHead(d_model, n_classes)
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, n_classes),
            )

    def forward(self, x: torch.Tensor,
                return_embedding: bool = False):
        t   = self.tokenizer(x)                          # (B, F, d)
        if self.use_daft_gate:
            t = self.daft_gate(t)                        # (B, F, d)
        cls = self.cls_token.expand(x.size(0), -1, -1)  # (B, 1, d)
        t   = torch.cat([cls, t], dim=1)                 # (B, F+1, d)
        t   = self.encoder(t)                            # (B, F+1, d)
        if self.use_intersample_attn:
            t = self.intersample_attn(t)                 # (B, F+1, d)
        if self.use_pooled_head:
            pooled = self.pool(t)
            cls_vec = self.fusion(torch.cat([t[:, 0], pooled], dim=-1))
        else:
            cls_vec = t[:, 0]
        if return_embedding:
            return cls_vec, self.head(cls_vec)           # (embedding, logits)
        return self.head(cls_vec)


# ===========================================================================
# v3 – Training loop with MixUp, val split, label smoothing, cosine LR
# ===========================================================================
def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """Sample lambda from Beta(alpha, alpha) and linearly mix pairs."""
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


class MacroRecallLoss(nn.Module):
    """
    Soft macro-recall loss — directly optimises balanced accuracy.

    For each class c: soft_recall_c = sum(p_c * 1[y==c]) / n_c
    macro_recall = mean(soft_recall_c over all classes present in batch)
    recall_loss  = 1 - macro_recall

    Combined with focal CE (alpha controls the blend) for training stability:
    pure recall loss degenerates if not regularised — the model can trivially
    set all p_c high simultaneously. The CE component prevents this.
    """
    def __init__(self, n_classes: int, focal_weight=None,
                 focal_gamma: float = 2.0, alpha: float = 0.7,
                 class_recall_weights=None, recall_threshold: float = None):
        super().__init__()
        self.n_classes = n_classes
        self.alpha = alpha
        self.recall_threshold = recall_threshold   # None → standard macro-recall; float → margin mode
        self._focal = FocalLoss(weight=focal_weight, gamma=focal_gamma)
        if class_recall_weights is not None:
            w = torch.tensor(class_recall_weights, dtype=torch.float32)
            self.register_buffer('_recall_weights', w)
        else:
            self._recall_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        n_present = 0
        if self.recall_threshold is not None:
            # Margin mode: penalise each class that is below the threshold
            # loss_c = relu(threshold - recall_c)^2  → zero when recall_c >= threshold
            margin_sum = torch.tensor(0.0, device=logits.device)
            for c in range(self.n_classes):
                mask = (targets == c).float()
                n_c = mask.sum()
                if n_c > 0:
                    soft_tp = (probs[:, c] * mask).sum()
                    recall_c = soft_tp / (n_c + 1e-8)
                    margin_sum = margin_sum + F.relu(self.recall_threshold - recall_c) ** 2
                    n_present += 1
            recall_loss = margin_sum / max(n_present, 1)
        else:
            # Standard mode: maximise weighted average recall
            recall_sum, weight_sum = 0.0, 0.0
            for c in range(self.n_classes):
                mask = (targets == c).float()
                n_c = mask.sum()
                if n_c > 0:
                    soft_tp = (probs[:, c] * mask).sum()
                    recall_c = soft_tp / (n_c + 1e-8)
                    w_c = float(self._recall_weights[c]) if self._recall_weights is not None else 1.0
                    recall_sum = recall_sum + w_c * recall_c
                    weight_sum += w_c
            macro_recall = recall_sum / max(weight_sum, 1e-8)
            recall_loss = 1.0 - macro_recall
        ce_loss = self._focal(logits, targets)
        return self.alpha * recall_loss + (1.0 - self.alpha) * ce_loss


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).
    Pulls same-class embeddings together and pushes different-class apart.
    Applied to L2-normalised projected CLS embeddings.
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # features: [B, D] L2-normalised; labels: [B]
        B = features.shape[0]
        device = features.device
        features = F.normalize(features, dim=1)
        sim = torch.matmul(features, features.T) / self.temperature  # [B, B]
        mask_self = torch.eye(B, dtype=torch.bool, device=device)
        mask_pos  = (labels.unsqueeze(1) == labels.unsqueeze(0)) & ~mask_self
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim).masked_fill(mask_self, 0.0)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))
        n_pos = mask_pos.float().sum(dim=1).clamp(min=1.0)
        loss = -(log_prob * mask_pos).sum(dim=1) / n_pos
        return loss.mean()


class SupConProjectionHead(nn.Module):
    """Small MLP that projects CLS embeddings into the contrastive space."""
    def __init__(self, d_model: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


def predict_proba_torch(model: nn.Module, X: np.ndarray,
                        batch_size: int = 1024, device: str = "cpu") -> np.ndarray:
    """Return softmax probabilities (N, n_classes)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32, device=device)
            out.append(F.softmax(model(xb), dim=-1).cpu().numpy())
    return np.vstack(out)


def calibrate_thresholds(probs: np.ndarray, y_true: np.ndarray,
                         n_classes: int) -> np.ndarray:
    """
    Find per-class additive threshold offsets that maximise balanced accuracy.
    pred = argmax(probs + offsets)
    Returns offsets array of shape (n_classes,).
    """
    def neg_ba(offsets):
        adjusted = probs + np.array(offsets)
        preds = adjusted.argmax(axis=1)
        return -balanced_accuracy_score(y_true, preds)

    result = minimize(
        neg_ba,
        x0=np.zeros(n_classes),
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-5, "fatol": 1e-5},
    )
    return result.x


def train_ft_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    device: str = "cpu",
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.0,
    mixup_alpha: float = 0.0,
    val_fraction: float = 0.1,
    X_val_external: np.ndarray = None,
    y_val_external: np.ndarray = None,
    lr_schedule: str = "constant",
    swa_start: int = 0,             # epoch to start SWA weight-averaging (0 = disabled)
    balanced_sampler: bool = False,
    checkpoint_dir: str = None,
    loss_type: str = "focal",        # "focal" | "macro_recall" | "combined"
    oversample_minority: bool = False,
    loss_alpha: float = 0.7,         # recall weight in MacroRecallLoss (1-alpha = CE weight)
    oversample_cap: int = None,      # max per-class count when oversampling (None = max class)
    per_class_caps: list = None,     # per-class sample caps [cap_c0, cap_c1, ...] overrides oversample_cap
    oversample_reshuffle: bool = False,  # resample balanced subset every epoch (uses all real data)
    class_recall_weights: list = None,   # per-class weights for MacroRecallLoss (e.g. [1,1,2] boosts Suspicious)
    recall_threshold: float = None,  # if set, use margin mode: penalise recall_c < threshold
    supcon_weight: float = 0.0,      # weight of SupCon loss (0 = disabled)
    supcon_temp: float = 0.07,       # temperature for SupCon loss
    proj_head: nn.Module = None,     # SupCon projection head (external module)
    world_size: int = 1,               # DDP: total number of processes (GPUs)
    rank: int = 0,                     # DDP: global rank of this process
    local_rank: int = -1,              # DDP: local GPU index on this node
    is_main: bool = True,              # DDP: True only on rank-0 (prints/saves)
):
    """
    Extended training loop for FT-Transformer v3.

    New vs. detector_common.train_torch_model:
      • val_fraction  – hold out a fraction of training data for val-loss
                        early stopping (previously: early-stop on train loss).
      • mixup_alpha   – feature-space MixUp augmentation (0 = disabled).
      • label_smoothing – label smoothing applied to the cross-entropy loss.
      • lr_schedule   – "cosine" enables CosineAnnealingLR.
    """
    set_seed(seed)

    n_classes = int(np.max(y_train)) + 1

    # Save per-class indices from the original (unmodified) training data.
    # Used by per-epoch reshuffling so the model sees ALL real samples across epochs
    # rather than a fixed subsample.
    orig_class_idx = [np.where(y_train == c)[0] for c in range(n_classes)]

    # ── Optional minority oversampling ───────────────────────────────────────
    # When oversample_reshuffle=True we skip the static one-time oversample and
    # instead resample a fresh balanced subset at the start of every epoch.
    if oversample_minority and oversample_reshuffle:
        # Compute target per-class count but do not modify X_train/y_train here.
        counts_pre  = np.bincount(y_train, minlength=n_classes)
        if per_class_caps is not None:
            _reshuffle_caps = per_class_caps          # per-class list overrides global
            _reshuffle_n    = max(per_class_caps)     # kept for compatibility
        else:
            _reshuffle_caps = None
            _reshuffle_n    = int(counts_pre.max())
            if oversample_cap is not None:
                _reshuffle_n = min(_reshuffle_n, oversample_cap)
        print(f"[oversample_reshuffle] caps={_reshuffle_caps or _reshuffle_n}/class "
              f"from {counts_pre.tolist()} — resampled each epoch")
    elif oversample_minority:
        counts_pre = np.bincount(y_train, minlength=n_classes)
        rng = np.random.default_rng(seed)
        X_parts, y_parts = [], []
        for c in range(n_classes):
            idx_c = np.where(y_train == c)[0]
            n_avail = len(idx_c)
            # Per-class cap takes priority; fall back to global oversample_cap.
            if per_class_caps is not None and c < len(per_class_caps):
                cap_c = per_class_caps[c]
            elif oversample_cap is not None:
                cap_c = oversample_cap
            else:
                cap_c = int(counts_pre.max())
            target = min(cap_c, n_avail) if cap_c <= n_avail else cap_c
            if n_avail >= target:
                chosen = rng.choice(idx_c, size=target, replace=False)
            else:
                chosen = np.concatenate([
                    idx_c,
                    rng.choice(idx_c, size=target - n_avail, replace=True)
                ])
            X_parts.append(X_train[chosen])
            y_parts.append(y_train[chosen])
        X_train = np.vstack(X_parts)
        y_train = np.concatenate(y_parts)
        perm = rng.permutation(len(y_train))
        X_train, y_train = X_train[perm], y_train[perm]
        counts_post = np.bincount(y_train, minlength=n_classes)
        print(f"[oversample] {counts_pre.tolist()} → {counts_post.tolist()}")

    # ── Validation split: externally-supplied (standardized protocol) takes
    # priority over the internal val_fraction split. When X_val_external is
    # given, X_train/y_train (used below for oversampling etc.) is the
    # manifest TRAIN partition only -- validation was already held out
    # before this function was ever called, so oversampling/reshuffling
    # above never touches it (unlike the internal-split path, where
    # oversampling runs BEFORE the val carve-out and could leave
    # near-duplicate oversampled rows split across train/val).
    if X_val_external is not None and y_val_external is not None:
        X_tr, y_tr = X_train, y_train
        val_loader = make_loader(X_val_external, y_val_external, batch_size, shuffle=False)
        early_stop_key = "val_loss"
    elif val_fraction > 0.0:
        try:
            X_tr, X_val, y_tr, y_val = sk_split(
                X_train, y_train, test_size=val_fraction, stratify=y_train, random_state=seed
            )
        except ValueError:
            X_tr, X_val, y_tr, y_val = sk_split(
                X_train, y_train, test_size=val_fraction, random_state=seed
            )
        val_loader = make_loader(X_val, y_val, batch_size, shuffle=False)
        early_stop_key = "val_loss"
    else:
        X_tr, y_tr = X_train, y_train
        val_loader = None
        early_stop_key = "train_loss"

    # After val split, orig_class_idx must index into X_tr (not full X_train).
    if oversample_minority and oversample_reshuffle:
        orig_class_idx = [np.where(y_tr == c)[0] for c in range(n_classes)]

    # ── Training loader (balanced sampler or plain shuffle) ─────────────────
    _dist_sampler = None
    if balanced_sampler:
        from torch.utils.data import WeightedRandomSampler, TensorDataset, DataLoader
        n_cls_tr = int(np.max(y_tr)) + 1
        counts_tr = np.bincount(y_tr, minlength=n_cls_tr).astype(float)
        cls_w_s   = 1.0 / (counts_tr + 1e-9)
        sample_w  = torch.tensor([cls_w_s[yi] for yi in y_tr], dtype=torch.float64)
        sampler   = WeightedRandomSampler(sample_w, num_samples=len(y_tr), replacement=True)
        ds_tr = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long),
        )
        train_loader = DataLoader(ds_tr, batch_size=batch_size,
                                  sampler=sampler, num_workers=0)
        print(f"[balanced_sampler] class counts: {dict(zip(range(n_cls_tr), counts_tr.astype(int)))} "
              f"| sample weights (×1e5): "
              f"{dict(zip(range(n_cls_tr), (cls_w_s * 1e5).round(2)))}")
    elif world_size > 1:
        from torch.utils.data import DistributedSampler, TensorDataset, DataLoader
        ds_tr = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long),
        )
        _dist_sampler = DistributedSampler(ds_tr, num_replicas=world_size,
                                           rank=rank, shuffle=True, drop_last=True)
        train_loader = DataLoader(ds_tr, batch_size=batch_size,
                                  sampler=_dist_sampler, num_workers=0)
    else:
        _dist_sampler = None
        train_loader = make_loader(X_tr, y_tr, batch_size, shuffle=True)

    # ── Class weights (sqrt inverse-frequency, normalised) ───────────────────
    # When oversample_minority is used the counts will be ~equal, so weights
    # naturally converge to 1:1:1. For non-oversampled runs sqrt still reduces
    # the Suspicious/Attack ratio from 3.87x to ~1.97x.
    counts  = np.bincount(y_tr, minlength=n_classes).astype(float)
    cls_w   = np.sqrt(counts.sum() / (len(counts) * (counts + 1e-9)))
    cls_w   = cls_w / cls_w.sum() * len(counts)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

    # ── Criterion ────────────────────────────────────────────────────────────
    if loss_type == "macro_recall":
        criterion = MacroRecallLoss(
            n_classes, focal_weight=cls_w_t, focal_gamma=focal_gamma, alpha=loss_alpha,
            class_recall_weights=class_recall_weights, recall_threshold=recall_threshold,
        )
    elif loss_type == "combined":
        criterion = MacroRecallLoss(
            n_classes, focal_weight=cls_w_t, focal_gamma=focal_gamma, alpha=0.5,
            class_recall_weights=class_recall_weights, recall_threshold=recall_threshold,
        )
    elif label_smoothing > 0.0:
        if focal_gamma == 0.0:
            criterion = nn.CrossEntropyLoss(
                weight=cls_w_t, label_smoothing=label_smoothing
            )
        else:
            focal_crit  = FocalLoss(weight=cls_w_t, gamma=focal_gamma)
            smooth_crit = nn.CrossEntropyLoss(weight=cls_w_t, label_smoothing=label_smoothing)
            criterion   = lambda logits, tgt: (
                0.8 * focal_crit(logits, tgt) + 0.2 * smooth_crit(logits, tgt)
            )
    else:
        criterion = FocalLoss(weight=cls_w_t, gamma=focal_gamma)

    # ── Optimiser + LR schedule ──────────────────────────────────────────────
    model     = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=lr * 1e-3
        )
    elif lr_schedule == "warmrestart":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=60, T_mult=2, eta_min=lr * 1e-3
        )
    else:
        scheduler = None

    best_state  = None
    best_metric = float("inf")
    wait        = 0
    history     = {"train_loss": [], "val_loss": []}
    # SWA: running average of model weights from epoch swa_start onward
    _swa_state  = None
    _swa_count  = 0

    for epoch in range(1, max_epochs + 1):
        # ── Per-epoch balanced resample ───────────────────────────────────────
        # Each epoch draws a fresh random _reshuffle_n samples per class from the
        # FULL original training set. Majority classes are subsampled (no data
        # discarded permanently), minority classes are oversampled with replacement.
        # Result: balanced batches every epoch, full data coverage across epochs.
        if oversample_minority and oversample_reshuffle:
            ep_rng = np.random.default_rng(seed + epoch)
            X_ep_parts, y_ep_parts = [], []
            for c in range(n_classes):
                idx_c = orig_class_idx[c]
                n_c   = len(idx_c)
                cap_c = (_reshuffle_caps[c]
                         if (_reshuffle_caps is not None and c < len(_reshuffle_caps))
                         else _reshuffle_n)
                if n_c >= cap_c:
                    chosen = ep_rng.choice(idx_c, size=cap_c, replace=False)
                else:
                    chosen = np.concatenate([
                        idx_c,
                        ep_rng.choice(idx_c, size=cap_c - n_c, replace=True)
                    ])
                X_ep_parts.append(X_tr[chosen])
                y_ep_parts.append(y_tr[chosen])
            X_ep = np.vstack(X_ep_parts)
            y_ep = np.concatenate(y_ep_parts)
            perm = ep_rng.permutation(len(y_ep))
            if world_size > 1:
                from torch.utils.data import DistributedSampler, TensorDataset, DataLoader
                _ep_ds = TensorDataset(
                    torch.tensor(X_ep[perm], dtype=torch.float32),
                    torch.tensor(y_ep[perm], dtype=torch.long),
                )
                _ep_sampler = DistributedSampler(_ep_ds, num_replicas=world_size,
                                                 rank=rank, shuffle=False, drop_last=True)
                train_loader = DataLoader(_ep_ds, batch_size=batch_size,
                                          sampler=_ep_sampler, num_workers=0)
            else:
                train_loader = make_loader(X_ep[perm], y_ep[perm], batch_size, shuffle=True)
        elif world_size > 1 and _dist_sampler is not None:
            _dist_sampler.set_epoch(epoch)

        # ── Training step ────────────────────────────────────────────────────
        model.train()
        if proj_head is not None:
            proj_head.train()
        _supcon = supcon_weight > 0.0 and proj_head is not None
        _supcon_crit = SupConLoss(temperature=supcon_temp) if _supcon else None
        tr_loss, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if mixup_alpha > 0.0:
                xb, ya, yb_mix, lam = mixup_data(xb, yb, mixup_alpha)
                logits = model(xb)
                loss   = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb_mix)
            elif _supcon:
                embedding, logits = model(xb, return_embedding=True)
                proj_emb = proj_head(embedding)
                sc_loss  = _supcon_crit(proj_emb, yb)
                cl_loss  = criterion(logits, yb)
                loss     = (1.0 - supcon_weight) * cl_loss + supcon_weight * sc_loss
            else:
                logits = model(xb)
                loss   = criterion(logits, yb)
            loss.backward()
            params_all = list(model.parameters())
            if proj_head is not None:
                params_all += list(proj_head.parameters())
            nn.utils.clip_grad_norm_(params_all, 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_n    += len(yb)

        if scheduler is not None:
            scheduler.step()

        # ── DDP: all-reduce loss so every rank logs the same value ───────────
        if world_size > 1:
            import torch.distributed as dist
            _loss_t = torch.tensor([tr_loss, float(tr_n)],
                                   dtype=torch.float64, device=device)
            dist.all_reduce(_loss_t, op=dist.ReduceOp.SUM)
            tr_loss, tr_n = _loss_t[0].item(), int(_loss_t[1].item())

        tr = tr_loss / max(tr_n, 1)
        history["train_loss"].append(tr)

        # ── Validation step ──────────────────────────────────────────────────
        # Monitor val_BA (not val_focal_CE) so early stopping directly tracks
        # the metric we care about.  Previously, focal-CE and macro-recall loss
        # diverged after warm-up, causing the saved checkpoint to be sub-optimal
        # for balanced accuracy.
        _val_ba = None
        _val_rc = None
        if val_loader is not None:
            model.eval()
            _vp, _vt = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    _vp.append(model(xb).argmax(dim=1).cpu().numpy())
                    _vt.append(yb.cpu().numpy())
            _vp = np.concatenate(_vp)
            _vt = np.concatenate(_vt)
            _val_ba = balanced_accuracy_score(_vt, _vp)
            _val_rc = [float((_vp[_vt == c] == c).mean()) if (_vt == c).any() else 0.0
                       for c in range(n_classes)]
            vl = 1.0 - _val_ba   # minimise (1 − BA) ≡ maximise BA
            history["val_loss"].append(vl)
            monitor_val = vl
        else:
            history["val_loss"].append(tr)
            monitor_val = tr

        # ── Epoch logging (rank-0 only) ───────────────────────────────────────
        if is_main:
            val_str = f"val_BA={_val_ba:.4f}" if _val_ba is not None else ""
            _is_best = monitor_val < best_metric
            star    = " *" if _is_best else f" (wait {wait+1}/{patience})"
            print(f"Epoch {epoch:3d}/{max_epochs} | train_loss={tr:.4f} {val_str}{star}",
                  flush=True)
            if _is_best and _val_rc is not None:
                rc_str = "  ".join(f"R{c}={_val_rc[c]:.4f}" for c in range(n_classes))
                print(f"  [{rc_str}]", flush=True)

        # ── Early stopping ───────────────────────────────────────────────────
        if monitor_val < best_metric:
            best_metric = monitor_val
            raw_model = model.module if hasattr(model, "module") else model
            best_state = {k: v.detach().cpu().clone()
                          for k, v in raw_model.state_dict().items()}
            wait = 0
            # Rank-0 flushes best weights to disk (timeout-safe checkpoint).
            if is_main and checkpoint_dir is not None:
                os.makedirs(checkpoint_dir, exist_ok=True)
                torch.save(best_state,
                           os.path.join(checkpoint_dir, "checkpoint_best.pt"))
                torch.save(best_state,
                           os.path.join(checkpoint_dir, "model_best.pt"))
        else:
            wait += 1
        if wait >= patience:
            break

        # ── SWA weight accumulation ───────────────────────────────────────────
        if swa_start > 0 and epoch >= swa_start:
            _raw = model.module if hasattr(model, "module") else model
            _cur = {k: v.detach().cpu() for k, v in _raw.state_dict().items()}
            if _swa_state is None:
                _swa_state = _cur
                _swa_count = 1
            else:
                for k in _swa_state:
                    _swa_state[k] = (_swa_state[k] * _swa_count + _cur[k]) / (_swa_count + 1)
                _swa_count += 1

    # ── Optionally replace best checkpoint with SWA average ──────────────────
    if _swa_state is not None and val_loader is not None and is_main:
        raw_model = model.module if hasattr(model, "module") else model
        _orig_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict(_swa_state)
        raw_model.eval()
        _vp, _vt = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                _vp.append(raw_model(xb).argmax(dim=1).cpu().numpy())
                _vt.append(yb.cpu().numpy())
        swa_ba = balanced_accuracy_score(np.concatenate(_vt), np.concatenate(_vp))
        print(f"[SWA] n={_swa_count} avg: val_BA={swa_ba:.4f}  best={1-best_metric:.4f}", flush=True)
        if swa_ba > 1 - best_metric:
            print(f"[SWA] SWA model is BETTER — saving as model_best.pt", flush=True)
            best_state = _swa_state
            if checkpoint_dir is not None:
                torch.save(best_state, os.path.join(checkpoint_dir, "model_best.pt"))
        else:
            raw_model.load_state_dict(_orig_state)

    if best_state is not None:
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(best_state)

    return model, history


# ===========================================================================
# Entry point
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Train FT-Transformer v3 detector on real tabular data."
    )
    # ── Data / output ────────────────────────────────────────────────────────
    parser.add_argument("--real",           required=False, default=None,
                        help="Real-data CSV path. Required UNLESS --split_manifest_dataset "
                             "is given, in which case the canonical dataset file is loaded "
                             "via _shared_split_src.split_manifest instead.")
    parser.add_argument("--output",         required=True)
    parser.add_argument("--label_col",      default=None)
    parser.add_argument("--max_train_rows", type=int, default=None)
    # ── Training ─────────────────────────────────────────────────────────────
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--data_seed",      type=int,   default=None,
                        help="Seed used exclusively for train/test split and StandardScaler fitting. "
                             "When set, --seed only controls model weight init and training randomness. "
                             "Defaults to --seed when not specified (backward compatible). "
                             "Use --data_seed 42 with different --seed values to train seed-diverse "
                             "ensemble members that share the same data preprocessing.")
    parser.add_argument("--epochs",         type=int,   default=100)
    parser.add_argument("--batch_size",     type=int,   default=512)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--weight_decay",   type=float, default=1e-5)
    parser.add_argument("--patience",       type=int,   default=15,
                        help="Early-stopping patience (epochs without improvement).")
    # ── Architecture ─────────────────────────────────────────────────────────
    parser.add_argument("--d_model",  type=int, default=128)
    parser.add_argument("--n_heads",  type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--d_ff",     type=int, default=256)
    # ── Robustness (v1–v2 fixes) ─────────────────────────────────────────────
    parser.add_argument("--dropout",        type=float, default=0.1,
                        help="Dropout rate for transformer encoder layers and classifier head. "
                             "Set to 0.0 when training on a fixed balanced subset to allow "
                             "the model to overfit and drive training loss < 0.01.")
    parser.add_argument("--feat_dropout",   type=float, default=0.05,
                        help="Stochastic feature-masking dropout rate (Fix 3). 0=off.")
    parser.add_argument("--drop_nan_thresh",  type=float, default=None,
                        help="Drop feature columns where NaN fraction > this threshold "
                             "(e.g. 0.5 drops columns with >50%% NaN). None=off.")
    parser.add_argument("--drop_const_thresh", type=float, default=None,
                        help="Drop near-constant feature columns where the most common value "
                             "accounts for > this fraction of rows (e.g. 0.99). None=off.")
    parser.add_argument("--focal_gamma",    type=float, default=2.0,
                        help="Focal Loss gamma (Fix 2). 0=standard cross-entropy.")
    parser.add_argument("--use_proto",      action="store_true", default=False,
                        help="Use PrototypicalHead instead of linear head (Fix 4).")
    parser.add_argument("--no_pooled_head", action="store_true", default=False,
                        help="Disable CLS + token-statistics fusion head.")
    parser.add_argument("--pool",           choices=["stats", "attn"], default="stats",
                        help="Pooling type: stats=mean/max/std, attn=learned attention.")
    parser.add_argument("--no_feat_norm",   action="store_true", default=False,
                        help="Disable per-sample FeatureNorm (Fix 1).")
    # ── v3 new architecture options ──────────────────────────────────────────
    parser.add_argument("--tokenizer",      choices=["efficient", "plr", "qpl", "legacy"],
                        default="efficient",
                        help="Feature tokenizer: efficient (default), plr (periodic), "
                             "qpl (quantile piecewise linear, v4), legacy (old).")
    parser.add_argument("--n_plr_freqs",    type=int, default=16,
                        help="Number of PLR frequency components (only used with --tokenizer plr).")
    parser.add_argument("--n_qpl_bins",     type=int, default=32,
                        help="Number of quantile bins for QPL tokenizer (v4). Default 32.")
    parser.add_argument("--use_intersample_attn", action="store_true", default=False,
                        help="Add SAINT-style intersample attention block after the encoder.")
    # ── v3 new training options ───────────────────────────────────────────────
    parser.add_argument("--mixup_alpha",    type=float, default=0.0,
                        help="MixUp alpha (Beta distribution). 0=disabled. Recommended: 0.2.")
    parser.add_argument("--val_fraction",   type=float, default=0.1,
                        help="Fraction of training data for internal val-loss early stopping. "
                             "0=disable (early-stop on train loss, legacy behaviour).")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="Label smoothing coefficient. 0=disabled. Recommended: 0.05.")
    parser.add_argument("--lr_schedule",    choices=["constant", "cosine", "warmrestart"], default="constant",
                        help="LR schedule: constant (default), cosine annealing, or warmrestart "
                             "(CosineAnnealingWarmRestarts T0=60 Tmult=2).")
    parser.add_argument("--swa_start",     type=int, default=0,
                        help="Epoch to start SWA weight-averaging (0=disabled). "
                             "Recommended: ~60% of expected best epoch. E.g. 120 for ~200-epoch runs.")
    parser.add_argument("--balanced_sampler", action="store_true", default=False,
                        help="v4: use WeightedRandomSampler so each batch sees balanced "
                             "class representation (helps with minority classes like Suspicious).")
    parser.add_argument("--add_zero_indicators", action="store_true", default=False,
                        help="Append binary is_nonzero columns for features where >30%% of "
                             "training values are zero (zero-inflated). Gives the transformer "
                             "the same split-at-x=0 information that XGBoost exploits for free.")
    parser.add_argument("--use_daft_gate", action="store_true", default=False,
                        help="Insert DAFT-Gate (Distribution-Aware Feature Token Gating) between "
                             "the feature tokenizer and transformer encoder.")
    parser.add_argument("--loss_type", choices=["focal", "macro_recall", "combined"],
                        default="focal",
                        help="Loss function: focal (default), macro_recall (directly optimises BA), "
                             "combined (50/50 macro_recall+focal).")
    parser.add_argument("--oversample_minority", action="store_true", default=False,
                        help="Upsample each class to max class count before training (with replacement). "
                             "Balances gradient signal across classes without modifying the loss.")
    parser.add_argument("--loss_alpha", type=float, default=0.7,
                        help="Recall weight in MacroRecallLoss: loss = alpha*recall_loss + (1-alpha)*CE. "
                             "Higher alpha (e.g. 0.9) puts more pressure on recall and lowers the CE floor, "
                             "making it easier for total loss to converge to near 0.")
    parser.add_argument("--oversample_cap", type=int, default=None,
                        help="Cap per-class count when --oversample_minority is used. "
                             "Default: sample all classes up to the max class size. "
                             "Set e.g. 50000 to cap at 50K/class (150K total) for much faster epochs.")
    parser.add_argument("--oversample_reshuffle", action="store_true", default=False,
                        help="Resample a fresh balanced subset from ALL real data at every epoch "
                             "(requires --oversample_minority and --oversample_cap). "
                             "Majority classes are subsampled, minority oversampled each epoch. "
                             "Ensures the model sees the full dataset across epochs while keeping "
                             "epochs fast. Better generalisation than a fixed one-time subsample.")
    parser.add_argument("--per_class_caps", type=str, default=None,
                        help="Comma-separated per-class sample caps for --oversample_minority, "
                             "e.g. '50000,150000,50000' gives Attack=50K, Benign=150K, Susp=50K. "
                             "Overrides --oversample_cap on a per-class basis.")
    parser.add_argument("--class_recall_weights", type=str, default=None,
                        help="Comma-separated per-class weights for macro recall loss, "
                             "e.g. '1.0,1.0,2.0' to weight Suspicious 2x in the recall objective.")
    parser.add_argument("--recall_threshold", type=float, default=None,
                        help="If set, switches MacroRecallLoss to margin mode: "
                             "loss_c = relu(threshold - soft_recall_c)^2, zero when recall_c >= threshold. "
                             "Directly penalises any class below the threshold. "
                             "E.g. 0.985 pushes all classes toward >= 0.985 recall simultaneously.")
    parser.add_argument("--supcon_weight", type=float, default=0.0,
                        help="Weight of Supervised Contrastive loss. 0=disabled. E.g. 0.3.")
    parser.add_argument("--supcon_temp", type=float, default=0.07,
                        help="Temperature for SupCon loss (default 0.07).")
    parser.add_argument("--init_checkpoint", type=str, default=None,
                        help="Path to a model_best.pt to warm-start from. "
                             "Loaded with strict=False: matched keys are used, "
                             "new keys (e.g. intersample_attn) initialise randomly.")
    # ── Hierarchical classifier support ──────────────────────────────────────
    parser.add_argument("--binary_positive_class", type=str, default=None,
                        help="If set, remap labels to binary: named class → 1, all others → 0. "
                             "Used for Stage-1 of hierarchical classifier (e.g. 'Suspicious').")
    parser.add_argument("--filter_classes", type=str, default=None,
                        help="Comma-separated class names to KEEP; all other rows are dropped. "
                             "Applied before --binary_positive_class. "
                             "Used for Stage-2 of hierarchical classifier (e.g. 'Attack,Benign').")
    # ── Standardized behavioural-detector protocol (additive) ────────────────
    parser.add_argument("--split_manifest_dataset", type=str, default=None,
                        choices=["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"],
                        help="If set, ignores --real/--max_train_rows and instead loads the "
                             "canonical dataset via _shared_split_src.split_manifest, using its "
                             "saved train/val/test row-ID manifests (shared across all five "
                             "detector families) instead of this script's own internal "
                             "train_test_split. --drop_nan_thresh/--drop_const_thresh prefilter "
                             "statistics and the scaler are then computed from the TRAIN partition "
                             "only. val_fraction is ignored in this mode (the manifest's own val "
                             "partition, held out identically for every detector, is used).")

    args = parser.parse_args()
    if args.real is None and args.split_manifest_dataset is None:
        parser.error("either --real or --split_manifest_dataset is required")

    use_feat_norm   = not args.no_feat_norm
    use_pooled_head = not args.no_pooled_head
    data_seed = args.data_seed if args.data_seed is not None else args.seed

    os.makedirs(args.output, exist_ok=True)
    set_seed(args.seed)

    # ── Distributed Data Parallel (DDP) init ─────────────────────────────────
    # torchrun sets LOCAL_RANK automatically. Single-GPU runs unaffected.
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank >= 0:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device    = f"cuda:{local_rank}"
        world_size = dist.get_world_size()
        rank       = dist.get_rank()
        is_main    = (rank == 0)
        if is_main:
            print(f"[DDP] world_size={world_size}, local_rank={local_rank}")
    else:
        device     = "cuda" if torch.cuda.is_available() else "cpu"
        world_size = 1
        rank       = 0
        is_main    = True

    _manifest_mode = args.split_manifest_dataset is not None
    if _manifest_mode:
        _split_src = os.path.join(os.path.dirname(SHARED_SRC), "_shared_split_src")
        if _split_src not in sys.path:
            sys.path.insert(0, _split_src)
        from split_manifest import load_canonical, load_manifest_ids  # noqa: E402
        real_df = load_canonical(args.split_manifest_dataset)
        _manifest_train_ids = load_manifest_ids(args.split_manifest_dataset, "train")
        _manifest_val_ids = load_manifest_ids(args.split_manifest_dataset, "val")
        _manifest_test_ids = load_manifest_ids(args.split_manifest_dataset, "test")
        if is_main:
            print(f"[split_manifest] dataset={args.split_manifest_dataset} "
                  f"train={len(_manifest_train_ids)} val={len(_manifest_val_ids)} "
                  f"test={len(_manifest_test_ids)}")
    else:
        real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_train_rows)

    # ── Optional: pre-processing feature quality filter ──────────────────────
    # Drop high-NaN columns (imputed from too few observations) and near-constant
    # columns (zero discriminative power) before the scaler and split.
    # In manifest mode, statistics are computed from the TRAIN partition only
    # (never val/test) -- instruction #4 of the standardized protocol.
    if args.drop_nan_thresh is not None or args.drop_const_thresh is not None:
        label_col = args.label_col if args.label_col else "label"
        feat_cols = [c for c in real_df.columns if c != label_col]
        _stats_df = real_df.loc[_manifest_train_ids] if _manifest_mode else real_df
        drop_set: set = set()
        if args.drop_nan_thresh is not None:
            nan_rates = _stats_df[feat_cols].isnull().mean()
            high_nan = nan_rates[nan_rates > args.drop_nan_thresh].index.tolist()
            drop_set.update(high_nan)
            print(f"[prefilter] High-NaN (>{args.drop_nan_thresh:.0%}): {len(high_nan)} cols → {high_nan[:10]}")
        if args.drop_const_thresh is not None:
            near_const = []
            for col in feat_cols:
                if col in drop_set:
                    continue
                vc = _stats_df[col].value_counts(normalize=True, dropna=True)
                if len(vc) == 0 or vc.iloc[0] > args.drop_const_thresh:
                    near_const.append(col)
            drop_set.update(near_const)
            print(f"[prefilter] Near-constant (>{args.drop_const_thresh:.0%}): {len(near_const)} cols → {near_const[:10]}")
        if drop_set:
            real_df = real_df.drop(columns=list(drop_set), errors="ignore")
            remaining = len(real_df.columns) - 1
            print(f"[prefilter] Dropped {len(drop_set)} low-quality features; {remaining} remain")
            import json as _json
            with open(os.path.join(args.output, "dropped_features.json"), "w") as _f:
                _json.dump(sorted(drop_set), _f, indent=2)

    _X_val_external = _y_val_external = None
    if _manifest_mode:
        from detector_common import preprocess_train_from_manifest
        # Test partition comes from preprocess_train_from_manifest's SAME
        # cleaned frame that produces feature_names/scaler (never a second,
        # separately-scoped clean_df(test_df) call) -- that pattern would
        # let clean_df's per-call constant-column drop silently zero out a
        # real, train-informative feature that merely happens to be
        # constant within the test partition alone (see
        # train_mlp_standardized.py for the concrete BCCC case that
        # surfaced this), corrupting it for every test row.
        X_train, y_train, X_val, y_val, X_test, y_test, le, scaler, feature_names, meta = (
            preprocess_train_from_manifest(real_df, _manifest_train_ids, _manifest_val_ids,
                                            label_col_override=args.label_col,
                                            test_row_ids=_manifest_test_ids)
        )
        _X_val_external, _y_val_external = X_val, y_val
        meta["split_source"] = "manifest"
        meta["n_val"] = int(len(X_val))
    else:
        X_train, X_test, y_train, y_test, le, scaler, feature_names, meta = preprocess_train(
            real_df, seed=data_seed, label_col_override=args.label_col
        )

    # ── Hierarchical classifier: class filtering + label remapping ───────────
    if args.filter_classes is not None:
        keep_names = [c.strip() for c in args.filter_classes.split(",")]
        keep_ids   = [i for i, c in enumerate(le.classes_) if c in keep_names]
        tr_mask    = np.isin(y_train, keep_ids)
        te_mask    = np.isin(y_test,  keep_ids)
        X_train, y_train = X_train[tr_mask], y_train[tr_mask]
        X_test,  y_test  = X_test[te_mask],  y_test[te_mask]
        # Remap class indices to 0..len(keep_ids)-1
        remap = {old: new for new, old in enumerate(keep_ids)}
        y_train = np.array([remap[y] for y in y_train])
        y_test  = np.array([remap[y] for y in y_test])
        le.classes_ = np.array([le.classes_[i] for i in keep_ids])
        print(f"[filter_classes] kept {keep_names} → {len(X_train)} train / {len(X_test)} test rows")
        meta["n_train"] = int(len(X_train))
        meta["n_test"]  = int(len(X_test))

    if args.binary_positive_class is not None:
        pos_name = args.binary_positive_class.strip()
        pos_ids  = [i for i, c in enumerate(le.classes_) if c == pos_name]
        if not pos_ids:
            raise ValueError(f"--binary_positive_class '{pos_name}' not found in classes {list(le.classes_)}")
        pos_id  = pos_ids[0]
        y_train = (y_train == pos_id).astype(np.int64)
        y_test  = (y_test  == pos_id).astype(np.int64)
        # Update label encoder so classes.pkl reflects binary names
        le.classes_ = np.array([f"Non-{pos_name}", pos_name])
        print(f"[binary_positive_class] '{pos_name}' → 1; others → 0; "
              f"train positives: {y_train.sum()} / {len(y_train)}")

    # ── Optional: binary zero-indicator features ─────────────────────────────
    # For zero-inflated tabular data (e.g. BCCC), append a binary 1/0 column
    # for every feature where >30% of training values are (near-)zero.
    # This gives the transformer the same "split at x=0" signal that tree
    # models (XGBoost, RF) exploit naturally — without any architecture change.
    # The mask is computed from *scaled* training data (raw-0 → scaled-0 when
    # data_min_=0) and saved so the eval script applies identical augmentation.
    zi_mask = None
    if args.add_zero_indicators:
        zi_mask = compute_zero_indicator_mask(X_train, threshold=0.3)
        n_zi = int(zi_mask.sum())
        print(f"Zero-indicator features: {n_zi}/{X_train.shape[1]} columns have >30% zeros")
        if n_zi > 0:
            X_train = apply_zero_indicators(X_train, zi_mask)
            X_test  = apply_zero_indicators(X_test,  zi_mask)
            joblib.dump(zi_mask, os.path.join(args.output, "zero_indicator_mask.pkl"))
            print(f"  → feature dim: {X_train.shape[1]} ({meta['n_features']} original + {n_zi} indicators)")

    # ── Save metadata early (before training) ────────────────────────────────
    # Saves scaler / feature list / class labels / architecture config to disk
    # BEFORE the training loop starts, so that eval can still run even if the
    # job is killed by SLURM timeout before main() finishes normally.
    # model_best.pt is written per-epoch inside train_ft_model(); together these
    # three pieces let final_eval_ft_transformer.py reconstruct the full pipeline.
    joblib.dump(scaler,            os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names,     os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta,                os.path.join(args.output, "split_info.json"))
    save_json({
        "model_type":          "ft_transformer_v3",
        "n_features":          X_train.shape[1],
        "n_classes":           len(le.classes_),
        "d_model":             args.d_model,
        "n_heads":             args.n_heads,
        "n_layers":            args.n_layers,
        "d_ff":                args.d_ff,
        "tokenizer":           args.tokenizer,
        "n_plr_freqs":         args.n_plr_freqs,
        "n_qpl_bins":          args.n_qpl_bins,
        "balanced_sampler":    args.balanced_sampler,
        "add_zero_indicators": args.add_zero_indicators,
        "n_zero_indicator_cols": int(zi_mask.sum()) if zi_mask is not None else 0,
        "use_intersample_attn": args.use_intersample_attn,
        "use_feat_norm":        use_feat_norm,
        "feat_dropout":         args.feat_dropout,
        "focal_gamma":          args.focal_gamma,
        "use_proto":            args.use_proto,
        "use_pooled_head":      use_pooled_head,
        "pool_type":            args.pool,
        "mixup_alpha":          args.mixup_alpha,
        "val_fraction":         args.val_fraction,
        "label_smoothing":      args.label_smoothing,
        "lr_schedule":          args.lr_schedule,
        "swa_start":            args.swa_start,
        "use_daft_gate":        args.use_daft_gate,
        "loss_type":            args.loss_type,
        "oversample_minority":  args.oversample_minority,
        "selection_metric":     ("val_balanced_accuracy" if _manifest_mode
                                  else ("val_loss" if args.val_fraction > 0 else "train_loss")),
        "split_source":         "manifest" if _manifest_mode else "internal",
        "best_artifact":        "model_best.pt",
        "training_complete":    False,   # updated to True when main() finishes normally
    }, os.path.join(args.output, "model_meta.json"))
    print("Metadata saved early (scaler/features/classes/meta) — timeout-safe.")

    model = FTTransformer(
        X_train.shape[1], len(le.classes_),
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff,
        dropout=args.dropout,
        use_feat_norm=use_feat_norm,
        feat_dropout=args.feat_dropout,
        use_proto=args.use_proto,
        use_pooled_head=use_pooled_head,
        pool_type=args.pool,
        tokenizer=args.tokenizer,
        n_plr_freqs=args.n_plr_freqs,
        n_qpl_bins=args.n_qpl_bins,
        use_intersample_attn=args.use_intersample_attn,
        use_daft_gate=args.use_daft_gate,
    )

    # ── QPL: compute quantile boundaries from training data ──────────────────
    if args.tokenizer == "qpl":
        if is_main:
            print(f"Computing QPL boundaries from training data "
                  f"({X_train.shape[0]} rows, {args.n_qpl_bins} bins) ...")
        model.tokenizer.set_boundaries(X_train)
        if is_main:
            print("  done.")

    # ── Warm-start from a previous checkpoint (strict=False) ─────────────────
    if args.init_checkpoint is not None and os.path.exists(args.init_checkpoint):
        ckpt = torch.load(args.init_checkpoint, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        if is_main:
            print(f"[warm-start] loaded {args.init_checkpoint}")
            print(f"  missing keys (new modules, random init): {len(missing)}")
            print(f"  unexpected keys (ignored): {len(unexpected)}")
    elif args.init_checkpoint is not None:
        if is_main:
            print(f"[warm-start] WARNING: {args.init_checkpoint} not found, training from scratch.")

    # ── SupCon projection head ────────────────────────────────────────────────
    proj_head = None
    if args.supcon_weight > 0.0:
        proj_head = SupConProjectionHead(d_model=args.d_model, proj_dim=128).to(device)
        if is_main:
            print(f"[SupCon] weight={args.supcon_weight}, temp={args.supcon_temp}, "
                  f"proj_dim=128")

    # ── Per-class caps ────────────────────────────────────────────────────────
    per_class_caps = None
    if args.per_class_caps is not None:
        per_class_caps = [int(x.strip()) for x in args.per_class_caps.split(",")]
        if is_main:
            print(f"[per_class_caps] {per_class_caps}")

    class_recall_weights = None
    if args.class_recall_weights is not None:
        class_recall_weights = [float(x.strip()) for x in args.class_recall_weights.split(",")]
        if is_main:
            print(f"[class_recall_weights] {class_recall_weights}")

    # ── DDP: wrap model after QPL boundary init (boundaries are part of model) ─
    model = model.to(device)
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank])

    model, history = train_ft_model(
        model, X_train, y_train,
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        val_fraction=args.val_fraction,
        X_val_external=_X_val_external,
        y_val_external=_y_val_external,
        lr_schedule=args.lr_schedule,
        swa_start=args.swa_start,
        balanced_sampler=args.balanced_sampler,
        checkpoint_dir=args.output,
        loss_type=args.loss_type,
        oversample_minority=args.oversample_minority,
        loss_alpha=args.loss_alpha,
        oversample_cap=args.oversample_cap,
        per_class_caps=per_class_caps,
        oversample_reshuffle=args.oversample_reshuffle,
        class_recall_weights=class_recall_weights,
        recall_threshold=args.recall_threshold,
        supcon_weight=args.supcon_weight,
        supcon_temp=args.supcon_temp,
        proj_head=proj_head,
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        is_main=is_main,
    )

    # ── Unwrap DDP before post-training steps ────────────────────────────────
    raw_model = model.module if hasattr(model, "module") else model

    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()   # ensure all ranks finish training before rank-0 saves

    # ── Post-training (rank-0 only) ───────────────────────────────────────────
    if not is_main:
        if world_size > 1:
            dist.destroy_process_group()
        return

    # Find per-class additive threshold offsets that maximise BA on training data.
    print("Calibrating decision thresholds on training data ...")
    probs_train = predict_proba_torch(raw_model, X_train, batch_size=1024, device=device)
    thresholds  = calibrate_thresholds(probs_train, y_train, len(le.classes_))
    np.save(os.path.join(args.output, "thresholds.npy"), thresholds)
    pred_train_cal = (probs_train + thresholds).argmax(axis=1)
    ba_train_cal   = balanced_accuracy_score(y_train, pred_train_cal)
    ba_train_raw   = balanced_accuracy_score(y_train, probs_train.argmax(axis=1))
    print(f"  Train BA (raw): {ba_train_raw:.4f}  → calibrated: {ba_train_cal:.4f}")
    print(f"  Thresholds: {thresholds.round(4).tolist()}")

    probs_test   = predict_proba_torch(raw_model, X_test, batch_size=1024, device=device)
    pred_real    = (probs_test + thresholds).argmax(axis=1)
    metrics_real = compute_metrics(y_test, pred_real, le)

    # Prefer the incrementally-saved best checkpoint if it exists
    ckpt_path = os.path.join(args.output, "checkpoint_best.pt")
    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location="cpu")
        raw_model.load_state_dict(state_dict)
        print(f"Loaded best checkpoint from {ckpt_path}")
    state_dict = raw_model.state_dict()
    torch.save(state_dict, os.path.join(args.output, "model.pt"))
    torch.save(state_dict, os.path.join(args.output, "model_best.pt"))
    if args.tokenizer == "qpl":
        torch.save(raw_model.tokenizer.boundaries.cpu(),
                   os.path.join(args.output, "qpl_boundaries.pt"))
    save_training_curve(
        history,
        os.path.join(args.output, "training_curve.png"),
        "FT-Transformer v3 training curve",
    )
    save_json(history,          os.path.join(args.output, "training_history.json"))
    # Overwrite model_meta.json with training_complete=True and final metrics
    save_json({
        "model_type": "ft_transformer_v3",
        "n_features": X_train.shape[1],
        "n_classes":  len(le.classes_),
        "d_model":    args.d_model,
        "n_heads":    args.n_heads,
        "n_layers":   args.n_layers,
        "d_ff":       args.d_ff,
        "tokenizer":  args.tokenizer,
        "n_plr_freqs": args.n_plr_freqs,
        "n_qpl_bins": args.n_qpl_bins,
        "balanced_sampler": args.balanced_sampler,
        "add_zero_indicators": args.add_zero_indicators,
        "n_zero_indicator_cols": int(zi_mask.sum()) if zi_mask is not None else 0,
        "use_intersample_attn": args.use_intersample_attn,
        "use_feat_norm":  use_feat_norm,
        "feat_dropout":   args.feat_dropout,
        "focal_gamma":    args.focal_gamma,
        "use_proto":      args.use_proto,
        "use_pooled_head": use_pooled_head,
        "pool_type":      args.pool,
        "mixup_alpha":    args.mixup_alpha,
        "val_fraction":   args.val_fraction,
        "label_smoothing": args.label_smoothing,
        "lr_schedule":    args.lr_schedule,
        "use_daft_gate":  args.use_daft_gate,
        "selection_metric": ("val_balanced_accuracy" if _manifest_mode
                              else ("val_loss" if args.val_fraction > 0 else "train_loss")),
        "split_source":   "manifest" if _manifest_mode else "internal",
        "best_artifact":  "model_best.pt",
        "training_complete": True,
    }, os.path.join(args.output, "model_meta.json"))
    # scaler/feature_names/classes/split_info were already saved early;
    # re-save here so they reflect the final state (identical, but explicit).
    joblib.dump(scaler,         os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names,  os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta,             os.path.join(args.output, "split_info.json"))
    save_json(metrics_real,     os.path.join(args.output, "metrics_real.json"))
    save_confusion(
        metrics_real["confusion_matrix"], le.classes_,
        "FT-Transformer v3: Real 30% test",
        os.path.join(args.output, "cm_real.png"),
    )
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in [
            "accuracy", "balanced_accuracy", "macro_precision",
            "macro_recall", "macro_f1", "weighted_f1",
        ]}}],
        os.path.join(args.output, "summary_metrics.csv"),
    )
    print(f"Saved FT-Transformer v3 outputs to {args.output}")
    if world_size > 1:
        import torch.distributed as dist
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
