"""
SCARF-style self-supervised pre-training for FT-Transformer.

Reference: Bahri et al., "SCARF: Self-Supervised Contrastive Learning using
Random Feature Corruption", ICLR 2022.

Phase 1 (this script): Pre-train the FT-Transformer encoder on ALL rows
(train + test) without using labels.  Each batch produces a "corrupted" view
of every sample by swapping ~30 % of its features with values drawn from
randomly selected other samples in the mini-batch (marginal corruption).
The encoder must learn to produce embeddings that are similar for the
original and its corrupted counterpart, and dissimilar for different samples.
Loss: NT-Xent (InfoNCE) between original and corrupted CLS embeddings.

Phase 2 (train_ft_transformer.py --init_checkpoint): Load the pre-trained
encoder weights (strict=False) and fine-tune with MacroRecallLoss.

Output: pretrained_encoder.pt  (raw model state dict, no projection head)

Usage:
    python pretrain_ft_scarf.py \
        --real BCCC_merged.csv \
        --output pretrain_output \
        --epochs 100 \
        --corruption_rate 0.3 \
        --tokenizer qpl \
        --n_qpl_bins 128 \
        --d_model 256 --n_heads 8 --n_layers 6 --d_ff 512 \
        --batch_size 1024 --lr 1e-3 --temperature 0.5
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler

# Reuse model classes from the main training script
sys.path.insert(0, os.path.dirname(__file__))
from train_ft_transformer import FTTransformer
from detector_common import set_seed, save_json


# ── NT-Xent (InfoNCE) loss ────────────────────────────────────────────────────
class NTXentLoss(nn.Module):
    """
    Normalised temperature-scaled cross-entropy loss.
    Given pairs (z_i, z_j) where i and j are the original and corrupted views
    of the same sample, the loss pulls them together and pushes apart all
    other pairs within the batch.
    """
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # z1, z2: [B, D], L2-normalised
        B = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)  # [2B, D]
        z = F.normalize(z, dim=1)
        sim = torch.matmul(z, z.T) / self.temperature  # [2B, 2B]
        # Mask diagonal (self-similarity)
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(mask, -1e9)
        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B, device=z.device),
        ])
        return F.cross_entropy(sim, labels)


# ── Projection head for contrastive pre-training ─────────────────────────────
class ScarfProjectionHead(nn.Module):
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


# ── Feature corruption (marginal sampling within batch) ──────────────────────
def corrupt_features(x: torch.Tensor, corruption_rate: float) -> torch.Tensor:
    """
    For each feature independently, replace the value with the value from a
    randomly drawn other sample in the same batch with probability
    corruption_rate.  This samples from the empirical marginal distribution.
    """
    B, F = x.shape
    device = x.device
    mask = torch.bernoulli(torch.full((B, F), corruption_rate, device=device)).bool()
    # Random row indices for each (sample, feature) pair
    rand_rows = torch.randint(0, B, (B, F), device=device)
    # Gather corrupted values
    corrupted_vals = x[rand_rows, torch.arange(F, device=device).unsqueeze(0).expand(B, F)]
    x_corrupt = x.clone()
    x_corrupt[mask] = corrupted_vals[mask]
    return x_corrupt


# ── Pre-training loop ─────────────────────────────────────────────────────────
def pretrain(model, proj_head, X_all, args, device):
    criterion = NTXentLoss(temperature=args.temperature)
    params = list(model.parameters()) + list(proj_head.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3
    )

    N = len(X_all)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        proj_head.train()
        perm = np.random.permutation(N)
        ep_loss, ep_n = 0.0, 0
        for start in range(0, N, args.batch_size):
            idx = perm[start:start + args.batch_size]
            if len(idx) < 2:
                continue
            xb = torch.tensor(X_all[idx], dtype=torch.float32, device=device)
            xb_corrupt = corrupt_features(xb, args.corruption_rate)

            optimizer.zero_grad()
            # Forward: get CLS embedding for original and corrupted views
            # FTTransformer.forward with return_embedding=True → (cls_vec, logits)
            z1_raw, _ = model(xb, return_embedding=True)
            z2_raw, _ = model(xb_corrupt, return_embedding=True)
            z1 = proj_head(z1_raw)
            z2 = proj_head(z2_raw)
            loss = criterion(z1, z2)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            ep_loss += loss.item() * len(idx)
            ep_n += len(idx)

        scheduler.step()
        avg = ep_loss / max(ep_n, 1)
        star = " *" if avg < best_loss else ""
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(),
                       os.path.join(args.output, "pretrained_encoder.pt"))
        print(f"Epoch {epoch:3d}/{args.epochs} | scarf_loss={avg:.4f}{star}", flush=True)

    print(f"Pre-training done. Best loss: {best_loss:.4f}")
    print(f"Encoder saved: {os.path.join(args.output, 'pretrained_encoder.pt')}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SCARF pre-training for FT-Transformer")
    parser.add_argument("--real",            required=True)
    parser.add_argument("--output",          required=True)
    parser.add_argument("--label_col",       default=None)
    parser.add_argument("--epochs",          type=int,   default=100)
    parser.add_argument("--batch_size",      type=int,   default=1024)
    parser.add_argument("--lr",              type=float, default=1e-3)
    parser.add_argument("--weight_decay",    type=float, default=1e-5)
    parser.add_argument("--temperature",     type=float, default=0.5)
    parser.add_argument("--corruption_rate", type=float, default=0.3)
    parser.add_argument("--d_model",         type=int,   default=256)
    parser.add_argument("--n_heads",         type=int,   default=8)
    parser.add_argument("--n_layers",        type=int,   default=6)
    parser.add_argument("--d_ff",            type=int,   default=512)
    parser.add_argument("--dropout",         type=float, default=0.0)
    parser.add_argument("--tokenizer",       default="qpl",
                        choices=["efficient", "qpl", "plr"])
    parser.add_argument("--n_qpl_bins",      type=int,   default=128)
    parser.add_argument("--drop_nan_thresh", type=float, default=0.5)
    parser.add_argument("--drop_const_thresh", type=float, default=0.99)
    parser.add_argument("--seed",            type=int,   default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Load ALL rows (no train/test split — labels not needed) ──────────────
    print(f"Loading {args.real} ...")
    df = pd.read_csv(args.real)
    label_col = args.label_col or "label"
    feat_cols = [c for c in df.columns if c != label_col]

    # Feature quality filter (same as train_ft_transformer.py)
    drop_set = set()
    if args.drop_nan_thresh is not None:
        nan_rates = df[feat_cols].isnull().mean()
        drop_set.update(nan_rates[nan_rates > args.drop_nan_thresh].index.tolist())
        print(f"[prefilter] High-NaN (>{args.drop_nan_thresh}): {len(drop_set)} cols dropped")
    if args.drop_const_thresh is not None:
        for col in feat_cols:
            if col in drop_set:
                continue
            vc = df[col].value_counts(normalize=True, dropna=True)
            if len(vc) == 0 or vc.iloc[0] > args.drop_const_thresh:
                drop_set.add(col)
    # Drop non-numeric columns (e.g. flow-ID strings)
    non_numeric = [c for c in feat_cols
                   if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        drop_set.update(non_numeric)
        print(f"[prefilter] Non-numeric: {len(non_numeric)} cols dropped "
              f"(e.g. {non_numeric[:3]})")
    if drop_set:
        df = df.drop(columns=list(drop_set), errors="ignore")
        feat_cols = [c for c in df.columns if c != label_col]
        print(f"[prefilter] Dropped {len(drop_set)} total; "
              f"{len(feat_cols)} features remain")

    X = df[feat_cols].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features (ALL rows, no label split)")

    # Scale
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    # ── Build model ───────────────────────────────────────────────────────────
    n_features = X.shape[1]
    n_classes_dummy = 2  # needed by FTTransformer constructor; head is ignored
    model = FTTransformer(
        n_features, n_classes_dummy,
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff,
        dropout=args.dropout,
        use_feat_norm=False,
        feat_dropout=0.0,
        use_pooled_head=True,
        pool_type="stats",
        tokenizer=args.tokenizer,
        n_qpl_bins=args.n_qpl_bins,
        use_intersample_attn=False,
    )

    if args.tokenizer == "qpl":
        print(f"Computing QPL boundaries ({args.n_qpl_bins} bins) from all {X.shape[0]} rows ...")
        model.tokenizer.set_boundaries(X)
        print("  done.")

    model = model.to(device)
    proj_head = ScarfProjectionHead(d_model=args.d_model, proj_dim=128).to(device)

    # Save feature names and scaler so fine-tuning script can reuse them
    joblib.dump(scaler,    os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feat_cols, os.path.join(args.output, "feature_names.pkl"))
    save_json({
        "n_features":  n_features,
        "d_model":     args.d_model,
        "n_heads":     args.n_heads,
        "n_layers":    args.n_layers,
        "d_ff":        args.d_ff,
        "tokenizer":   args.tokenizer,
        "n_qpl_bins":  args.n_qpl_bins,
        "corruption_rate": args.corruption_rate,
        "temperature": args.temperature,
    }, os.path.join(args.output, "pretrain_meta.json"))

    pretrain(model, proj_head, X, args, device)


if __name__ == "__main__":
    main()
