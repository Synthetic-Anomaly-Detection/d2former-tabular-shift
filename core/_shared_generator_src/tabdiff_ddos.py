# -*- coding: utf-8 -*-
"""
TabDiff-style baseline for DDoS tabular synthesis.
Mixed-feature denoiser: continuous features via conditional diffusion,
static/discrete features restored with class-aware nearest-neighbor matching.
Generation count is proportional to real class distribution via --multiply_factor.
"""

import argparse
import os
import sys
import warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

from generator_common import (
    load_csvs,
    nearest_neighbor_static_fill,
    preprocess,
    restore_dataframe,
    save_dist_plot,
    save_loss_plot,
    set_seed,
)

warnings.filterwarnings("ignore")


class Config:
    OUTPUT_DIR = "./output_tabdiff"
    CHECKPOINT_DIR = "./checkpoints_tabdiff"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    EPOCHS = 300
    BATCH_SIZE = 512
    LR = 1e-3
    TIMESTEPS = 500
    HIDDEN = 512


cfg = Config()
set_seed(cfg.SEED)


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t[:, None].float() * freq[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class MixedDenoiser(nn.Module):
    def __init__(self, cont_dim: int, n_classes: int, hidden: int):
        super().__init__()
        self.t_emb = TimeEmbedding(128)
        self.c_emb = nn.Embedding(n_classes, 128)
        self.net = nn.Sequential(
            nn.Linear(cont_dim + 256, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, cont_dim),
        )

    def forward(self, x_t, t, y):
        return self.net(torch.cat([x_t, self.t_emb(t), self.c_emb(y)], dim=-1))


class TabDiffBaseline:
    def __init__(self, cont_dim: int, n_classes: int):
        self.cont_dim = cont_dim
        self.model = MixedDenoiser(cont_dim, n_classes, cfg.HIDDEN).to(cfg.DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.LR, weight_decay=1e-5)
        beta = torch.linspace(1e-4, 0.02, cfg.TIMESTEPS, device=cfg.DEVICE)
        alpha = 1 - beta
        self.alpha = alpha
        self.alpha_bar = torch.cumprod(alpha, dim=0)
        self.beta = beta

    def fit(self, X_cont, y):
        ds = TensorDataset(torch.tensor(X_cont), torch.tensor(y, dtype=torch.long))
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True)
        losses = []
        for epoch in range(1, cfg.EPOCHS + 1):
            self.model.train()
            total = 0.0
            for xb, yb in loader:
                xb = xb.to(cfg.DEVICE)
                yb = yb.to(cfg.DEVICE)
                t = torch.randint(0, cfg.TIMESTEPS, (xb.size(0),), device=cfg.DEVICE)
                noise = torch.randn_like(xb)
                x_t = torch.sqrt(self.alpha_bar[t])[:, None] * xb + torch.sqrt(1 - self.alpha_bar[t])[:, None] * noise
                pred = self.model(x_t, t, yb)
                loss = F.mse_loss(pred, noise)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total += loss.item()
            avg = total / max(len(loader), 1)
            losses.append(avg)
            if epoch % 25 == 0 or epoch == 1:
                print(f"  Ep {epoch:4d}/{cfg.EPOCHS} loss={avg:.6f}")
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(cfg.CHECKPOINT_DIR, "tabdiff.pt"))
        return losses

    @torch.no_grad()
    def generate(self, class_id: int, n_samples: int):
        self.model.eval()
        out = []
        for start in range(0, n_samples, cfg.BATCH_SIZE):
            n_this = min(cfg.BATCH_SIZE, n_samples - start)
            x = torch.randn(n_this, self.cont_dim, device=cfg.DEVICE)
            y = torch.full((n_this,), class_id, dtype=torch.long, device=cfg.DEVICE)
            for step in reversed(range(cfg.TIMESTEPS)):
                t = torch.full((n_this,), step, dtype=torch.long, device=cfg.DEVICE)
                eps = self.model(x, t, y)
                alpha = self.alpha[step]
                alpha_bar = self.alpha_bar[step]
                beta = self.beta[step]
                z = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
                x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * eps) + torch.sqrt(beta) * z
            out.append(x.cpu().numpy())
        return np.concatenate(out, axis=0)


def main():
    parser = argparse.ArgumentParser(description="TabDiff-style DDoS generator")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--multiply_factor", type=float, default=1.0,
                        help="Generate (class_count * multiply_factor) samples per class.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=500)
    parser.add_argument("--output", default="./output_tabdiff/synthetic_ddos.csv")
    parser.add_argument("--generate_only", action="store_true",
                        help="Load checkpoints_tabdiff/tabdiff.pt and only generate synthetic data.")
    parser.add_argument("--force_string_labels", action="store_true")
    parser.add_argument("--max_train_rows", type=int, default=None,
                        help="Cap rows read from CSV to limit memory on large datasets.")
    parser.add_argument("--no_nn_fill", action="store_true",
                        help="Skip nearest_neighbor_static_fill (use QM post-processing instead).")
    args = parser.parse_args()

    cfg.EPOCHS = args.epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.TIMESTEPS = args.timesteps
    cfg.OUTPUT_DIR = os.path.dirname(os.path.abspath(args.output)) or cfg.OUTPUT_DIR

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n{'='*62}")
    print("  TabDiff-style baseline — DDoS Generation")
    print(f"  Device         : {cfg.DEVICE}")
    print(f"  multiply_factor: {args.multiply_factor}")
    print(f"{'='*62}")

    df = load_csvs(args.data, max_rows=args.max_train_rows)
    if args.max_train_rows and len(df) >= args.max_train_rows:
        print(f"  [max_train_rows] Loaded {len(df):,} rows (capped at {args.max_train_rows:,})")
    prepared = preprocess(df, args.label_col)
    del df

    # Compute per-class generation targets from real distribution
    class_counts = Counter(prepared.y.tolist())
    generate_per_class = {cid: max(1, int(count * args.multiply_factor))
                          for cid, count in class_counts.items()}
    print("Class distribution and generation targets:")
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        real_n = class_counts.get(cid, 0)
        gen_n = generate_per_class.get(cid, 0)
        print(f"  {cname}: real={real_n:,}  generate={gen_n:,}")

    cont_idx = (
        prepared.continuous_idx
        if prepared.continuous_idx is not None and len(prepared.continuous_idx) > 0
        else np.arange(prepared.X_scaled.shape[1], dtype=int)
    )
    X_cont = prepared.X_scaled[:, cont_idx]
    model = TabDiffBaseline(X_cont.shape[1], len(prepared.label_encoder.classes_))
    checkpoint = os.path.join(cfg.CHECKPOINT_DIR, "tabdiff.pt")
    if args.generate_only:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Missing checkpoint for --generate_only: {checkpoint}")
        print(f"  Loading checkpoint: {checkpoint}")
        model.model.load_state_dict(torch.load(checkpoint, map_location=cfg.DEVICE))
    else:
        losses = model.fit(X_cont, prepared.y)
        save_loss_plot(losses, "TabDiff-style Training Loss", cfg.OUTPUT_DIR)

    if args.generate_only:
        if os.path.exists(args.output):
            os.remove(args.output)
        wrote_header = False
        total_rows = 0
        for cid, cname in enumerate(prepared.label_encoder.classes_):
            n_gen = generate_per_class.get(cid, 1)
            print(f"\n  Generating class '{cname}'  ({n_gen:,} samples)")
            for start in range(0, n_gen, cfg.BATCH_SIZE):
                n_this = min(cfg.BATCH_SIZE, n_gen - start)
                x_cont = model.generate(cid, n_this)
                full = np.zeros((len(x_cont), prepared.X_scaled.shape[1]), dtype=np.float32)
                full[:, cont_idx] = x_cont
                if not args.no_nn_fill:
                    full = nearest_neighbor_static_fill(
                        prepared.X_scaled, prepared.y, full,
                        np.full(len(full), cid), prepared.continuous_idx, prepared.static_idx
                    )
                synth_chunk = restore_dataframe(full, prepared, args.force_string_labels, np.full(len(full), cid))
                synth_chunk.to_csv(args.output, mode="a", header=not wrote_header, index=False, float_format="%.8f")
                wrote_header = True
                total_rows += len(synth_chunk)
        print(f"\n  Saved → {args.output}")
        print(f"\nDone. Rows: {total_rows:,}")
        return

    xs, cs = [], []
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        n_gen = generate_per_class.get(cid, 1)
        print(f"\n  Generating class '{cname}'  ({n_gen:,} samples)")
        x_cont = model.generate(cid, n_gen)
        full = np.zeros((len(x_cont), prepared.X_scaled.shape[1]), dtype=np.float32)
        full[:, cont_idx] = x_cont
        if not args.no_nn_fill:
            full = nearest_neighbor_static_fill(
                prepared.X_scaled, prepared.y, full,
                np.full(len(full), cid), prepared.continuous_idx, prepared.static_idx
            )
        xs.append(full)
        cs.append(np.full(len(full), cid))

    X_syn_sc = np.vstack(xs)
    class_ids = np.concatenate(cs)
    synth = restore_dataframe(X_syn_sc, prepared, args.force_string_labels, class_ids)
    synth.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\n  Saved → {args.output}")
    save_dist_plot(prepared.X_scaled, X_syn_sc, prepared.feature_names, cfg.OUTPUT_DIR, "Real vs Synthetic (TabDiff-style)")
    print(f"\nDone. Rows: {len(synth):,}")


if __name__ == "__main__":
    main()
