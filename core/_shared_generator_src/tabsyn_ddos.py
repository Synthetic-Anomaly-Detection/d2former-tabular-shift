# -*- coding: utf-8 -*-
"""
TabSyn-style baseline for DDoS tabular synthesis.
Autoencoder + latent diffusion pipeline.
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
    OUTPUT_DIR = "./output_tabsyn"
    CHECKPOINT_DIR = "./checkpoints_tabsyn"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    AE_EPOCHS = 150
    DIFF_EPOCHS = 250
    BATCH_SIZE = 512
    LR = 1e-3
    LATENT_DIM = 64
    TIMESTEPS = 500


cfg = Config()
set_seed(cfg.SEED)


def pick_latent_dim(n_features: int) -> int:
    if n_features < 30:
        return 32
    if n_features < 100:
        return 64
    return 128


class AutoEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        hidden = max(256, min(1024, in_dim * 4))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t[:, None].float() * freq[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class LatentDenoiser(nn.Module):
    def __init__(self, latent_dim: int, n_classes: int):
        super().__init__()
        self.t_emb = TimeEmbedding(128)
        self.c_emb = nn.Embedding(n_classes, 128)
        hidden = max(256, latent_dim * 8)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 256, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z_t, t, y):
        return self.net(torch.cat([z_t, self.t_emb(t), self.c_emb(y)], dim=-1))


class TabSynBaseline:
    def __init__(self, input_dim: int, n_classes: int):
        cfg.LATENT_DIM = pick_latent_dim(input_dim)
        self.autoencoder = AutoEncoder(input_dim, cfg.LATENT_DIM).to(cfg.DEVICE)
        self.denoiser = LatentDenoiser(cfg.LATENT_DIM, n_classes).to(cfg.DEVICE)
        self.ae_opt = torch.optim.AdamW(self.autoencoder.parameters(), lr=cfg.LR)
        self.diff_opt = torch.optim.AdamW(self.denoiser.parameters(), lr=cfg.LR)
        beta = torch.linspace(1e-4, 0.02, cfg.TIMESTEPS, device=cfg.DEVICE)
        alpha = 1 - beta
        self.alpha = alpha
        self.alpha_bar = torch.cumprod(alpha, dim=0)
        self.beta = beta

    def fit_autoencoder(self, X):
        ds = TensorDataset(torch.tensor(X))
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True)
        losses = []
        for epoch in range(1, cfg.AE_EPOCHS + 1):
            self.autoencoder.train()
            total = 0.0
            for (xb,) in loader:
                xb = xb.to(cfg.DEVICE)
                x_hat, _ = self.autoencoder(xb)
                loss = F.mse_loss(x_hat, xb)
                self.ae_opt.zero_grad()
                loss.backward()
                self.ae_opt.step()
                total += loss.item()
            avg = total / max(len(loader), 1)
            losses.append(avg)
            if epoch % 25 == 0 or epoch == 1:
                print(f"  AE Ep {epoch:4d}/{cfg.AE_EPOCHS} loss={avg:.6f}")
        return losses

    def encode(self, X):
        self.autoencoder.eval()
        with torch.no_grad():
            z = []
            for start in range(0, len(X), cfg.BATCH_SIZE):
                xb = torch.tensor(X[start:start+cfg.BATCH_SIZE], device=cfg.DEVICE)
                z.append(self.autoencoder.encoder(xb).cpu().numpy())
        return np.concatenate(z, axis=0)

    def fit_latent_diffusion(self, Z, y):
        ds = TensorDataset(torch.tensor(Z), torch.tensor(y, dtype=torch.long))
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True)
        losses = []
        for epoch in range(1, cfg.DIFF_EPOCHS + 1):
            self.denoiser.train()
            total = 0.0
            for zb, yb in loader:
                zb = zb.to(cfg.DEVICE)
                yb = yb.to(cfg.DEVICE)
                t = torch.randint(0, cfg.TIMESTEPS, (zb.size(0),), device=cfg.DEVICE)
                noise = torch.randn_like(zb)
                z_t = torch.sqrt(self.alpha_bar[t])[:, None] * zb + torch.sqrt(1 - self.alpha_bar[t])[:, None] * noise
                pred = self.denoiser(z_t, t, yb)
                loss = F.mse_loss(pred, noise)
                self.diff_opt.zero_grad()
                loss.backward()
                self.diff_opt.step()
                total += loss.item()
            avg = total / max(len(loader), 1)
            losses.append(avg)
            if epoch % 25 == 0 or epoch == 1:
                print(f"  Diff Ep {epoch:4d}/{cfg.DIFF_EPOCHS} loss={avg:.6f}")
        return losses

    @torch.no_grad()
    def generate(self, class_id: int, n_samples: int):
        self.denoiser.eval()
        self.autoencoder.eval()
        out = []
        for start in range(0, n_samples, cfg.BATCH_SIZE):
            n_this = min(cfg.BATCH_SIZE, n_samples - start)
            z = torch.randn(n_this, cfg.LATENT_DIM, device=cfg.DEVICE)
            y = torch.full((n_this,), class_id, dtype=torch.long, device=cfg.DEVICE)
            for step in reversed(range(cfg.TIMESTEPS)):
                t = torch.full((n_this,), step, dtype=torch.long, device=cfg.DEVICE)
                eps = self.denoiser(z, t, y)
                alpha = self.alpha[step]
                alpha_bar = self.alpha_bar[step]
                beta = self.beta[step]
                noise = torch.randn_like(z) if step > 0 else torch.zeros_like(z)
                z = (1 / torch.sqrt(alpha)) * (z - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * eps) + torch.sqrt(beta) * noise
            x = self.autoencoder.decoder(z)
            out.append(x.cpu().numpy())
        return np.concatenate(out, axis=0)


def main():
    parser = argparse.ArgumentParser(description="TabSyn-style DDoS generator")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--multiply_factor", type=float, default=1.0,
                        help="Generate (class_count * multiply_factor) samples per class.")
    parser.add_argument("--ae_epochs", type=int, default=150)
    parser.add_argument("--diff_epochs", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=500)
    parser.add_argument("--output", default="./output_tabsyn/synthetic_ddos.csv")
    parser.add_argument("--generate_only", action="store_true",
                        help="Load checkpoints_tabsyn/*.pt and only generate synthetic data.")
    parser.add_argument("--force_string_labels", action="store_true")
    parser.add_argument("--max_train_rows", type=int, default=None,
                        help="Cap rows read from CSV to limit memory on large datasets.")
    parser.add_argument("--no_nn_fill", action="store_true",
                        help="Skip nearest_neighbor_static_fill (use QM post-processing instead).")
    args = parser.parse_args()

    cfg.AE_EPOCHS = args.ae_epochs
    cfg.DIFF_EPOCHS = args.diff_epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.TIMESTEPS = args.timesteps
    cfg.OUTPUT_DIR = os.path.dirname(os.path.abspath(args.output)) or cfg.OUTPUT_DIR

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n{'='*62}")
    print("  TabSyn-style baseline — DDoS Generation")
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

    model = TabSynBaseline(prepared.X_scaled.shape[1], len(prepared.label_encoder.classes_))
    ae_checkpoint = os.path.join(cfg.CHECKPOINT_DIR, "tabsyn_ae.pt")
    diff_checkpoint = os.path.join(cfg.CHECKPOINT_DIR, "tabsyn_diffusion.pt")
    if args.generate_only:
        missing = [p for p in [ae_checkpoint, diff_checkpoint] if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Missing checkpoint(s) for --generate_only: {missing}")
        print(f"  Loading checkpoint: {ae_checkpoint}")
        model.autoencoder.load_state_dict(torch.load(ae_checkpoint, map_location=cfg.DEVICE))
        print(f"  Loading checkpoint: {diff_checkpoint}")
        model.denoiser.load_state_dict(torch.load(diff_checkpoint, map_location=cfg.DEVICE))
    else:
        ae_losses = model.fit_autoencoder(prepared.X_scaled)
        Z = model.encode(prepared.X_scaled)
        diff_losses = model.fit_latent_diffusion(Z, prepared.y)
        save_loss_plot(ae_losses, "TabSyn-style AE Loss", cfg.OUTPUT_DIR)
        save_loss_plot(diff_losses, "TabSyn-style Diffusion Loss", cfg.OUTPUT_DIR)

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
                x = model.generate(cid, n_this)
                x = nearest_neighbor_static_fill(
                    prepared.X_scaled, prepared.y, x,
                    np.full(len(x), cid), prepared.continuous_idx, prepared.static_idx
                )
                synth_chunk = restore_dataframe(x, prepared, args.force_string_labels, np.full(len(x), cid))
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
        x = model.generate(cid, n_gen)
        if not args.no_nn_fill:
            x = nearest_neighbor_static_fill(
                prepared.X_scaled, prepared.y, x,
                np.full(len(x), cid), prepared.continuous_idx, prepared.static_idx
            )
        xs.append(x)
        cs.append(np.full(len(x), cid))

    X_syn_sc = np.vstack(xs)
    class_ids = np.concatenate(cs)
    synth = restore_dataframe(X_syn_sc, prepared, args.force_string_labels, class_ids)
    synth.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\n  Saved → {args.output}")
    save_dist_plot(prepared.X_scaled, X_syn_sc, prepared.feature_names, cfg.OUTPUT_DIR, "Real vs Synthetic (TabSyn-style)")
    if not args.generate_only:
        torch.save(model.autoencoder.state_dict(), os.path.join(cfg.CHECKPOINT_DIR, "tabsyn_ae.pt"))
        torch.save(model.denoiser.state_dict(), os.path.join(cfg.CHECKPOINT_DIR, "tabsyn_diffusion.pt"))
    print(f"\nDone. Rows: {len(synth):,}")


if __name__ == "__main__":
    main()
