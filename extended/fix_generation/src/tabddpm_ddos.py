# -*- coding: utf-8 -*-
"""
TabDDPM-style baseline for DDoS tabular synthesis.
This is a practical conditional DDPM implementation built on the shared DDoS preprocessing
pipeline so it can be run side-by-side with the other generators.
"""

import argparse
import os
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

GENERATOR_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if GENERATOR_ROOT not in sys.path:
    sys.path.insert(0, GENERATOR_ROOT)

from generator_common import (
    _detect_label_col,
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
    OUTPUT_DIR = "./output_tabddpm"
    CHECKPOINT_DIR = "./checkpoints_tabddpm"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    EPOCHS = 300
    BATCH_SIZE = 512
    LR = 1e-3
    TIMESTEPS = 1000
    HIDDEN = 512


cfg = Config()
set_seed(cfg.SEED)


def scale_hidden(n_features):
    if n_features < 30:
        return 256
    if n_features < 100:
        return 512
    return 1024


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return emb


class DenoiseMLP(nn.Module):
    def __init__(self, data_dim: int, n_classes: int, hidden: int):
        super().__init__()
        self.time_emb = TimeEmbedding(128)
        self.class_emb = nn.Embedding(n_classes, 128)
        in_dim = data_dim + 256
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x_t, self.time_emb(t), self.class_emb(y)], dim=-1)
        return self.net(h)


class TabDDPM:
    def __init__(self, data_dim: int, n_classes: int):
        self.data_dim = data_dim
        self.n_classes = n_classes
        cfg.HIDDEN = scale_hidden(data_dim)
        self.model = DenoiseMLP(data_dim, n_classes, cfg.HIDDEN).to(cfg.DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.LR, weight_decay=1e-5)

        beta = torch.linspace(1e-4, 0.02, cfg.TIMESTEPS, device=cfg.DEVICE)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def q_sample(self, x0, t, noise):
        return self.sqrt_alpha_bar[t][:, None] * x0 + self.sqrt_one_minus_alpha_bar[t][:, None] * noise

    def train_epoch(self, loader):
        self.model.train()
        total = 0.0
        for xb, yb in loader:
            xb = xb.to(cfg.DEVICE)
            yb = yb.to(cfg.DEVICE)
            t = torch.randint(0, cfg.TIMESTEPS, (xb.size(0),), device=cfg.DEVICE)
            noise = torch.randn_like(xb)
            x_t = self.q_sample(xb, t, noise)
            pred = self.model(x_t, t, yb)
            loss = F.mse_loss(pred, noise)
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            total += loss.item()
        return total / max(len(loader), 1)

    def fit(self, X, y):
        x_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        y_tensor = torch.from_numpy(np.asarray(y, dtype=np.int64)).long()
        ds = TensorDataset(x_tensor, y_tensor)
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True)
        losses = []
        for epoch in range(1, cfg.EPOCHS + 1):
            loss = self.train_epoch(loader)
            losses.append(loss)
            if epoch % 25 == 0 or epoch == 1:
                print(f"  Ep {epoch:4d}/{cfg.EPOCHS} loss={loss:.6f}")
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(cfg.CHECKPOINT_DIR, "tabddpm.pt"))
        return losses

    @torch.no_grad()
    def generate(self, class_id: int, n_samples: int, batch_size: int = 1024):
        self.model.eval()
        all_samples = []
        for start in range(0, n_samples, batch_size):
            n_this = min(batch_size, n_samples - start)
            x = torch.randn(n_this, self.data_dim, device=cfg.DEVICE)
            y = torch.full((n_this,), class_id, dtype=torch.long, device=cfg.DEVICE)
            for step in reversed(range(cfg.TIMESTEPS)):
                t = torch.full((n_this,), step, dtype=torch.long, device=cfg.DEVICE)
                eps = self.model(x, t, y)
                alpha = self.alpha[step]
                alpha_bar = self.alpha_bar[step]
                beta = self.beta[step]
                z = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
                x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * eps) + torch.sqrt(beta) * z
            all_samples.append(x.cpu().numpy())
        return np.concatenate(all_samples, axis=0)


def main():
    parser = argparse.ArgumentParser(description="TabDDPM-style DDoS generator")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--multiply_factor", type=float, default=1.0,
                        help="Generate (class_count * multiply_factor) samples per class.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--output", default="./output_tabddpm/synthetic_ddos.csv")
    parser.add_argument("--generate_only", action="store_true",
                        help="Load checkpoints_tabddpm/tabddpm.pt and only generate synthetic data.")
    parser.add_argument("--force_string_labels", action="store_true")
    parser.add_argument("--max_train_rows", type=int, default=None,
                        help="Cap rows read from CSV to limit memory on large datasets.")
    parser.add_argument(
        "--max_rows_per_class",
        type=int,
        default=None,
        help="Cap training rows per class to reduce memory and ensure minority classes are represented.",
    )
    args = parser.parse_args()

    cfg.EPOCHS = args.epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.TIMESTEPS = args.timesteps
    cfg.OUTPUT_DIR = os.path.dirname(os.path.abspath(args.output)) or cfg.OUTPUT_DIR

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n{'='*62}")
    print("  TabDDPM-style baseline — DDoS Generation")
    print(f"  Device         : {cfg.DEVICE}")
    print(f"  multiply_factor: {args.multiply_factor}")
    print(f"{'='*62}")

    df = load_csvs(args.data, max_rows=args.max_train_rows)
    if args.max_train_rows and len(df) >= args.max_train_rows:
        print(f"  [max_train_rows] Loaded {len(df):,} rows (capped at {args.max_train_rows:,})")

    # Per-class cap: compute original distribution first, then cap for training.
    original_class_counts_raw = None
    if args.max_rows_per_class is not None:
        raw_lc = _detect_label_col(df, args.label_col)
        raw_labels = df[raw_lc].astype(str).str.strip().replace({"0.0": "0", "1.0": "1"})
        original_class_counts_raw = dict(raw_labels.value_counts())
        parts = []
        for cv, grp in df.groupby(raw_lc):
            n_cap = min(len(grp), args.max_rows_per_class)
            parts.append(grp.sample(n=n_cap, random_state=42) if len(grp) > n_cap else grp)
        df = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"  [max_rows_per_class={args.max_rows_per_class}] Training on {len(df):,} rows "
              f"({len(parts)} classes represented)")

    prepared = preprocess(df, args.label_col)
    del df

    if original_class_counts_raw is not None:
        reverse_numeric_map = {"Benign": "0", "Attack": "1"}
        class_counts = Counter()
        for cid, cname in enumerate(prepared.label_encoder.classes_):
            raw_count = original_class_counts_raw.get(
                cname, original_class_counts_raw.get(reverse_numeric_map.get(cname, ""), 0)
            )
            class_counts[cid] = max(1, raw_count)
    else:
        class_counts = Counter(prepared.y.tolist())

    generate_per_class = {cid: max(1, int(count * args.multiply_factor))
                          for cid, count in class_counts.items()}
    print("Class distribution and generation targets:")
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        real_n = class_counts.get(cid, 0)
        gen_n = generate_per_class.get(cid, 0)
        print(f"  {cname}: real={real_n:,}  generate={gen_n:,}")

    model = TabDDPM(prepared.X_scaled.shape[1], len(prepared.label_encoder.classes_))
    checkpoint = os.path.join(cfg.CHECKPOINT_DIR, "tabddpm.pt")
    if args.generate_only:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Missing checkpoint for --generate_only: {checkpoint}")
        print(f"  Loading checkpoint: {checkpoint}")
        model.model.load_state_dict(torch.load(checkpoint, map_location=cfg.DEVICE))
    else:
        losses = model.fit(prepared.X_scaled, prepared.y)
        save_loss_plot(losses, "TabDDPM-style Training Loss", cfg.OUTPUT_DIR)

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
                x = model.generate(cid, n_this, batch_size=cfg.BATCH_SIZE)
                x = nearest_neighbor_static_fill(
                    prepared.X_scaled, prepared.y, x,
                    np.full(len(x), cid), prepared.continuous_idx, prepared.static_idx
                )
                synth_chunk = restore_dataframe(x, prepared, args.force_string_labels, np.full(len(x), cid))
                synth_chunk.to_csv(args.output, mode="a", header=not wrote_header, index=False, float_format="%.8f")
                wrote_header = True
                total_rows += len(synth_chunk)
        print(f"\n  Saved -> {args.output}")
        print(f"\nDone. Rows: {total_rows:,}")
        return

    # Stream one class at a time to avoid accumulating all generated rows in RAM.
    if os.path.exists(args.output):
        os.remove(args.output)
    wrote_header = False
    total_rows = 0
    X_syn_sample = []  # small per-class sample for dist plot only
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        n_gen = generate_per_class.get(cid, 1)
        print(f"\n  Generating class '{cname}'  ({n_gen:,} samples)")
        x = model.generate(cid, n_gen)
        x = nearest_neighbor_static_fill(
            prepared.X_scaled, prepared.y, x,
            np.full(len(x), cid), prepared.continuous_idx, prepared.static_idx
        )
        X_syn_sample.append(x[:min(len(x), 2000)])
        synth_chunk = restore_dataframe(x, prepared, args.force_string_labels, np.full(len(x), cid))
        synth_chunk.to_csv(args.output, mode="a", header=not wrote_header, index=False, float_format="%.8f")
        wrote_header = True
        total_rows += len(synth_chunk)
        del x, synth_chunk

    print(f"\n  Saved → {args.output}")
    X_syn_sc = np.vstack(X_syn_sample)
    save_dist_plot(prepared.X_scaled[:min(len(prepared.X_scaled), 16000)], X_syn_sc,
                   prepared.feature_names, cfg.OUTPUT_DIR, "Real vs Synthetic (TabDDPM-style)")
    print(f"\nDone. Rows: {total_rows:,}")


if __name__ == "__main__":
    main()
