# -*- coding: utf-8 -*-
"""
TabbyFlow-OT: Flow Matching Generator for DDoS.
Generation count is proportional to real class distribution via --multiply_factor.
"""

import os
import math
import argparse
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchdiffeq import odeint

warnings.filterwarnings("ignore")

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

from generator_common import load_csvs, preprocess, restore_dataframe, set_seed


# ================= CONFIG =================
class Config:
    CHECKPOINT_DIR = "./checkpoints_tabbyflow"
    OUTPUT_DIR = "./output_tabbyflow"

    EMBED_DIM = 128
    FLOW_LR = 1e-3
    FLOW_EPOCHS = 1000
    FLOW_BATCH = 2048

    ODE_METHOD = "dopri5"
    ODE_RTOL = 1e-3
    ODE_ATOL = 1e-4

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

cfg = Config()
set_seed(cfg.SEED)


def save_loss_artifacts(losses, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    loss_path = os.path.join(out_dir, "train_losses.csv")
    pd.DataFrame({"epoch": np.arange(len(losses)), "loss": losses}).to_csv(loss_path, index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(losses)
    plt.title("TabbyFlow-OT Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "train_losses.png"), dpi=160)
    plt.close()


# ================= MODEL =================
class SinusoidalEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        emb = t[:, None] * freq[None]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)

class VectorFieldNet(nn.Module):
    def __init__(self, dim, n_classes):
        super().__init__()
        self.t_emb = SinusoidalEmb(cfg.EMBED_DIM)
        self.c_emb = nn.Embedding(n_classes, cfg.EMBED_DIM)

        self.net = nn.Sequential(
            nn.Linear(dim + cfg.EMBED_DIM * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, dim)
        )

    def forward(self, z, t, c):
        t_emb = self.t_emb(t)
        c_emb = self.c_emb(c)
        return self.net(torch.cat([z, t_emb, c_emb], dim=-1))

class TabbyFlowOT:
    def __init__(self, dim, n_classes):
        self.model = VectorFieldNet(dim, n_classes).to(cfg.DEVICE)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.FLOW_LR)

    def load_partial(self, path):
        """Load a mid-training checkpoint. Returns the next epoch to train from."""
        state = torch.load(path, map_location=cfg.DEVICE)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        epoch = state["epoch"]
        print(f"  Resuming from partial checkpoint: epoch {epoch}")
        return epoch

    def train(self, X, y, checkpoint_dir, start_epoch=0, save_every=100):
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        dl = DataLoader(ds, batch_size=cfg.FLOW_BATCH, shuffle=True)

        losses = []
        partial_path = os.path.join(checkpoint_dir, "tabbyflow_partial.pt")

        for ep in range(start_epoch, cfg.FLOW_EPOCHS):
            loss_sum = 0
            for xb, yb in dl:
                xb, yb = xb.to(cfg.DEVICE), yb.to(cfg.DEVICE)
                t = torch.rand(len(xb), device=cfg.DEVICE)
                z0 = torch.randn_like(xb)
                zt = t[:, None] * xb + (1 - t[:, None]) * z0
                target = xb - z0

                pred = self.model(zt, t, yb)
                loss = F.mse_loss(pred, target)

                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

                loss_sum += loss.item()

            avg_loss = loss_sum / len(dl)
            losses.append(avg_loss)

            if ep % 50 == 0:
                print(f"Epoch {ep} loss {avg_loss:.4f}")

            # Save partial checkpoint every save_every epochs so preempted jobs can resume
            if save_every > 0 and (ep + 1) % save_every == 0:
                torch.save({"model": self.model.state_dict(),
                            "opt": self.opt.state_dict(),
                            "epoch": ep + 1}, partial_path)

        # Remove partial checkpoint once training completes
        if os.path.exists(partial_path):
            os.remove(partial_path)

        return losses

    @torch.no_grad()
    def generate(self, cid, n, dim, batch_size=200000):
        chunks = []
        for start in range(0, n, batch_size):
            bs = min(batch_size, n - start)
            z0 = torch.randn(bs, dim).to(cfg.DEVICE)
            c = torch.full((bs,), cid, dtype=torch.long).to(cfg.DEVICE)

            def f(t, z, _c=c):
                t_batch = torch.full((z.size(0),), t, device=cfg.DEVICE)
                return self.model(z, t_batch, _c)

            t = torch.tensor([0., 1.]).to(cfg.DEVICE)
            z1 = odeint(f, z0, t)[-1]
            chunks.append(z1.cpu().numpy())
            del z0, c, z1
            torch.cuda.empty_cache()
        return np.concatenate(chunks, axis=0)


# ================= MAIN =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--multiply_factor", type=float, default=1.0,
                        help="Generate (class_count * multiply_factor) samples per class.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--output", default="./output_tabbyflow/synthetic.csv")
    parser.add_argument("--generate_only", action="store_true",
                        help="Load checkpoints_tabbyflow/tabbyflow.pt and only generate synthetic data.")
    parser.add_argument("--force_string_labels", action="store_true")
    parser.add_argument("--max_train_rows", type=int, default=None,
                        help="Cap rows read from CSV to limit memory on large datasets.")
    args = parser.parse_args()

    cfg.FLOW_EPOCHS = args.epochs
    cfg.FLOW_BATCH = args.batch_size
    cfg.OUTPUT_DIR = os.path.dirname(os.path.abspath(args.output)) or cfg.OUTPUT_DIR

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n{'='*62}")
    print("  TabbyFlow-OT — DDoS Generation")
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

    model = TabbyFlowOT(prepared.X_scaled.shape[1], len(prepared.label_encoder.classes_))
    checkpoint = os.path.join(cfg.CHECKPOINT_DIR, "tabbyflow.pt")
    partial = os.path.join(cfg.CHECKPOINT_DIR, "tabbyflow_partial.pt")
    if args.generate_only:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Missing checkpoint for --generate_only: {checkpoint}")
        print(f"  Loading checkpoint: {checkpoint}")
        model.model.load_state_dict(torch.load(checkpoint, map_location=cfg.DEVICE))
    else:
        start_epoch = 0
        if os.path.exists(partial):
            start_epoch = model.load_partial(partial)
        losses = model.train(prepared.X_scaled, prepared.y,
                             checkpoint_dir=cfg.CHECKPOINT_DIR,
                             start_epoch=start_epoch)
        torch.save(model.model.state_dict(), checkpoint)
        save_loss_artifacts(losses, cfg.OUTPUT_DIR)

    xs, cs = [], []
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        n_gen = generate_per_class.get(cid, 1)
        print(f"\n  Generating class '{cname}'  ({n_gen:,} samples)")
        Xg = model.generate(cid, n_gen, prepared.X_scaled.shape[1])
        xs.append(Xg)
        cs.append(np.full(len(Xg), cid))

    X_syn_sc = np.vstack(xs)
    class_ids = np.concatenate(cs)
    synth = restore_dataframe(X_syn_sc, prepared, args.force_string_labels, class_ids)
    synth.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\nSaved → {args.output}")
    print(f"Done. Rows: {len(synth):,}")


if __name__ == "__main__":
    main()
