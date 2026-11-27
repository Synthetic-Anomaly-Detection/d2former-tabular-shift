"""
Per-class TabDDPM generator.

Trains a separate unconditional DDPM on each class's rows.
Avoids class-conditional collapse caused by class imbalance + weak conditioning.

Usage:
  python tabddpm_perclass.py \
    --data BCCC_merged.csv \
    --output output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv \
    --multiply_factor 1.0 \
    --epochs 300
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)
from generator_common import set_seed, _detect_label_col

warnings.filterwarnings("ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


def make_hidden(n_feat):
    if n_feat < 50:   return 256
    if n_feat < 150:  return 512
    return 1024


class DenoiseMLP(nn.Module):
    def __init__(self, data_dim, hidden):
        super().__init__()
        self.time_emb = TimeEmbedding(128)
        self.net = nn.Sequential(
            nn.Linear(data_dim + 128, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x_t, t):
        return self.net(torch.cat([x_t, self.time_emb(t)], dim=-1))


class DDPM:
    def __init__(self, data_dim, timesteps=1000, lr=1e-3, batch_size=512):
        self.data_dim = data_dim
        self.T = timesteps
        self.batch_size = batch_size
        hidden = make_hidden(data_dim)
        self.model = DenoiseMLP(data_dim, hidden).to(DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        beta = torch.linspace(1e-4, 0.02, timesteps, device=DEVICE)
        alpha = 1.0 - beta
        ab = torch.cumprod(alpha, dim=0)
        self.beta = beta; self.alpha = alpha
        self.sqrt_ab = torch.sqrt(ab)
        self.sqrt_1mab = torch.sqrt(1 - ab)

    def q_sample(self, x0, t, noise):
        return self.sqrt_ab[t][:, None] * x0 + self.sqrt_1mab[t][:, None] * noise

    def fit(self, X_np, epochs):
        xt = torch.from_numpy(X_np.astype(np.float32))
        ds = TensorDataset(xt)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        self.model.train()
        for ep in range(1, epochs + 1):
            total = 0.0
            for (xb,) in loader:
                xb = xb.to(DEVICE)
                t = torch.randint(0, self.T, (xb.size(0),), device=DEVICE)
                noise = torch.randn_like(xb)
                x_t = self.q_sample(xb, t, noise)
                pred = self.model(x_t, t)
                loss = F.mse_loss(pred, noise)
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                total += loss.item()
            if ep % 50 == 0 or ep == 1:
                print(f"    ep {ep:4d}/{epochs}  loss={total/len(loader):.6f}")

    @torch.no_grad()
    def generate(self, n, batch_size=1024):
        self.model.eval()
        parts = []
        for s in range(0, n, batch_size):
            nb = min(batch_size, n - s)
            x = torch.randn(nb, self.data_dim, device=DEVICE)
            for step in reversed(range(self.T)):
                t = torch.full((nb,), step, dtype=torch.long, device=DEVICE)
                eps = self.model(x, t)
                a = self.alpha[step]; ab = self.sqrt_ab[step] ** 2; b = self.beta[step]
                z = torch.randn_like(x) if step > 0 else 0
                x = (1 / torch.sqrt(a)) * (x - ((1 - a) / torch.sqrt(1 - ab)) * eps) + torch.sqrt(b) * z
            parts.append(x.cpu().numpy())
        return np.concatenate(parts, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--multiply_factor", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_rows_per_class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quantile_match", action="store_true",
                        help="Post-process: match synthetic feature distributions to real data per class")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"Loading {args.data} ...")
    df = pd.read_csv(args.data, low_memory=False)
    label_col = _detect_label_col(df, None)
    print(f"Label col: {label_col!r}  Shape: {df.shape}")

    # Drop non-numeric non-label columns
    drop_cols = []
    for c in df.columns:
        if c == label_col:
            continue
        cl = c.strip().lower()
        if any(t in cl for t in ["src_ip", "dst_ip", "flow_id", "source ip", "dest ip"]):
            drop_cols.append(c)
        elif not pd.api.types.is_numeric_dtype(df[c]):
            # try to parse timestamps
            parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.5:
                df[c] = parsed.astype(np.int64) / 1e9
            else:
                drop_cols.append(c)
    if drop_cols:
        df = df.drop(columns=drop_cols)
        print(f"Dropped non-feature cols: {drop_cols}")

    # Fix inf / NaN
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    feature_names = [c for c in df.columns if c != label_col]
    classes = df[label_col].value_counts()
    print(f"\nClass distribution:\n{classes.to_string()}")

    parts = []
    for cls_name, cls_count in classes.items():
        df_cls = df[df[label_col] == cls_name][feature_names].copy().reset_index(drop=True)
        if args.max_rows_per_class and len(df_cls) > args.max_rows_per_class:
            df_cls = df_cls.sample(n=args.max_rows_per_class, random_state=args.seed)
            print(f"\n[{cls_name}] capped to {args.max_rows_per_class:,} rows")

        n_gen = max(1, int(cls_count * args.multiply_factor))
        print(f"\n[{cls_name}] training DDPM on {len(df_cls):,} rows → generating {n_gen:,}")

        # Fit scaler on this class only
        scaler = StandardScaler()
        X = scaler.fit_transform(df_cls.values.astype(np.float32))
        X = np.clip(X, -10, 10)

        ddpm = DDPM(data_dim=X.shape[1], timesteps=args.timesteps,
                    lr=args.lr, batch_size=args.batch_size)
        ddpm.fit(X, epochs=args.epochs)

        X_gen = ddpm.generate(n_gen)
        X_gen = np.clip(X_gen, -10, 10)
        X_raw = scaler.inverse_transform(X_gen).astype(np.float32)

        # Clip to training data range and enforce non-negative where applicable
        feat_min = df_cls.values.min(axis=0)
        feat_max = df_cls.values.max(axis=0)
        X_raw = np.clip(X_raw, feat_min, feat_max)
        nonneg = feat_min >= 0
        X_raw[:, nonneg] = np.maximum(X_raw[:, nonneg], 0.0)

        df_gen = pd.DataFrame(X_raw, columns=feature_names)
        df_gen[label_col] = cls_name
        parts.append(df_gen)
        print(f"  Done: {len(df_gen):,} rows for {cls_name!r}")

    df_syn = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    df_syn.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\nSaved → {args.output}  shape={df_syn.shape}")
    print(f"Synthetic distribution:\n{df_syn[label_col].value_counts().to_string()}")

    if args.quantile_match:
        print(f"\n[QM] Applying quantile matching using {args.data} ...")
        df_real_qm = pd.read_csv(args.data, low_memory=False)
        df_syn_qm  = pd.read_csv(args.output, low_memory=False)
        feat_cols = [c for c in df_syn_qm.columns
                     if c != label_col and pd.api.types.is_numeric_dtype(df_syn_qm[c])]
        for cls in df_syn_qm[label_col].unique():
            mask_s = df_syn_qm[label_col] == cls
            mask_r = df_real_qm[label_col] == cls
            if not mask_r.any():
                continue
            for c in feat_cols:
                if c not in df_real_qm.columns:
                    continue
                x_r = pd.to_numeric(df_real_qm.loc[mask_r, c], errors="coerce").dropna().values
                x_s = pd.to_numeric(df_syn_qm.loc[mask_s, c], errors="coerce").values
                if len(x_r) < 2:
                    continue
                # Quantile match: rank x_s in its own distribution, map to x_r's quantiles
                real_sorted = np.sort(x_r[np.isfinite(x_r)])
                n_r = len(real_sorted)
                ranks = np.argsort(np.argsort(x_s))
                q = ranks / max(len(x_s) - 1, 1)
                real_idx = np.clip((q * (n_r - 1)).astype(int), 0, n_r - 1)
                df_syn_qm.loc[mask_s, c] = real_sorted[real_idx].astype(x_s.dtype)
        df_syn_qm.to_csv(args.output, index=False, float_format="%.8f")
        print(f"[QM] Saved quantile-matched output → {args.output}")


if __name__ == "__main__":
    main()
