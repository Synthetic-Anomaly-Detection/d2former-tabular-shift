"""
Evaluate MLP, RF, TabTransformer, XGB on real test + per-class synthetic BCCC.

Preprocessing: reconstruct from scratch with seed=42 (deterministic — same
as training). For real test, uses each model's own reconstructed scaler.
For synthetic data, uses a shared scaler (fitted on real 70% train, seed=42)
so all models receive the same input — fair comparison across models.

Results: final_eval_baselines_perclass_synthetic/final_eval_baselines_summary.csv
"""
import sys, os, json, csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

SRC = Path("/path/to/repo/0508/_shared_detector_src")
sys.path.insert(0, str(SRC))
from detector_common import clean_df

ROOT    = Path(__file__).parent
DATA    = Path("/path/to/repo/0508/BCCC/data/BCCC_merged.csv")
GEN     = Path("/path/to/repo/0508/BCCC/Generator")
OUT_DIR = ROOT / "final_eval_baselines_perclass_synthetic"
OUT_DIR.mkdir(exist_ok=True)

SPLIT_SEED = 42

SYNTHETIC_FILES = {
    "tabddpm_perclass":   GEN / "TabDDPM/output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv",
    "tabsyn_perclass":    GEN / "TabSyn/output_tabsyn_perclass/synthetic_bccc_tabsyn_perclass.csv",
    "tabdiff_perclass":   GEN / "TabDiff/output_tabdiff_perclass/synthetic_bccc_tabdiff_perclass.csv",
    "ctgan_perclass":     GEN / "CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv",
    "tabbyflow_perclass": GEN / "TabbyFlow-OT/output_tabbyflow_perclass/synthetic_bccc_tabbyflow_perclass.csv",
}

DETECTORS = {
    "MLP":            ROOT / "MLP/output_mlp",
    "TabTransformer": ROOT / "TabTransformer/output_tabtransformer",
    "RF":             ROOT / "RF/output_rf",
    "XGB":            ROOT / "XGB/output_xgb",
}


# ── Model definitions ─────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256),        nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )
    def forward(self, x): return self.net(x)


class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_model):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_features)])
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x):
        return self.norm(torch.stack([p(x[:, i:i+1]) for i, p in enumerate(self.proj)], dim=1))

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, n_features, d_model):
        super().__init__()
        self.pos = nn.Embedding(n_features, d_model)
    def forward(self, x):
        return x + self.pos(torch.arange(x.size(1), device=x.device))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout))
    def forward(self, x):
        x2 = self.norm1(x); x = x + self.attn(x2, x2, x2)[0]
        return x + self.ff(self.norm2(x))

class TabTransformer(nn.Module):
    def __init__(self, n_features, n_classes, d_model=128, n_heads=8, n_layers=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_model)
        self.pos_enc   = LearnedPositionalEncoding(n_features, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks    = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm      = nn.LayerNorm(d_model)
        self.head      = nn.Sequential(
            nn.Linear(d_model, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128),     nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )
    def forward(self, x):
        t = self.pos_enc(self.tokenizer(x))
        t = torch.cat([self.cls_token.expand(x.size(0), -1, -1), t], dim=1)
        for b in self.blocks: t = b(t)
        return self.head(self.norm(t[:, 0]))


# ── Inference helpers ─────────────────────────────────────────────────────────

def predict_torch(model, X_np, device, batch=4096):
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(X_np), batch):
            xb = torch.tensor(X_np[s:s+batch], dtype=torch.float32, device=device)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)

def predict_sklearn(model, X_np):
    return model.predict(X_np)

def eval_ba(preds, y_true, le):
    ba = balanced_accuracy_score(y_true, preds)
    rc = [float((preds[y_true==c]==c).mean()) if (y_true==c).any() else 0.0 for c in range(len(le.classes_))]
    return ba, rc


# ── Feature alignment for synthetic data ─────────────────────────────────────

def align_features(df_syn, feature_names, le, label_col):
    y_raw = df_syn[label_col].astype(str).str.strip()
    class_map = {c: i for i, c in enumerate(le.classes_)}
    y = []
    for v in y_raw:
        if v in class_map: y.append(class_map[v])
        else:
            matched = next((k for k in class_map if k.lower()==v.lower()), None)
            y.append(class_map[matched] if matched else -1)
    y = np.array(y)
    mask = y >= 0
    if not mask.all():
        print(f"    [warn] {(~mask).sum()} rows with unmapped labels dropped")
    df_syn, y = df_syn[mask].reset_index(drop=True), y[mask]
    if len(y) == 0: return None, None

    df_syn = df_syn.copy()
    for col in list(df_syn.columns):
        low = str(col).strip().lower()
        if "timestamp" in low or "time" in low:
            col_s = df_syn[col]
            dt = None
            if col_s.dtype == object:
                dt = pd.to_datetime(col_s, errors="coerce", utc=True)
            elif pd.api.types.is_numeric_dtype(col_s):
                med = col_s.median()
                if pd.notna(med) and med > 1e9:
                    dt = pd.to_datetime(col_s, unit='s', utc=True, errors='coerce')
            if dt is not None and dt.notna().any():
                for attr, name in [('year','_year'),('month','_month'),('day','_day'),
                                   ('hour','_hour'),('minute','_minute'),('second','_second')]:
                    df_syn[col+name] = getattr(dt.dt, attr).astype(np.float64)
                _m = dt.dt.month.astype(np.float64); _h = dt.dt.hour.astype(np.float64)
                _mi = dt.dt.minute.astype(np.float64); _s = dt.dt.second.astype(np.float64)
                df_syn[col+'_month_sin']  = np.sin(2*np.pi*_m/12)
                df_syn[col+'_month_cos']  = np.cos(2*np.pi*_m/12)
                df_syn[col+'_hour_sin']   = np.sin(2*np.pi*_h/24)
                df_syn[col+'_hour_cos']   = np.cos(2*np.pi*_h/24)
                df_syn[col+'_minute_sin'] = np.sin(2*np.pi*_mi/60)
                df_syn[col+'_minute_cos'] = np.cos(2*np.pi*_mi/60)
                df_syn[col+'_second_sin'] = np.sin(2*np.pi*_s/60)
                df_syn[col+'_second_cos'] = np.cos(2*np.pi*_s/60)
                df_syn.drop(columns=[col], inplace=True)

    _sc = set(df_syn.columns)
    def _div(a, b):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(b)>1e-12, a/b, 0.0).astype(np.float64)
    pairs = [('fwd_packets_count','bwd_packets_count','ratio__fwd_bwd_packets'),
             ('fwd_total_payload_bytes','bwd_total_payload_bytes','ratio__fwd_bwd_bytes'),
             ('total_payload_bytes','packets_count','ratio__bytes_per_pkt'),
             ('fwd_total_payload_bytes','fwd_packets_count','ratio__fwd_bytes_per_pkt'),
             ('bwd_total_payload_bytes','bwd_packets_count','ratio__bwd_bytes_per_pkt'),
             ('total_header_bytes','total_payload_bytes','ratio__header_payload'),
             ('active_mean','idle_mean','ratio__active_idle'),
             ('syn_flag_counts','rst_flag_counts','ratio__syn_rst')]
    for a, b, name in pairs:
        if a in _sc and b in _sc:
            df_syn[name] = _div(df_syn[a].values, df_syn[b].values+1)
    for (a,b,name) in [('packet_IAT_std','packets_IAT_mean','ratio__iat_cv'),
                       ('fwd_packets_IAT_std','fwd_packets_IAT_mean','ratio__fwd_iat_cv')]:
        if a in _sc and b in _sc:
            df_syn[name] = _div(df_syn[a].values, np.abs(df_syn[b].values)+1e-8)

    X = pd.DataFrame(index=range(len(df_syn)))
    for f in feature_names:
        X[f] = pd.to_numeric(df_syn[f].values if f in df_syn.columns else np.zeros(len(df_syn)), errors='coerce')
    X = X.fillna(0).values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Step 1: reconstruct preprocessing (deterministic: seed=42, same data) ──
    print("\nReconstructing preprocessing from real data (seed=42)...")
    df_real = pd.read_csv(DATA, low_memory=False)
    clean_real, labels_real, label_col = clean_df(df_real)
    feature_names = sorted(clean_real.columns.tolist())
    le = LabelEncoder()
    le.fit(labels_real.astype(str))
    y_all = le.transform(labels_real.astype(str))
    X_full = clean_real[feature_names].values.astype(np.float64)
    X_full = np.nan_to_num(X_full, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  Features: {len(feature_names)}, Classes: {list(le.classes_)}, Rows: {len(y_all)}")

    # Shared scaler: fit on 70% real train (seed=42)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_full, y_all, test_size=0.3, stratify=y_all, random_state=SPLIT_SEED
    )
    shared_scaler = MinMaxScaler()
    shared_scaler.fit(X_train_raw)
    X_test_shared  = shared_scaler.transform(X_test_raw).astype(np.float32)
    X_test_shared  = np.nan_to_num(X_test_shared, nan=0.0, posinf=0.0, neginf=0.0)
    # Own-scaler real test (same split, just scaler fitted on same train — identical)
    X_test_own = X_test_shared  # both are the same since preprocess_train uses seed=42 same split

    # ── Step 2: pre-load synthetic datasets ──────────────────────────────────
    print("\nPre-loading synthetic datasets...")
    syn_datasets = {"REAL_TEST_30%": (X_test_shared, y_test)}
    for syn_name, syn_path in SYNTHETIC_FILES.items():
        if not syn_path.exists():
            print(f"  {syn_name}: SKIP (not found)")
            continue
        print(f"  Loading {syn_name} ({syn_path.stat().st_size/1e6:.0f} MB)...")
        df_syn = pd.read_csv(syn_path, low_memory=False)
        lc = next((c for c in ["label","Label","class","Class","attack_type","category"] if c in df_syn.columns), df_syn.columns[-1])
        X_syn_raw, y_syn = align_features(df_syn, feature_names, le, lc)
        if X_syn_raw is None:
            print(f"  {syn_name}: SKIP (no valid labels)")
            continue
        X_syn = shared_scaler.transform(X_syn_raw).astype(np.float32)
        X_syn = np.nan_to_num(X_syn, nan=0.0, posinf=0.0, neginf=0.0)
        syn_datasets[syn_name] = (X_syn, y_syn)
        print(f"  {syn_name}: {len(y_syn)} rows")

    dataset_names = list(syn_datasets.keys())
    n_features = len(feature_names)

    # ── Step 3: evaluate each detector ───────────────────────────────────────
    header = f"{'Detector':<16}  " + "  ".join(f"{d[:20]:>20}" for d in dataset_names)
    print(f"\n{header}")
    print("-" * len(header))

    all_rows = []
    for det_name, det_dir in DETECTORS.items():
        meta = json.loads((det_dir / "model_meta.json").read_text())
        mtype = meta["model_type"]

        # Skip if model was trained on a different feature set
        if "n_features" in meta and meta["n_features"] != n_features:
            print(f"{det_name}: SKIP (model has {meta['n_features']} features, data has {n_features})")
            continue

        # Load model
        if mtype == "mlp":
            model = MLP(n_features, len(le.classes_)).to(device)
            model.load_state_dict(torch.load(det_dir / "model_best.pt", map_location=device))
            model.eval()
            infer = lambda X: predict_torch(model, X, device)
        elif mtype == "tabtransformer":
            model = TabTransformer(n_features, len(le.classes_),
                                   d_model=meta["d_model"], n_heads=meta["n_heads"],
                                   n_layers=meta["n_layers"], d_ff=meta["d_ff"]).to(device)
            model.load_state_dict(torch.load(det_dir / "model_best.pt", map_location=device))
            model.eval()
            infer = lambda X: predict_torch(model, X, device)
        elif mtype == "rf":
            ckpt = det_dir / "model_best.joblib"
            if not ckpt.exists(): ckpt = det_dir / "model.joblib"
            skmodel = joblib.load(ckpt)
            infer = lambda X: predict_sklearn(skmodel, X)
        elif mtype == "xgb":
            ckpt = det_dir / "model.joblib"
            skmodel = joblib.load(ckpt)
            infer = lambda X: predict_sklearn(skmodel, X)
        else:
            print(f"{det_name}: unknown model type {mtype}, skipping")
            continue

        row_bas = []
        for dname, (X_d, y_d) in syn_datasets.items():
            preds = infer(X_d)
            ba, rc = eval_ba(preds, y_d, le)
            row_bas.append(ba)
            all_rows.append({
                "detector": det_name,
                "dataset": dname,
                "n_samples": len(y_d),
                "balanced_accuracy": round(ba, 6),
                "attack_recall":    round(rc[0], 4),
                "benign_recall":    round(rc[1], 4),
                "suspicious_recall":round(rc[2], 4),
            })

        ba_str = "  ".join(f"{b:>20.4f}" for b in row_bas)
        print(f"{det_name:<16}  {ba_str}")

        if mtype in ("mlp", "tabtransformer"):
            del model; torch.cuda.empty_cache()

    # ── Save summary ──────────────────────────────────────────────────────────
    summary_path = OUT_DIR / "final_eval_baselines_summary.csv"
    fields = ["detector","dataset","n_samples","balanced_accuracy","attack_recall","benign_recall","suspicious_recall"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(all_rows)
    print(f"\nSaved → {summary_path}")
    print("Done.")


if __name__ == "__main__":
    main()
