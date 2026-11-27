"""
Evaluate each FT-Transformer model INDIVIDUALLY on per-class synthetic BCCC datasets.
Each model is a separate detector; results are one row per (model, dataset).

Preprocessing: fresh shared MinMaxScaler fitted on 70% real train split (seed=42),
applied uniformly — same approach that gives BA≈0.984 on real test.
No calibration offsets (raw argmax per model).
"""
import sys, json, csv
import numpy as np
import torch
import joblib
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split as sk_split
import pandas as pd

ROOT = Path(__file__).parent
DATA = Path("/path/to/repo/0508/BCCC/data/BCCC_merged.csv")
GEN  = Path("/path/to/repo/0508/BCCC/Generator")
SRC  = Path("/path/to/repo/0508/_shared_detector_src")
sys.path.insert(0, str(SRC))

from train_ft_transformer import FTTransformer
from detector_common import clean_df

OUT_DIR = ROOT / "final_eval_individual_perclass_synthetic"
OUT_DIR.mkdir(exist_ok=True)

MODELS = {
    "v14b": ROOT / "output_ft_transformer_v14b",
    "v18a": ROOT / "output_ft_transformer_v18a",
    "v20a": ROOT / "output_ft_transformer_v20a",
    "v22a": ROOT / "output_ft_transformer_v22a",
    "v22b": ROOT / "output_ft_transformer_v22b",
    "v22c": ROOT / "output_ft_transformer_v22c",
    "v24a": ROOT / "output_ft_transformer_v24a",
    "v25c": ROOT / "output_ft_transformer_v25c",
    "v26a": ROOT / "output_ft_transformer_v26a",
    "v26b": ROOT / "output_ft_transformer_v26b",
    "v26c": ROOT / "output_ft_transformer_v26c",
    "v26d": ROOT / "output_ft_transformer_v26d",
    "v27a": ROOT / "output_ft_transformer_v27a",
    "v27b": ROOT / "output_ft_transformer_v27b",
    "v27c": ROOT / "output_ft_transformer_v27c",
    "v27d": ROOT / "output_ft_transformer_v27d",
    "v28a": ROOT / "output_ft_transformer_v28a",
    "v28b": ROOT / "output_ft_transformer_v28b",
    "v29a": ROOT / "output_ft_transformer_v29a",
    "v29b": ROOT / "output_ft_transformer_v29b",
    "v29c": ROOT / "output_ft_transformer_v29c",
    "v30a": ROOT / "output_ft_transformer_v30a",
}
SPLIT_SEED = 42

SYNTHETIC_FILES = {
    "tabddpm_perclass":   GEN / "TabDDPM/output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv",
    "tabsyn_perclass":    GEN / "TabSyn/output_tabsyn_perclass/synthetic_bccc_tabsyn_perclass.csv",
    "tabdiff_perclass":   GEN / "TabDiff/output_tabdiff_perclass/synthetic_bccc_tabdiff_perclass.csv",
    "ctgan_perclass":     GEN / "CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv",
    "tabbyflow_perclass": GEN / "TabbyFlow-OT/output_tabbyflow_perclass/synthetic_bccc_tabbyflow_perclass.csv",
}


def build_model(meta, device):
    return FTTransformer(
        n_features=meta["n_features"], n_classes=meta["n_classes"],
        d_model=meta.get("d_model", 256), n_heads=meta.get("n_heads", 8),
        n_layers=meta.get("n_layers", 6), d_ff=meta.get("d_ff", 512),
        dropout=meta.get("dropout", 0.1), use_feat_norm=meta.get("use_feat_norm", True),
        feat_dropout=meta.get("feat_dropout", 0.0),
        use_pooled_head=meta.get("use_pooled_head", True),
        pool_type=meta.get("pool_type", "stats"),
        tokenizer=meta.get("tokenizer", "efficient"),
        n_qpl_bins=meta.get("n_qpl_bins", 128),
        use_intersample_attn=meta.get("use_intersample_attn", False),
        use_daft_gate=meta.get("use_daft_gate", False),
    ).to(device)


def get_logits(model, X_np, device, batch=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X_np), batch):
            xb = torch.tensor(X_np[s:s+batch], dtype=torch.float32, device=device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


def eval_model_on_X(model, X_scaled_np, y_true, le, device):
    logits = get_logits(model, X_scaled_np, device)
    preds = logits.argmax(axis=1)
    ba = balanced_accuracy_score(y_true, preds)
    oa = float((preds == y_true).mean())
    rc = [float((preds[y_true == c] == c).mean()) if (y_true == c).any() else 0.0
          for c in range(len(le.classes_))]
    return ba, oa, rc


def align_features(df_syn, feature_names, le, label_col):
    y_raw = df_syn[label_col].astype(str).str.strip()
    class_map = {c: i for i, c in enumerate(le.classes_)}
    y = []
    unmapped = set()
    for v in y_raw:
        if v in class_map:
            y.append(class_map[v])
        else:
            matched = next((k for k in class_map if k.lower() == v.lower()), None)
            if matched:
                y.append(class_map[matched])
            else:
                unmapped.add(v)
                y.append(-1)
    y = np.array(y)
    if unmapped:
        print(f"    [warn] unmapped labels: {unmapped} — {(y==-1).sum()} rows dropped")
        mask = y >= 0
        y = y[mask]
        df_syn = df_syn[mask].reset_index(drop=True)
    if len(y) == 0:
        return None, None

    df_syn = df_syn.copy()
    for col in list(df_syn.columns):
        low = str(col).strip().lower()
        if ("timestamp" in low) or ("time" in low):
            col_s = df_syn[col]
            dt = None
            if col_s.dtype == object:
                dt = pd.to_datetime(col_s, errors="coerce", utc=True)
            elif pd.api.types.is_numeric_dtype(col_s):
                median_val = col_s.median()
                if pd.notna(median_val) and median_val > 1e9:
                    dt = pd.to_datetime(col_s, unit='s', utc=True, errors='coerce')
            if dt is not None and dt.notna().any():
                df_syn[col + "_year"]       = dt.dt.year.astype(np.float64)
                df_syn[col + "_month"]      = dt.dt.month.astype(np.float64)
                df_syn[col + "_day"]        = dt.dt.day.astype(np.float64)
                df_syn[col + "_hour"]       = dt.dt.hour.astype(np.float64)
                df_syn[col + "_minute"]     = dt.dt.minute.astype(np.float64)
                df_syn[col + "_second"]     = dt.dt.second.astype(np.float64)
                _month  = dt.dt.month.astype(np.float64)
                _hour   = dt.dt.hour.astype(np.float64)
                _minute = dt.dt.minute.astype(np.float64)
                _second = dt.dt.second.astype(np.float64)
                df_syn[col + "_month_sin"]  = np.sin(2 * np.pi * _month  / 12)
                df_syn[col + "_month_cos"]  = np.cos(2 * np.pi * _month  / 12)
                df_syn[col + "_hour_sin"]   = np.sin(2 * np.pi * _hour   / 24)
                df_syn[col + "_hour_cos"]   = np.cos(2 * np.pi * _hour   / 24)
                df_syn[col + "_minute_sin"] = np.sin(2 * np.pi * _minute / 60)
                df_syn[col + "_minute_cos"] = np.cos(2 * np.pi * _minute / 60)
                df_syn[col + "_second_sin"] = np.sin(2 * np.pi * _second / 60)
                df_syn[col + "_second_cos"] = np.cos(2 * np.pi * _second / 60)
                df_syn.drop(columns=[col], inplace=True)

    _sc = set(df_syn.columns)
    def _div(a, b, fill=0.0):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(b) > 1e-12, a / b, fill).astype(np.float64)
    if 'fwd_packets_count' in _sc and 'bwd_packets_count' in _sc:
        df_syn['ratio__fwd_bwd_packets'] = _div(
            df_syn['fwd_packets_count'].values, df_syn['bwd_packets_count'].values + 1)
    if 'fwd_total_payload_bytes' in _sc and 'bwd_total_payload_bytes' in _sc:
        df_syn['ratio__fwd_bwd_bytes'] = _div(
            df_syn['fwd_total_payload_bytes'].values, df_syn['bwd_total_payload_bytes'].values + 1)
    if 'total_payload_bytes' in _sc and 'packets_count' in _sc:
        df_syn['ratio__bytes_per_pkt'] = _div(
            df_syn['total_payload_bytes'].values, df_syn['packets_count'].values + 1)
    if 'fwd_total_payload_bytes' in _sc and 'fwd_packets_count' in _sc:
        df_syn['ratio__fwd_bytes_per_pkt'] = _div(
            df_syn['fwd_total_payload_bytes'].values, df_syn['fwd_packets_count'].values + 1)
    if 'bwd_total_payload_bytes' in _sc and 'bwd_packets_count' in _sc:
        df_syn['ratio__bwd_bytes_per_pkt'] = _div(
            df_syn['bwd_total_payload_bytes'].values, df_syn['bwd_packets_count'].values + 1)
    if 'packet_IAT_std' in _sc and 'packets_IAT_mean' in _sc:
        df_syn['ratio__iat_cv'] = _div(
            df_syn['packet_IAT_std'].values, np.abs(df_syn['packets_IAT_mean'].values) + 1e-8)
    if 'fwd_packets_IAT_std' in _sc and 'fwd_packets_IAT_mean' in _sc:
        df_syn['ratio__fwd_iat_cv'] = _div(
            df_syn['fwd_packets_IAT_std'].values, np.abs(df_syn['fwd_packets_IAT_mean'].values) + 1e-8)
    if 'total_header_bytes' in _sc and 'total_payload_bytes' in _sc:
        df_syn['ratio__header_payload'] = _div(
            df_syn['total_header_bytes'].values, df_syn['total_payload_bytes'].values + 1)
    if 'active_mean' in _sc and 'idle_mean' in _sc:
        df_syn['ratio__active_idle'] = _div(
            df_syn['active_mean'].values, np.abs(df_syn['idle_mean'].values) + 1e-8)
    if 'syn_flag_counts' in _sc and 'rst_flag_counts' in _sc:
        df_syn['ratio__syn_rst'] = _div(
            df_syn['syn_flag_counts'].values, df_syn['rst_flag_counts'].values + 1)

    X = pd.DataFrame(index=range(len(df_syn)))
    for f in feature_names:
        if f in df_syn.columns:
            X[f] = pd.to_numeric(df_syn[f].values, errors="coerce")
        else:
            X[f] = 0.0
    X = X.fillna(0).values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ref_dir = MODELS["v22a"]
    feature_names = joblib.load(ref_dir / "feature_names.pkl")
    le_classes    = joblib.load(ref_dir / "classes.pkl")
    le = LabelEncoder()
    le.classes_ = np.array(le_classes)
    print(f"Features: {len(feature_names)}, Classes: {list(le.classes_)}")

    dropped = sorted(set().union(*[
        json.loads((MODELS[m] / "dropped_features.json").read_text())
        for m in MODELS if (MODELS[m] / "dropped_features.json").exists()
    ]))

    print("\nLoading real BCCC data and fitting shared scaler on train split...")
    df_real = pd.read_csv(DATA, low_memory=False)
    if dropped:
        df_real = df_real.drop(columns=[c for c in dropped if c in df_real.columns], errors="ignore")

    clean_real, labels_real, label_col = clean_df(df_real)
    y_all = le.transform(labels_real.astype(str))
    X_df = pd.DataFrame(index=range(len(clean_real)))
    for f in feature_names:
        X_df[f] = pd.to_numeric(clean_real[f].values if f in clean_real.columns else np.zeros(len(clean_real)), errors="coerce")
    X_full = X_df.fillna(0).values.astype(np.float64)
    X_full = np.nan_to_num(X_full, nan=0.0, posinf=0.0, neginf=0.0)

    X_train_raw, X_test_raw, y_train, y_test = sk_split(
        X_full, y_all, test_size=0.3, stratify=y_all, random_state=SPLIT_SEED
    )
    shared_scaler = MinMaxScaler()
    shared_scaler.fit(X_train_raw)
    X_test = shared_scaler.transform(X_test_raw).astype(np.float32)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  Real test: {len(y_test)} rows, X range [{X_test.min():.4f}, {X_test.max():.4f}]")

    # Pre-load all synthetic datasets
    print("\nPre-loading synthetic datasets...")
    syn_datasets = {}
    syn_datasets["REAL_TEST_30%"] = (X_test, y_test)
    for syn_name, syn_path in SYNTHETIC_FILES.items():
        if not syn_path.exists():
            print(f"  {syn_name}: SKIP (not found)")
            continue
        print(f"  Loading {syn_name} ({syn_path.stat().st_size/1e6:.0f} MB)...")
        df_syn = pd.read_csv(syn_path, low_memory=False)
        lc = next((c for c in ["label", "Label", "class", "Class", "attack_type", "category"] if c in df_syn.columns), df_syn.columns[-1])
        X_syn_raw, y_syn = align_features(df_syn, feature_names, le, lc)
        if X_syn_raw is None:
            print(f"  {syn_name}: SKIP (no valid labels)")
            continue
        X_syn = shared_scaler.transform(X_syn_raw.astype(np.float64)).astype(np.float32)
        X_syn = np.nan_to_num(X_syn, nan=0.0, posinf=0.0, neginf=0.0)
        syn_datasets[syn_name] = (X_syn, y_syn)
        print(f"  {syn_name}: {len(y_syn)} rows loaded")

    dataset_names = list(syn_datasets.keys())

    # Print header
    print(f"\n{'Model':<8}  " + "  ".join(f"{d[:20]:>20}" for d in dataset_names))
    print("-" * (10 + 23 * len(dataset_names)))

    all_rows = []
    for mname, mdir in MODELS.items():
        ckpt = mdir / "model_best.pt"
        if not ckpt.exists():
            print(f"{mname:<8}  SKIP (no checkpoint)")
            continue
        meta = json.loads((mdir / "model_meta.json").read_text())
        mdl = build_model(meta, device)
        state = torch.load(ckpt, map_location=device)
        mdl.load_state_dict(state, strict=True)
        mdl.eval()

        row_bas = []
        for dname, (X_d, y_d) in syn_datasets.items():
            ba, oa, rc = eval_model_on_X(mdl, X_d, y_d, le, device)
            row_bas.append(ba)
            all_rows.append({
                "model": mname,
                "dataset": dname,
                "n_samples": len(y_d),
                "balanced_accuracy": round(ba, 6),
                "overall_accuracy": round(oa, 6),
                "attack_recall":    round(rc[0], 4),
                "benign_recall":    round(rc[1], 4),
                "suspicious_recall":round(rc[2], 4),
            })

        ba_str = "  ".join(f"{b:>20.4f}" for b in row_bas)
        print(f"{mname:<8}  {ba_str}")

        # Free GPU memory
        del mdl
        torch.cuda.empty_cache()

    # Save CSV
    summary_path = OUT_DIR / "final_eval_individual_summary.csv"
    fieldnames = ["model", "dataset", "n_samples", "balanced_accuracy", "overall_accuracy",
                  "attack_recall", "benign_recall", "suspicious_recall"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    print(f"\nSaved → {summary_path}")
    print("Done.")


if __name__ == "__main__":
    main()
