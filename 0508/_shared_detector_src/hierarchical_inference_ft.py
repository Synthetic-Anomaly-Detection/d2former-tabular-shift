"""
Hierarchical 2-stage FT-Transformer inference for BCCC.

Stage 1 model: Suspicious vs {Attack+Benign}  (binary)
Stage 2 model: Attack vs Benign                (binary, applied when Stage-1 → Non-Suspicious)

Final prediction:
  Stage-1 predicts Suspicious  → label = Suspicious
  Stage-1 predicts Non-Susp    → label = Stage-2 prediction (Attack or Benign)

Usage:
  python hierarchical_inference_ft.py \
      --real   BCCC_merged.csv \
      --stage1 output_ft_hier_s1/ \
      --stage2 output_ft_hier_s2/ \
      --output output_ft_hier_combined/ \
      --sus_threshold 0.5
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score,
    classification_report, confusion_matrix
)

sys.path.insert(0, os.path.dirname(__file__))
from train_ft_transformer import FTTransformer
from detector_common import set_seed, save_json


def load_stage(stage_dir: str, device: str):
    """Load scaler, feature names, classes, QPL boundaries, and model for one stage."""
    scaler       = joblib.load(os.path.join(stage_dir, "scaler.pkl"))
    feat_names   = joblib.load(os.path.join(stage_dir, "feature_names.pkl"))
    classes      = joblib.load(os.path.join(stage_dir, "classes.pkl"))
    import json
    with open(os.path.join(stage_dir, "model_meta.json")) as f:
        cfg = json.load(f)

    n_features = len(feat_names)
    n_classes  = len(classes)
    model = FTTransformer(
        n_features, n_classes,
        d_model   = cfg.get("d_model",   256),
        n_heads   = cfg.get("n_heads",   8),
        n_layers  = cfg.get("n_layers",  6),
        d_ff      = cfg.get("d_ff",      512),
        dropout   = 0.0,
        use_feat_norm    = cfg.get("use_feat_norm", False),
        feat_dropout     = 0.0,
        use_pooled_head  = cfg.get("use_pooled_head", True),
        pool_type        = cfg.get("pool_type", "stats"),
        tokenizer        = cfg.get("tokenizer", "qpl"),
        n_qpl_bins       = cfg.get("n_qpl_bins", 128),
        use_intersample_attn = cfg.get("use_intersample_attn", False),
    )
    ckpt = torch.load(os.path.join(stage_dir, "model_best.pt"),
                      map_location="cpu")
    model.load_state_dict(ckpt)
    model.eval().to(device)
    return model, scaler, feat_names, classes


def predict_proba(model, X: np.ndarray, device: str, batch_size: int = 2048) -> np.ndarray:
    """Return softmax probability array (N, n_classes)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            logits = model(xb)
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real",           required=True)
    parser.add_argument("--stage1",         required=True,
                        help="Output dir of Stage-1 model (Suspicious vs Rest)")
    parser.add_argument("--stage2",         required=True,
                        help="Output dir of Stage-2 model (Attack vs Benign)")
    parser.add_argument("--output",         required=True)
    parser.add_argument("--label_col",      default="label")
    parser.add_argument("--sus_threshold",  type=float, default=0.5,
                        help="Stage-1 probability threshold for Suspicious prediction.")
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--batch_size",     type=int, default=2048)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Load full dataset (same 70/30 split via fixed seed) ──────────────────
    print(f"Loading {args.real} ...")
    df = pd.read_csv(args.real, low_memory=False)

    # Apply same feature filter as training via detector_common.clean_df
    # This correctly handles timestamp→unix-seconds conversion and string coercion.
    label_col = args.label_col
    from detector_common import clean_df
    df_clean, y_raw_ser, _ = clean_df(df, label_override=label_col)
    feat_cols = list(df_clean.columns)

    # 70/30 split with seed=42 (must match training)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    y_raw = y_raw_ser.values
    le_full = LabelEncoder()
    y_enc = le_full.fit_transform(y_raw)
    X_all = df_clean[feat_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all, nan=0.0)
    X_tr_full, X_test_full, y_tr_full, y_test_full = train_test_split(
        X_all, y_enc, test_size=0.3, stratify=y_enc, random_state=42
    )
    print(f"Test set: {len(X_test_full)} rows, classes: {le_full.classes_}")

    # ── Load Stage 1 (Suspicious vs Rest) ────────────────────────────────────
    print("\n--- Loading Stage 1 (Suspicious vs Rest) ---")
    s1_model, s1_scaler, s1_feats, s1_classes = load_stage(args.stage1, device)
    print(f"  Classes: {s1_classes}")

    # Align features to Stage-1's feature set and scale
    X_test_s1 = pd.DataFrame(X_test_full, columns=feat_cols)[s1_feats].values.astype(np.float32)
    X_test_s1 = s1_scaler.transform(X_test_s1).astype(np.float32)

    # QPL boundaries loaded from model checkpoint (set_boundaries was done at training time)
    # The QPL boundaries are stored inside the model state dict — already loaded.
    s1_probs = predict_proba(s1_model, X_test_s1, device, args.batch_size)
    # Find index of positive class (Suspicious) — use exact match to avoid matching 'Non-Suspicious'
    sus_idx_s1 = list(s1_classes).index("Suspicious")
    s1_sus_prob = s1_probs[:, sus_idx_s1]
    s1_pred_suspicious = s1_sus_prob >= args.sus_threshold

    print(f"  Stage-1 predicts Suspicious for {s1_pred_suspicious.sum()} / {len(s1_pred_suspicious)} samples "
          f"(threshold={args.sus_threshold})")

    # ── Load Stage 2 (Attack vs Benign) ──────────────────────────────────────
    print("\n--- Loading Stage 2 (Attack vs Benign) ---")
    s2_model, s2_scaler, s2_feats, s2_classes = load_stage(args.stage2, device)
    print(f"  Classes: {s2_classes}")

    X_test_s2 = pd.DataFrame(X_test_full, columns=feat_cols)[s2_feats].values.astype(np.float32)
    X_test_s2 = s2_scaler.transform(X_test_s2).astype(np.float32)
    s2_probs = predict_proba(s2_model, X_test_s2, device, args.batch_size)
    atk_idx_s2 = list(s2_classes).index("Attack")
    s2_pred = np.where(s2_probs[:, atk_idx_s2] >= 0.5, "Attack", "Benign")

    # ── Combine predictions ───────────────────────────────────────────────────
    final_pred_names = np.where(s1_pred_suspicious, "Suspicious", s2_pred)

    # Ground truth names
    y_test_names = le_full.inverse_transform(y_test_full)

    # ── Metrics ───────────────────────────────────────────────────────────────
    ba   = balanced_accuracy_score(y_test_names, final_pred_names)
    acc  = accuracy_score(y_test_names, final_pred_names)
    rep  = classification_report(y_test_names, final_pred_names, output_dict=True)
    cm   = confusion_matrix(y_test_names, final_pred_names,
                            labels=["Attack", "Benign", "Suspicious"])

    print(f"\n{'='*60}")
    print(f"Hierarchical FT-Transformer — BCCC Test Results")
    print(f"{'='*60}")
    print(f"Balanced Accuracy : {ba:.4f}")
    print(f"Overall Accuracy  : {acc:.4f}")
    print(f"\nPer-class:")
    for cls in ["Attack", "Benign", "Suspicious"]:
        r = rep.get(cls, {})
        print(f"  {cls:12s}  P={r.get('precision',0):.4f}  R={r.get('recall',0):.4f}  F1={r.get('f1-score',0):.4f}")
    print(f"\nConfusion matrix (Attack / Benign / Suspicious):")
    print(cm)

    # Save
    save_json({
        "balanced_accuracy": ba,
        "accuracy": acc,
        "report": rep,
        "confusion_matrix": cm.tolist(),
        "sus_threshold": args.sus_threshold,
        "stage1_dir": args.stage1,
        "stage2_dir": args.stage2,
    }, os.path.join(args.output, "metrics_hierarchical.json"))
    print(f"\nSaved to {args.output}/metrics_hierarchical.json")

    # ── Threshold sweep on Suspicious probability ─────────────────────────────
    print("\n--- Threshold sweep (Stage-1 Suspicious threshold) ---")
    best_ba, best_thresh = 0.0, 0.5
    for thresh in np.arange(0.1, 0.9, 0.02):
        pred_s = s1_sus_prob >= thresh
        fp = np.where(pred_s, "Suspicious", s2_pred)
        b  = balanced_accuracy_score(y_test_names, fp)
        if b > best_ba:
            best_ba, best_thresh = b, thresh
        print(f"  thresh={thresh:.2f}  BA={b:.4f}")
    print(f"\nBest threshold: {best_thresh:.2f}  →  BA={best_ba:.4f}")
    save_json({"best_threshold": float(best_thresh), "best_ba": best_ba},
              os.path.join(args.output, "threshold_sweep.json"))


if __name__ == "__main__":
    main()
