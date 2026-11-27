# -*- coding: utf-8 -*-
"""
Standalone inference for the leakage-free APA pilot detectors (MLP,
TabTransformer, D2Former), scored on arbitrary caller-supplied CSVs.

Why this exists
----------------
`detector_common.preprocess_eval()` is the shared eval helper used by
`final_eval_mlp.py` / `final_eval_tabtransformer.py` / `final_eval_ft_transformer.py`,
but it ALWAYS internally re-derives its own 70/30 split of whatever `real_df`
you hand it:

    _, X_test, _, y_test = train_test_split(
        Xr, y_real_all, test_size=0.3, stratify=y_real_all, random_state=seed
    )                                                    # detector_common.py ~L419-427

So it can never score a CSV "as-is" in full -- it silently throws away 70%% of
whatever you pass as `real_df`. This module reimplements the *identical*
cleaning/scaling pipeline (same `clean_df()` call, same feature-name
reindexing-with-0.0-fill convention, same `scaler.transform()`) minus the
forced split, so a full arbitrary CSV (real benign, generated-attack hybrid,
whatever) can be scored end-to-end.

Model reconstruction
---------------------
All three model classes (`MLP`, `TabTransformer`, `FTTransformer`) are
imported directly from the shared, UNMODIFIED training scripts in
`0508/_shared_detector_src/` -- not reimplemented here -- so architecture
reconstruction is guaranteed identical to what produced the checkpoint.
Hyperparameters needed to reconstruct each architecture (d_model, n_heads,
n_layers, d_ff, tokenizer type, etc.) are read from each model's
`model_meta.json`; `model_best.pt` / `checkpoint_best.pt` is a plain
`state_dict()` (not wrapped with extra keys).

D2Former / QPL boundaries
--------------------------
"D2Former" is `train_ft_transformer.py`'s `FTTransformer` with
`tokenizer="qpl"`. The QPL quantile-bin boundaries computed from training
data (`QPLFeatureTokenizer.set_boundaries`) are stored as a *registered
buffer* (`tokenizer.boundaries`), which means they are already part of the
`state_dict` saved into `model_best.pt` / `checkpoint_best.pt` -- loading the
checkpoint restores the exact boundaries fit during training automatically.
They are never refit on new data here. If a redundant standalone
`qpl_boundaries.pt` file exists (also written by `train_ft_transformer.py`
after training completes), it is loaded as an explicit override, mirroring
`final_eval_ft_transformer.py`'s own logic.

Unseen label classes
----------------------
Matches `preprocess_eval()`'s fallback (detector_common.py ~L402-404): any
label value not among the model's saved `classes.pkl` is mapped to the first
known class (`classes[0]`) rather than raising, so accuracy against a hybrid
CSV containing generator-specific label strings still computes.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder

# CPU inference on this dataset's tiny per-row feature count (<250) gains
# nothing from torch's default of using every visible core for intra-op
# parallelism -- on a shared many-core node that default (e.g. 256 threads
# on a 128-core-hyperthreaded box) causes severe scheduling/contention
# overhead per forward pass, observed to inflate a ~30-combo batch-eval
# script from an expected few minutes to 30-40+ minutes of wall time
# despite near-100% CPU utilization throughout (i.e. it *was* running,
# just extremely inefficiently). Capping to a modest fixed thread count
# avoids this without meaningfully slowing down any single forward pass.
torch.set_num_threads(min(8, torch.get_num_threads()))

# ---------------------------------------------------------------------------
# Wire up the shared, unmodified training source so we import the exact same
# model classes / clean_df / zero-indicator helpers used at training time.
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
PILOT_DIR = _THIS_FILE.parents[1]          # 0508/APA/pilot_leakage_free
SHARED_SRC = _THIS_FILE.parents[3] / "_shared_detector_src"  # 0508/_shared_detector_src
if str(SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(SHARED_SRC))

from detector_common import clean_df, apply_zero_indicators           # noqa: E402
from train_mlp import MLP                                             # noqa: E402
from train_tabtransformer import TabTransformer                       # noqa: E402
from train_ft_transformer import FTTransformer                        # noqa: E402


def _device() -> str:
    """Use CUDA only if a device is both visible AND actually usable.

    On shared HPC login/analysis nodes `torch.cuda.is_available()` can return
    True (the driver enumerates a GPU) while every device is reserved by
    other jobs, so init raises `cudaErrorDevicesUnavailable` on first real
    use. Probe with a trivial allocation and fall back to CPU on any failure
    -- this module is meant to run standalone in a plain analysis script
    without a SLURM GPU allocation.
    """
    if not torch.cuda.is_available():
        return "cpu"
    try:
        torch.zeros(1, device="cuda")
        return "cuda"
    except Exception:
        return "cpu"


def _load_common(model_dir: Path):
    """Load the artifacts every detector saves: feature schema, scaler,
    class list, and architecture/training metadata."""
    model_dir = Path(model_dir)
    feature_names = joblib.load(model_dir / "feature_names.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")
    classes = joblib.load(model_dir / "classes.pkl")
    with open(model_dir / "model_meta.json") as f:
        meta = json.load(f)
    return feature_names, scaler, classes, meta


def _prepare_features(df: pd.DataFrame, label_col: str, feature_names, scaler, classes):
    """Clean + reindex-to-schema + scale an arbitrary CSV, WITHOUT the
    train_test_split preprocess_eval() forces. Mirrors detector_common.py's
    preprocess_eval() row-level transform (L396-433) and preprocess_train()'s
    inf/NaN sanitisation (L298-325), just applied to every row of `df`.

    Returns (X_scaled: float32 [n, len(feature_names)], y_true: int64 [n],
    classes: list[str] echoed back unchanged).
    """
    x_df, y_raw, _ = clean_df(df, label_override=label_col)

    known = set(str(c) for c in classes)
    y_str = y_raw.astype(str).map(lambda v: v if v in known else str(classes[0]))
    le = LabelEncoder()
    le.fit(list(classes))
    y_true = le.transform(y_str)

    for feat in feature_names:
        if feat not in x_df.columns:
            x_df[feat] = 0.0
    X = x_df[feature_names].values.astype(np.float64)

    # Sanitize inf/NaN -> column median, same convention as preprocess_train/_eval.
    inf_mask = np.isinf(X)
    if inf_mask.any():
        X[inf_mask] = np.nan
    nan_mask = np.isnan(X)
    if nan_mask.any():
        col_medians = np.nanmedian(X, axis=0)
        col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
        idx = np.where(nan_mask)
        X[idx] = col_medians[idx[1]]

    X = scaler.transform(X).astype(np.float32)
    return X, y_true.astype(np.int64), list(classes)


@torch.no_grad()
def _predict_proba(model, X: np.ndarray, device: str, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(F.softmax(model(xb), dim=-1).cpu().numpy())
    if not out:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(out)


def _resolve_checkpoint(model_dir: Path) -> Path:
    """Prefer the always-freshest checkpoint. checkpoint_best.pt is flushed
    incrementally on every improved epoch (timeout/interruption-safe); some
    training scripts additionally write model_best.pt only at the very end."""
    ckpt = model_dir / "checkpoint_best.pt"
    if ckpt.exists():
        return ckpt
    return model_dir / "model_best.pt"


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
def load_and_predict_mlp(model_dir, df: pd.DataFrame, label_col: str) -> dict:
    """Reload a train_mlp.py checkpoint and predict on `df` in full.

    Returns {'y_true', 'y_pred', 'y_proba', 'classes'}.
    """
    model_dir = Path(model_dir)
    feature_names, scaler, classes, meta = _load_common(model_dir)
    X, y_true, classes = _prepare_features(df, label_col, feature_names, scaler, classes)

    device = _device()
    model = MLP(meta["n_features"], meta["n_classes"])
    state = torch.load(_resolve_checkpoint(model_dir), map_location=device)
    model.load_state_dict(state)
    model = model.to(device)

    y_proba = _predict_proba(model, X, device)
    y_pred = y_proba.argmax(axis=1)
    return {"y_true": y_true, "y_pred": y_pred, "y_proba": y_proba, "classes": classes}


# ---------------------------------------------------------------------------
# TabTransformer
# ---------------------------------------------------------------------------
def load_and_predict_tabtransformer(model_dir, df: pd.DataFrame, label_col: str) -> dict:
    """Reload a train_tabtransformer.py checkpoint and predict on `df` in full.

    Returns {'y_true', 'y_pred', 'y_proba', 'classes'}.
    """
    model_dir = Path(model_dir)
    feature_names, scaler, classes, meta = _load_common(model_dir)
    X, y_true, classes = _prepare_features(df, label_col, feature_names, scaler, classes)

    device = _device()
    model = TabTransformer(
        meta["n_features"], meta["n_classes"],
        d_model=meta.get("d_model", 128),
        n_heads=meta.get("n_heads", 8),
        n_layers=meta.get("n_layers", 4),
        d_ff=meta.get("d_ff", 256),
    )
    state = torch.load(_resolve_checkpoint(model_dir), map_location=device)
    model.load_state_dict(state)
    model = model.to(device)

    y_proba = _predict_proba(model, X, device)
    y_pred = y_proba.argmax(axis=1)
    return {"y_true": y_true, "y_pred": y_pred, "y_proba": y_proba, "classes": classes}


# ---------------------------------------------------------------------------
# D2Former (train_ft_transformer.py's FTTransformer + QPL tokenizer)
# ---------------------------------------------------------------------------
def load_and_predict_d2former(model_dir, df: pd.DataFrame, label_col: str) -> dict:
    """Reload a train_ft_transformer.py (QPL) checkpoint and predict on `df`
    in full. QPL bin boundaries are restored from the checkpoint's
    `tokenizer.boundaries` buffer (or an explicit qpl_boundaries.pt override,
    if present) -- never refit on `df`.

    If training finished and saved calibrated per-class thresholds
    (`thresholds.npy`), predictions use `(proba + thresholds).argmax(axis=1)`
    exactly like final_eval_ft_transformer.py's predict_with_thresholds().
    Otherwise (e.g. training still in progress -> only checkpoint_best.pt
    and no thresholds.npy yet) falls back to raw argmax.

    Returns {'y_true', 'y_pred', 'y_proba', 'classes'}.
    """
    model_dir = Path(model_dir)
    feature_names, scaler, classes, meta = _load_common(model_dir)
    X, y_true, classes = _prepare_features(df, label_col, feature_names, scaler, classes)

    # Optional zero-indicator augmentation (only ever used by the FT-Transformer
    # training script). Must match training exactly: append binary is_nonzero
    # columns using the mask fit on TRAINING data, never refit here.
    zi_mask_path = model_dir / "zero_indicator_mask.pkl"
    n_zi = 0
    if zi_mask_path.exists():
        zi_mask = joblib.load(zi_mask_path)
        n_zi = int(zi_mask.sum())
        if n_zi > 0:
            X = apply_zero_indicators(X, zi_mask)

    device = _device()
    model = FTTransformer(
        len(feature_names) + n_zi, meta["n_classes"],
        d_model=meta.get("d_model", 128),
        n_heads=meta.get("n_heads", 8),
        n_layers=meta.get("n_layers", 4),
        d_ff=meta.get("d_ff", 256),
        use_feat_norm=meta.get("use_feat_norm", False),
        feat_dropout=meta.get("feat_dropout", 0.0),
        use_proto=meta.get("use_proto", False),
        use_pooled_head=meta.get("use_pooled_head", False),
        pool_type=meta.get("pool_type", "stats"),
        tokenizer=meta.get("tokenizer", "original"),
        n_plr_freqs=meta.get("n_plr_freqs", 16),
        n_qpl_bins=meta.get("n_qpl_bins", 32),
        use_intersample_attn=meta.get("use_intersample_attn", False),
        use_daft_gate=meta.get("use_daft_gate", False),
    )

    ckpt_path = _resolve_checkpoint(model_dir)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)  # restores tokenizer.boundaries buffer too

    # Optional redundant explicit override -- matches final_eval_ft_transformer.py.
    # Boundaries here still come from training; this file (if present) is only
    # ever written by train_ft_transformer.py itself post-training, so this is
    # not a refit, just an alternate persistence path for the same values.
    qpl_path = model_dir / "qpl_boundaries.pt"
    if meta.get("tokenizer") == "qpl" and qpl_path.exists():
        model.tokenizer.boundaries = torch.load(qpl_path, map_location=device)

    model = model.to(device)

    thresholds_path = model_dir / "thresholds.npy"
    thresholds = np.load(thresholds_path) if thresholds_path.exists() else None

    y_proba = _predict_proba(model, X, device)
    if thresholds is not None:
        y_pred = (y_proba + thresholds).argmax(axis=1)
    else:
        y_pred = y_proba.argmax(axis=1)

    return {"y_true": y_true, "y_pred": y_pred, "y_proba": y_proba, "classes": classes}


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    TEST_CSV = PILOT_DIR / "splits" / "BCCC_test.csv"
    LABEL_COL = "label"

    DETECTORS = [
        ("MLP", PILOT_DIR / "detectors" / "MLP" / "output", load_and_predict_mlp),
        ("TabTransformer", PILOT_DIR / "detectors" / "TabTransformer" / "output",
         load_and_predict_tabtransformer),
        ("D2Former", PILOT_DIR / "detectors" / "D2Former" / "output", load_and_predict_d2former),
    ]

    if not TEST_CSV.exists():
        print(f"[smoke-test] Test CSV not found (nothing to score): {TEST_CSV}")
        sys.exit(0)

    df = pd.read_csv(TEST_CSV, low_memory=False)
    print(f"[smoke-test] Loaded {TEST_CSV} -> shape={df.shape}")

    for name, model_dir, fn in DETECTORS:
        ckpt = _resolve_checkpoint(model_dir)
        if not ckpt.exists():
            print(f"[smoke-test] {name}: SKIP -- no checkpoint yet at {model_dir} "
                  f"(training may still be running).")
            continue
        try:
            result = fn(model_dir, df, LABEL_COL)
            n = len(result["y_true"])
            acc = float((result["y_pred"] == result["y_true"]).mean()) if n else float("nan")
            print(f"[smoke-test] {name}: n={n}  accuracy={acc:.4f}  "
                  f"classes={result['classes']}  checkpoint={ckpt.name}")
        except Exception as e:  # noqa: BLE001 -- smoke test should report, not crash
            print(f"[smoke-test] {name}: FAILED -- {type(e).__name__}: {e}")
