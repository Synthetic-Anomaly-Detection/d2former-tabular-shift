# -*- coding: utf-8 -*-
"""Manifest-driven counterpart to each dataset's {DS}/Detector/run_synthetic_eval.py:
TRTR on the manifest's real 30% test partition + TRTS on each synthetic CSV,
for BERT-based (DistilBERT-SE/TinyBERT-SE, vanilla-architecture) checkpoints.

Rather than duplicating each dataset's tokenization-architecture-specific
helper functions (RMT soft-bin, hard-bin, or BCCC's WordPiece/float-text),
this DYNAMICALLY IMPORTS that dataset's own original run_synthetic_eval.py
module and reuses its functions verbatim -- only the real-test-partition
source differs: the original re-derives "real test 30%" via its own
train_test_split(seed=42) call (which does NOT match the standardized
protocol's row-id-based manifest split), whereas this loads the EXACT
manifest test_row_ids via split_manifest.py. See
final_eval_mlp_standardized.py / detector_common.preprocess_eval_from_manifest()
for the same fix applied to the tabular detectors.
"""
import argparse
import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SPLIT_SRC = os.path.dirname(os.path.abspath(__file__))
if SPLIT_SRC not in sys.path:
    sys.path.insert(0, SPLIT_SRC)
from split_manifest import load_canonical, load_manifest_ids, join_by_row_id  # noqa: E402

BASE = "/path/to/repo/0508"
ORIG_EVAL_SCRIPT = {
    "APA":         f"{BASE}/APA/Detector/run_synthetic_eval.py",
    "SDN":         f"{BASE}/SDN/Detector/run_synthetic_eval.py",
    "CICDDoS2019": f"{BASE}/CICDDoS2019/Detector/run_synthetic_eval.py",
    "CRCDDoS2022": f"{BASE}/CRCDDoS2022/Detector/run_synthetic_eval.py",
    "BCCC":        f"{BASE}/BCCC/Detector/run_synthetic_eval.py",
}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _detect_tokenization_mode(src_dir):
    """Ground truth for how THIS checkpoint was actually trained: inspect the
    STANDARDIZED src_dir's own preprocess_tokenize.py source text, never the
    dynamically-imported historical {DS}/Detector/run_synthetic_eval.py.

    Bug this fixes: SDN's and CIC's original run_synthetic_eval.py predate
    the RMT-tokenization upgrade and have no _uses_rmt_tokenization/
    _build_rmt_arrays at all, even though SDN-DistilBERT-SE and
    CIC-DistilBERT/TinyBERT-SE's standardized checkpoints were genuinely
    trained with true RMT soft-interpolation. Relying on hasattr(orig, ...)
    silently fell back to hard-bin tokenization for those checkpoints --
    completely wrong input representation, degrading CIC-DistilBERT-SE's
    REAL_TEST_30 from a val-time 0.7431 to 0.2219 (near the 1/8=0.125 random
    baseline). Reading the actual training script's source instead makes
    this immune to any given dataset's original eval script being stale.
    """
    tok_path = os.path.join(src_dir, "preprocess_tokenize.py")
    txt = ""
    if os.path.exists(tok_path):
        with open(tok_path) as f:
            txt = f.read()
    use_float_text = ("_row_to_text" in txt) or ("WordPiece" in txt and "AutoTokenizer" in txt)

    # The official TinySEED architecture (TinyBERT_General_6L_768D + SE, repo
    # commit 97786c9a) has NO RMT soft-interpolation path -- its forward()
    # carries only a hard-bin compatibility shim that asserts
    # lower_ids == upper_ids and alphas == 0. APA / CICDDoS2019 / CRCDDoS2022
    # TinySEED were trained with HARD binning that merely reuses the
    # (lower_ids, upper_ids, alphas) container (lo == hi, alpha = 0), so the
    # bare "'lower_ids' in txt" test below would mis-route them to true soft
    # interpolation at eval and crash the shim (AssertionError:
    # "lower_ids != upper_ids"). Detect the official-TinySEED checkpoint from
    # its se_distilbert.py and never treat it as soft-RMT. (SDN TinySEED
    # already exports plain input_ids; BCCC TinySEED is float-text -- both
    # unaffected. No DistilBERT-family src_dir carries this marker.)
    se_path = os.path.join(src_dir, "se_distilbert.py")
    se_txt = ""
    if os.path.exists(se_path):
        with open(se_path) as f:
            se_txt = f.read()
    is_official_tinyseed = "TinySEED compatibility shim" in se_txt

    use_rmt = (not use_float_text) and (not is_official_tinyseed) \
        and ("lower_ids" in txt or "_build_rmt_arrays" in txt)
    return use_float_text, use_rmt


def _rmt_bin(values_arr, edges):
    """Self-contained copy of the RMT soft-bin interpolation formula (pure
    numpy, dataset-agnostic) -- does not depend on the historical
    {DS}/Detector/run_synthetic_eval.py providing this function, since not
    every dataset's original eval script has it even when the standardized
    checkpoint genuinely needs it (see _detect_tokenization_mode)."""
    n_bins = len(edges) - 1
    v = values_arr.astype(np.float64)
    v = np.where(np.isfinite(v), v, edges[0])
    lower = np.searchsorted(edges[1:-1], v).astype(np.int32)
    lower = np.clip(lower, 0, n_bins - 1)
    upper = np.minimum(lower + 1, n_bins - 1)
    edge_lo = edges[lower]
    edge_hi = edges[upper]
    width = edge_hi - edge_lo
    alpha = np.where(width > 0, (v - edge_lo) / width, 0.0).astype(np.float32)
    alpha = np.clip(alpha, 0.0, 1.0)
    return lower.astype(np.int32), upper.astype(np.int32), alpha


def _build_rmt_arrays_self(df, feature_columns, feature_bins, max_len,
                            cls_id=101, sep_id=102, pad_id=0, bin_token_offset=1):
    """Self-contained RMT sequence builder operating on a pandas DataFrame
    (matches the (lower_ids, upper_ids, alphas, attention_mask) contract of
    every dataset's own _build_rmt_arrays, but never depends on `orig`
    actually providing one -- see _detect_tokenization_mode."""
    n = len(df)
    n_feat = len(feature_columns)
    seq_len = 1 + n_feat * 2

    lower_ids = np.full((n, max_len), pad_id, dtype=np.int16)
    upper_ids = np.full((n, max_len), pad_id, dtype=np.int16)
    alphas_arr = np.zeros((n, max_len), dtype=np.float32)
    attention_mask = np.zeros((n, max_len), dtype=np.uint8)

    lower_ids[:, 0] = cls_id
    upper_ids[:, 0] = cls_id

    for fi, col in enumerate(feature_columns):
        pos = 1 + fi * 2
        sep_pos = pos + 1
        edges = feature_bins.get(col) if feature_bins else None
        if edges is not None and col in df.columns:
            raw = df[col].values
            try:
                vals = raw.astype(np.float64)
            except (ValueError, TypeError):
                vals = np.zeros(n, dtype=np.float64)
            lo, hi, alp = _rmt_bin(vals, np.asarray(edges))
            lower_ids[:, pos] = (lo + bin_token_offset).astype(np.int16)
            upper_ids[:, pos] = (hi + bin_token_offset).astype(np.int16)
            alphas_arr[:, pos] = alp.astype(np.float32)
        else:
            lower_ids[:, pos] = bin_token_offset
            upper_ids[:, pos] = bin_token_offset
        if sep_pos < max_len:
            lower_ids[:, sep_pos] = sep_id
            upper_ids[:, sep_pos] = sep_id

    attention_mask[:, :min(seq_len, max_len)] = 1
    if seq_len > max_len:
        print(f"WARNING: seq_len={seq_len} > max_len={max_len}, sequence will be truncated")
    return lower_ids, upper_ids, alphas_arr, attention_mask


def _predict_self(model, input_ids, attention_mask, *,
                   lower_ids=None, upper_ids=None, alphas=None,
                   batch_size, device):
    """Self-contained batched-inference loop (RMT/float-text via lower_ids,
    else hard-bin via input_ids) -- does not depend on `orig._predict`,
    since not every dataset's original eval script's _predict function
    accepts the lower_ids/upper_ids/alphas RMT calling convention (e.g.
    CICDDoS2019's never needed to, historically, even though its
    standardized checkpoint requires it -- see _detect_tokenization_mode)."""
    model.eval()
    preds = []
    use_rmt = lower_ids is not None
    n = len(lower_ids) if use_rmt else len(input_ids)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            msk = torch.tensor(attention_mask[i:i+batch_size].astype(np.int32), dtype=torch.long).to(device)
            if use_rmt:
                lo = torch.tensor(lower_ids[i:i+batch_size].astype(np.int32), dtype=torch.long).to(device)
                hi = torch.tensor(upper_ids[i:i+batch_size].astype(np.int32), dtype=torch.long).to(device)
                alp = torch.tensor(alphas[i:i+batch_size], dtype=torch.float32).to(device)
                logits = model(lower_ids=lo, upper_ids=hi, alphas=alp, attention_mask=msk)
            else:
                ids = torch.tensor(input_ids[i:i+batch_size].astype(np.int32), dtype=torch.long).to(device)
                logits = model(input_ids=ids, attention_mask=msk)
            preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds) if preds else np.zeros((0,), dtype=np.int64)




# ===================================================================================
# [extended fix, 2026-11-07] Tokenizer collapse fix.
# The original _rmt_bin/_hard_bin index BINS (n_bins = len(edges)-1) and clip upper to the
# same bin, so a feature whose unique quantile edges are [a, b] (n_bins = 1; e.g. a binary
# flag) maps EVERY value to one token, and values inside the last bin of any feature also
# collapse. These overrides index EDGES instead: K unique edges -> K anchor tokens
# (K <= N_BINS + 1 = 33; token ids stay inside the unused-vocabulary range), with linear
# interpolation between neighbouring edges. Binary flags now map 0 -> token 0, 1 -> token 1.
# ===================================================================================
def _rmt_bin_fixed(values_arr, edges):
    edges = np.asarray(edges, dtype=np.float64)
    K = len(edges)
    v = np.asarray(values_arr).astype(np.float64)
    v = np.where(np.isfinite(v), v, edges[0])
    if K <= 1:
        z = np.zeros(len(v), dtype=np.int32)
        return z, z.copy(), np.zeros(len(v), dtype=np.float32)
    lower = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, K - 1).astype(np.int32)
    upper = np.minimum(lower + 1, K - 1).astype(np.int32)
    width = edges[upper] - edges[lower]
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(width > 0, (v - edges[lower]) / width, 0.0)
    return lower, upper, np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _hard_bin_fixed(values_arr, edges):
    edges = np.asarray(edges, dtype=np.float64)
    K = len(edges)
    v = np.asarray(values_arr).astype(np.float64)
    v = np.where(np.isfinite(v), v, edges[0])
    if K <= 1:
        return np.zeros(len(v), dtype=np.int32)
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, K - 1).astype(np.int32)


_rmt_bin = _rmt_bin_fixed  # used by _build_rmt_arrays_self


def main():
    p = argparse.ArgumentParser(description="Manifest-driven synthetic final-eval for standardized BERT detectors")
    p.add_argument("--dataset", required=True, choices=list(ORIG_EVAL_SCRIPT.keys()))
    p.add_argument("--src_dir", required=True, help="Path to the STANDARDIZED src/ (config.py, se_distilbert.py, tokenized_data/)")
    p.add_argument("--synthetic_csvs", nargs="+", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--label_map", default=None)
    p.add_argument("--batch_size", type=int, default=512)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Import the ORIGINAL dataset's run_synthetic_eval.py to reuse its
    # tokenization-architecture-specific helper functions verbatim.
    orig = _load_module("orig_synth_eval", ORIG_EVAL_SCRIPT[args.dataset])
    orig._rmt_bin = _rmt_bin_fixed; orig._hard_bin = _hard_bin_fixed  # [fix] same tokenizer as training

    src_dir = str(Path(args.src_dir).resolve())
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    cfg = orig._load_module("config", os.path.join(src_dir, "config.py"))
    se_mod = orig._load_module("se_distilbert", os.path.join(src_dir, "se_distilbert.py"))
    DistilBertSEForDDOS = se_mod.DistilBertSEForDDOS
    print(f"Model: {cfg.MODEL_NAME}  MAX_SEQ_LEN: {cfg.MAX_SEQ_LEN}")

    use_float_text, use_rmt = _detect_tokenization_mode(src_dir)
    mode = "float-text/WordPiece" if use_float_text else ("RMT (soft interpolation)" if use_rmt else "hard-bin")
    print(f"Tokenization: {mode}")

    lmap = orig._parse_label_map(args.label_map) if args.label_map else {}
    class_names = [name for name, _ in sorted(lmap.items(), key=lambda x: x[1])] if lmap else []

    feature_bins = orig._load_feature_bins(src_dir) if not use_float_text else None
    feature_order = orig._load_feature_order(src_dir) if use_float_text and hasattr(orig, "_load_feature_order") else None

    # ---- Load REAL data from the manifest (not a re-derived split) ----
    print(f"Loading canonical dataset {args.dataset} (manifest-indexed) ...")
    real_df_full = load_canonical(args.dataset)
    test_ids = load_manifest_ids(args.dataset, "test")
    print(f"[split_manifest] {args.dataset}: test={len(test_ids)}")
    test_real_df = join_by_row_id(real_df_full, test_ids).reset_index(drop=True)
    test_real_df = orig._normalise_cols(test_real_df)

    feature_cols = orig._get_feature_cols(test_real_df, cfg)
    if feature_bins:
        feature_cols = [c for c in feature_cols if c in feature_bins]
    elif feature_order:
        feature_cols = [c for c in feature_order if c in test_real_df.columns]
    print(f"Features ({len(feature_cols)}): {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}")

    raw_real = test_real_df["label"].tolist()
    if not class_names:
        class_names = sorted(set(str(v) for v in raw_real))
    test_labels = orig._normalise_real_labels(raw_real)

    # Re-index labels to 0..N-1 (mirrors the original script's post-hoc
    # remap; manifest building already dropped genuinely-rare (<2 total)
    # classes, so this is a pure re-indexing step here, not a filter).
    _uniq = sorted(set(test_labels))
    _remap = {old: new for new, old in enumerate(_uniq)}
    test_labels = [_remap[l] for l in test_labels]
    num_labels = len(_uniq)
    print(f"Classes: {_uniq} -> num_labels={num_labels}")

    # ---- Load model ----
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_num_classes = ckpt.get("num_classes") if isinstance(ckpt, dict) else None
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if ckpt_num_classes is None:
        for cls_key in ("cls.weight", "classifier.weight"):
            if cls_key in state:
                ckpt_num_classes = state[cls_key].shape[0]
                print(f"  NOTE: checkpoint missing 'num_classes'; inferred {ckpt_num_classes} from {cls_key}")
                break
    if ckpt_num_classes is not None and ckpt_num_classes != num_labels:
        if ckpt_num_classes < num_labels:
            print(f"  NOTE: checkpoint trained with {ckpt_num_classes} classes; restricting eval to those")
            keep = [i for i, l in enumerate(test_labels) if l < ckpt_num_classes]
            test_labels = [test_labels[i] for i in keep]
            test_real_df = test_real_df.iloc[keep].reset_index(drop=True)
            num_labels = ckpt_num_classes
        else:
            print(f"  WARNING: checkpoint num_classes={ckpt_num_classes} but data has {num_labels}. Results may be unreliable.")

    ckpt_has_ifa = any(k.startswith("ifa.") for k in state)
    ifa_n_features = len(feature_cols) if ckpt_has_ifa else 0
    if not ckpt_has_ifa:
        print("  NOTE: checkpoint has no IFA weights; n_features=0 (IFA disabled)")

    pos_emb_key = "backbone.embeddings.position_embeddings.weight"
    ckpt_max_seq_len = state[pos_emb_key].shape[0] if pos_emb_key in state else getattr(cfg, "MAX_SEQ_LEN", 512)

    model = DistilBertSEForDDOS(
        name=cfg.MODEL_NAME, num_labels=num_labels,
        r=cfg.SE_REDUCTION_RATIO, dropout=cfg.SE_DROPOUT, activation=cfg.SE_ACTIVATION,
        n_features=ifa_n_features,
        ifa_n_heads=getattr(cfg, "IFA_N_HEADS", 4), ifa_dropout=getattr(cfg, "IFA_DROPOUT", 0.1),
        max_seq_len=ckpt_max_seq_len,
    )
    model.load_state_dict(state, strict=False)
    model = model.to(device)

    def _run(df, cols):
        if use_float_text:
            lo, hi, alp, mask = orig._build_float_text_arrays(df, cols, cfg.TOKENIZER_NAME, ckpt_max_seq_len)
            return _predict_self(model, None, mask, lower_ids=lo, upper_ids=hi, alphas=alp,
                                  batch_size=args.batch_size, device=device)
        elif use_rmt:
            lo, hi, alp, mask = _build_rmt_arrays_self(df, cols, feature_bins, ckpt_max_seq_len)
            return _predict_self(model, None, mask, lower_ids=lo, upper_ids=hi, alphas=alp,
                                  batch_size=args.batch_size, device=device)
        else:
            ids, mask = orig._build_bin_arrays(df, cols, feature_bins, ckpt_max_seq_len)
            return _predict_self(model, ids, mask, batch_size=args.batch_size, device=device)

    summary_rows = []

    print("\n=== Evaluating manifest real test set ===")
    real_preds = _run(test_real_df, feature_cols)
    metrics_real = orig._compute_metrics(test_labels, real_preds.tolist(), num_labels, class_names)
    orig._save_json(metrics_real, Path(args.output_dir) / "metrics_real.json")
    orig._save_confusion_png(metrics_real, class_names, "BERT (standardized): Real 30% test",
                              Path(args.output_dir) / "cm_real.png")
    print(f"  accuracy={metrics_real['accuracy']:.4f}  balanced_accuracy={metrics_real['balanced_accuracy']:.4f}")
    summary_rows.append({
        "generator": "REAL_TEST_30",
        **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]},
    })

    for syn_path in args.synthetic_csvs:
        gen_name = Path(syn_path).stem
        print(f"\n=== {gen_name} ===")
        if not Path(syn_path).exists():
            print(f"  SKIP: file not found: {syn_path}")
            continue
        syn_df = pd.read_csv(syn_path, low_memory=False)
        syn_df = orig._normalise_cols(syn_df)
        syn_df = syn_df.loc[:, ~syn_df.columns.duplicated()]

        raw_labels = syn_df["label"].tolist() if "label" in syn_df.columns else []
        if not raw_labels:
            print(f"  SKIP: no 'label' column in {gen_name}")
            continue
        syn_labels = orig._apply_label_map(raw_labels, lmap) if lmap else orig._normalise_real_labels(raw_labels)

        syn_avail = set(syn_df.columns) - {"label"}
        common_cols = [c for c in feature_cols if c in syn_avail]
        missing = [c for c in feature_cols if c not in syn_avail]
        if missing:
            print(f"  WARNING: {len(missing)} features missing from synthetic: {missing[:5]}...")
        if not common_cols:
            print("  SKIP: no common features")
            continue

        syn_preds = _run(syn_df, common_cols)
        metrics_syn = orig._compute_metrics(syn_labels, syn_preds.tolist(), num_labels, class_names)
        orig._save_json(metrics_syn, Path(args.output_dir) / f"metrics_{gen_name}.json")
        orig._save_confusion_png(metrics_syn, class_names, f"BERT (standardized): {gen_name}",
                                  Path(args.output_dir) / f"cm_{gen_name}.png")
        print(f"  accuracy={metrics_syn['accuracy']:.4f}  balanced_accuracy={metrics_syn['balanced_accuracy']:.4f}")
        summary_rows.append({
            "generator": gen_name,
            **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]},
        })

    fieldnames = ["generator", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    summary_path = Path(args.output_dir) / "final_eval_summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
