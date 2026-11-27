"""Float-text tokenization for BCCC BERT detector (no-bin, MI-based feature selection).

Each sample is encoded as a space-joined string of feature values
("1.23456 0.987654 234.567 ...") and tokenized with the BERT WordPiece
tokenizer.  The output format is backward-compatible with train_val.py:
  lower_ids = upper_ids = input_ids   (BERT token IDs, range 0..vocab_size-1)
  alphas    = zeros                   (model computes: (1-0)*emb(lo) = emb(input_ids))
  attention_mask                      (1 for real tokens, 0 for padding)

Feature selection: mutual_info_classif (sklearn) — selects features that are
actually discriminative for the 3-class (Benign/Attack/Suspicious) problem.
Variance-based selection was wrong: top IAT features had zero class-discriminative
power (MI overlap with MI top-50 was only 1/50).

Sentinel used by run_synthetic_eval.py to select the right tokenizer branch:
  FLOAT_TEXT_TOKENIZATION = True
"""
# FLOAT_TEXT_TOKENIZATION = True   ← sentinel for run_synthetic_eval.py (DO NOT REMOVE)
FLOAT_TEXT_TOKENIZATION = True

import os
import gc
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoTokenizer

import config

print(f"[DEBUG] Running preprocess_tokenize.py from: {os.path.abspath(__file__)}")


# ---------------------------------------------------------------------------
# Feature resolution: all numeric features, or MI-selected top-N
# ---------------------------------------------------------------------------

def get_all_numeric_features(data_path: str, tokenized_data_dir: str,
                              allowed_features=None, allowed_row_ids=None) -> list:
    """Return feature names to use for tokenization.

    When config.USE_FEATURE_SELECTION=True:
      - Reads a stratified 100K sample from the full dataset
      - Drops features with >1% NaN/Inf (noisy skewness/cov features)
      - Runs mutual_info_classif and returns top config.TOP_N_FEATURES
    Otherwise returns all numeric features (original behaviour).
    Result cached in tokenized_data/feature_order.pkl.

    allowed_row_ids: optional set of 0-indexed dataset_row_id values --
    when given, the MI sample is drawn only from these (train-partition)
    rows, not the full dataset (standardized-protocol #4: this was the
    confirmed leak -- MI feature selection previously saw val/test rows).
    """
    order_path = os.path.join(tokenized_data_dir, "feature_order.pkl")
    if os.path.exists(order_path):
        with open(order_path, "rb") as f:
            features = pickle.load(f)
        print(f"Loaded feature order from cache: {len(features)} features")
        return features

    use_mi  = getattr(config, "USE_FEATURE_SELECTION", False)
    top_n   = getattr(config, "TOP_N_FEATURES", 78)

    # ── Step 1: identify numeric candidate columns ──────────────────────────
    sample_df = pd.read_csv(data_path, nrows=1000, low_memory=False)
    sample_df.columns = sample_df.columns.str.lower().str.strip()
    cand_cols = [c for c in sample_df.columns if c not in ("label", "activity")]
    if allowed_features is not None:
        cand_cols = [c for c in cand_cols if c in allowed_features]
    numeric_cols = [
        col for col in cand_cols
        if pd.to_numeric(sample_df[col], errors="coerce").notna().sum() >= len(sample_df) * 0.5
    ]
    print(f"  Candidate numeric features: {len(numeric_cols)}")

    if not use_mi:
        print(f"  USE_FEATURE_SELECTION=False — using all {len(numeric_cols)} features")
        os.makedirs(tokenized_data_dir, exist_ok=True)
        with open(order_path, "wb") as f:
            pickle.dump(numeric_cols, f)
        print(f"  Saved feature_order.pkl ({len(numeric_cols)} features)")
        return numeric_cols

    # ── Step 2: class-balanced 100K sample for MI (all 3 classes guaranteed) ──
    print(f"  USE_FEATURE_SELECTION=True — selecting top-{top_n} by MI ...")
    SAMPLE_SIZE = 100_000

    # Read full dataset keeping only numeric + label cols to limit memory.
    # If allowed_row_ids is given, restrict to those (train-partition) rows
    # BEFORE sampling for MI -- standardized-protocol #4.
    all_chunks = []
    _row_cursor = 0
    for chunk in pd.read_csv(data_path, chunksize=50_000, low_memory=False):
        chunk.columns = chunk.columns.str.lower().str.strip()
        _chunk_len_original = len(chunk)
        if allowed_row_ids is not None:
            chunk_row_ids = np.arange(_row_cursor, _row_cursor + _chunk_len_original)
            keep_mask = np.isin(chunk_row_ids, np.asarray(list(allowed_row_ids)))
            chunk = chunk.loc[keep_mask]
        _row_cursor += _chunk_len_original
        if len(chunk) == 0:
            continue
        keep = [c for c in numeric_cols + ["label"] if c in chunk.columns]
        all_chunks.append(chunk[keep])
    full_df = pd.concat(all_chunks, ignore_index=True)
    del all_chunks; gc.collect()

    class_dist = full_df["label"].value_counts().to_dict()
    print(f"  Full dataset: {len(full_df):,} rows — class dist: {class_dist}")
    per_class = SAMPLE_SIZE // full_df["label"].nunique()
    mi_df = (full_df
             .groupby("label", group_keys=False)
             .apply(lambda x: x.sample(min(len(x), per_class), random_state=42)))
    mi_df = mi_df.sample(frac=1, random_state=42).reset_index(drop=True)
    del full_df; gc.collect()
    print(f"  MI sample: {len(mi_df):,} rows — classes: {mi_df['label'].value_counts().to_dict()}")

    # ── Step 3: drop features with >1% NaN/Inf ──────────────────────────────
    num_data = mi_df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    nan_rate = num_data.isna().mean()
    vals = num_data.fillna(0).values.astype(np.float64)
    inf_rate = pd.Series(np.isinf(vals).mean(axis=0), index=num_data.columns)
    bad_rate  = nan_rate + inf_rate
    clean_cols = [c for c in numeric_cols if bad_rate.get(c, 0) <= 0.01]
    print(f"  After NaN/Inf filter (>1%): {len(numeric_cols)} → {len(clean_cols)} features")

    # ── Step 4: encode labels ────────────────────────────────────────────────
    labels = mi_df["label"].tolist()
    if labels and isinstance(labels[0], str):
        ulbls = sorted(set(labels))
        lmap  = {l: i for i, l in enumerate(ulbls)}
        y     = np.array([lmap[l] for l in labels], dtype=np.int32)
        print(f"  Label mapping for MI: {lmap}")
    else:
        y = np.array(labels, dtype=np.int32)

    # ── Step 5: compute MI and select top-N ─────────────────────────────────
    from sklearn.feature_selection import mutual_info_classif
    X = num_data[clean_cols].fillna(0).values.astype(np.float64)
    np.clip(X, -1e15, 1e15, out=X)
    print(f"  Computing MI for {len(clean_cols)} features on {len(y)} samples ...")
    mi_scores = mutual_info_classif(X, y, random_state=42, n_neighbors=3)
    top_idx   = np.argsort(mi_scores)[-top_n:][::-1]
    selected  = [clean_cols[i] for i in top_idx]
    print(f"  Top-5 by MI: {selected[:5]}")
    print(f"  Selected {len(selected)} features")

    os.makedirs(tokenized_data_dir, exist_ok=True)
    with open(order_path, "wb") as f:
        pickle.dump(selected, f)
    print(f"  Saved feature_order.pkl ({len(selected)} features)")
    return selected


# ---------------------------------------------------------------------------
# Text encoding
# ---------------------------------------------------------------------------

def _row_to_text(values: np.ndarray) -> str:
    """Convert a 1-D float array to [SEP]-separated full-precision string.

    Uses str(float(v)) to preserve all finite values — matching TinySEED's
    approach which achieves >0.99 F1 on BCCC. The previous .4g + zeroing
    approach discarded 70.9% of values (those < 1e-3), losing discriminating
    signal. With full precision and ~280 features this yields ~1200 tokens,
    fitting within MAX_SEQ_LEN=1400.
    """
    parts = []
    for v in values:
        try:
            f = float(v)
            parts.append("0" if not np.isfinite(f) else str(f))
        except Exception:
            parts.append("0")
    return "[SEP]".join(parts)


def _tokenize_chunk(texts: list, tokenizer, max_len: int):
    """Batch-tokenize texts; return (lower_ids, upper_ids, alphas, attn_mask) arrays."""
    enc = tokenizer(
        texts,
        add_special_tokens=True,
        max_length=max_len,
        padding="max_length",
        truncation=True,
    )
    input_ids = np.array(enc["input_ids"], dtype=np.int32)     # (n, max_len)
    attn_mask = np.array(enc["attention_mask"], dtype=np.int32)  # (n, max_len)
    alphas    = np.zeros_like(input_ids, dtype=np.float32)
    # lower_ids == upper_ids == input_ids → model computes emb(input_ids) exactly
    return input_ids.copy(), input_ids.copy(), alphas, attn_mask


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TokenizedDataset(Dataset):
    def __init__(self, split_name: str):
        print(f"Loading {split_name} dataset ...")

        if self._tokenized_data_exists():
            print("Loading existing tokenized data ...")
            tokenized_data = self._load_tokenized_data()
        else:
            print("Creating tokenized data ...")
            tokenized_data = self._create_tokenized_data()

        split_data = tokenized_data[split_name]
        self.labels = split_data["labels"]
        enc = split_data["encodings"]

        self.lower_ids      = enc["lower_ids"].astype(np.int32)
        self.upper_ids      = enc["upper_ids"].astype(np.int32)
        self.alphas         = enc["alphas"].astype(np.float32)
        self.attention_mask = enc["attention_mask"].astype(np.int32)

        if self.labels:
            self.labels = torch.tensor(self.labels, dtype=torch.long)

        print(f"Loaded {split_name}: {len(self.labels)} samples, "
              f"seq_len={self.lower_ids.shape[1]}")
        print(f"Classes: {int(torch.unique(self.labels).numel())}")

    # ---- internal ----

    def _get_script_dir(self):
        return os.path.dirname(os.path.abspath(__file__))

    def _tokenized_data_exists(self):
        parent = os.path.dirname(self._get_script_dir())
        required = [
            os.path.join(parent, "tokenized_data/train_data.pkl"),
            os.path.join(parent, "tokenized_data/test_data.pkl"),
        ]
        if config.VAL_RATIO > 0.0:
            required.append(os.path.join(parent, "tokenized_data/val_data.pkl"))
        return all(os.path.exists(f) for f in required)

    def _load_tokenized_data(self):
        parent = os.path.dirname(self._get_script_dir())
        td = os.path.join(parent, "tokenized_data")

        with open(os.path.join(td, "train_data.pkl"), "rb") as f:
            train_data = pickle.load(f)

        val_path = os.path.join(td, "val_data.pkl")
        if os.path.exists(val_path) and config.VAL_RATIO > 0.0:
            with open(val_path, "rb") as f:
                val_data = pickle.load(f)
        else:
            val_data = _empty_split()

        with open(os.path.join(td, "test_data.pkl"), "rb") as f:
            test_data = pickle.load(f)

        return {"train": train_data, "val": val_data, "test": test_data}

    def _create_tokenized_data(self):
        script_dir  = self._get_script_dir()
        parent      = os.path.dirname(script_dir)
        td          = os.path.join(parent, "tokenized_data")
        os.makedirs(td, exist_ok=True)

        if not os.path.exists(config.DATA_PATH):
            raise FileNotFoundError(f"Data not found: {config.DATA_PATH}")

        # ---- Determine allowed features (column alignment with synth reference) ----
        allowed_features = None
        if getattr(config, "SYNTHETIC_REFERENCE_CSV", None):
            ref = pd.read_csv(config.SYNTHETIC_REFERENCE_CSV, nrows=1)
            ref.columns = ref.columns.str.lower().str.strip()
            allowed_features = {c for c in ref.columns if c != "label"}
            print(f"Column alignment: {len(allowed_features)} allowed features")

        # ---- Standardized protocol: manifest-based split ----
        _manifest_dataset = getattr(config, "SPLIT_MANIFEST_DATASET", None)
        _manifest_train_ids = _manifest_val_ids = _manifest_test_ids = None
        if _manifest_dataset is not None:
            _p = os.path.abspath(__file__)
            for _ in range(6):
                _p = os.path.dirname(_p)
            _split_src = os.path.join(_p, "_shared_split_src")
            import sys as _sys
            if _split_src not in _sys.path:
                _sys.path.insert(0, _split_src)
            from split_manifest import load_manifest_ids as _load_manifest_ids
            _manifest_train_ids = set(_load_manifest_ids(_manifest_dataset, "train").tolist())
            _manifest_val_ids = set(_load_manifest_ids(_manifest_dataset, "val").tolist())
            _manifest_test_ids = set(_load_manifest_ids(_manifest_dataset, "test").tolist())
            print(f"[split_manifest] {_manifest_dataset}: train={len(_manifest_train_ids)} "
                  f"val={len(_manifest_val_ids)} test={len(_manifest_test_ids)}")

        # ---- Feature resolution (MI on train-partition only if manifest mode) ----
        top_features = get_all_numeric_features(config.DATA_PATH, td, allowed_features,
                                                  allowed_row_ids=_manifest_train_ids)
        top_feat_set = set(top_features)

        # ---- Load BERT tokenizer ----
        tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME, revision="8b6152f3be8ab89055dea2d040cebb9591d97ef6")
        max_len   = config.MAX_SEQ_LEN

        # ---- Tokenize full dataset in chunks ----
        all_lower, all_upper, all_alphas, all_masks, all_labels = [], [], [], [], []
        chunk_size = getattr(config, "CHUNK_SIZE", 50_000)

        for chunk_idx, chunk_df in enumerate(
            pd.read_csv(config.DATA_PATH, chunksize=chunk_size, low_memory=False)
        ):
            chunk_df.columns = chunk_df.columns.str.lower().str.strip()
            if chunk_idx % 5 == 0:
                print(f"  Chunk {chunk_idx + 1}, samples: {len(all_labels):,}")

            # Select features in MI-sorted order (most discriminative first)
            feat_cols = [c for c in top_features if c in chunk_df.columns]

            texts = []
            for _, row in chunk_df[feat_cols].iterrows():
                vals = pd.to_numeric(row, errors="coerce").fillna(0).values
                texts.append(_row_to_text(vals))

            lo, hi, alp, msk = _tokenize_chunk(texts, tokenizer, max_len)

            if chunk_idx == 0:
                avg_tok = float(np.sum(msk, axis=1).mean())
                print(f"  Features used: {feat_cols[:5]}...")
                print(f"  Avg tokens/sample: {avg_tok:.1f}")

            all_lower.append(lo)
            all_upper.append(hi)
            all_alphas.append(alp)
            all_masks.append(msk)
            all_labels.extend(chunk_df["label"].tolist())

            del chunk_df, texts, lo, hi, alp, msk
            gc.collect()

        lower_all = np.concatenate(all_lower, axis=0)
        upper_all = np.concatenate(all_upper, axis=0)
        alphas_all = np.concatenate(all_alphas, axis=0)
        masks_all  = np.concatenate(all_masks,  axis=0)
        del all_lower, all_upper, all_alphas, all_masks
        gc.collect()

        print(f"Total samples: {len(all_labels):,}")

        row_id_all = np.arange(len(all_labels))

        # ---- Encode string labels ----
        if all_labels and isinstance(all_labels[0], str):
            unique_labels = sorted(set(all_labels))
            label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
            all_labels = [label_to_idx[lbl] for lbl in all_labels]
            print(f"Label mapping: {label_to_idx}")

        # ---- Drop rare classes ----
        from collections import Counter
        label_counts = Counter(all_labels)
        valid_labels = {lbl for lbl, cnt in label_counts.items() if cnt >= 2}
        if len(valid_labels) < len(label_counts):
            keep = np.array([lbl in valid_labels for lbl in all_labels])
            lower_all  = lower_all[keep]
            upper_all  = upper_all[keep]
            alphas_all  = alphas_all[keep]
            masks_all   = masks_all[keep]
            row_id_all  = row_id_all[keep]
            all_labels  = [l for l, m in zip(all_labels, keep) if m]

        unique_remaining = sorted(set(all_labels))
        remap = {old: new for new, old in enumerate(unique_remaining)}
        all_labels = [remap[l] for l in all_labels]

        # ---- Train / val / test split ----
        print("Splitting dataset ...")
        idx = np.arange(len(all_labels))
        if _manifest_dataset is not None:
            train_idx = idx[np.isin(row_id_all, np.asarray(list(_manifest_train_ids)))]
            val_idx   = idx[np.isin(row_id_all, np.asarray(list(_manifest_val_ids)))]
            test_idx  = idx[np.isin(row_id_all, np.asarray(list(_manifest_test_ids)))]
            print(f"[split_manifest] post-rare-class-filter: train={len(train_idx)} "
                  f"val={len(val_idx)} test={len(test_idx)}")
        elif config.VAL_RATIO == 0.0:
            train_idx, test_idx = train_test_split(
                idx, test_size=config.TEST_RATIO, random_state=42, stratify=all_labels
            )
            val_idx = np.array([], dtype=np.int64)
        else:
            train_idx, temp_idx = train_test_split(
                idx, test_size=config.VAL_RATIO + config.TEST_RATIO,
                random_state=42, stratify=all_labels
            )
            temp_labels = [all_labels[i] for i in temp_idx]
            val_rel = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
            val_idx, test_idx = train_test_split(
                temp_idx, test_size=1 - val_rel, random_state=42, stratify=temp_labels
            )

        def _make_split(idxs):
            enc = {
                "lower_ids":      lower_all[idxs],
                "upper_ids":      upper_all[idxs],
                "alphas":         alphas_all[idxs],
                "attention_mask": masks_all[idxs],
            }
            return {"labels": [all_labels[i] for i in idxs], "encodings": enc}

        train_data = _make_split(train_idx)
        val_data   = _make_split(val_idx) if len(val_idx) > 0 else _empty_split()
        test_data  = _make_split(test_idx)

        del lower_all, upper_all, alphas_all, masks_all
        gc.collect()

        # ---- Save ----
        for name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
            with open(os.path.join(td, f"{name}_data.pkl"), "wb") as f:
                pickle.dump(data, f)
        print("All tokenized data saved.")
        return {"train": train_data, "val": val_data, "test": test_data}

    # ---- Dataset interface ----

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "lower_ids":      torch.tensor(self.lower_ids[idx],      dtype=torch.long),
            "upper_ids":      torch.tensor(self.upper_ids[idx],      dtype=torch.long),
            "alphas":         torch.tensor(self.alphas[idx],         dtype=torch.float),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "label":          self.labels[idx],
        }


def _empty_split():
    return {
        "labels": [],
        "encodings": {
            "lower_ids":      np.array([], dtype=np.int32),
            "upper_ids":      np.array([], dtype=np.int32),
            "alphas":         np.array([], dtype=np.float32),
            "attention_mask": np.array([], dtype=np.int32),
        },
    }


def run_tokenization_separately():
    print("=" * 80)
    print("RUNNING FLOAT-TEXT TOKENIZATION (MI-based feature selection, no bins)")
    print("=" * 80)
    TokenizedDataset("train")
    print("Done.")


if __name__ == "__main__":
    run_tokenization_separately()
