import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
import config
import os
import pickle
import gc
import numpy as np

# RMT: bin i maps to [unusedI+1] token (IDs 1..N_BINS)
# [CLS]=101, [SEP]=102, [PAD]=0
N_BINS = 32
BIN_TOKEN_OFFSET = 1   # bin 0 -> token ID 1 ([unused1])
CLS_ID = 101
SEP_ID = 102
PAD_ID = 0

print(f"[DEBUG] Running preprocess_tokenize.py from: {os.path.abspath(__file__)}")


def compute_feature_bins(data_path, tokenized_data_dir, allowed_features, allowed_row_ids=None):
    """allowed_row_ids: optional set of 0-indexed dataset_row_id values -- when given, only rows in this set contribute (standardized protocol #4: train-only fit)."""
    bins_path = os.path.join(tokenized_data_dir, "feature_bins.pkl")
    if os.path.exists(bins_path):
        print("Loading existing feature bins...")
        with open(bins_path, "rb") as f:
            return pickle.load(f)

    print(f"Computing feature bins from {data_path} ...")
    feature_samples = {}
    _bin_samples_seen = 0
    _MAX_BIN_SAMPLES = 1_000_000  # cap to avoid OOM on large datasets

    _row_cursor = 0
    for chunk_df in pd.read_csv(data_path, chunksize=50_000, low_memory=False):
        chunk_df.columns = chunk_df.columns.str.lower().str.strip()
        _chunk_len_original = len(chunk_df)
        if allowed_row_ids is not None:
            chunk_row_ids = np.arange(_row_cursor, _row_cursor + _chunk_len_original)
            keep_mask = np.isin(chunk_row_ids, np.asarray(list(allowed_row_ids)))
            chunk_df = chunk_df.loc[keep_mask]
        _row_cursor += _chunk_len_original
        if len(chunk_df) == 0:
            continue
        for col in chunk_df.columns:
            if col == "label":
                continue
            if allowed_features is not None and col not in allowed_features:
                continue
            if col not in feature_samples:
                feature_samples[col] = []
            try:
                vals = pd.to_numeric(
                    chunk_df[col].astype(str).str.strip(), errors="coerce"
                ).dropna().tolist()
                feature_samples[col].extend(vals)
            except Exception:
                pass
        _bin_samples_seen += len(chunk_df)
        if _bin_samples_seen >= _MAX_BIN_SAMPLES:
            print(f"Bin computation capped at {_bin_samples_seen:,} samples")
            break

    feature_bins = {}
    for col, vals in feature_samples.items():
        try:
            arr = np.array(vals, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0:
                feature_bins[col] = None
                continue
            edges = np.percentile(arr, np.linspace(0, 100, N_BINS + 1))
            edges = np.unique(edges)
            feature_bins[col] = edges
        except Exception:
            feature_bins[col] = None

    numeric_count = sum(1 for v in feature_bins.values() if v is not None)
    print(f"Computed bins for {numeric_count}/{len(feature_bins)} numeric features")
    os.makedirs(tokenized_data_dir, exist_ok=True)
    with open(bins_path, "wb") as f:
        pickle.dump(feature_bins, f)
    print(f"Saved feature bins to {bins_path}")
    return feature_bins


def _rmt_bin(values_arr, edges):
    """Vectorized: return (lower_bin, upper_bin, alpha) for a 1-D float array.

    lower_bin, upper_bin are int arrays in [0, N_BINS-1].
    alpha is float32 in [0, 1].
    """
    n_bins = len(edges) - 1   # may be < N_BINS after np.unique
    v = values_arr.astype(np.float64)
    v = np.where(np.isfinite(v), v, edges[0])  # replace nan/inf with min

    lower = np.searchsorted(edges[1:-1], v).astype(np.int32)   # in [0, n_bins-1]
    lower = np.clip(lower, 0, n_bins - 1)
    upper = np.minimum(lower + 1, n_bins - 1)

    edge_lo = edges[lower]
    edge_hi = edges[upper]
    width = edge_hi - edge_lo
    alpha = np.where(width > 0, (v - edge_lo) / width, 0.0).astype(np.float32)
    alpha = np.clip(alpha, 0.0, 1.0)
    return lower.astype(np.int32), upper.astype(np.int32), alpha


def _build_rmt_arrays(chunk_values, feature_indices, feature_columns, feature_bins, max_len):
    """Build (lower_ids, upper_ids, alphas, attention_mask) numpy arrays for one chunk."""
    n = len(chunk_values)
    n_feat = len(feature_indices)
    seq_len = 1 + n_feat * 2   # [CLS] + n_feat*(feature + [SEP])

    lower_ids     = np.full((n, max_len), PAD_ID,  dtype=np.int16)
    upper_ids     = np.full((n, max_len), PAD_ID,  dtype=np.int16)
    alphas_arr    = np.zeros((n, max_len),          dtype=np.float16)
    attention_mask = np.zeros((n, max_len),          dtype=np.uint8)

    # [CLS] at position 0
    lower_ids[:, 0] = CLS_ID
    upper_ids[:, 0] = CLS_ID

    for fi, (feat_idx, col) in enumerate(zip(feature_indices, feature_columns)):
        pos = 1 + fi * 2        # feature token position
        sep_pos = pos + 1        # [SEP] after feature

        edges = feature_bins.get(col) if feature_bins else None
        if edges is not None:
            raw = chunk_values[:, feat_idx]
            try:
                vals = raw.astype(np.float64)
            except (ValueError, TypeError):
                # non-numeric column fallback: use bin 0
                vals = np.zeros(n, dtype=np.float64)
            lo, _, _ = _rmt_bin(vals, edges)  # hard-bin: use lower only, alpha=0
            lower_ids[:, pos] = (lo + BIN_TOKEN_OFFSET).astype(np.int16)
            upper_ids[:, pos] = (lo + BIN_TOKEN_OFFSET).astype(np.int16)  # same → embed = embed(lo)
            # alphas_arr[:, pos] stays 0 → hard-bin equiv: embed(lo) * 1 + embed(lo) * 0
        else:
            # non-numeric: use bin 0 for everything
            lower_ids[:, pos] = BIN_TOKEN_OFFSET
            upper_ids[:, pos] = BIN_TOKEN_OFFSET

        lower_ids[:, sep_pos] = SEP_ID
        upper_ids[:, sep_pos] = SEP_ID

    attention_mask[:, :seq_len] = 1

    if seq_len > max_len:
        print(f"WARNING: seq_len={seq_len} > max_len={max_len}, sequence will be truncated")

    return lower_ids, upper_ids, alphas_arr, attention_mask


class TokenizedDataset(Dataset):
    def __init__(self, split_name):
        print(f"Loading {split_name} dataset...")

        if self._tokenized_data_exists():
            print("Loading existing tokenized data...")
            tokenized_data = self._load_tokenized_data()
        else:
            print("Creating new tokenized data...")
            tokenized_data = self._create_tokenized_data()

        split_data = tokenized_data[split_name]
        self.labels = split_data['labels']
        enc = split_data['encodings']

        # Store as int32 numpy arrays; convert to torch.long in __getitem__ to avoid
        # tripling memory by holding both numpy and int64 tensors simultaneously.
        if isinstance(enc.get('lower_ids'), np.ndarray):
            self.lower_ids      = enc['lower_ids'].astype(np.int32)
            self.upper_ids      = enc['upper_ids'].astype(np.int32)
            self.alphas         = enc['alphas'].astype(np.float32)
            self.attention_mask = enc['attention_mask'].astype(np.int32)
        else:
            raise RuntimeError("Stale tokenized data -- delete tokenized_data/*.pkl and retokenize")

        if self.labels:
            self.labels = torch.tensor(self.labels, dtype=torch.long)

        print(f"Loaded {split_name} dataset: {len(self.labels)} samples")
        print(f"Number of classes: {int(torch.unique(self.labels).numel())}")
        print(f"Sequence length: {self.lower_ids.shape[1]}, RMT bins: {N_BINS}")

    def _get_script_dir(self):
        return os.path.dirname(os.path.abspath(__file__))

    def _tokenized_data_exists(self):
        script_dir = self._get_script_dir()
        parent_dir = os.path.dirname(script_dir)
        required_files = [
            os.path.join(parent_dir, "tokenized_data/train_data.pkl"),
            os.path.join(parent_dir, "tokenized_data/test_data.pkl"),
        ]
        if config.VAL_RATIO > 0.0:
            required_files.append(os.path.join(parent_dir, "tokenized_data/val_data.pkl"))
        return all(os.path.exists(f) for f in required_files)

    def _load_tokenized_data(self):
        print("Loading tokenized data from pickle files...")
        script_dir = self._get_script_dir()
        parent_dir = os.path.dirname(script_dir)

        with open(os.path.join(parent_dir, "tokenized_data/train_data.pkl"), "rb") as f:
            train_data = pickle.load(f)

        val_data_path = os.path.join(parent_dir, "tokenized_data/val_data.pkl")
        if os.path.exists(val_data_path) and config.VAL_RATIO > 0.0:
            with open(val_data_path, "rb") as f:
                val_data = pickle.load(f)
        else:
            val_data = {'labels': [], 'encodings': {
                'lower_ids': np.array([]), 'upper_ids': np.array([]),
                'alphas': np.array([]), 'attention_mask': np.array([])
            }}

        with open(os.path.join(parent_dir, "tokenized_data/test_data.pkl"), "rb") as f:
            test_data = pickle.load(f)

        return {'train': train_data, 'val': val_data, 'test': test_data}

    def _create_tokenized_data(self):
        print("Running RMT preprocessing pipeline...")
        script_dir = self._get_script_dir()
        tokenized_data_dir = os.path.join(os.path.dirname(script_dir), "tokenized_data")

        os.makedirs(tokenized_data_dir, exist_ok=True)

        if not os.path.exists(config.DATA_PATH):
            raise FileNotFoundError(f"Data file not found: {config.DATA_PATH}")

        # Generator-compatible columns only
        allowed_features = None
        if getattr(config, 'SYNTHETIC_REFERENCE_CSV', None):
            _ref = pd.read_csv(config.SYNTHETIC_REFERENCE_CSV, nrows=1)
            _ref.columns = _ref.columns.str.lower().str.strip()
            allowed_features = {c for c in _ref.columns if c != 'label'}
            print(f"Column alignment: restricting to {len(allowed_features)} features")
        else:
            # No synthetic-generator reference file available (the original
            # CTGAN output path no longer exists on disk). Fall back to a
            # deterministic, purely name-based restriction: drop ID/IP
            # columns using the SAME DROP_SUBSTRINGS list the tabular
            # standardized detectors (MLP/TabTransformer/D2Former) use via
            # detector_common.clean_df(), plus 'timestamp' per the
            # documented CICDDoS2019-specific schema-cleaning requirement
            # (instruction #3). This is purely structural (column-name
            # based, not data-dependent), so it carries no train/val/test
            # leakage risk and keeps feature definitions consistent across
            # every standardized detector family for this dataset. Without
            # this restriction, all 87 raw columns get tokenized, producing
            # a 1+87*2=175-token sequence that overflows MAX_SEQ_LEN=170.
            _id_drop_substrings = [
                "flow id", "flow_id", "flowid",
                "source ip", "src ip", "src_ip",
                "destination ip", "dst ip", "dst_ip", "dest ip",
                "unnamed", "timestamp",
            ]
            _hdr = pd.read_csv(config.DATA_PATH, nrows=0)
            _hdr_cols = [str(c).lower().strip() for c in _hdr.columns]
            allowed_features = {
                c for c in _hdr_cols
                if c != "label" and not any(s in c for s in _id_drop_substrings)
            }
            print(f"Column alignment: no synthetic reference available; "
                  f"restricting to {len(allowed_features)} name-based "
                  f"generator-compatible features instead")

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

        feature_bins = compute_feature_bins(config.DATA_PATH, tokenized_data_dir, allowed_features,
                                             allowed_row_ids=_manifest_train_ids)
        gc.collect()

        chunk_size = getattr(config, 'CHUNK_SIZE', 50_000)
        max_len = config.MAX_SEQ_LEN

        all_lower = []
        all_upper = []
        all_alphas = []
        all_masks = []
        all_labels = []

        for chunk_idx, chunk_df in enumerate(pd.read_csv(config.DATA_PATH, chunksize=chunk_size, low_memory=False)):
            chunk_df.columns = chunk_df.columns.str.lower().str.strip()
            if chunk_idx % 20 == 0:
                print(f"Chunk {chunk_idx + 1}, samples so far: {len(all_labels):,}")

            feature_columns = [c for c in chunk_df.columns
                                if c != 'label' and (allowed_features is None or c in allowed_features)]
            feature_indices = [i for i, c in enumerate(chunk_df.columns)
                                if c != 'label' and (allowed_features is None or c in allowed_features)]

            lo, hi, alp, mask = _build_rmt_arrays(
                chunk_df.values, feature_indices, feature_columns, feature_bins, max_len)

            if chunk_idx == 0:
                print(f"Sequence structure: [CLS] + {len(feature_columns)} features x (token+[SEP]) = {1+len(feature_columns)*2} real tokens")

            all_lower.append(lo)
            all_upper.append(hi)
            all_alphas.append(alp)
            all_masks.append(mask)
            all_labels.extend(chunk_df['label'].tolist())

            del chunk_df
            gc.collect()

        lower_ids_all = np.concatenate(all_lower, axis=0)
        upper_ids_all = np.concatenate(all_upper, axis=0)
        alphas_all    = np.concatenate(all_alphas, axis=0)
        masks_all     = np.concatenate(all_masks,  axis=0)
        del all_lower, all_upper, all_alphas, all_masks
        gc.collect()

        print(f"Total samples: {len(all_labels):,}")

        row_id_all = np.arange(len(all_labels))

        # Encode string labels
        if all_labels and isinstance(all_labels[0], str):
            unique_labels = sorted(set(all_labels))
            label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
            all_labels = [label_to_idx[lbl] for lbl in all_labels]
            print(f"Label mapping: {label_to_idx}")

        # Remove rare classes
        from collections import Counter
        label_counts = Counter(all_labels)
        valid_labels = {lbl for lbl, cnt in label_counts.items() if cnt >= 2}
        if len(valid_labels) < len(label_counts):
            mask_valid = np.array([lbl in valid_labels for lbl in all_labels])
            lower_ids_all = lower_ids_all[mask_valid]
            upper_ids_all = upper_ids_all[mask_valid]
            alphas_all    = alphas_all[mask_valid]
            masks_all     = masks_all[mask_valid]
            row_id_all    = row_id_all[mask_valid]
            all_labels    = [l for l, m in zip(all_labels, mask_valid) if m]

        unique_remaining = sorted(set(all_labels))
        remap = {old: new for new, old in enumerate(unique_remaining)}
        all_labels = [remap[l] for l in all_labels]

        # Split
        print("Splitting dataset...")
        idx = np.arange(len(all_labels))
        if _manifest_dataset is not None:
            train_idx = idx[np.isin(row_id_all, np.asarray(list(_manifest_train_ids)))]
            val_idx   = idx[np.isin(row_id_all, np.asarray(list(_manifest_val_ids)))]
            test_idx  = idx[np.isin(row_id_all, np.asarray(list(_manifest_test_ids)))]
            print(f"[split_manifest] post-rare-class-filter: train={len(train_idx)} "
                  f"val={len(val_idx)} test={len(test_idx)}")
        elif config.VAL_RATIO == 0.0:
            train_idx, test_idx = train_test_split(idx, test_size=config.TEST_RATIO, random_state=42, stratify=all_labels)
            val_idx = np.array([], dtype=np.int64)
        else:
            train_idx, temp_idx = train_test_split(idx, test_size=config.VAL_RATIO + config.TEST_RATIO, random_state=42, stratify=all_labels)
            temp_labels = [all_labels[i] for i in temp_idx]
            val_rel = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
            val_idx, test_idx = train_test_split(temp_idx, test_size=1 - val_rel, random_state=42, stratify=temp_labels)

        def _make_split(idxs):
            enc = {
                'lower_ids':      lower_ids_all[idxs],
                'upper_ids':      upper_ids_all[idxs],
                'alphas':         alphas_all[idxs],
                'attention_mask': masks_all[idxs],
            }
            return {'labels': [all_labels[i] for i in idxs], 'encodings': enc}

        train_data = _make_split(train_idx)
        val_data   = _make_split(val_idx) if len(val_idx) > 0 else {'labels': [], 'encodings': {
            'lower_ids': np.array([]), 'upper_ids': np.array([]),
            'alphas': np.array([]), 'attention_mask': np.array([])}}
        test_data  = _make_split(test_idx)

        del lower_ids_all, upper_ids_all, alphas_all, masks_all
        gc.collect()

        os.makedirs(tokenized_data_dir, exist_ok=True)
        for name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
            with open(os.path.join(tokenized_data_dir, f"{name}_data.pkl"), "wb") as f:
                pickle.dump(data, f)
        print("All tokenized data saved.")
        return {'train': train_data, 'val': val_data, 'test': test_data}

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'lower_ids':      torch.tensor(self.lower_ids[idx],      dtype=torch.long),
            'upper_ids':      torch.tensor(self.upper_ids[idx],      dtype=torch.long),
            'alphas':         torch.tensor(self.alphas[idx],         dtype=torch.float),
            'attention_mask': torch.tensor(self.attention_mask[idx], dtype=torch.long),
            'label':          self.labels[idx],
        }


def run_tokenization_separately():
    print("=" * 80)
    print("RUNNING RMT TOKENIZATION")
    print("=" * 80)
    TokenizedDataset('train')
    print("Done.")



# ===================================================================================
# [extended fix, 2026-11-07] Tokenizer collapse fix.
# The original _rmt_bin/_hard_bin index BINS (n_bins = len(edges)-1) and clip upper to the
# same bin, so a feature whose unique quantile edges are [a, b] (n_bins = 1; e.g. a binary
# flag) maps EVERY value to one token, and values inside the last bin of any feature also
# collapse. These overrides index EDGES instead: K unique edges -> K anchor tokens
# (K <= N_BINS + 1 = 33; token ids stay inside the unused-vocabulary range), with linear
# interpolation between neighbouring edges. Binary flags now map 0 -> token 0, 1 -> token 1.
# ===================================================================================
def _rmt_bin(values_arr, edges):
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


def _hard_bin(values_arr, edges):
    edges = np.asarray(edges, dtype=np.float64)
    K = len(edges)
    v = np.asarray(values_arr).astype(np.float64)
    v = np.where(np.isfinite(v), v, edges[0])
    if K <= 1:
        return np.zeros(len(v), dtype=np.int32)
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, K - 1).astype(np.int32)


if __name__ == "__main__":
    run_tokenization_separately()
