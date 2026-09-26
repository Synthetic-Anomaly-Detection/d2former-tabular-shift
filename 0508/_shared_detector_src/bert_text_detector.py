"""Shared detector: fine-tune a Hugging Face BERT-like encoder on tabular rows.

Converts each row of scaled numeric features into a short pseudo-text sequence
of discrete feature-bin tokens, then fine-tunes a BERT-like model.

Training uses REAL DATA ONLY (70% train / 30% test). Final eval takes
real 30% test + multiple synthetic CSVs.

Outputs are aligned with other detectors:
- output_dir/feature_names.pkl, scaler.pkl, classes.pkl, split_info.json
- output_dir/metrics_real.json, cm_real.png, summary_metrics.csv
- final_eval_dir/metrics_real.json, metrics_<gen>.json, final_eval_summary.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

from detector_common import (
    set_seed,
    preprocess_train,
    preprocess_eval,
    compute_metrics,
    save_json,
    save_confusion,
    save_summary_csv,
)


# ---------------------------------------------------------------------------
# Text encoding utilities
# ---------------------------------------------------------------------------
def row_to_bin_tokens(row: np.ndarray, *, bins: int) -> List[str]:
    r = np.clip(row, 0.0, 1.0)
    b = np.minimum((r * bins).astype(np.int64), bins - 1)
    return [f"f{i}b{int(v)}" for i, v in enumerate(b)]


def row_to_numeric_tokens(row: np.ndarray, *, value_decimals: int) -> List[str]:
    fmt = f"{{:.{int(value_decimals)}f}}"
    tokens: List[str] = []
    for i, value in enumerate(row):
        tokens.append(f"f{i}")
        tokens.append(fmt.format(float(value)))
    return tokens


def rows_to_texts(
    X: np.ndarray,
    *,
    encoding: str,
    bins: int,
    value_decimals: int,
    max_rows: Optional[int] = None,
) -> List[str]:
    n = len(X)
    if max_rows is not None:
        n = min(n, int(max_rows))
    if encoding == "bin":
        return [" ".join(row_to_bin_tokens(X[i], bins=bins)) for i in range(n)]
    if encoding == "numeric":
        return [" ".join(row_to_numeric_tokens(X[i], value_decimals=value_decimals)) for i in range(n)]
    raise ValueError(f"Unknown BERT text encoding: {encoding}")


def _add_feature_bin_tokens_to_tokenizer(tokenizer, *, n_features: int, bins: int) -> List[str]:
    tokens = [f"f{i}b{b}" for i in range(int(n_features)) for b in range(int(bins))]
    return _add_tokens_to_tokenizer(tokenizer, tokens)


def _add_feature_tokens_to_tokenizer(tokenizer, *, n_features: int) -> List[str]:
    tokens = [f"f{i}" for i in range(int(n_features))]
    return _add_tokens_to_tokenizer(tokenizer, tokens)


def _add_tokens_to_tokenizer(tokenizer, tokens: List[str]) -> List[str]:
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in tokens if t not in existing]
    if not to_add:
        return []
    tokenizer.add_tokens(to_add, special_tokens=False)
    return to_add


def _enforce_max_length_for_features(*, requested: int, n_features: int, max_positions: int) -> int:
    required = int(n_features) + 2  # [CLS] + tokens + [SEP]
    effective = max(int(requested), required)
    if effective > int(max_positions):
        raise ValueError(
            f"Too many features ({n_features}) for model max positions ({max_positions}). "
            f"Need max_length >= {required}, but model supports at most {max_positions}."
        )
    if effective != int(requested):
        warnings.warn(
            f"max_length={requested} is too small for n_features={n_features}; "
            f"using max_length={effective} to avoid truncating features."
        )
    return effective


# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------
class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        return self.texts[idx], int(self.labels[idx])


def _make_dataloaders(tokenizer, train_texts, train_y, val_texts, val_y, *, max_length, batch_size):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    train_ds = TextDataset(train_texts, train_y)
    val_ds = TextDataset(val_texts, val_y)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    return train_loader, val_loader


@torch.no_grad()
def _predict(model, tokenizer, texts: List[str], *, max_length: int, batch_size: int, device: str) -> np.ndarray:
    model.eval()
    out: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        out.append(logits.argmax(dim=-1).detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,), dtype=np.int64)


def _train_loop(model, tokenizer, train_loader, val_loader, *, epochs, lr, weight_decay,
                warmup_ratio, device, class_weights=None) -> dict:
    from transformers import get_linear_schedule_with_warmup

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else torch.nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None

    for _epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"]
            inputs = {k: v for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item()) * int(batch["labels"].shape[0])
            tr_n += int(batch["labels"].shape[0])

        model.eval()
        va_loss = 0.0
        va_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch["labels"]
                inputs = {k: v for k, v in batch.items() if k != "labels"}
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels)
                va_loss += float(loss.item()) * int(batch["labels"].shape[0])
                va_n += int(batch["labels"].shape[0])

        tr = tr_loss / max(tr_n, 1)
        va = va_loss / max(va_n, 1)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)

        if va < best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def _plot_training_curve(history: dict, path, title: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history.get("train_loss", []), label="train")
    plt.plot(history.get("val_loss", []), label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# train_detector — real data only
# ---------------------------------------------------------------------------
def train_detector(
    *,
    real_csv: str,
    output_dir: str,
    model_name_or_path: str,
    label_col: Optional[str],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_length: int,
    bins: int,
    encoding: str,
    value_decimals: int,
    warmup_ratio: float,
    max_train_rows: Optional[int],
    max_eval_rows: Optional[int],
    max_real_rows: Optional[int] = None,
    use_class_weights: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real_df = pd.read_csv(real_csv, low_memory=False,
                          nrows=(int(max_real_rows) if max_real_rows is not None else None))
    if max_real_rows is not None:
        real_df = real_df.iloc[:int(max_real_rows)].copy()

    # Train on REAL ONLY — no synthetic input
    X_train, X_test, y_train, y_test, le, scaler, feature_names, meta = preprocess_train(
        real_df, seed=seed, label_col_override=label_col
    )

    train_texts = rows_to_texts(
        X_train, encoding=encoding, bins=bins, value_decimals=value_decimals, max_rows=max_train_rows
    )
    train_y = y_train[:len(train_texts)]
    selection_texts = rows_to_texts(
        X_train, encoding=encoding, bins=bins, value_decimals=value_decimals, max_rows=max_eval_rows
    )
    selection_y = y_train[:len(selection_texts)]

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path, num_labels=len(le.classes_), ignore_mismatched_sizes=True
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if encoding == "bin":
        added_tokens = _add_feature_bin_tokens_to_tokenizer(tokenizer, n_features=len(feature_names), bins=bins)
    elif encoding == "numeric":
        added_tokens = _add_feature_tokens_to_tokenizer(tokenizer, n_features=len(feature_names))
    else:
        raise ValueError(f"Unknown BERT text encoding: {encoding}")
    if added_tokens:
        old_n = int(model.get_input_embeddings().weight.shape[0])
        model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            emb = model.get_input_embeddings().weight
            mean_emb = emb[:old_n].mean(dim=0)
            for tok in added_tokens:
                tid = int(tokenizer.convert_tokens_to_ids(tok))
                if tid >= old_n and tid < emb.shape[0]:
                    emb[tid].copy_(mean_emb)

    max_positions = int(getattr(model.config, "max_position_embeddings", max_length))
    max_length = _enforce_max_length_for_features(
        requested=int(max_length), n_features=len(feature_names), max_positions=max_positions
    )
    model = model.to(device).float()

    train_loader, val_loader = _make_dataloaders(
        tokenizer, train_texts, train_y, selection_texts, selection_y, max_length=max_length, batch_size=batch_size
    )

    class_weights = None
    if use_class_weights:
        counts = np.bincount(y_train.astype(np.int64), minlength=len(le.classes_)).astype(np.float64)
        weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    history = _train_loop(
        model, tokenizer, train_loader, val_loader,
        epochs=epochs, lr=lr, weight_decay=weight_decay,
        warmup_ratio=warmup_ratio, device=device, class_weights=class_weights
    )

    # Evaluate on real test
    test_texts = rows_to_texts(
        X_test, encoding=encoding, bins=bins, value_decimals=value_decimals, max_rows=max_eval_rows
    )
    y_test_cut = y_test[:len(test_texts)]
    pred_real = _predict(model, tokenizer, test_texts, max_length=max_length, batch_size=batch_size, device=device)
    metrics_real = compute_metrics(y_test_cut, pred_real, le)

    # Save artifacts
    save_json({
        "model_type": "bert_text",
        "model_name_or_path": model_name_or_path,
        "max_length": int(max_length),
        "bins": int(bins),
        "encoding": encoding,
        "value_decimals": int(value_decimals),
        "feature_token_format": "f{i}b{bin}" if encoding == "bin" else "f{i} {scaled_value}",
        "selection_metric": "train_loss",
        "train_fraction": 0.7,
        "uses_internal_validation_split": False,
        "best_artifact": "hf_model",
    }, Path(output_dir) / "model_meta.json")
    save_json(meta, Path(output_dir) / "split_info.json")
    joblib.dump(scaler, Path(output_dir) / "scaler.pkl")
    joblib.dump(feature_names, Path(output_dir) / "feature_names.pkl")
    joblib.dump(list(le.classes_), Path(output_dir) / "classes.pkl")
    save_json(metrics_real, Path(output_dir) / "metrics_real.json")
    save_confusion(metrics_real["confusion_matrix"], list(le.classes_), "BERT-text: Real 30% test",
                   Path(output_dir) / "cm_real.png")
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}}],
        Path(output_dir) / "summary_metrics.csv"
    )
    _plot_training_curve(history, Path(output_dir) / "training_curve.png", "BERT-text training curve")
    save_json(history, Path(output_dir) / "training_history.json")

    hf_dir = Path(output_dir) / "hf_model"
    hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir)
    tokenizer.save_pretrained(hf_dir)

    print(f"Saved BERT-text detector outputs to {output_dir}")


# ---------------------------------------------------------------------------
# final_eval_detector
# ---------------------------------------------------------------------------
def final_eval_detector(
    *,
    model_dir: str,
    real_csv: str,
    synthetic_csvs: List[str],
    output_dir: str,
    label_col: Optional[str],
    max_real_rows: Optional[int] = None,
    max_synth_rows: Optional[int] = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_dir_p = Path(model_dir)
    feature_names = joblib.load(model_dir_p / "feature_names.pkl")
    scaler = joblib.load(model_dir_p / "scaler.pkl")
    classes = joblib.load(model_dir_p / "classes.pkl")
    meta = json.loads((model_dir_p / "split_info.json").read_text())
    seed = int(meta["seed"])

    model_meta = json.loads((model_dir_p / "model_meta.json").read_text())
    max_length = int(model_meta.get("max_length", 256))
    bins = int(model_meta.get("bins", 32))
    encoding = str(model_meta.get("encoding", "bin"))
    value_decimals = int(model_meta.get("value_decimals", 4))

    hf_dir = model_dir_p / "hf_model"
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(hf_dir)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device)

    real_df = pd.read_csv(real_csv, low_memory=False,
                          nrows=(int(max_real_rows) if max_real_rows is not None else None))
    if max_real_rows is not None:
        real_df = real_df.iloc[:int(max_real_rows)].copy()

    rows = []
    real_done = False

    for syn_path in synthetic_csvs:
        syn_df = pd.read_csv(syn_path, low_memory=False,
                             nrows=(int(max_synth_rows) if max_synth_rows is not None else None))
        if max_synth_rows is not None:
            syn_df = syn_df.iloc[:int(max_synth_rows)].copy()

        X_test, y_test, Xs, ys, le = preprocess_eval(
            real_df, syn_df, feature_names, scaler, classes, seed=seed, label_col_override=label_col
        )

        test_texts = rows_to_texts(
            X_test, encoding=encoding, bins=bins, value_decimals=value_decimals
        )
        syn_texts = rows_to_texts(
            Xs, encoding=encoding, bins=bins, value_decimals=value_decimals
        )
        pred_real = _predict(model, tokenizer, test_texts, max_length=max_length, batch_size=256, device=device)
        pred_syn = _predict(model, tokenizer, syn_texts, max_length=max_length, batch_size=256, device=device)

        if not real_done:
            metrics_real = compute_metrics(y_test[:len(test_texts)], pred_real, le)
            save_json(metrics_real, Path(output_dir) / "metrics_real.json")
            save_confusion(metrics_real["confusion_matrix"], list(le.classes_), "BERT-text: Real 30% test",
                           Path(output_dir) / "cm_real.png")
            rows.append({"generator": "REAL_TEST_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})
            real_done = True

        gen_name = os.path.splitext(os.path.basename(syn_path))[0]
        metrics_syn = compute_metrics(ys[:len(syn_texts)], pred_syn, le)
        save_json(metrics_syn, Path(output_dir) / f"metrics_{gen_name}.json")
        save_confusion(metrics_syn["confusion_matrix"], list(le.classes_), f"BERT-text: {gen_name}",
                       Path(output_dir) / f"cm_{gen_name}.png")
        rows.append({"generator": gen_name, **{k: metrics_syn[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}})

    save_summary_csv(rows, Path(output_dir) / "final_eval_summary.csv")
    print(f"Saved BERT-text final eval outputs to {output_dir}")


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------
def build_train_argparser(*, default_model_name_or_path: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--real", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--label_col", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_name_or_path", default=default_model_name_or_path)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--bins", type=int, default=32)
    p.add_argument("--encoding", choices=["bin", "numeric"], default="numeric",
                   help="BERT text encoding: 'numeric' keeps fixed-precision scaled values; 'bin' uses range bins.")
    p.add_argument("--value_decimals", type=int, default=8,
                   help="Decimal places for --encoding numeric.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--use_class_weights", action="store_true")
    p.add_argument("--max_train_rows", type=int, default=None)
    p.add_argument("--max_eval_rows", type=int, default=None)
    p.add_argument("--max_real_rows", type=int, default=None)
    return p


def build_final_eval_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--real", required=True)
    p.add_argument("--synthetic", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--label_col", default=None)
    p.add_argument("--max_real_rows", type=int, default=None)
    p.add_argument("--max_synth_rows", type=int, default=None)
    return p


def cli_train(*, default_model_name_or_path: str) -> None:
    args = build_train_argparser(default_model_name_or_path=default_model_name_or_path).parse_args()
    train_detector(
        real_csv=args.real,
        output_dir=args.output,
        model_name_or_path=args.model_name_or_path,
        label_col=args.label_col,
        seed=int(args.seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        max_length=int(args.max_length),
        bins=int(args.bins),
        encoding=str(args.encoding),
        value_decimals=int(args.value_decimals),
        warmup_ratio=float(args.warmup_ratio),
        max_train_rows=args.max_train_rows,
        max_eval_rows=args.max_eval_rows,
        max_real_rows=args.max_real_rows,
        use_class_weights=bool(args.use_class_weights),
    )
    # Some HF/tokenizer worker threads can keep Slurm jobs alive after all
    # artifacts are written. Flush logs and terminate the worker process cleanly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def cli_final_eval() -> None:
    args = build_final_eval_argparser().parse_args()
    final_eval_detector(
        model_dir=args.model_dir,
        real_csv=args.real,
        synthetic_csvs=list(args.synthetic),
        output_dir=args.output,
        label_col=args.label_col,
        max_real_rows=args.max_real_rows,
        max_synth_rows=args.max_synth_rows,
    )
