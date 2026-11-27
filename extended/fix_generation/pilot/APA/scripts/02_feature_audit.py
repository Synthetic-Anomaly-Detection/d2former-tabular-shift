"""
02_feature_audit.py
--------------------
Feature audit for the APA-DDoS leakage-free pilot (Part B of the plan).

1. Classifies every raw column as: label / identifier-like / timestamp /
   constant-metadata / behavioral-feature.
2. Quantifies, per column, whether it deterministically (or near-
   deterministically) separates the label classes (value-set overlap
   across classes) -- this is the concrete "does a feature map to the
   target" check.
3. Defines the canonical FEATURE_COLS used by every detector and every
   generator in this pilot from now on: behavioral columns only, with
   label-shortcut identifier/timestamp columns and constant columns
   removed.
4. Defines hard validity constraints for APA flow records.
5. Reports validity rates (computed only on the REAL data here; synthetic
   validity rates are recomputed in 03_regenerate_generators.py once the
   leakage-free-refit synthetic data exists -- there is no meaningful
   "generated attack validity rate" before that data is produced).

Output: audit/feature_audit_report.json, audit/FEATURE_COLS.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PILOT_ROOT.parent
REAL_CSV = DATASET_ROOT / "data" / "APA-DDoS-Dataset.csv"
LABEL_COL = "Label"
AUDIT_DIR = PILOT_ROOT / "audit"

RAW_COLUMNS = {
    "ip.src":          "identifier",   # 7 unique values, disjoint sets benign vs attack
    "ip.dst":          "identifier",   # constant (nunique=1) -- also uninformative
    "tcp.srcport":     "identifier",   # 31,009 unique values; ZERO overlap benign vs
                                        # either attack class -- near-perfect label
                                        # shortcut, NOT behavioral signal. EXCLUDED.
    "tcp.dstport":     "constant",
    "ip.proto":        "constant",     # always 6 (TCP) in this dataset
    "frame.len":       "behavioral",
    "tcp.flags.syn":   "constant",
    "tcp.flags.reset": "constant",
    "tcp.flags.push":  "behavioral",
    "tcp.flags.ack":   "constant",
    "ip.flags.mf":     "constant",
    "ip.flags.df":     "behavioral",
    "ip.flags.rb":     "constant",
    "tcp.seq":         "identifier",   # constant but semantically a raw sequence number
    "tcp.ack":         "identifier",   # constant but semantically a raw ack number
    "frame.time":      "timestamp",    # ZERO overlap in raw string value across ALL
                                        # three classes -- capture-session artifact,
                                        # not traffic behavior. EXCLUDED.
    "Packets":         "behavioral",
    "Bytes":            "behavioral",
    "Tx Packets":      "behavioral",
    "Tx Bytes":        "behavioral",
    "Rx Packets":      "behavioral",
    "Rx Bytes":        "behavioral",
    "Label":           "label",
}

# Canonical feature set for every detector/generator in this pilot:
# behavioral columns only. Constant columns are also dropped (zero
# information, not a leakage concern but pure dead weight). Identifier
# and timestamp columns are dropped because they either near-perfectly
# leak the label (ip.src, tcp.srcport, frame.time) or are otherwise
# non-generalizable per-flow identifiers (tcp.seq, tcp.ack).
FEATURE_COLS = [c for c, kind in RAW_COLUMNS.items() if kind == "behavioral"]


def overlap_report(df: pd.DataFrame, col: str) -> dict:
    groups = df.groupby(LABEL_COL)[col].apply(lambda s: set(s.unique()))
    labels = sorted(groups.index)
    out = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = groups[labels[i]], groups[labels[j]]
            inter = a & b
            out[f"{labels[i]} vs {labels[j]}"] = {
                "n_unique_a": len(a), "n_unique_b": len(b),
                "n_overlap": len(inter),
                "frac_overlap_of_smaller": len(inter) / max(1, min(len(a), len(b))),
            }
    return out


def validity_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Hard validity constraints for APA flow records. Returns a per-row
    boolean DataFrame, one column per constraint, so failure modes are
    individually inspectable (never silently combined-and-discarded)."""
    checks = {}
    for c in ["Packets", "Tx Packets", "Rx Packets", "Bytes", "Tx Bytes", "Rx Bytes"]:
        v = pd.to_numeric(df[c], errors="coerce")
        checks[f"{c}_nonneg_integer"] = (v >= 0) & (v == v.round())
    checks["tx_rx_packets_sum_eq_total"] = (
        df["Tx Packets"].round() + df["Rx Packets"].round() == df["Packets"].round()
    )
    checks["tx_rx_bytes_sum_eq_total"] = (
        (df["Tx Bytes"] + df["Rx Bytes"] - df["Bytes"]).abs() <= 1
    )
    if "ip.proto" in df.columns:
        checks["protocol_valid"] = pd.to_numeric(df["ip.proto"], errors="coerce") == 6
    for c in ["tcp.flags.push", "ip.flags.df"]:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            checks[f"{c}_binary"] = v.isin([0, 1])
    return pd.DataFrame(checks, index=df.index)


def main():
    df = pd.read_csv(REAL_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()

    report = {"columns": {}, "canonical_feature_cols": FEATURE_COLS}

    for col, kind in RAW_COLUMNS.items():
        entry = {"kind": kind, "n_unique": int(df[col].nunique())}
        if kind != "label":
            entry["class_overlap"] = overlap_report(df, col)
            max_smaller_overlap = max(
                (v["frac_overlap_of_smaller"] for v in entry["class_overlap"].values()),
                default=1.0,
            )
            entry["near_deterministic_label_shortcut"] = bool(max_smaller_overlap < 0.05)
        report["columns"][col] = entry

    vm = validity_mask(df)
    all_valid = vm.all(axis=1)
    report["real_data_validity"] = {
        "n_rows": int(len(df)),
        "overall_valid_rate": float(all_valid.mean()),
        "per_constraint_valid_rate": {c: float(vm[c].mean()) for c in vm.columns},
    }
    report["note"] = (
        "Synthetic validity rates are NOT computed here -- they require the "
        "leakage-free-refit synthetic data from 03_regenerate_generators.py. "
        "This script only audits the real data and fixes the canonical "
        "feature/constraint definitions used by every later step."
    )

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_DIR / "feature_audit_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(AUDIT_DIR / "FEATURE_COLS.json", "w") as f:
        json.dump({"feature_cols": FEATURE_COLS, "label_col": LABEL_COL}, f, indent=2)

    print(json.dumps(report, indent=2, default=str))
    print(f"\nSaved audit to {AUDIT_DIR}")


if __name__ == "__main__":
    main()
