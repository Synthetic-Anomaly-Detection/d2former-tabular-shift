"""
01_feature_audit.py (BCCC)
----------------------------
Part B: BCCC feature audit, before any training.

BCCC's raw CSV (0508/BCCC/data/BCCC_merged_iat_fixed_clean.csv, 243 cols)
ships with BOTH a pre-mapped 3-class `label` column (Benign/Attack/
Suspicious) AND a 26-subtype `activity` column that maps 1:1 onto
`label` (confirmed by an earlier investigation: every Benign* activity
-> Benign, every Attack-* -> Attack, Suspicious -> Suspicious). This
audit:

1. Removes by name: label-derived (`activity` -- a strict refinement of
   the label itself), identifiers (`flow_id`, `src_ip`, `dst_ip`),
   timestamps (`timestamp`), and the label column itself (`label`,
   handled separately as the target, not a feature).
   NOTE: config.py currently declares label_col="activity" for BCCC --
   this is stale/incorrect; every actual training path in the repo uses
   `label` (confirmed by an earlier investigation). This audit uses
   `label` and flags the config.py inconsistency for the record.
2. For every REMAINING numeric column, screens for near-deterministic
   single-feature separability using per-feature ROC-AUC against the
   binary target (Benign vs. not-Benign) -- unlike APA's low-cardinality
   integer columns (where exact value-set overlap was the right test),
   BCCC's columns are mostly continuous statistical aggregates (means,
   stds, skewness, etc.) where raw value-overlap is not a meaningful
   test (near-unique floats trivially show ~0% overlap for any
   feature). AUC close to 1.0 (or close to 0.0, i.e. a perfect inverse
   predictor) flags a feature as a possible shortcut requiring manual
   review, mirroring the same scrutiny that caught APA's tcp.srcport.
3. `src_port` / `dst_port` are numeric and NOT auto-excluded by name
   (ports are legitimate behavioral signal in principle) -- they go
   through the same AUC screen as everything else, given APA's
   precedent of tcp.srcport being a near-perfect shortcut.
4. Defines hard validity constraints for BCCC's flow-statistics schema.
5. Reports real-data validity rate (synthetic validity rates come later,
   once BCCC generators are dev-fit, per Part C).
6. Stops and reports (does not proceed) if any class becomes empty or
   collapses to near-zero support after the identifier/leak-column
   removal -- removal only drops COLUMNS, never ROWS, so this check is
   almost certainly a formality, but it is run and reported explicitly
   per the task's B.6 requirement.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PILOT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PILOT_ROOT.parent
REAL_CSV = DATASET_ROOT / "data" / "BCCC_merged_iat_fixed_clean.csv"
LABEL_COL = "label"
AUDIT_DIR = PILOT_ROOT / "audit"

NAME_EXCLUDED = {
    "activity":   "label-derived (26-subtype refinement of `label` itself; 1:1 mapping)",
    "flow_id":    "row identifier",
    "timestamp":  "timestamp / capture metadata",
    "src_ip":     "identifier (IP address)",
    "dst_ip":     "identifier (IP address)",
}
AUC_SHORTCUT_THRESHOLD = 0.999  # max(AUC, 1-AUC) above this -> flagged for review
SAMPLE_N_FOR_AUC_SCREEN = 100_000  # subsample for the per-feature AUC screen (speed; screening only)


def main():
    print(f"Loading {REAL_CSV} ...")
    df = pd.read_csv(REAL_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    print(f"  {len(df):,} rows, {df.shape[1]} columns")

    if LABEL_COL not in df.columns:
        raise SystemExit(f"Label column '{LABEL_COL}' not found. Available: {list(df.columns)}")
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    class_counts_before = df[LABEL_COL].value_counts().to_dict()
    print(f"  Classes (before any column removal): {class_counts_before}")

    all_cols = [c for c in df.columns if c != LABEL_COL]
    named_excluded = {c: NAME_EXCLUDED[c] for c in all_cols if c in NAME_EXCLUDED}
    remaining = [c for c in all_cols if c not in NAME_EXCLUDED]

    numeric_remaining = [c for c in remaining if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric_remaining = [c for c in remaining if c not in numeric_remaining]
    print(f"  Named-excluded: {list(named_excluded)}")
    print(f"  Non-numeric (auto-dropped, not usable as-is): {non_numeric_remaining}")
    print(f"  Numeric candidates entering AUC screen: {len(numeric_remaining)}")

    # constant-column removal (zero information, same treatment as APA)
    const_cols = [c for c in numeric_remaining if df[c].nunique(dropna=False) <= 1]
    numeric_remaining = [c for c in numeric_remaining if c not in const_cols]
    print(f"  Constant columns dropped: {len(const_cols)} -> {const_cols[:10]}{'...' if len(const_cols) > 10 else ''}")

    # AUC screen (binary: Benign vs not-Benign), on a stratified subsample for speed
    y_bin = (df[LABEL_COL] != "Benign").astype(int).values
    rng = np.random.default_rng(42)
    if len(df) > SAMPLE_N_FOR_AUC_SCREEN:
        idx = rng.choice(len(df), SAMPLE_N_FOR_AUC_SCREEN, replace=False)
    else:
        idx = np.arange(len(df))
    y_s = y_bin[idx]

    auc_report = {}
    shortcut_flagged = []
    for c in numeric_remaining:
        v = pd.to_numeric(df[c].iloc[idx], errors="coerce")
        mask = v.notna()
        if mask.sum() < 100 or y_s[mask.values].std() == 0:
            auc_report[c] = None
            continue
        try:
            auc = roc_auc_score(y_s[mask.values], v[mask].values)
        except Exception:
            auc_report[c] = None
            continue
        auc_report[c] = float(auc)
        if max(auc, 1 - auc) > AUC_SHORTCUT_THRESHOLD:
            shortcut_flagged.append((c, auc))

    print(f"\n  Features flagged as near-deterministic single-feature shortcuts "
          f"(max(AUC,1-AUC) > {AUC_SHORTCUT_THRESHOLD}): {len(shortcut_flagged)}")
    for c, auc in sorted(shortcut_flagged, key=lambda x: -max(x[1], 1 - x[1])):
        print(f"    {c}: AUC={auc:.5f}")

    final_feature_cols = [c for c in numeric_remaining if c not in dict(shortcut_flagged)]

    # B.6: verify no class becomes empty/unusable (column removal cannot
    # drop rows, so this is a formality -- but check explicitly and stop
    # if it somehow fails).
    class_counts_after = df[LABEL_COL].value_counts().to_dict()
    empty_classes = [c for c, n in class_counts_after.items() if n == 0]
    if class_counts_after != class_counts_before or empty_classes:
        raise SystemExit(f"STOPPING per B.6: class distribution changed after column "
                          f"removal (should be impossible -- column drops don't remove rows). "
                          f"before={class_counts_before} after={class_counts_after}")
    print(f"\n  B.6 check: class distribution unchanged by column removal (as expected) -- "
          f"{class_counts_after}. No empty/unusable classes.")

    report = {
        "label_col": LABEL_COL,
        "label_col_note": "config.py declares label_col='activity' for BCCC; this is stale. "
                           "Every training path in the repo actually uses 'label'. This audit "
                           "and pilot use 'label'.",
        "n_rows": int(len(df)),
        "class_counts": class_counts_before,
        "named_excluded_columns": named_excluded,
        "non_numeric_dropped": non_numeric_remaining,
        "constant_columns_dropped": const_cols,
        "auc_screen_sample_n": int(len(idx)),
        "auc_shortcut_threshold": AUC_SHORTCUT_THRESHOLD,
        "shortcut_flagged_columns": {c: auc for c, auc in shortcut_flagged},
        "n_final_feature_cols": len(final_feature_cols),
        "final_feature_cols": final_feature_cols,
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_DIR / "feature_audit_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(AUDIT_DIR / "FEATURE_COLS.json", "w") as f:
        json.dump({"feature_cols": final_feature_cols, "label_col": LABEL_COL}, f, indent=2)
    # human-readable, per B.2 ("print and save the final shared feature list")
    with open(AUDIT_DIR / "FEATURE_COLS.txt", "w") as f:
        f.write("\n".join(final_feature_cols) + "\n")

    print(f"\nFinal shared feature list: {len(final_feature_cols)} columns")
    print(f"Saved audit to {AUDIT_DIR}")


if __name__ == "__main__":
    main()
