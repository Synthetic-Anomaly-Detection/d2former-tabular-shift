"""
12_check_validity_classmatched.py (APA)
-------------------------------------------
Constraint-validity audit for the class-matched generators (fit once per
generator on the FULL dev partition, all native classes). Same hard
validity constraints as the attack-only round (reused from
02_feature_audit.py's validity_mask -- dataset-schema-level, not
generation-scope-specific). New output paths throughout; does not touch
any existing attack-only file.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PILOT_ROOT / "audit"
SPLITS_DIR = PILOT_ROOT / "splits"
GEN_DIR = PILOT_ROOT / "generators_classmatched"

import importlib.util
spec = importlib.util.spec_from_file_location("feature_audit", PILOT_ROOT / "scripts" / "02_feature_audit.py")
feature_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_audit)
validity_mask = feature_audit.validity_mask

GENERATORS = {
    "CTGAN":     GEN_DIR / "CTGAN" / "output_perclass_classmatched" / "synthetic_apa_ctgan_classmatched_raw.csv",
    "TabDDPM":   GEN_DIR / "TabDDPM" / "output_perclass_classmatched" / "synthetic_apa_tabddpm_classmatched_raw.csv",
    "TabDiff":   GEN_DIR / "TabDiff" / "output_perclass_classmatched" / "synthetic_apa_tabdiff_classmatched_raw.csv",
    "TabSyn":    GEN_DIR / "TabSyn" / "output_perclass_classmatched" / "synthetic_apa_tabsyn_classmatched_raw.csv",
    "TabbyFlow": GEN_DIR / "TabbyFlow-OT" / "output_perclass_classmatched" / "synthetic_apa_tabbyflow_classmatched_raw.csv",
}

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]


def load_gen_csv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    if LABEL_COL not in df.columns:
        cand = next((c for c in df.columns if c.strip().lower() == LABEL_COL.lower()), None)
        if cand:
            df = df.rename(columns={cand: LABEL_COL})
    missing = [c for c in FEATURE_COLS + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing expected columns {missing}, has {list(df.columns)}")
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df[FEATURE_COLS + [LABEL_COL]]


def row_hashes(df):
    return pd.util.hash_pandas_object(df, index=False)


def main():
    train_df = pd.read_csv(SPLITS_DIR / "APA_dev.csv")
    train_df[LABEL_COL] = train_df[LABEL_COL].astype(str).str.strip()
    train_hashes = set(row_hashes(train_df[FEATURE_COLS + [LABEL_COL]]))

    report = {}
    for gen, path in GENERATORS.items():
        entry = {"path": str(path)}
        df = load_gen_csv(path)
        if df is None:
            entry["status"] = "FAILED_OR_MISSING"
            report[gen] = entry
            print(f"{gen}: FAILED/MISSING ({path})")
            continue

        entry["status"] = "OK"
        entry["n_rows_raw"] = int(len(df))
        entry["class_counts_raw"] = {str(k): int(v) for k, v in df[LABEL_COL].value_counts().items()}

        hashes = row_hashes(df)
        entry["internal_duplicate_rate"] = float(len(df) - hashes.nunique()) / len(df)
        mem_mask = hashes.isin(train_hashes)
        entry["memorization_rate"] = float(mem_mask.mean())
        entry["n_memorized"] = int(mem_mask.sum())

        vm = validity_mask(df)
        valid = vm.all(axis=1)
        entry["overall_valid_rate"] = float(valid.mean())
        entry["per_constraint_valid_rate"] = {c: float(vm[c].mean()) for c in vm.columns}
        entry["class_counts_valid"] = {
            str(k): int(v) for k, v in df.loc[valid, LABEL_COL].value_counts().items()
        }
        # per-class validity rate (item 2.6: record raw and valid counts
        # for every dataset, generator, AND traffic class)
        entry["per_class_valid_rate"] = {}
        for cls, raw_n in entry["class_counts_raw"].items():
            valid_n = entry["class_counts_valid"].get(cls, 0)
            entry["per_class_valid_rate"][cls] = valid_n / raw_n if raw_n else float("nan")

        raw_out = path.parent / path.name.replace("_raw.csv", "_raw_labeled.csv")
        valid_out = path.parent / path.name.replace("_raw.csv", "_constraint_valid.csv")
        df.to_csv(raw_out, index=False)
        df.loc[valid].to_csv(valid_out, index=False)
        entry["raw_out"] = str(raw_out)
        entry["valid_out"] = str(valid_out)

        report[gen] = entry
        print(f"{gen}: n={entry['n_rows_raw']:,} valid_rate={entry['overall_valid_rate']:.4f} "
              f"per_class_valid={entry['per_class_valid_rate']} "
              f"memorized={entry['memorization_rate']:.4f}")

    out_path = AUDIT_DIR / "generation_and_validity_report_classmatched.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
