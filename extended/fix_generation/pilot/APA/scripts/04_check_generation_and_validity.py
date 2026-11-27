"""
04_check_generation_and_validity.py
-------------------------------------
Part C.7 + B.3/B.4: audits each generator's raw output (fit only on
APA_dev_attack_only.csv) and produces the constraint-valid subset.

For each generator, reports:
  - generation success/failure (file exists, non-empty, expected columns)
  - class counts (raw)
  - exact-duplicate rate within the raw synthetic output
  - memorization rate: fraction of raw synthetic rows that are EXACT
    duplicates of a training-input row (APA_dev_attack_only.csv) -- i.e.
    the generator reproduced a real training example verbatim, evaluated
    on the leakage-safe feature+label tuple (the only columns the
    generator was ever trained on).
  - per-constraint and overall validity rate (same hard constraints
    defined in 02_feature_audit.py's validity_mask, reused here)

No rounding, clipping, or repair of invalid rows: this script only
SPLITS each raw output into a constraint-valid and constraint-invalid
subset and reports rates -- both raw and valid CSVs are preserved as
separate files.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PILOT_ROOT / "audit"
SPLITS_DIR = PILOT_ROOT / "splits"
GEN_DIR = PILOT_ROOT / "generators"

# import validity_mask directly by path since the module name starts with a digit
import importlib.util
spec = importlib.util.spec_from_file_location("feature_audit", PILOT_ROOT / "scripts" / "02_feature_audit.py")
feature_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_audit)
validity_mask = feature_audit.validity_mask

GENERATORS = {
    "CTGAN":       GEN_DIR / "CTGAN" / "output_perclass_devfit" / "synthetic_apa_ctgan_devfit_attack_raw.csv",
    "TabDDPM":     GEN_DIR / "TabDDPM" / "output_perclass_devfit" / "synthetic_apa_tabddpm_devfit_attack_raw.csv",
    "TabDiff":     GEN_DIR / "TabDiff" / "output_perclass_devfit" / "synthetic_apa_tabdiff_devfit_attack_raw.csv",
    "TabSyn":      GEN_DIR / "TabSyn" / "output_perclass_devfit" / "synthetic_apa_tabsyn_devfit_attack_raw.csv",
    "TabbyFlow":   GEN_DIR / "TabbyFlow-OT" / "output_perclass_devfit" / "synthetic_apa_tabbyflow_devfit_attack_raw.csv",
}

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]


def load_gen_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    # tolerate a generic 'label'/case-variant column name
    if LABEL_COL not in df.columns:
        cand = next((c for c in df.columns if c.strip().lower() == LABEL_COL.lower()), None)
        if cand:
            df = df.rename(columns={cand: LABEL_COL})
    missing = [c for c in FEATURE_COLS + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing expected columns {missing}, has {list(df.columns)}")
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df[FEATURE_COLS + [LABEL_COL]]


def row_hashes(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df, index=False)


def main():
    train_df = pd.read_csv(SPLITS_DIR / "APA_dev_attack_only.csv")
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
        n_dup_internal = int(len(df) - hashes.nunique())
        entry["internal_duplicate_rate"] = n_dup_internal / len(df)

        mem_mask = hashes.isin(train_hashes)
        entry["memorization_rate"] = float(mem_mask.mean())
        entry["n_memorized"] = int(mem_mask.sum())

        vm = validity_mask(df.assign(**{
            # validity_mask expects original column names incl. 'ip.proto',
            # 'tcp.flags.push', 'ip.flags.df' spacing; already matches
            # FEATURE_COLS naming from the audit, so pass through directly.
        }))
        valid = vm.all(axis=1)
        entry["overall_valid_rate"] = float(valid.mean())
        entry["per_constraint_valid_rate"] = {c: float(vm[c].mean()) for c in vm.columns}
        entry["class_counts_valid"] = {
            str(k): int(v) for k, v in df.loc[valid, LABEL_COL].value_counts().items()
        }

        raw_out = path.parent / path.name.replace("_raw.csv", "_raw_labeled.csv")
        valid_out = path.parent / path.name.replace("_raw.csv", "_constraint_valid.csv")
        df.to_csv(raw_out, index=False)
        df.loc[valid].to_csv(valid_out, index=False)
        entry["raw_out"] = str(raw_out)
        entry["valid_out"] = str(valid_out)

        report[gen] = entry
        print(f"{gen}: n={entry['n_rows_raw']:,} valid_rate={entry['overall_valid_rate']:.4f} "
              f"memorized={entry['memorization_rate']:.4f} internal_dup={entry['internal_duplicate_rate']:.4f}")

    out_path = AUDIT_DIR / "generation_and_validity_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
