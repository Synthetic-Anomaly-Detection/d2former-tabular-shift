"""
14_check_validity_v5_original.py (APA)
-------------------------------------------
v5: constraint-validity check for the ORIGINAL, complete-real-dataset-fit
generator outputs (core/APA/Generator/*/output_perclass/*.csv) -- NOT
refit, reused as-is per the v5 spec. These are explicitly NOT
leakage-free (fit on the full real dataset, including rows now in the
pilot's test partition) -- this is a deliberate, disclosed property of
v5, not an oversight; every v5 output must carry this caveat.

Same hard validity constraints as v3/v4 (validity_mask from
02_feature_audit.py). New output paths throughout (v5_original/ dir);
does not touch any existing v3/v4 file or the original Generator/
directories themselves (read-only access to those).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PILOT_ROOT / "audit"
V5_DIR = PILOT_ROOT / "generators_v5_original"
V5_DIR.mkdir(parents=True, exist_ok=True)

import importlib.util
spec = importlib.util.spec_from_file_location("feature_audit", PILOT_ROOT / "scripts" / "02_feature_audit.py")
feature_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_audit)
validity_mask = feature_audit.validity_mask

ORIGINAL_ROOT = PILOT_ROOT.parent  # core/APA
GENERATORS = {
    "CTGAN":     ORIGINAL_ROOT / "Generator" / "CTGAN" / "output_perclass" / "synthetic_apa_ctgan_perclass.csv",
    "TabDDPM":   ORIGINAL_ROOT / "Generator" / "TabDDPM" / "output_perclass" / "synthetic_apa_tabddpm_perclass.csv",
    "TabDiff":   ORIGINAL_ROOT / "Generator" / "TabDiff" / "output_perclass" / "synthetic_apa_tabdiff_perclass.csv",
    "TabSyn":    ORIGINAL_ROOT / "Generator" / "TabSyn" / "output_perclass" / "synthetic_apa_tabsyn_perclass.csv",
    "TabbyFlow": ORIGINAL_ROOT / "Generator" / "TabbyFlow-OT" / "output_perclass" / "synthetic_apa_tabbyflow_perclass.csv",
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
    # case-insensitive column resolution (the original files predate a
    # naming cleanup applied to the current schema -- verified this is a
    # pure casing difference, not a genuine missing-column gap)
    lower_map = {c.lower(): c for c in df.columns}
    rename = {}
    for want in FEATURE_COLS + [LABEL_COL]:
        if want in df.columns:
            continue
        if want.lower() in lower_map:
            rename[lower_map[want.lower()]] = want
    df = df.rename(columns=rename)
    missing = [c for c in FEATURE_COLS + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing expected columns {missing}")
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df[FEATURE_COLS + [LABEL_COL]]


def row_hashes(df):
    return pd.util.hash_pandas_object(df, index=False)


def main():
    # NOTE: no leakage-free "training reference" for memorization-rate
    # comparison here, since v5's generators were fit on the COMPLETE
    # real dataset (train+val+test all together) -- there is no clean
    # "training-only" real reference to check memorization against
    # without re-deriving one, which would require assumptions this
    # script does not make. Memorization rate is NOT reported for v5;
    # this is disclosed explicitly rather than computed against the
    # wrong reference.
    report = {}
    for gen, path in GENERATORS.items():
        entry = {"path": str(path), "leakage_free": False,
                 "note": "Generator fit on the COMPLETE real dataset (train+val+test) -- NOT leakage-free. Reused as-is per v5 spec."}
        df = load_gen_csv(path)
        if df is None:
            entry["status"] = "FAILED_OR_MISSING"
            report[gen] = entry
            print(f"{gen}: FAILED/MISSING ({path})")
            continue

        entry["status"] = "OK"
        entry["n_rows_raw"] = int(len(df))
        entry["class_counts_raw"] = {str(k): int(v) for k, v in df[LABEL_COL].value_counts().items()}

        vm = validity_mask(df)
        valid = vm.all(axis=1)
        entry["overall_valid_rate"] = float(valid.mean())
        entry["class_counts_valid"] = {
            str(k): int(v) for k, v in df.loc[valid, LABEL_COL].value_counts().items()
        }
        entry["per_class_valid_rate"] = {}
        for cls, raw_n in entry["class_counts_raw"].items():
            valid_n = entry["class_counts_valid"].get(cls, 0)
            entry["per_class_valid_rate"][cls] = valid_n / raw_n if raw_n else float("nan")

        raw_out = V5_DIR / f"{gen}_v5_raw_labeled.csv"
        valid_out = V5_DIR / f"{gen}_v5_constraint_valid.csv"
        df.to_csv(raw_out, index=False)
        df.loc[valid].to_csv(valid_out, index=False)
        entry["raw_out"] = str(raw_out)
        entry["valid_out"] = str(valid_out)

        report[gen] = entry
        print(f"{gen}: n={entry['n_rows_raw']:,} valid_rate={entry['overall_valid_rate']:.4f} "
              f"per_class_valid={entry['per_class_valid_rate']}")

    out_path = AUDIT_DIR / "generation_and_validity_report_v5_original.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
