"""
12_check_validity_v5_original.py (BCCC)
-------------------------------------------
v5: constraint-validity check for the ORIGINAL, complete-real-dataset-fit
generator outputs (0508/BCCC/Generator/*/output_*_perclass/*.csv) -- NOT
refit, reused as-is per the v5 spec. Explicitly NOT leakage-free (fit on
the full real dataset, including rows now in the pilot's test partition)
-- disclosed, not an oversight.

Same hard validity constraints as v3/v4 (validity_mask from
04_check_generation_and_validity.py). Handles the known packets_IAT_*
(mixed case) vs. packets_iat_* (expected lowercase) naming difference in
these older files via case-insensitive column resolution -- confirmed
earlier this is purely a casing difference, all 24 columns resolve.

TWO more substantive fixes, found and root-caused while running this
script the first time (an initial cut only applied a log1p to
validity_mask's COUNT_COLS list, which is the WRONG list for this
purpose -- it's validity_mask's own "count-like" check set, not the
actual set of columns the real pipeline log-transforms; that version is
superseded by this one):

1. SCALE MISMATCH: these original files store nearly all magnitude
   features (not just obvious "count" columns -- also duration,
   *_iat_mean, bytes_rate, etc.) as raw untransformed quantities, e.g.
   packets_count up to several thousand, packets_iat_mean up to ~1.7e9.
   The current pipeline's real splits (BCCC_dev.csv etc.) are NOT raw --
   they were produced by 0508/BCCC/data/preprocess_bccc_iat_fixed.py,
   which applies np.log1p() to exactly the columns listed under
   "log1p_features" in its sibling bccc_iat_fixed_clean_meta.json (119
   columns, chosen by that script as: non-negative AND skew > 3.0 on the
   real data). Applying validity_mask() directly to the original files'
   raw scale made expm1() blow up (RuntimeWarning: overflow) and
   produced a ~0% valid rate across every generator in the first cut --
   not a real finding about generator quality, a scale mismatch. Fixed
   by loading that exact log1p_features list from the meta JSON (not
   re-deriving or guessing a column set) and applying np.log1p() to
   those columns, and ONLY those columns, immediately after
   case-insensitive column resolution.

2. IAT UNIX-TIMESTAMP CORRUPTION (CICFlowMeter bug, documented in
   preprocess_bccc_iat_fixed.py's own docstring): single-packet flows
   store the Unix timestamp of the packet (~1.7e9 for late-2023/2024
   data) as the IAT value instead of 0. The real pipeline fixes this by
   replacing any value > UNIX_THRESH (1,500,000,000) in a fixed list of
   21 corrupted columns ("iat_fixed_columns" in the same meta JSON) with
   0, BEFORE the log1p step (skewness for log1p-feature selection was
   computed on the already-fixed data). The original generator files
   were fit on BCCC_merged.csv -- the pre-fix, pre-log1p file -- so they
   were never IAT-fixed either; sampled packets_iat_mean values confirm
   the same corruption pattern. This fix is a pure per-value threshold
   replacement (no re-derivation from raw packet timestamps), so it is
   mechanically reproducible on already-generated synthetic rows without
   retraining or regenerating anything -- consistent with the v5 "reuse
   as-is" constraint. Applied here in the SAME order as the source
   script: IAT-fix first, log1p second.

Both fixes reuse the exact column lists and thresholds from
bccc_iat_fixed_clean_meta.json / preprocess_bccc_iat_fixed.py verbatim
(loaded, not re-typed) so there is no risk of transcription drift from
the authoritative real-data preprocessing.

New output paths throughout (generators_v5_original/); read-only access
to the original Generator/ directories and to 0508/BCCC/data/.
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
spec = importlib.util.spec_from_file_location("check_validity", PILOT_ROOT / "scripts" / "04_check_generation_and_validity.py")
check_validity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_validity)
validity_mask = check_validity.validity_mask

ORIGINAL_ROOT = PILOT_ROOT.parent  # 0508/BCCC
DATA_DIR = ORIGINAL_ROOT / "data"

UNIX_THRESH = 1_500_000_000
with open(DATA_DIR / "bccc_iat_fixed_clean_meta.json") as f:
    _prep_meta = json.load(f)
LOG1P_FEATURES = set(_prep_meta["log1p_features"])
CORRUPTED_IAT_COLS = list(_prep_meta["iat_fixed_columns"])
GENERATORS = {
    "CTGAN":     ORIGINAL_ROOT / "Generator" / "CTGAN" / "output_ctgan_perclass" / "synthetic_bccc_ctgan_perclass.csv",
    "TabDDPM":   ORIGINAL_ROOT / "Generator" / "TabDDPM" / "output_tabddpm_perclass" / "synthetic_bccc_tabddpm_perclass.csv",
    "TabDiff":   ORIGINAL_ROOT / "Generator" / "TabDiff" / "output_tabdiff_perclass" / "synthetic_bccc_tabdiff_perclass.csv",
    "TabSyn":    ORIGINAL_ROOT / "Generator" / "TabSyn" / "output_tabsyn_perclass" / "synthetic_bccc_tabsyn_perclass.csv",
    "TabbyFlow": ORIGINAL_ROOT / "Generator" / "TabbyFlow-OT" / "output_tabbyflow_perclass" / "synthetic_bccc_tabbyflow_perclass.csv",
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
        raise ValueError(f"{path}: missing expected columns {missing[:10]} (of {len(missing)} total)")
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    df = df[FEATURE_COLS + [LABEL_COL]].copy()

    # Step 0 (matches preprocess_bccc_iat_fixed.py): fix CICFlowMeter's
    # Unix-timestamp IAT corruption BEFORE log1p.
    n_iat_fixed = 0
    for c in CORRUPTED_IAT_COLS:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            mask = v > UNIX_THRESH
            n_iat_fixed += int(mask.sum())
            df.loc[mask, c] = 0

    # Step 1: log1p, exact column set from the real-data preprocessing meta.
    for c in FEATURE_COLS:
        if c in LOG1P_FEATURES:
            v = pd.to_numeric(df[c], errors="coerce").clip(lower=0)
            df[c] = np.log1p(v)

    # Step 4 (matches preprocess_bccc_iat_fixed.py exactly): some raw
    # feature columns (e.g. rate columns for degenerate zero-duration
    # synthetic flows) already contain literal inf in the ORIGINAL
    # generator output, independent of the IAT/log1p fixes above --
    # confirmed via an XGBoost "Input data contains inf" crash on the
    # unfixed loader. The source preprocessing script hits the same
    # condition on real data and handles it identically: replace
    # inf/-inf with NaN, then fill NaN with this file's own per-column
    # median (post IAT-fix, post log1p).
    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    inf_mask = np.isinf(df[FEATURE_COLS].to_numpy(dtype="float64"))
    inf_count = int(inf_mask.sum())
    nan_count = int(df[FEATURE_COLS].isna().sum().sum())
    if inf_count > 0 or nan_count > 0:
        df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
        col_medians = df[FEATURE_COLS].median()
        df[FEATURE_COLS] = df[FEATURE_COLS].fillna(col_medians)

    df.attrs["n_iat_values_fixed"] = n_iat_fixed
    df.attrs["n_inf_replaced"] = inf_count
    df.attrs["n_nan_replaced"] = nan_count
    return df


def main():
    # No leakage-free training-only reference exists for these generators
    # (fit on the complete real dataset) -- memorization rate is not
    # computed against the wrong reference; disclosed, not silently
    # dropped. See APA's 14_check_validity_v5_original.py for the same
    # note.
    report = {}
    for gen, path in GENERATORS.items():
        entry = {"path": str(path), "leakage_free": False,
                 "note": ("Generator fit on the COMPLETE real dataset (train+val+test) -- NOT leakage-free. "
                           "Reused as-is per v5 spec. Original files were on raw/untransformed scale and "
                           "pre-date the IAT fix. At load time, matching preprocess_bccc_iat_fixed.py exactly: "
                           "(1) CICFlowMeter IAT Unix-timestamp corruption fixed using the exact "
                           "CORRUPTED_COLS/UNIX_THRESH; (2) the exact log1p_features column set from "
                           "bccc_iat_fixed_clean_meta.json applied via np.log1p(), matching the real "
                           "BCCC_dev.csv/BCCC_test.csv scale exactly; (3) inf/-inf and NaN in feature columns "
                           "(from degenerate zero-duration synthetic flows) replaced with this file's own "
                           "per-column median, matching the source script's Step 4.")}
        print(f"Loading {gen} ({path}) ...", flush=True)
        df = load_gen_csv(path)
        if df is None:
            entry["status"] = "FAILED_OR_MISSING"
            report[gen] = entry
            print(f"{gen}: FAILED/MISSING ({path})")
            continue

        entry["status"] = "OK"
        entry["n_iat_values_fixed"] = df.attrs.get("n_iat_values_fixed", 0)
        entry["n_inf_replaced"] = df.attrs.get("n_inf_replaced", 0)
        entry["n_nan_replaced"] = df.attrs.get("n_nan_replaced", 0)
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
              f"per_class_valid={entry['per_class_valid_rate']}", flush=True)

    out_path = AUDIT_DIR / "generation_and_validity_report_v5_original.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
