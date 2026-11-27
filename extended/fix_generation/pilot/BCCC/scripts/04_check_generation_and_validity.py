"""
04_check_generation_and_validity.py (BCCC)
----------------------------------------------
Part C.7 / B.3-B.5: constraint-validity audit for BCCC's raw generator
outputs, mirroring APA's 04_check_generation_and_validity.py.

BCCC's schema differs fundamentally from APA's: nearly all count-like
columns (packets_count, fwd/bwd_packets_count, the raw *_flag_counts
columns) are stored LOG1P-TRANSFORMED in the source data itself (verified:
e.g. a stored value of 0.693147 = ln(1+2), i.e. a raw count of 2 -- NOT a
raw integer count the way APA's Packets/Bytes columns were). Confirmed
against real data: expm1(value) lands within float-precision (<2e-9) of
the nearest integer for every real row. This changes what "nonnegative
integer where applicable" (the task's B.3 instruction) means here:

  - COUNT_COLS (log1p-transformed packet/flag counts): constraint is
    value >= 0 (log1p of a nonnegative count is always >= 0) AND
    expm1(value) within a small tolerance of the nearest integer.
  - PERCENTAGE_COLS (*_percentage_in_*): constraint is value in [0, 1]
    (confirmed bounded in real data, e.g. ack_flag_percentage_in_total
    max=1.0, fin_flag_percentage_in_total max=0.4055 -- genuine
    fractions, not log-transformed).
  - Every other numeric feature (rates, byte statistics, durations,
    window sizes, IAT statistics, etc.): constraint is value >= 0 --
    the only constraint defensible without knowing each column's exact
    transform. This is transform-agnostic: log1p of any nonnegative raw
    quantity is itself nonnegative, so >=0 is safe whether or not a
    given column happens to be log-transformed. Real BCCC data confirms
    every remaining feature's minimum is 0 or above.

This means BCCC's validity check is coarser than APA's (fewer distinct
constraint types), which is disclosed rather than papered over -- BCCC's
237-feature schema does not expose the same kind of explicit additive
relationships (Tx+Rx=Total) that APA's compact 9-feature schema did.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PILOT_ROOT / "audit"
SPLITS_DIR = PILOT_ROOT / "splits"
GEN_DIR = PILOT_ROOT / "generators"

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]

# Log1p-transformed count columns (verified against real data: expm1()
# lands within float precision of an integer for every real row).
COUNT_COLS = [c for c in FEATURE_COLS if (
    c in ("packets_count", "fwd_packets_count", "bwd_packets_count",
          "fwd_bulk_state_count", "bwd_bulk_state_count",
          "fin_flag_counts", "psh_flag_counts", "urg_flag_counts",
          "ece_flag_counts", "syn_flag_counts", "cwr_flag_counts",
          "rst_flag_counts", "fwd_fin_flag_counts", "fwd_psh_flag_counts",
          "fwd_urg_flag_counts", "fwd_syn_flag_counts", "fwd_rst_flag_counts",
          "bwd_fin_flag_counts", "bwd_psh_flag_counts", "bwd_urg_flag_counts",
          "bwd_ece_flag_counts", "bwd_syn_flag_counts", "bwd_cwr_flag_counts",
          "bwd_rst_flag_counts", "subflow_fwd_packets", "subflow_bwd_packets")
)]
PERCENTAGE_COLS = [c for c in FEATURE_COLS if "percentage" in c.lower()]

# Columns confirmed to take negative values in REAL data (skewness, covariance,
# and *_delta_len / *_delta_time fields -- deltas between consecutive packets
# are signed differences, not magnitudes). A nonneg constraint is NOT
# defensible for these; they are left unconstrained rather than given a
# fabricated bound. Determined empirically against BCCC_dev_attack_only.csv
# (any column with at least one real negative value is excluded here).
SIGNED_REAL_COLS = {
    "payload_bytes_skewness", "fwd_payload_bytes_skewness", "bwd_payload_bytes_skewness",
    "skewness_header_bytes", "fwd_skewness_header_bytes", "bwd_skewness_header_bytes",
    "active_min", "active_skewness", "active_cov", "idle_skewness",
    "packets_iat_skewness", "fwd_packets_iat_skewness", "bwd_packets_iat_skewness",
    "skewness_packets_delta_time", "skewness_bwd_packets_delta_time", "skewness_fwd_packets_delta_time",
    "max_packets_delta_len", "mean_packets_delta_len", "mode_packets_delta_len",
    "median_packets_delta_len", "skewness_packets_delta_len", "cov_packets_delta_len",
    "min_bwd_packets_delta_len", "max_bwd_packets_delta_len", "mean_bwd_packets_delta_len",
    "mode_bwd_packets_delta_len", "median_bwd_packets_delta_len", "skewness_bwd_packets_delta_len",
    "cov_bwd_packets_delta_len", "min_fwd_packets_delta_len", "max_fwd_packets_delta_len",
    "mean_fwd_packets_delta_len", "mode_fwd_packets_delta_len", "median_fwd_packets_delta_len",
    "skewness_fwd_packets_delta_len", "cov_fwd_packets_delta_len",
    "min_header_bytes_delta_len", "max_header_bytes_delta_len", "mean_header_bytes_delta_len",
    "mode_header_bytes_delta_len", "median_header_bytes_delta_len", "skewness_header_bytes_delta_len",
    "cov_header_bytes_delta_len", "min_bwd_header_bytes_delta_len", "max_bwd_header_bytes_delta_len",
    "mean_bwd_header_bytes_delta_len", "mode_bwd_header_bytes_delta_len", "median_bwd_header_bytes_delta_len",
    "skewness_bwd_header_bytes_delta_len", "cov_bwd_header_bytes_delta_len",
    "min_fwd_header_bytes_delta_len", "max_fwd_header_bytes_delta_len", "mean_fwd_header_bytes_delta_len",
    "mode_fwd_header_bytes_delta_len", "median_fwd_header_bytes_delta_len",
    "skewness_fwd_header_bytes_delta_len", "cov_fwd_header_bytes_delta_len",
    "mean_payload_bytes_delta_len", "mode_payload_bytes_delta_len", "median_payload_bytes_delta_len",
    "cov_payload_bytes_delta_len", "mode_bwd_payload_bytes_delta_len", "cov_bwd_payload_bytes_delta_len",
    "mode_fwd_payload_bytes_delta_len", "cov_fwd_payload_bytes_delta_len",
}
OTHER_COLS = [c for c in FEATURE_COLS
              if c not in COUNT_COLS and c not in PERCENTAGE_COLS and c not in SIGNED_REAL_COLS]
UNCONSTRAINED_COLS = [c for c in FEATURE_COLS if c in SIGNED_REAL_COLS]

INT_TOLERANCE = 1e-3  # generous vs. real data's <2e-9 float-precision distance


def validity_mask(df: pd.DataFrame) -> pd.DataFrame:
    checks = {}
    for c in COUNT_COLS:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        nonneg = v >= 0
        raw = np.expm1(v.clip(lower=-1))  # clip guards against expm1 blowing up on wildly negative synthetic garbage
        near_int = (raw - raw.round()).abs() <= INT_TOLERANCE
        checks[f"{c}_nonneg_and_count_like"] = nonneg & near_int
    for c in PERCENTAGE_COLS:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        checks[f"{c}_in_0_1"] = (v >= -1e-6) & (v <= 1 + 1e-6)
    for c in OTHER_COLS:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        checks[f"{c}_nonneg"] = v >= -1e-6
    return pd.DataFrame(checks, index=df.index)


GENERATORS = {
    "CTGAN":     GEN_DIR / "CTGAN" / "output_perclass_devfit" / "synthetic_bccc_ctgan_devfit_attack_raw.csv",
    "TabDDPM":   GEN_DIR / "TabDDPM" / "output_perclass_devfit" / "synthetic_bccc_tabddpm_devfit_attack_raw.csv",
    "TabDiff":   GEN_DIR / "TabDiff" / "output_perclass_devfit" / "synthetic_bccc_tabdiff_devfit_attack_raw.csv",
    "TabSyn":    GEN_DIR / "TabSyn" / "output_perclass_devfit" / "synthetic_bccc_tabsyn_devfit_attack_raw.csv",
    "TabbyFlow": GEN_DIR / "TabbyFlow-OT" / "output_perclass_devfit" / "synthetic_bccc_tabbyflow_devfit_attack_raw.csv",
}


def load_gen_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    if LABEL_COL not in df.columns:
        cand = next((c for c in df.columns if c.strip().lower() == LABEL_COL.lower()), None)
        if cand:
            df = df.rename(columns={cand: LABEL_COL})
    missing = [c for c in FEATURE_COLS + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing expected columns {missing[:10]}{'...' if len(missing)>10 else ''}")
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df[FEATURE_COLS + [LABEL_COL]]


def row_hashes(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df, index=False)


LOW_SUPPORT_THRESHOLD = 1000


def main():
    train_df = pd.read_csv(SPLITS_DIR / "BCCC_dev_attack_only.csv")
    train_df[LABEL_COL] = train_df[LABEL_COL].astype(str).str.strip()
    train_hashes = set(row_hashes(train_df[FEATURE_COLS + [LABEL_COL]]))

    print(f"Constraint groups: {len(COUNT_COLS)} count-like, {len(PERCENTAGE_COLS)} percentage, "
          f"{len(OTHER_COLS)} nonneg-only, {len(UNCONSTRAINED_COLS)} left unconstrained "
          f"(signed in real data: skewness/covariance/delta fields) "
          f"({len(COUNT_COLS)+len(PERCENTAGE_COLS)+len(OTHER_COLS)+len(UNCONSTRAINED_COLS)} total)")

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
        entry["n_valid"] = int(valid.sum())
        entry["low_support"] = entry["n_valid"] < LOW_SUPPORT_THRESHOLD
        entry["class_counts_valid"] = {
            str(k): int(v) for k, v in df.loc[valid, LABEL_COL].value_counts().items()
        }
        # per-constraint-GROUP valid rate (not all 237 individually, for readability)
        count_cols_present = [c for c in vm.columns if c.endswith("_nonneg_and_count_like")]
        pct_cols_present = [c for c in vm.columns if c.endswith("_in_0_1")]
        other_cols_present = [c for c in vm.columns if c.endswith("_nonneg") and not c.endswith("_in_0_1")]
        entry["group_valid_rate"] = {
            "count_like": float(vm[count_cols_present].all(axis=1).mean()) if count_cols_present else None,
            "percentage": float(vm[pct_cols_present].all(axis=1).mean()) if pct_cols_present else None,
            "nonneg_other": float(vm[other_cols_present].all(axis=1).mean()) if other_cols_present else None,
        }

        raw_out = path.parent / path.name.replace("_raw.csv", "_raw_labeled.csv")
        valid_out = path.parent / path.name.replace("_raw.csv", "_constraint_valid.csv")
        df.to_csv(raw_out, index=False)
        df.loc[valid].to_csv(valid_out, index=False)
        entry["raw_out"] = str(raw_out)
        entry["valid_out"] = str(valid_out)

        report[gen] = entry
        print(f"{gen}: n={entry['n_rows_raw']:,} valid_rate={entry['overall_valid_rate']:.4f} "
              f"n_valid={entry['n_valid']:,}{'  [LOW SUPPORT]' if entry['low_support'] else ''} "
              f"memorized={entry['memorization_rate']:.4f} internal_dup={entry['internal_duplicate_rate']:.4f} "
              f"groups={entry['group_valid_rate']}")

    out_path = AUDIT_DIR / "generation_and_validity_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
