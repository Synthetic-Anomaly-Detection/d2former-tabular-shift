"""
run_verification.py
-------------------
Compute W1, PCD, and Detection AUROC for every dataset × generator pair
defined in config.py and save results to results/fidelity_results.csv.

Usage
-----
  cd generation_verification/
  python run_verification.py [--datasets APA SDN] [--generators CTGAN TabDDPM]

Without arguments, all datasets and generators are evaluated.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASETS
from metrics import compute_all_metrics

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
OUTPUT_CSV = RESULTS_DIR / "fidelity_results.csv"


def load_csv(path: Path, label_col: str, label_map: dict | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    # Strip whitespace from all column names
    df.columns = [c.strip() for c in df.columns]
    # Drop duplicate columns (keep first occurrence)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    label_col_stripped = label_col.strip()
    col_map = {c.lower(): c for c in df.columns}
    if label_col_stripped not in df.columns:
        # Case-insensitive match on the REQUESTED column only — no silent
        # fallback to a different label column (e.g. 'activity' vs 'label'),
        # since that previously caused generators to be scored against the
        # wrong label granularity without any warning.
        matched = col_map.get(label_col_stripped.lower())
        if matched is None:
            raise KeyError(f"Label column '{label_col}' not found in {path}. "
                           f"Available: {list(df.columns)}")
        df = df.rename(columns={matched: label_col_stripped})
    if label_map:
        # Normalise int-coded labels (e.g. real data's 0/1 encoding) to the
        # canonical string labels used elsewhere, so real/synthetic labels
        # compare on the same footing. Values with no matching key (already
        # canonical strings) pass through unchanged.
        mapped = df[label_col_stripped].map(label_map)
        df[label_col_stripped] = mapped.where(mapped.notna(), df[label_col_stripped])
    df[label_col_stripped] = df[label_col_stripped].astype(str).str.strip()
    return df


def run(datasets: list[str], generators: list[str]) -> pd.DataFrame:
    rows = []
    total = sum(len(DATASETS[d]["generators"]) for d in datasets)
    done = 0

    for ds_name in datasets:
        cfg = DATASETS[ds_name]
        label_col = cfg["label_col"]
        label_map = cfg.get("label_map")

        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  |  label: '{label_col}'")
        print(f"{'='*60}")

        print(f"  Loading real data from {cfg['real'].name} ...", end=" ", flush=True)
        real_df = load_csv(cfg["real"], label_col, label_map)
        print(f"{len(real_df):,} rows, {real_df.shape[1]} cols")
        print(f"  Classes: {sorted(real_df[label_col].unique())}")

        for gen_name, syn_path in cfg["generators"].items():
            if gen_name not in generators:
                continue
            done += 1
            print(f"\n  [{done}/{total}] {gen_name} ...", flush=True)

            if not syn_path.exists():
                print(f"    WARNING: {syn_path} not found — skipping.")
                rows.append({"dataset": ds_name, "generator": gen_name,
                             "w1": None, "pcd": None, "detection_auroc": None,
                             "tstr_ba": None, "real_ba": None,
                             "n_real": len(real_df), "n_syn": None})
                continue

            t0 = time.time()
            syn_df = load_csv(syn_path, label_col, label_map)
            print(f"    Loaded synthetic: {len(syn_df):,} rows")

            metrics = compute_all_metrics(real_df, syn_df, label_col)
            elapsed = time.time() - t0

            print(f"    W1={metrics['w1']:.4f}  PCD={metrics['pcd']:.4f}  "
                  f"AUROC={metrics['detection_auroc']:.4f}  "
                  f"TSTR={metrics['tstr_ba']:.4f}  RealBA={metrics['real_ba']:.4f}  "
                  f"({elapsed:.1f}s)")

            rows.append({
                "dataset":         ds_name,
                "generator":       gen_name,
                "w1":              metrics["w1"],
                "pcd":             metrics["pcd"],
                "detection_auroc": metrics["detection_auroc"],
                "tstr_ba":         metrics["tstr_ba"],
                "real_ba":         metrics["real_ba"],
                "n_real":          len(real_df),
                "n_syn":           len(syn_df),
            })

    results = pd.DataFrame(rows, columns=["dataset", "generator", "w1", "pcd",
                                           "detection_auroc", "tstr_ba", "real_ba",
                                           "n_real", "n_syn"])
    results.to_csv(OUTPUT_CSV, index=False)
    print(f"\nResults saved to {OUTPUT_CSV}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Generator fidelity verification")
    parser.add_argument("--datasets",   nargs="+", default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()),
                        help="Datasets to evaluate (default: all)")
    parser.add_argument("--generators", nargs="+",
                        default=["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"],
                        help="Generators to evaluate (default: all)")
    args = parser.parse_args()

    print(f"Datasets  : {args.datasets}")
    print(f"Generators: {args.generators}")

    results = run(args.datasets, args.generators)

    print("\n=== Summary ===")
    summary = (results.groupby("generator")[["w1", "pcd", "detection_auroc", "tstr_ba", "real_ba"]]
               .mean().round(4))
    print(summary.to_string())


if __name__ == "__main__":
    main()
