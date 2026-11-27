"""
regen_pca_only.py
------------------
Regenerate ONLY the five pca_<dataset>.pdf appendix figures via the
existing, unmodified pipeline (plot_fidelity._load_dataset + .plot_pca_scatter).
Does not touch dist_/tsne_/jsd_/ks_/corr_/classdist_ outputs.

Usage: python regen_pca_only.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASETS
import plot_fidelity as pf

ALL_GENERATORS = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]
DATASET_ORDER = ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]

for ds_name in DATASET_ORDER:
    print(f"\n== {ds_name} ==")
    cfg = DATASETS[ds_name]
    real_sub, gen_dfs, num_cols, label_col = pf._load_dataset(cfg, ALL_GENERATORS)
    pf.plot_pca_scatter(ds_name, real_sub, gen_dfs, num_cols, label_col)

print("\nDone.")
