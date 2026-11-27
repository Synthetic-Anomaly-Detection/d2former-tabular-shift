"""
verify_cic_pca_repro.py
------------------------
Reproducibility check for the CICDDoS2019 PCA explained-variance shift
investigation. Loads CICDDoS2019 (real + 5 generators) ONCE, then runs
the exact subsample -> MinMaxScaler -> PCA(random_state=42) sequence
used by plot_fidelity.plot_pca_scatter TWICE against the same in-memory
dataframes. If the pipeline is deterministic given fixed input data,
both runs must produce identical explained-variance ratios and 2-D
coordinates. This isolates the compute pipeline's determinism from any
change in the on-disk source files (which is checked separately via
file mtimes/row counts, not here). No PDF is written; this only prints
a comparison.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASETS
import plot_fidelity as pf

ALL_GENERATORS = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]

cfg = DATASETS["CICDDoS2019"]
print("Loading CICDDoS2019 (once) ...")
real_sub, gen_dfs, num_cols, label_col = pf._load_dataset(cfg, ALL_GENERATORS)


def fit_once():
    r_arr, g_arrs, valid = pf._prep_scatter(real_sub, gen_dfs, num_cols, pf.N_PCA_POINTS)
    X_all = np.vstack([r_arr] + list(g_arrs.values()))
    X_scaled = MinMaxScaler().fit_transform(X_all)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    return pca.explained_variance_ratio_, X_2d


print("Fit 1 ...")
ev1, X1 = fit_once()
print("Fit 2 ...")
ev2, X2 = fit_once()

print(f"\nEV1: PC1={ev1[0]*100:.4f}%  PC2={ev1[1]*100:.4f}%")
print(f"EV2: PC1={ev2[0]*100:.4f}%  PC2={ev2[1]*100:.4f}%")
print("Explained-variance ratios identical:", np.array_equal(ev1, ev2))
print("2-D coordinates identical:", np.array_equal(X1, X2))
print("Max abs coordinate difference:", np.max(np.abs(X1 - X2)) if X1.shape == X2.shape else "shape mismatch")
