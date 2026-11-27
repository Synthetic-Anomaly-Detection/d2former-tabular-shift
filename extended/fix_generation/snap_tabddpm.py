"""A6: post-hoc discretisation of the TabDDPM TRTS subset (no retraining, no row copying).

Operates on <subset_root>/<DS>/tabddpm.csv, i.e. exactly the rows used for evaluation (the subset is
drawn from the ORIGINAL TabDDPM file, so the rows are the same as in the paper; only values change).
For each class, features that are low-cardinality in the real TRAIN rows of that class
(same heuristic as generator_common._infer_static_indices: <=20 unique values, or <=100 and
<=1% ratio) are snapped, independently per feature, to the nearest value observed for that feature in
those real rows. Other features are untouched. The unsnapped file is kept as tabddpm_unsnapped.csv.
Usage: python snap_tabddpm.py --subset_root DIR [--datasets ...]
"""
import argparse, os, sys, shutil
import numpy as np, pandas as pd
R = '/path/to/repo/0508/'
sys.path[:0] = [R + '_shared_split_src', R + '_shared_detector_src']
from split_manifest import load_canonical, load_manifest_ids
from detector_common import detect_label_col, normalize_numeric_labels


def labels(s):
    s = s.astype(str).str.strip()
    try:
        return pd.Series(normalize_numeric_labels(s), index=s.index).astype(str).str.strip()
    except Exception:
        return s


def snap(v, sup):
    if len(sup) == 1:
        return np.full(len(v), sup[0])
    pos = np.clip(np.searchsorted(sup, v), 1, len(sup) - 1)
    l, r = sup[pos - 1], sup[pos]
    return np.where(np.abs(v - l) <= np.abs(r - v), l, r)


ap = argparse.ArgumentParser(); ap.add_argument('--subset_root', required=True)
ap.add_argument('--datasets', nargs='+', default=['APA', 'SDN', 'CICDDoS2019', 'CRCDDoS2022', 'BCCC'])
a = ap.parse_args()
for ds in a.datasets:
    p = os.path.join(a.subset_root, ds, 'tabddpm.csv'); keep = os.path.join(a.subset_root, ds, 'tabddpm_unsnapped.csv')
    if not os.path.exists(keep):
        shutil.copy(p, keep)
    syn = pd.read_csv(keep, low_memory=False)
    real = load_canonical(ds); real = real.loc[real.index.isin(load_manifest_ids(ds, 'train'))]
    rl, sl = detect_label_col(real), detect_label_col(syn)
    rlab, slab = labels(real[rl]), labels(syn[sl])
    rstrip = {str(c).strip(): c for c in real.columns}
    cols = [c for c in syn.columns if c != sl and str(c).strip() in rstrip
            and pd.api.types.is_numeric_dtype(real[rstrip[str(c).strip()]]) and pd.api.types.is_numeric_dtype(syn[c])]
    out, rep = syn.copy(), {}
    for cls in sorted(slab.unique()):
        rm, sm = (rlab == cls).values, (slab == cls).values
        if rm.sum() == 0:
            rep[cls] = 'no real rows; unchanged'; continue
        n = 0
        for c in cols:
            x = real.loc[rm, rstrip[str(c).strip()]].replace([np.inf, -np.inf], np.nan).dropna().values.astype(np.float64)
            u = np.unique(np.round(x, 6))
            if len(u) and (len(u) <= 20 or (len(u) <= 100 and len(u) / max(len(x), 1) <= 0.01)):
                v = pd.to_numeric(out.loc[sm, c], errors='coerce').fillna(u[0]).values.astype(np.float64)
                out.loc[sm, c] = snap(v, u); n += 1
            elif len(x) and np.allclose(x % 1, 0):
                # integer-valued in real data but high-cardinality (ports, byte counts, ...):
                # round the generated value to an integer inside the real class range
                v = pd.to_numeric(out.loc[sm, c], errors='coerce').fillna(np.median(x)).values.astype(np.float64)
                out.loc[sm, c] = np.clip(np.round(v), x.min(), x.max()); n += 1
        rep[cls] = f'{n}/{len(cols)} snapped or rounded'
    out.to_csv(p, index=False)
    print(ds, rep, flush=True)
