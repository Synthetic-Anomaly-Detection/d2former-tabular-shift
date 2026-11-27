"""Discriminator strength check: AUROC of the paper's XGBoost discriminator vs a logistic-regression
discriminator (the classifier behind the C2ST / 'Detection' score commonly reported for tabular generators),
on the same 25 real/synthetic pairs, same feature alignment, same 30k-row subsampling and the same 3 folds.
Also reports the SDMetrics-style detection score 1 - (2*max(AUROC,0.5) - 1) for the logistic regression."""
import sys, numpy as np, pandas as pd
F = '/path/to/repo/extended/fix_generation/fidelity'
sys.path.insert(0, F)
from config import DATASETS
from run_verification import load_csv
from metrics import _align, compute_detection_auroc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

def lr_auroc(real_df, syn_df, feats, n_splits=3, max_rows=30_000):
    rng = np.random.RandomState(42)                       # identical sampling to compute_detection_auroc
    r = real_df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).values
    s = syn_df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).values
    if len(r) > max_rows: r = r[rng.choice(len(r), max_rows, replace=False)]
    if len(s) > max_rows: s = s[rng.choice(len(s), max_rows, replace=False)]
    X = np.vstack([r, s]); y = np.array([1] * len(r) + [0] * len(s))
    out = []
    for tr, va in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        out.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
    return float(np.mean(out))

rows = []
for ds, cfg in DATASETS.items():
    real = load_csv(cfg['real'], cfg['label_col'], cfg.get('label_map'))
    for g, p in cfg['generators'].items():
        syn = load_csv(p, cfg['label_col'], cfg.get('label_map'))
        r2, s2, feats = _align(real, syn, cfg['label_col'])
        xgb = compute_detection_auroc(r2, s2, feats); lr = lr_auroc(r2, s2, feats)
        rows.append(dict(dataset=ds, generator=g, auroc_xgb=xgb, auroc_logreg=lr, c2st_score_logreg=1 - (2 * max(lr, .5) - 1)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f'{sys.argv[1]}/weak_vs_strong.csv', index=False)
