"""Evaluate an already-trained tuned XGBoost (experiments/xgb) on extra synthetic sets (no retraining)."""
import sys, os, joblib, numpy as np, pandas as pd
R = "/path/to/repo/core/"
sys.path[:0] = [R + "_shared_detector_src", R + "_shared_split_src"]
from detector_common import preprocess_eval_from_manifest, compute_metrics, save_json
from split_manifest import load_canonical, load_manifest_ids
ds, model_dir, out = sys.argv[1:4]; syn_paths = sys.argv[4:]
clf = joblib.load(f"{model_dir}/xgb_model.joblib"); feats, scaler, classes = joblib.load(f"{model_dir}/preproc.joblib")
real = load_canonical(ds); tr, te = load_manifest_ids(ds, "train"), load_manifest_ids(ds, "test")
if ds == "CICDDoS2019":  # same 500k cap/seed as training (only affects which train rows define preprocessing stats)
    tr = np.sort(np.random.default_rng(42).choice(tr, 500000, replace=False))
os.makedirs(out, exist_ok=True)
for p in syn_paths:
    syn = pd.read_csv(p, low_memory=False)
    Xt, yt, Xs, ys, le = preprocess_eval_from_manifest(real, syn, feats, scaler, classes, tr, te)
    m = compute_metrics(ys, clf.predict(Xs), le); m["classes"] = list(le.classes_)
    save_json(m, os.path.join(out, f"metrics_{os.path.splitext(os.path.basename(p))[0]}.json"))
    print(os.path.basename(p), round(m["balanced_accuracy"], 4), flush=True)
