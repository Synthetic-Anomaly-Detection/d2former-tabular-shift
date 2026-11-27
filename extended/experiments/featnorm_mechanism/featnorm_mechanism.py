"""DSN: why does per-sample FeatureNorm collapse under generator shift?

FeatureNorm (train_ft_transformer.FeatureNorm) normalises each row by its own mean and std
across features. If one feature of a generated row takes an extreme value, it dominates the
row std and every other feature is squeezed towards 0 after normalisation.

For each dataset, using the base_transformer (standard tokenizer + FeatureNorm) preprocessing
artefacts (same `preprocess_eval_from_manifest` call as the evaluation), and for the real test
partition and each fixed generated subset, per row:
  dominance   = max_j (x_j - mu)^2 / sum_j (x_j - mu)^2      (1 = one feature carries all variance)
  rest_mag    = mean_{j != argmax} |(x_j - mu)/std|           (information left in the other features)
Then per (dataset, generator): the shift vs real, and the FeatureNorm penalty from the 3-seed
ablation = BA(featnorm_ctrl_cls_only) - BA(base_transformer) (same model, FeatureNorm off vs on).
"""
import glob, json, os, sys
import numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr
R = "/path/to/repo/"
sys.path[:0] = [R + "0508/_shared_detector_src", R + "0508/_shared_split_src"]
from detector_common import preprocess_eval_from_manifest
from split_manifest import load_canonical, load_manifest_ids

SUB = R + "extended/fix_generation/trts_eval_subsets_fixed"
ABL = R + "extended/experiments/ablation_seeds/eval_fixed"
OUT = os.path.dirname(os.path.abspath(__file__)) + "/results"
GENS = ["ctgan", "tabddpm", "tabdiff", "tabsyn", "tabbyflow"]
os.makedirs(OUT, exist_ok=True)


def row_stats(X, cap=50000):
    X = np.nan_to_num(np.asarray(X, dtype=np.float64))
    if len(X) > cap:
        X = X[np.random.default_rng(0).choice(len(X), cap, replace=False)]
    mu = X.mean(1, keepdims=True); d = X - mu
    ss = (d ** 2).sum(1); dom = np.where(ss > 0, (d ** 2).max(1) / np.maximum(ss, 1e-300), 0.0)
    sd = X.std(1, ddof=1, keepdims=True).clip(min=1e-6); z = np.abs(d / sd)
    jm = np.abs(d).argmax(1); mask = np.ones_like(z, bool); mask[np.arange(len(z)), jm] = False
    rest = (z * mask).sum(1) / mask.sum(1)
    return dict(dominance_median=float(np.median(dom)), dominance_p90=float(np.quantile(dom, .9)),
                frac_dominance_gt_0_9=float(np.mean(dom > 0.9)), rest_mag_median=float(np.median(rest)),
                abs_max_feature_p99=float(np.quantile(np.abs(X).max(1), .99)))


def ba_by_gen(var, ds):
    v = {}
    for f in glob.glob(f"{ABL}/{var}/{ds}/seed*/final_eval_summary.csv"):
        d = pd.read_csv(f).set_index("generator").balanced_accuracy
        for g in GENS:
            if g in d: v.setdefault(g, []).append(d[g])
    return {g: float(np.mean(x)) for g, x in v.items()}


rows = []
for ds in (sys.argv[1:] or ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]):
    md = glob.glob(f"{R}extended/ablation/base_transformer/{ds}/output")[0]
    feats = joblib.load(md + "/feature_names.pkl"); scaler = joblib.load(md + "/scaler.pkl"); classes = joblib.load(md + "/classes.pkl")
    real = load_canonical(ds); tr, te = load_manifest_ids(ds, "train"), load_manifest_ids(ds, "test")
    on, off = ba_by_gen("base_transformer", ds), ba_by_gen("featnorm_ctrl_cls_only", ds)
    real_stats = None
    for g in GENS:
        syn = pd.read_csv(f"{SUB}/{ds}/{g}.csv", low_memory=False)
        Xt, yt, Xs, ys, le = preprocess_eval_from_manifest(real, syn, feats, scaler, classes, tr, te)
        if real_stats is None:
            real_stats = row_stats(Xt); rows.append(dict(dataset=ds, source="real_test", **real_stats))
        s = row_stats(Xs)
        rows.append(dict(dataset=ds, source=g, **s,
                         dominance_shift=s["dominance_median"] - real_stats["dominance_median"],
                         rest_mag_shift=s["rest_mag_median"] - real_stats["rest_mag_median"],
                         ba_featnorm_on=on.get(g), ba_featnorm_off=off.get(g),
                         featnorm_penalty=(off.get(g, np.nan) - on.get(g, np.nan))))
        print(json.dumps(rows[-1]), flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/featnorm_mechanism.csv", index=False)

D = pd.DataFrame(rows); S = D[D.source != "real_test"].dropna(subset=["featnorm_penalty"])
with open(f"{OUT}/summary.txt", "w") as fh:
    for k in ["dominance_shift", "rest_mag_shift", "frac_dominance_gt_0_9", "abs_max_feature_p99"]:
        r, p = spearmanr(S[k], S.featnorm_penalty)
        fh.write(f"Spearman({k}, FeatureNorm penalty) over {len(S)} cells: rho={r:.3f} p={p:.4f}\n")
    fh.write(D.round(4).to_string())
print(open(f"{OUT}/summary.txt").read())
