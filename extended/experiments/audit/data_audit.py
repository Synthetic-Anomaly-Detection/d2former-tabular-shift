"""A5 + B2(part): memorization and validity audit of TRTS evaluation subsets.

For each dataset x generator subset (all columns name-stripped, numeric features shared with the
canonical real data, values rounded to 6 decimals):
  exact_dup_train / exact_dup_test : share of generated rows identical to some real TRAIN / TEST row
  dcr_*                            : distance to closest real-train record (min-max scaled on train),
                                     with the real-test -> train baseline for comparison
  valid_*                          : finite; non-negative where real train is non-negative; integer where
                                     real train is integer-valued; inside the real per-class [min, max]
Usage: python data_audit.py --subset_root DIR --tag NAME
"""
import argparse, os, sys, json
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
R = "/path/to/repo/0508/"
sys.path[:0] = [R + "_shared_split_src", R + "_shared_detector_src"]
from split_manifest import load_canonical, load_manifest_ids
from detector_common import detect_label_col, normalize_numeric_labels

GENS = ["ctgan", "tabddpm", "tabdiff", "tabsyn", "tabbyflow"]
HERE = os.path.dirname(os.path.abspath(__file__))


def norm_labels(series, ds):
    s = series.astype(str).str.strip()
    try:
        s = pd.Series(normalize_numeric_labels(s.values, ds), index=series.index).astype(str).str.strip()
    except Exception:
        pass
    return s


def rowkeys(df):
    # cast to float64 first: hash_pandas_object is dtype-sensitive (int 5 != float 5.0),
    # which is why the earlier memorization audit reported 0% duplicates.
    return pd.util.hash_pandas_object(df.astype(np.float64).round(6).reset_index(drop=True), index=False).values


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--subset_root", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--datasets", nargs="+", default=["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"])
    a = ap.parse_args(); rows = []
    for ds in a.datasets:
        real = load_canonical(ds); real.columns = [str(c).strip() for c in real.columns]
        real = real.loc[:, ~real.columns.duplicated(keep="last")]
        lab = detect_label_col(real)
        tr = real.loc[real.index.isin(load_manifest_ids(ds, "train"))]
        te = real.loc[real.index.isin(load_manifest_ids(ds, "test"))]
        for g in GENS:
            p = os.path.join(a.subset_root, ds, f"{g}.csv")
            if not os.path.exists(p):
                continue
            syn = pd.read_csv(p, low_memory=False); syn.columns = [str(c).strip() for c in syn.columns]
            syn = syn.loc[:, ~syn.columns.duplicated(keep="last")]
            slab = detect_label_col(syn)
            feats = [c for c in syn.columns if c not in (slab, lab) and c in real.columns
                     and pd.api.types.is_numeric_dtype(real[c])]
            S = syn[feats].apply(pd.to_numeric, errors="coerce"); T = tr[feats]; E = te[feats]
            Sf = S.replace([np.inf, -np.inf], np.nan)
            ktr = set(rowkeys(T.fillna(0))); kte = set(rowkeys(E.fillna(0))); ks = rowkeys(Sf.fillna(0))
            out = dict(tag=a.tag, dataset=ds, generator=g, n_syn=len(S), n_feat=len(feats),
                       exact_dup_train=float(np.mean([k in ktr for k in ks])),
                       exact_dup_test=float(np.mean([k in kte for k in ks])),
                       real_test_dup_train=float(np.mean([k in ktr for k in rowkeys(E.fillna(0))])))
            # DCR in min-max space of real train
            lo, hi = T.min(), T.max(); rng_ = (hi - lo).replace(0, 1)
            Ts = ((T - lo) / rng_).fillna(0).values; Ts = Ts[np.random.default_rng(0).choice(len(Ts), min(len(Ts), 200000), replace=False)]
            nn = NearestNeighbors(n_neighbors=1).fit(Ts)
            def dcr(X):
                X = ((X - lo) / rng_).clip(-10, 10).fillna(0).values
                X = X[np.random.default_rng(1).choice(len(X), min(len(X), 5000), replace=False)]
                return nn.kneighbors(X)[0][:, 0]
            ds_, db = dcr(Sf), dcr(E)
            out.update(dcr_syn_median=float(np.median(ds_)), dcr_syn_p05=float(np.quantile(ds_, .05)),
                       dcr_syn_frac_zero=float(np.mean(ds_ < 1e-9)),
                       dcr_realtest_median=float(np.median(db)), dcr_realtest_p05=float(np.quantile(db, .05)),
                       dcr_realtest_frac_zero=float(np.mean(db < 1e-9)))
            # validity
            fin = np.isfinite(S.values).all(1)
            nonneg_cols = [c for c in feats if (T[c].dropna() >= 0).all()]
            int_cols = [c for c in feats if np.allclose(T[c].dropna().values[:200000] % 1, 0)]
            nn_ok = (S[nonneg_cols].fillna(0) >= 0).all(1).values if nonneg_cols else np.ones(len(S), bool)
            int_ok = np.isclose(S[int_cols].fillna(0).values % 1, 0).all(1) if int_cols else np.ones(len(S), bool)
            sl = norm_labels(syn[slab], ds); rl = norm_labels(tr[lab], ds); rng_ok = np.zeros(len(S), bool)
            for c in sl.unique():
                m = (sl == c).values; rc = T[(rl == c).values]
                if len(rc) == 0:
                    continue
                rng_ok[m] = ((S[m] >= rc.min() - 1e-9) & (S[m] <= rc.max() + 1e-9) | S[m].isna()).all(1).values
            out.update(valid_finite=float(fin.mean()), valid_nonneg=float(nn_ok.mean()), valid_integer=float(int_ok.mean()),
                       valid_in_class_range=float(rng_ok.mean()), valid_all=float((fin & nn_ok & int_ok & rng_ok).mean()),
                       n_int_cols=len(int_cols), n_nonneg_cols=len(nonneg_cols))
            rows.append(out); print(json.dumps(out), flush=True)
            os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
            pd.DataFrame(rows).to_csv(os.path.join(HERE, f"results/data_audit_{a.tag}.csv"), index=False)


if __name__ == "__main__":
    main()
