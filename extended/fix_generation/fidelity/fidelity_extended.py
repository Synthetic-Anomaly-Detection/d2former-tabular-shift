"""B4: class-conditional and class-prior-matched fidelity, same metric code as Fig. 2.

For each dataset x generator:
  * per-class W1 / PCD / discriminator AUROC (real class c vs generated class c);
  * prior-weighted average of the per-class values (weights = real class proportions);
  * pooled metrics after resampling the generated data to the REAL class proportions
    (so the pooled comparison is not driven by differing class priors).
Usage: python fidelity_extended.py --variant {fixed,original} [--datasets ...]
  fixed    -> config.py in this folder (TabDiff/TabSyn no-copy, TabDDPM snapped)
  original -> 0508/generation_verification/config.py (paper's generated data)
"""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from metrics import compute_w1, compute_pcd, compute_detection_auroc, _get_numeric_features, _align  # noqa
from run_verification import load_csv  # noqa


def load_cfg(variant):
    p = HERE / "config.py" if variant == "fixed" else \
        Path("/path/to/repo/0508/generation_verification/config.py")
    spec = importlib.util.spec_from_file_location(f"cfg_{variant}", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.DATASETS


def trio(r, s, lab):
    r2, s2 = r.drop(columns=[lab]), s.drop(columns=[lab])
    feats = [c for c in _get_numeric_features(r, lab) if c in s.columns]
    r2, s2 = r[feats + [lab]], s[feats + [lab]]
    return dict(w1=compute_w1(r2, s2, lab, feats), pcd=compute_pcd(r2, s2, feats),
                auroc=compute_detection_auroc(r2, s2, feats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["fixed", "original"])
    ap.add_argument("--datasets", nargs="+", default=None)
    a = ap.parse_args()
    D = load_cfg(a.variant)
    rows = []
    for ds in a.datasets or list(D):
        cfg = D[ds]; lab = cfg["label_col"].strip()
        real = load_csv(cfg["real"], cfg["label_col"], cfg.get("label_map"))
        prior = real[lab].value_counts(normalize=True)
        for g, p in cfg["generators"].items():
            if not Path(p).exists():
                print("missing", p); continue
            syn = load_csv(p, cfg["label_col"], cfg.get("label_map"))
            per = {}
            for c in prior.index:
                rc, sc = real[real[lab] == c], syn[syn[lab] == c]
                if len(sc) < 20 or len(rc) < 20:
                    continue
                per[c] = trio(rc, sc, lab)
                rows.append(dict(variant=a.variant, dataset=ds, generator=g, scope=f"class:{c}",
                                 n_real=len(rc), n_syn=len(sc), **per[c]))
            w = prior[list(per)] / prior[list(per)].sum()
            rows.append(dict(variant=a.variant, dataset=ds, generator=g, scope="prior_weighted_mean",
                             **{k: float(sum(w[c] * per[c][k] for c in per)) for k in ("w1", "pcd", "auroc")}))
            # pooled after matching generated class proportions to the real priors
            n = min(len(syn), len(real), 60000)
            parts = []
            for c in per:
                sc = syn[syn[lab] == c]; k = max(1, int(round(prior[c] * n)))
                parts.append(sc.sample(k, replace=len(sc) < k, random_state=42))
            sm = pd.concat(parts)
            rows.append(dict(variant=a.variant, dataset=ds, generator=g, scope="pooled_prior_matched",
                             n_real=len(real), n_syn=len(sm), **trio(real, sm, lab)))
            print(rows[-2:], flush=True)
            pd.DataFrame(rows).to_csv(HERE / f"results/fidelity_extended_{a.variant}.csv", index=False)


if __name__ == "__main__":
    main()
