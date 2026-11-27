# -*- coding: utf-8 -*-
"""Freeze the CICDDoS2019 500,000-row training subset used by the seed-42
standardized MLP / TabTransformer runs, so seeds 43/44 reuse the IDENTICAL rows.

The seed-42 standardized trainers do (train_mlp_standardized.py / train_tab...):
    _rng = np.random.default_rng(42)
    train_ids = np.sort(_rng.choice(manifest_train_ids, size=500000, replace=False))
This script reproduces that exact draw and saves it + a provenance manifest.
Read-only w.r.t. everything else. Run once.
"""
import hashlib, json, os, sys, time
import numpy as np

SPLIT_SRC = "/path/to/repo/core/_shared_split_src"
OUT = os.path.dirname(os.path.abspath(__file__))
N = 500_000
SEED42 = 42

tr = np.load(os.path.join(SPLIT_SRC, "manifests", "CICDDoS2019", "train_row_ids.npy"))
assert tr.ndim == 1 and len(tr) > N, tr.shape
frozen = np.sort(np.random.default_rng(SEED42).choice(tr, size=N, replace=False))
assert len(np.unique(frozen)) == N

npy = os.path.join(OUT, "cic_frozen_500k_seed42_ids.npy")
np.save(npy, frozen)

def sha(b):
    return hashlib.sha256(b).hexdigest()

manifest = {
    "purpose": "CICDDoS2019 MLP/TabTransformer stability: identical 500k train rows for seeds 42/43/44",
    "source_manifest": os.path.join(SPLIT_SRC, "manifests/CICDDoS2019/train_row_ids.npy"),
    "source_manifest_sha256": sha(tr.tobytes()),
    "source_manifest_n": int(len(tr)),
    "n_frozen": N,
    "draw": "np.sort(np.random.default_rng(42).choice(manifest_train_ids, size=500000, replace=False))",
    "reproduces": "the seed-42 standardized CIC MLP/TabTransformer runs (split_info.json n_real_train=500000)",
    "frozen_ids_npy": npy,
    "frozen_ids_sha256": sha(frozen.tobytes()),
    "frozen_ids_dtype": str(frozen.dtype),
    "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
with open(os.path.join(OUT, "cic_frozen_500k_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print(json.dumps(manifest, indent=2))
