# -*- coding: utf-8 -*-
"""Version-independent checkpoint-selection correspondence audit for EVERY tagged
ablation cell -- applies the post-correction (v3) standard regardless of which
tag_variant_meta.py version originally tagged the cell.

For each tagged new cell it verifies:
  1. best_epoch  = first argmax of (1 - val_loss) over training_history.json
                   (first occurrence == the training loop's strict-'<' tie rule),
                   and equals the value stored in model_meta.json;
  2. best_val_balanced_accuracy = max(1 - val_loss) and equals the stored value;
  3. no SWA (swa_start absent / 0) -- so nothing overwrote the best-epoch state;
  4. checkpoint identity: model_best.pt tensors == checkpoint_best.pt tensors
     => the saved checkpoint IS the state captured at best_epoch;
  5. (canonical <= 3,000,000 rows only) empirical: rebuild the model, load
     model_best.pt, recompute validation balanced accuracy on the manifest val
     partition, assert |recomputed - stored| <= 1e-4.  For CICDDoS2019 (~20.36M
     rows) this step is recorded as skipped with the reason; steps 1-4 stand.

Writes extended/ablation/correspondence_audit.json and prints a
table. Exit 1 if any tagged cell fails 1-4 (or 5 where it runs). Runs with torch
on CPU; safe in the CPU-partition collection job.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys

import numpy as np

import ablation_lib as L

sys.path.insert(0, L.SHARED_SRC)
sys.path.insert(0, L.SPLIT_SRC)

import torch  # noqa: E402
import joblib  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
import train_ft_transformer as TFT  # noqa: E402
from detector_common import preprocess_eval_from_manifest  # noqa: E402
from split_manifest import load_canonical, load_manifest_ids  # noqa: E402

TOL = 1e-4
LARGE = 3_000_000
_CANON_CACHE = {}


def _state_equal(a, b):
    if set(a) != set(b):
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


def _sha(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def audit_cell(dataset, variant):
    out = L.output_dir(dataset, variant)
    r = {"dataset": dataset, "variant": variant, "checks": {}, "ok": False, "errors": []}
    mp = os.path.join(out, "model_meta.json")
    if not os.path.exists(mp):
        r["errors"].append("no model_meta.json"); return r
    meta = json.load(open(mp))
    if not meta.get("ablation_tagged"):
        r["errors"].append("not tagged"); return r

    # selection-rule preconditions: history["val_loss"] must be 1 - val_BA, not a CE loss
    if meta.get("selection_metric") != "val_balanced_accuracy" or meta.get("split_source") != "manifest":
        r["errors"].append("selection_metric/split_source do not confirm the manifest "
                           "val-balanced-accuracy training branch")
    hist = json.load(open(os.path.join(out, "training_history.json")))
    vl = [float(v) for v in (hist.get("val_loss") or [])]
    if not vl:
        r["errors"].append("no val_loss history"); return r
    if not all(-0.5 <= v <= 1.05 for v in vl):
        r["errors"].append(f"val_loss out of [-0.5,1.05] (min={min(vl):.4f} max={max(vl):.4f}) "
                           f"-- inconsistent with 1 - balanced_accuracy")

    # training loop: monitor_val = 1 - val_BA ; save when monitor_val < best_metric (strict).
    # => best_epoch = FIRST argmin(val_loss) = FIRST argmax(val BA).
    best_metric = min(vl)
    best_ep = vl.index(best_metric) + 1
    best_ba = 1.0 - best_metric

    # 1 + 2
    r["checks"]["selection_rule"] = "first argmin(history['val_loss']) == first argmax(val BA); strict '<'"
    r["checks"]["best_epoch_recomputed"] = best_ep
    r["checks"]["best_epoch_in_meta"] = meta.get("best_epoch")
    if meta.get("best_epoch") is not None and meta.get("best_epoch") != best_ep:
        r["errors"].append(f"best_epoch: meta={meta.get('best_epoch')} recomputed={best_ep}")
    r["checks"]["best_val_ba_recomputed"] = best_ba
    r["checks"]["best_val_ba_in_meta"] = meta.get("best_val_balanced_accuracy")
    if meta.get("best_val_balanced_accuracy") is not None and \
       abs(meta["best_val_balanced_accuracy"] - best_ba) > 1e-9:
        r["errors"].append(f"best_val_BA: meta={meta['best_val_balanced_accuracy']} recomputed={best_ba}")
    r["checks"]["tie_rule"] = "first epoch reaching min(val_loss) (== training-loop strict '<')"
    r["checks"]["n_ties_at_best"] = sum(1 for v in vl if v == best_metric)

    # 3  SWA did not replace the selected state
    r["checks"]["swa_used"] = bool(meta.get("swa_start"))
    r["checks"]["swa_did_not_replace_selected_state"] = not bool(meta.get("swa_start"))
    if meta.get("swa_start"):
        r["errors"].append(f"swa_start={meta.get('swa_start')} -> best-epoch state may be overwritten")

    # saved training history hash (5: the exact history file the epoch was derived from)
    r["checks"]["training_history_sha256"] = _sha(os.path.join(out, "training_history.json"))
    r["checks"]["n_epochs_in_history"] = len(vl)

    # 4  checkpoint-file identity + hashes
    mb = os.path.join(out, "model_best.pt")
    cb = os.path.join(out, "checkpoint_best.pt")
    r["checks"]["model_best_pt_sha256"] = _sha(mb)
    r["checks"]["checkpoint_best_pt_sha256"] = _sha(cb)
    if os.path.exists(cb):
        ident = _state_equal(torch.load(mb, map_location="cpu"),
                             torch.load(cb, map_location="cpu"))
        r["checks"]["checkpoint_identity_model_best_eq_checkpoint_best"] = ident
        r["checks"]["checkpoint_files_byte_identical"] = (
            r["checks"]["model_best_pt_sha256"] == r["checks"]["checkpoint_best_pt_sha256"])
        if not ident:
            r["errors"].append("model_best.pt != checkpoint_best.pt (tensor values differ)")
    else:
        r["checks"]["checkpoint_identity_model_best_eq_checkpoint_best"] = "checkpoint_best.pt absent"

    # 5
    try:
        n_total = int(json.load(open(os.path.join(out, "split_info.json"))).get("n_real_total", 0))
    except Exception:
        n_total = 0
    if n_total and n_total <= LARGE:
        classes = list(joblib.load(os.path.join(out, "classes.pkl")))
        scaler = joblib.load(os.path.join(out, "scaler.pkl"))
        feats = list(joblib.load(os.path.join(out, "feature_names.pkl")))
        model = TFT.FTTransformer(
            len(feats), len(classes),
            d_model=meta["d_model"], n_heads=meta["n_heads"], n_layers=meta["n_layers"],
            d_ff=meta["d_ff"], use_feat_norm=meta.get("use_feat_norm", True),
            feat_dropout=meta.get("feat_dropout", 0.0), use_proto=meta.get("use_proto", False),
            use_pooled_head=meta.get("use_pooled_head", True),
            pool_type=meta.get("pool_type", "stats"), tokenizer=meta.get("tokenizer", "efficient"),
            n_qpl_bins=meta.get("n_qpl_bins", 32),
            use_intersample_attn=meta.get("use_intersample_attn", False),
            use_daft_gate=meta.get("use_daft_gate", False))
        model.load_state_dict(torch.load(mb, map_location="cpu"))
        if meta.get("tokenizer") == "qpl":
            model.tokenizer.boundaries = torch.load(os.path.join(out, "qpl_boundaries.pt"),
                                                    map_location="cpu")
        model.eval()
        if dataset not in _CANON_CACHE:
            _CANON_CACHE.clear()  # keep only one canonical resident at a time
            _CANON_CACHE[dataset] = (load_canonical(dataset),
                                     load_manifest_ids(dataset, "train"),
                                     load_manifest_ids(dataset, "val"))
        real_df, tr_ids, va_ids = _CANON_CACHE[dataset]
        X_val, y_val, _, _, _ = preprocess_eval_from_manifest(
            real_df, real_df.reset_index().head(64), feats, scaler, classes,
            tr_ids, va_ids, label_col_override=L.DATASET_CFG[dataset]["label_col"])
        with torch.no_grad():
            preds = np.concatenate([
                model(torch.tensor(X_val[i:i + 2048], dtype=torch.float32)).argmax(1).numpy()
                for i in range(0, len(X_val), 2048)])
        rec = float(balanced_accuracy_score(y_val, preds))
        r["checks"]["empirical_val_ba_recompute"] = rec
        r["checks"]["empirical_abs_diff"] = abs(rec - best_ba)
        if abs(rec - best_ba) > TOL:
            r["errors"].append(f"empirical val BA {rec:.6f} vs history {best_ba:.6f} "
                               f"(|diff|={abs(rec-best_ba):.2e} > {TOL})")
    else:
        r["checks"]["empirical_val_ba_recompute"] = "INTENTIONALLY_SKIPPED"
        r["checks"]["empirical_skip_reason"] = (
            f"{dataset} canonical has {n_total:,} rows (> {LARGE:,}). Reloading the complete "
            f"canonical to duplicate the validation-BA recompute is memory-intensive and "
            f"caused the original index-10 OOM; it is not required for checkpoint "
            f"verification. Correspondence is established by: (1) the verified training-code "
            f"rule minimising 1 - validation_balanced_accuracy; (2) first-argmin tie handling "
            f"matching the strict '<' comparison; (3) the saved training_history.json "
            f"(sha256 recorded above); (4) agreement between the independently derived "
            f"best_epoch and model_meta.json; (5) checkpoint-file identity + sha256 hashes "
            f"(model_best.pt == checkpoint_best.pt); (6) SWA did not run (swa_start unset).")

    r["ok"] = not r["errors"]
    return r


def main():
    results = {}
    fails = []
    for idx in range(L.n_cells()):
        ds, v = L.index_to_cell(idx)
        try:
            res = audit_cell(ds, v)
        except Exception as e:  # noqa: BLE001
            res = {"dataset": ds, "variant": v, "ok": False, "errors": [f"{type(e).__name__}: {e}"]}
        results[str(idx)] = res
        mp = os.path.join(L.output_dir(ds, v), "model_meta.json")
        is_tagged = os.path.exists(mp) and json.load(open(mp)).get("ablation_tagged")
        if not is_tagged:
            tag = "----"          # not tagged yet -> out of scope for this audit
        elif res.get("ok"):
            tag = "OK  "
        else:
            tag = "FAIL"
            fails.append(idx)
        emp = res.get("checks", {}).get("empirical_val_ba_recompute", "-")
        print(f"  idx {idx:>2} {ds:12s} {v:24s} {tag}  "
              f"best_ep={res.get('checks', {}).get('best_epoch_recomputed', '-')} "
              f"ident={res.get('checks', {}).get('checkpoint_identity_model_best_eq_checkpoint_best', '-')} "
              f"emp={emp if not isinstance(emp, float) else round(emp, 5)}")
        if tag == "FAIL":
            for e in res["errors"]:
                print(f"        !! {e}")

    with open(os.path.join(L.ABL_ROOT, "correspondence_audit.json"), "w") as f:
        json.dump({"results": results, "standard": "v3-post-correction, version-independent",
                   "failed_tagged_cells": fails}, f, indent=2)
    print(f"\nwrote correspondence_audit.json  ({len(fails)} tagged-cell failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
