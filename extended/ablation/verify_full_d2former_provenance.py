# -*- coding: utf-8 -*-
"""Verify + snapshot the five reused seed-42 full-D2Former standardized
checkpoints (variant `full_d2former`, the QPL + statistical-aggregation-with-
fusion cell).

For each dataset this:
  * confirms model_meta.json matches the full_d2former variant spec
    (tokenizer=qpl, n_qpl_bins=128, use_pooled_head=True, pool_type=stats,
     use_feat_norm=True, selection_metric=val_balanced_accuracy,
     split_source=manifest, training_complete=True);
  * confirms the required artefacts exist (model_best.pt, qpl_boundaries.pt,
     thresholds.npy, scaler.pkl, feature_names.pkl, classes.pkl,
     training_history.json, final_eval/final_eval_summary.csv);
  * records SHA-256 of every artefact + the best epoch derived from the
     training history (max val balanced accuracy, first occurrence);
  * writes  extended/ablation/full_d2former/<DS>/provenance.json

Run before Stage-2 collection. Read-only w.r.t. the existing outputs.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys

import ablation_lib as L

ARTEFACTS = ["model_best.pt", "model.pt", "checkpoint_best.pt", "qpl_boundaries.pt",
             "thresholds.npy", "scaler.pkl", "feature_names.pkl", "classes.pkl",
             "model_meta.json", "split_info.json", "training_history.json"]
REQUIRED = ["model_best.pt", "qpl_boundaries.pt", "thresholds.npy", "scaler.pkl",
            "feature_names.pkl", "classes.pkl", "model_meta.json",
            "training_history.json"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def best_epoch_from_history(hist_path: str):
    with open(hist_path) as f:
        hist = json.load(f)
    vl = hist.get("val_loss") or []
    if not vl:
        return None, None, "no val_loss in history"
    # history stores val_loss = 1 - val_balanced_accuracy  (train loop line ~1032)
    val_ba = [1.0 - v for v in vl]
    best = max(val_ba)
    epoch = val_ba.index(best) + 1          # 1-indexed, first occurrence == train-loop tie rule
    return epoch, best, None


def main() -> int:
    spec = L.VARIANT_SPEC["full_d2former"]["meta"]
    all_ok = True
    for ds in L.DATASETS:
        out = L.existing_full_output_dir(ds)
        ev = L.existing_full_eval_dir(ds)
        errs = []
        present = {a: os.path.join(out, a) for a in ARTEFACTS if os.path.exists(os.path.join(out, a))}
        for r in REQUIRED:
            if r not in present:
                errs.append(f"missing required artefact {r}")
        summ = os.path.join(ev, "final_eval_summary.csv")
        if not os.path.exists(summ):
            errs.append(f"missing {summ}")

        meta = {}
        mpath = os.path.join(out, "model_meta.json")
        if os.path.exists(mpath):
            with open(mpath) as f:
                meta = json.load(f)
            for k, v in spec.items():
                if meta.get(k) != v:
                    errs.append(f"model_meta[{k}]={meta.get(k)!r} expected {v!r}")
            if meta.get("selection_metric") != "val_balanced_accuracy":
                errs.append(f"selection_metric={meta.get('selection_metric')!r}")
            if meta.get("split_source") != "manifest":
                errs.append(f"split_source={meta.get('split_source')!r}")
            if not meta.get("training_complete"):
                errs.append("training_complete is not True")
            if int(meta.get("n_classes", -1)) != L.DATASET_CFG[ds]["n_classes"]:
                errs.append(f"n_classes={meta.get('n_classes')} != {L.DATASET_CFG[ds]['n_classes']}")

        be = bba = None
        hp = os.path.join(out, "training_history.json")
        if os.path.exists(hp):
            be, bba, herr = best_epoch_from_history(hp)
            if herr:
                errs.append(herr)

        hashes = {a: sha256(p) for a, p in sorted(present.items())}
        prov = {
            "dataset": ds,
            "variant": "full_d2former",
            "factor_tokenizer": "qpl",
            "factor_pooling": "stats_fusion",
            "feat_norm_effective": "bypassed_by_qpl_tokenizer",
            "reused_output_dir": out,
            "reused_eval_dir": ev,
            "model_meta": meta,
            "best_epoch": be,
            "best_val_balanced_accuracy": bba,
            "best_epoch_selection_rule": "max_val_balanced_accuracy_first_occurrence",
            "statistical_representation_dim": L.STAT_REPR_DIM,
            "fused_representation_dim": L.FUSED_REPR_DIM,
            "classifier_head_input_dim": L.HEAD_INPUT_DIM,
            "sha256": hashes,
            "verified_ok": not errs,
            "errors": errs,
        }
        pdir = os.path.join(L.ABL_ROOT, "full_d2former", ds)
        os.makedirs(pdir, exist_ok=True)
        with open(os.path.join(pdir, "provenance.json"), "w") as f:
            json.dump(prov, f, indent=2)

        tag = "OK " if not errs else "FAIL"
        print(f"[{tag}] {ds}: best_epoch={be} best_val_BA={bba} "
              f"n_artefacts={len(hashes)}  -> {os.path.join(pdir, 'provenance.json')}")
        for e in errs:
            print(f"        - {e}")
        all_ok &= not errs
    print("\nALL FIVE REUSED CHECKPOINTS VERIFIED" if all_ok else "\nVERIFICATION FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
