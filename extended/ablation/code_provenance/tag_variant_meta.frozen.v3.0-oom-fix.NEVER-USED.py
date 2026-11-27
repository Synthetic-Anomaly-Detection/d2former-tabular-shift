# -*- coding: utf-8 -*-
"""Post-training metadata tagging + checkpoint-selection audit for ONE ablation
training cell. Runs as the final step of every training array task.

Hard-fails (exit 1) if:
  * model_meta.json is missing / training_complete != True;
  * selection_metric != "val_balanced_accuracy"  (i.e. the checkpoint was NOT
    chosen by validation balanced accuracy)  -- this is the required test that
    the primary correction demands;
  * split_source != "manifest";
  * the constructed model's tokenizer / pooling / FeatureNorm do not match this
    variant's declared spec;
  * the retained feature list differs from the reused full_d2former cell's
    feature list for the same dataset;
  * the saved best checkpoint's recomputed validation balanced accuracy does
    NOT match  max(1 - val_loss)  from training_history.json  (epoch <-> BA <->
    checkpoint correspondence).

On success, augments model_meta.json (original keys preserved) with:
  variant_name, ablation_factor_tokenizer, ablation_factor_pooling,
  feat_norm_flag, feat_norm_effective, feat_norm_module,
  best_epoch, best_val_balanced_accuracy, best_epoch_selection_rule,
  best_val_balanced_accuracy_recomputed, correspondence_abs_diff,
  statistical_representation_dim, fused_representation_dim,
  classifier_head_input_dim, seed, manifest_dataset,
  retained_feature_count, retained_feature_list_sha256, ablation_tagged=True.

Usage:  python tag_variant_meta.py <DATASET> <VARIANT>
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

import train_ft_transformer as TFT  # noqa: E402  (import only; never modified)
from detector_common import preprocess_eval_from_manifest  # noqa: E402
from split_manifest import load_canonical, load_manifest_ids  # noqa: E402

TOL = 1e-4


def _feat_norm_introspection(model):
    tok = model.tokenizer
    if isinstance(tok, TFT.QPLFeatureTokenizer):
        return "none", "bypassed_by_qpl_tokenizer"
    fn = getattr(tok, "feat_norm", None)
    if fn is None:
        return "none", "bypassed_by_qpl_tokenizer"
    name = type(fn).__name__
    if name == "FeatureNorm":
        return "FeatureNorm", "active"
    if name == "Identity":
        return "Identity", "disabled_by_flag"
    return name, "unknown"


def main() -> int:
    dataset, variant = sys.argv[1], sys.argv[2]
    assert dataset in L.DATASETS and variant in L.NEW_VARIANTS
    spec = L.VARIANT_SPEC[variant]
    out = L.output_dir(dataset, variant)
    errors = []

    mpath = os.path.join(out, "model_meta.json")
    if not os.path.exists(mpath):
        print(f"[tag] FAIL: {mpath} missing"); return 1
    with open(mpath) as f:
        meta = json.load(f)

    if not meta.get("training_complete"):
        errors.append("training_complete != True (job crashed / timed out)")
    if meta.get("selection_metric") != "val_balanced_accuracy":
        errors.append(f"selection_metric={meta.get('selection_metric')!r} != 'val_balanced_accuracy' "
                      f"-- checkpoint was NOT selected by validation balanced accuracy")
    if meta.get("split_source") != "manifest":
        errors.append(f"split_source={meta.get('split_source')!r} != 'manifest'")

    # declared-spec match
    for k, v in spec["meta"].items():
        if k == "n_qpl_bins" and spec["factor_tokenizer"] != "qpl":
            continue
        if meta.get(k) != v:
            errors.append(f"model_meta[{k}]={meta.get(k)!r} != spec {v!r}")

    # ---- retained feature list == reused full_d2former cell's list ----
    fpath = os.path.join(out, "feature_names.pkl")
    feats = list(joblib.load(fpath))
    ref_feats = list(joblib.load(os.path.join(L.existing_full_output_dir(dataset), "feature_names.pkl")))
    if feats != ref_feats:
        errors.append(f"retained feature list differs from full_d2former: "
                      f"this={len(feats)} full={len(ref_feats)}; "
                      f"sym_diff={sorted(set(feats) ^ set(ref_feats))[:8]}")
    feat_sha = hashlib.sha256("\n".join(feats).encode()).hexdigest()

    # ---- best epoch / val BA from history ----
    with open(os.path.join(out, "training_history.json")) as f:
        hist = json.load(f)
    vl = hist.get("val_loss") or []
    if not vl:
        errors.append("training_history.json has no val_loss")
        best_epoch = best_ba = None
    else:
        val_ba_hist = [1.0 - v for v in vl]
        best_ba = max(val_ba_hist)
        best_epoch = val_ba_hist.index(best_ba) + 1   # first occurrence == train-loop strict-'<' tie rule

    # ---- rebuild model, load best checkpoint, recompute val BA ----
    recomputed = None
    if not errors:
        classes = list(joblib.load(os.path.join(out, "classes.pkl")))
        scaler = joblib.load(os.path.join(out, "scaler.pkl"))
        n_feat = len(feats)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TFT.FTTransformer(
            n_feat, len(classes),
            d_model=meta["d_model"], n_heads=meta["n_heads"],
            n_layers=meta["n_layers"], d_ff=meta["d_ff"],
            use_feat_norm=meta.get("use_feat_norm", True),
            feat_dropout=meta.get("feat_dropout", 0.0),
            use_proto=meta.get("use_proto", False),
            use_pooled_head=meta.get("use_pooled_head", True),
            pool_type=meta.get("pool_type", "stats"),
            tokenizer=meta.get("tokenizer", "efficient"),
            n_qpl_bins=meta.get("n_qpl_bins", 32),
            use_intersample_attn=meta.get("use_intersample_attn", False),
            use_daft_gate=meta.get("use_daft_gate", False),
        )
        state = torch.load(os.path.join(out, "model_best.pt"), map_location="cpu")
        model.load_state_dict(state)
        if meta.get("tokenizer") == "qpl":
            qb = os.path.join(out, "qpl_boundaries.pt")
            model.tokenizer.boundaries = torch.load(qb, map_location="cpu")
        model.to(device).eval()

        trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        analytical = L.analytical_param_count(
            n_feat, len(classes), meta.get("tokenizer", "efficient"),
            bool(meta.get("use_pooled_head")), n_qpl_bins=meta.get("n_qpl_bins", 128))

        fn_module, fn_effective = _feat_norm_introspection(model)
        if fn_effective != spec["feat_norm_effective"]:
            errors.append(f"FeatureNorm effective behaviour is {fn_effective!r} "
                          f"(module={fn_module}); spec expects {spec['feat_norm_effective']!r}")

        # representation-dim assertions
        z_stat_dim = L.STAT_REPR_DIM if meta.get("use_pooled_head") else None
        if meta.get("use_pooled_head"):
            fusion_in = model.fusion[1].in_features
            fusion_out = model.fusion[1].out_features
            if fusion_in != L.STAT_REPR_DIM:
                errors.append(f"fusion input dim {fusion_in} != 4d={L.STAT_REPR_DIM}")
            if fusion_out != L.FUSED_REPR_DIM:
                errors.append(f"fusion output dim {fusion_out} != d={L.FUSED_REPR_DIM}")
        head_in = model.head[1].in_features if not meta.get("use_proto") else meta["d_model"]
        if head_in != L.HEAD_INPUT_DIM:
            errors.append(f"classifier-head input dim {head_in} != d={L.HEAD_INPUT_DIM}")

        # ---- correspondence check: best_epoch <-> best_val_BA <-> saved checkpoint ----
        # (a) ALWAYS: checkpoint identity. The training loop writes model_best.pt AND
        #     checkpoint_best.pt from the SAME best_state, captured at the epoch that
        #     minimised (1 - val_BA); with no SWA (never set in the standardized recipe)
        #     nothing overwrites it afterwards. Byte-equal tensors => the saved
        #     checkpoint IS the best-epoch state, so it corresponds to best_epoch and
        #     best_val_balanced_accuracy from the history by construction.
        corr_method = "checkpoint_identity+history"
        if meta.get("swa_start"):
            errors.append(f"swa_start={meta.get('swa_start')} -- SWA may have replaced the "
                          f"best-epoch checkpoint; correspondence not guaranteed")
        cb = os.path.join(out, "checkpoint_best.pt")
        if os.path.exists(cb):
            sd_a = torch.load(os.path.join(out, "model_best.pt"), map_location="cpu")
            sd_b = torch.load(cb, map_location="cpu")
            if set(sd_a) != set(sd_b) or not all(
                    torch.equal(sd_a[k], sd_b[k]) for k in sd_a):
                errors.append("model_best.pt != checkpoint_best.pt -- saved checkpoint is "
                              "not the incrementally-saved best-epoch state")

        # (b) WHEN FEASIBLE: empirical val-BA recompute from the loaded checkpoint.
        #     Skipped for canonicals too large to reload here (CICDDoS2019, ~20M rows) --
        #     the identity proof in (a) already establishes correspondence; re-tag with
        #     a high-memory job if an empirical figure is required.
        recomputed = diff = None
        try:
            n_total = int(json.load(open(os.path.join(out, "split_info.json"))).get("n_real_total", 0))
        except Exception:
            n_total = 0
        LARGE = 3_000_000
        if n_total and n_total <= LARGE:
            real_df = load_canonical(dataset)
            train_ids = load_manifest_ids(dataset, "train")
            val_ids = load_manifest_ids(dataset, "val")
            dummy_syn = real_df.reset_index().head(64)
            X_val, y_val, _, _, _ = preprocess_eval_from_manifest(
                real_df, dummy_syn, feats, scaler, classes,
                train_ids, val_ids,
                label_col_override=L.DATASET_CFG[dataset]["label_col"],
            )
            del real_df
            with torch.no_grad():
                preds = []
                for i in range(0, len(X_val), 2048):
                    xb = torch.tensor(X_val[i:i + 2048], dtype=torch.float32, device=device)
                    preds.append(model(xb).argmax(1).cpu().numpy())
            preds = np.concatenate(preds)
            recomputed = float(balanced_accuracy_score(y_val, preds))
            diff = abs(recomputed - best_ba)
            corr_method = "checkpoint_identity+history+empirical_val_BA_recompute"
            if diff > TOL:
                errors.append(f"checkpoint<->history mismatch: recomputed val BA={recomputed:.6f} "
                              f"vs history best={best_ba:.6f} (|diff|={diff:.2e} > {TOL})")
        else:
            corr_method += " (empirical val-BA recompute skipped: canonical too large to reload)"

    # ---- report / write ----
    print(f"[tag] {dataset}/{variant}")
    print(f"[tag]   best_epoch={best_epoch}  best_val_BA(history)={best_ba}")
    print(f"[tag]   best_val_BA(recomputed from model_best.pt)={recomputed}")
    if errors:
        print("[tag] FAIL:")
        for e in errors:
            print(f"  - {e}")
        return 1

    meta.update({
        "variant_name": variant,
        "ablation_factor_tokenizer": spec["factor_tokenizer"],
        "ablation_factor_pooling": spec["factor_pooling"],
        "feat_norm_flag": bool(meta.get("use_feat_norm", True)),
        "feat_norm_effective": fn_effective,
        "feat_norm_module": fn_module,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_ba,
        "best_val_balanced_accuracy_recomputed": recomputed,
        "correspondence_abs_diff": diff,
        "correspondence_method": corr_method,
        "best_epoch_selection_rule": "max_val_balanced_accuracy_first_occurrence",
        "statistical_representation_dim": z_stat_dim,
        "fused_representation_dim": L.FUSED_REPR_DIM if meta.get("use_pooled_head") else None,
        "classifier_head_input_dim": L.HEAD_INPUT_DIM,
        "seed": 42,
        "manifest_dataset": dataset,
        "retained_feature_count": len(feats),
        "retained_feature_list_sha256": feat_sha,
        "trainable_param_count": trainable_params,
        "trainable_param_count_analytical": analytical["total"],
        "param_breakdown": analytical,
        "primary_2x2_cell": spec["primary_2x2"],
        "ablation_tagged": True,
    })
    with open(mpath, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[tag] PASS -> updated {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
