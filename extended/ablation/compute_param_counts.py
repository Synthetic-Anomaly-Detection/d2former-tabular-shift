# -*- coding: utf-8 -*-
"""Exact total + trainable parameter counts for EVERY instantiated
dataset x variant model (all 6 variants x 5 datasets).

Counts come from the actual nn.Module built with each run's saved config -- NOT
estimated from checkpoint file size. Three independent figures are recorded and
cross-checked:
  * trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
  * total      = trainable + sum(b.numel() for b in model.buffers())
  * ckpt_state = sum(t.numel() for t in torch.load(model_best.pt).values())

Writes extended/ablation/param_counts.json. Runs in a GPU/CPU job
(imports torch). Cells that are not trained yet are skipped and reported.
"""
from __future__ import annotations
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_lib as L  # noqa: E402

sys.path.insert(0, L.SHARED_SRC)
import torch  # noqa: E402
import joblib  # noqa: E402
import train_ft_transformer as TFT  # noqa: E402

ORDER = ["base_transformer", "qpl_only", "stats_only", "full_d2former",
         "featnorm_ctrl_cls_only", "featnorm_ctrl_stats"]


def _model_dir(dataset, variant):
    if variant == "full_d2former":
        return L.existing_full_output_dir(dataset)
    return L.output_dir(dataset, variant)


def _build_from_meta(meta, n_feat, n_classes):
    return TFT.FTTransformer(
        n_feat, n_classes,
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


def _submodule_counts(model):
    out = {}
    for name, mod in model.named_children():
        out[name] = int(sum(p.numel() for p in mod.parameters()))
    return out


def main():
    result = {}
    skipped = []
    for ds in L.DATASETS:
        result[ds] = {}
        for v in ORDER:
            md = _model_dir(ds, v)
            mp = os.path.join(md, "model_meta.json")
            fp = os.path.join(md, "feature_names.pkl")
            ckpt = os.path.join(md, "model_best.pt")
            if not (os.path.exists(mp) and os.path.exists(fp)):
                skipped.append(f"{ds}/{v}")
                continue
            meta = json.load(open(mp))
            feats = list(joblib.load(fp))
            n_classes = L.DATASET_CFG[ds]["n_classes"]
            model = _build_from_meta(meta, len(feats), n_classes)

            trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            buffers = int(sum(b.numel() for b in model.buffers()))
            total = trainable + buffers

            ckpt_state = None
            if os.path.exists(ckpt):
                sd = torch.load(ckpt, map_location="cpu")
                ckpt_state = int(sum(t.numel() for t in sd.values()))

            rec = {
                "trainable_param_count": trainable,
                "buffer_element_count": buffers,
                "total_param_count": total,
                "checkpoint_state_dict_element_count": ckpt_state,
                "submodule_param_counts": _submodule_counts(model),
                "n_features": len(feats),
                "n_classes": n_classes,
                "tokenizer": meta.get("tokenizer"),
                "use_pooled_head": bool(meta.get("use_pooled_head")),
                "use_feat_norm": bool(meta.get("use_feat_norm", True)),
                "analytical_total": L.analytical_param_count(
                    len(feats), n_classes, meta.get("tokenizer", "efficient"),
                    bool(meta.get("use_pooled_head")), n_qpl_bins=meta.get("n_qpl_bins", 128))["total"],
            }
            # cross-checks
            rec["matches_analytical_within_0.5pct"] = (
                abs(rec["total_param_count"] - rec["analytical_total"])
                <= 0.005 * rec["analytical_total"])
            if ckpt_state is not None:
                rec["checkpoint_matches_module"] = (ckpt_state == total)
            result[ds][v] = rec
            flag = "" if rec.get("checkpoint_matches_module", True) else "  <-- CKPT MISMATCH"
            print(f"{ds:12s} {v:24s} trainable={trainable:>11,} total={total:>11,} "
                  f"ckpt_state={ckpt_state}{flag}")

    out = os.path.join(L.ABL_ROOT, "param_counts.json")
    with open(out, "w") as f:
        json.dump({"counts": result, "skipped_not_trained": skipped}, f, indent=2)
    print(f"\nwrote {out}   (skipped, not trained: {skipped or 'none'})")

    bad = [f"{ds}/{v}" for ds in result for v, r in result[ds].items()
           if not r.get("matches_analytical_within_0.5pct")
           or not r.get("checkpoint_matches_module", True)]
    if bad:
        print("CROSS-CHECK FAILURES:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
