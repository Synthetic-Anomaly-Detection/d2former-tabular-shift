# -*- coding: utf-8 -*-
"""Assemble the Stage-2 ablation deliverable.

Outputs (all under extended/ablation/):
  ablation_results.csv                  all 6 variants x 5 datasets (30 rows)
  ablation_results_primary.csv          the 4 primary 2x2 variants only (20 rows)
  ablation_results_featnorm_controls.csv  the 2 --no_feat_norm controls (10 rows)
  ablation_results.json                 same data + provenance + run metadata

Row columns:
  dataset, variant, factor_tokenizer, factor_pooling, feat_norm_effective,
  primary_2x2, status,
  selected_val_balanced_accuracy, selected_epoch,
  trtr_balanced_accuracy,
  trts_ctgan, trts_tabddpm, trts_tabdiff, trts_tabsyn, trts_tabbyflow,
  mean_trts, worst_trts, worst_trts_generator, trtr_minus_mean_trts,
  total_param_count, trainable_param_count, param_count_source,
  checkpoint_provenance, result_provenance

Exact parameter counts come from param_counts.json (produced by
compute_param_counts.py from the instantiated nn.Module -- never from file size).
Pure stdlib; safe to run on the login node after compute_param_counts.py.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import statistics
import sys

import ablation_lib as L

GENERATORS = ["ctgan", "tabddpm", "tabdiff", "tabsyn", "tabbyflow"]
ORDER = ["base_transformer", "qpl_only", "stats_only", "full_d2former",
         "featnorm_ctrl_cls_only", "featnorm_ctrl_stats"]
PRIMARY = ["base_transformer", "qpl_only", "stats_only", "full_d2former"]
CONTROLS = ["featnorm_ctrl_cls_only", "featnorm_ctrl_stats"]

COLS = ["dataset", "variant", "factor_tokenizer", "factor_pooling",
        "feat_norm_effective", "primary_2x2", "status",
        "selected_val_balanced_accuracy", "selected_epoch",
        "trtr_balanced_accuracy"] + [f"trts_{g}" for g in GENERATORS] + \
       ["mean_trts", "worst_trts", "worst_trts_generator", "trtr_minus_mean_trts",
        "total_param_count", "trainable_param_count", "param_count_source",
        "checkpoint_provenance", "result_provenance"]


def _sha(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def _read_summary(path):
    if not os.path.exists(path):
        return None
    ba = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            ba[r["generator"]] = float(r["balanced_accuracy"])
    return ba


def _load_param_counts():
    p = os.path.join(L.ABL_ROOT, "param_counts.json")
    if os.path.exists(p):
        return json.load(open(p)).get("counts", {})
    return {}


def _row(dataset, variant, pcounts):
    spec = L.VARIANT_SPEC[variant]
    out = {c: "" for c in COLS}
    out.update({
        "dataset": dataset, "variant": variant,
        "factor_tokenizer": spec["factor_tokenizer"],
        "factor_pooling": spec["factor_pooling"],
        "feat_norm_effective": spec["feat_norm_effective"],
        "primary_2x2": spec["primary_2x2"], "status": "PENDING",
    })

    if variant == "full_d2former":
        prov_p = os.path.join(L.ABL_ROOT, "full_d2former", dataset, "provenance.json")
        summ_p = os.path.join(L.existing_full_eval_dir(dataset), "final_eval_summary.csv")
        if os.path.exists(prov_p):
            prov = json.load(open(prov_p))
            out["selected_val_balanced_accuracy"] = prov.get("best_val_balanced_accuracy", "")
            out["selected_epoch"] = prov.get("best_epoch", "")
            out["checkpoint_provenance"] = (
                f"{prov['reused_output_dir']}/model_best.pt "
                f"sha256:{prov.get('sha256', {}).get('model_best.pt', '?')[:16]} (REUSED seed-42)")
    else:
        model_dir = L.output_dir(dataset, variant)
        meta_p = os.path.join(model_dir, "model_meta.json")
        summ_p = os.path.join(L.eval_dir(dataset, variant), "final_eval_summary.csv")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        out["selected_val_balanced_accuracy"] = meta.get("best_val_balanced_accuracy", "")
        out["selected_epoch"] = meta.get("best_epoch", "")
        ck = os.path.join(model_dir, "model_best.pt")
        out["checkpoint_provenance"] = (
            f"{ck} sha256:{_sha(ck)}" if os.path.exists(ck) else "(not trained)")

    # exact parameter counts -- always from an instantiated nn.Module, never file size.
    # Preferred: param_counts.json (compute_param_counts.py: total + trainable + buffers,
    # cross-checked against the checkpoint state_dict). Interim fallback: the count the
    # post-training tagger recorded via sum(p.numel() ...) on the same module.
    pc = pcounts.get(dataset, {}).get(variant)
    if pc:
        out["total_param_count"] = pc["total_param_count"]
        out["trainable_param_count"] = pc["trainable_param_count"]
        out["param_count_source"] = "instantiated_module(param_counts.json)"
    elif variant != "full_d2former":
        mp = os.path.join(L.output_dir(dataset, variant), "model_meta.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            if m.get("trainable_param_count"):
                out["trainable_param_count"] = m["trainable_param_count"]
                out["param_count_source"] = "instantiated_module(tagger, trainable only)"
    if not out["param_count_source"]:
        out["param_count_source"] = "pending(compute_param_counts.py)"

    ba = _read_summary(summ_p)
    if ba:
        out["result_provenance"] = f"{summ_p} sha256:{_sha(summ_p)}"
        out["trtr_balanced_accuracy"] = ba.get("REAL_TEST_30", "")
        trts = {g: ba[g] for g in GENERATORS if g in ba}
        for g, val in trts.items():
            out[f"trts_{g}"] = val
        if trts:
            out["mean_trts"] = statistics.fmean(trts.values())
            wg = min(trts, key=trts.get)
            out["worst_trts"] = trts[wg]
            out["worst_trts_generator"] = wg
            if out["trtr_balanced_accuracy"] != "":
                out["trtr_minus_mean_trts"] = out["trtr_balanced_accuracy"] - out["mean_trts"]
        out["status"] = "COMPLETE" if (out["trtr_balanced_accuracy"] != "" and trts) else "PARTIAL"
    return out


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


def main():
    pcounts = _load_param_counts()
    rows = [_row(ds, v, pcounts) for ds in L.DATASETS for v in ORDER]

    _write_csv(os.path.join(L.ABL_ROOT, "ablation_results.csv"), rows)
    _write_csv(os.path.join(L.ABL_ROOT, "ablation_results_primary.csv"),
               [r for r in rows if r["variant"] in PRIMARY])
    _write_csv(os.path.join(L.ABL_ROOT, "ablation_results_featnorm_controls.csv"),
               [r for r in rows if r["variant"] in CONTROLS])
    with open(os.path.join(L.ABL_ROOT, "ablation_results.json"), "w") as f:
        json.dump({"rows": rows,
                   "primary_2x2_variants": PRIMARY,
                   "featnorm_control_variants": CONTROLS,
                   "note": "Stage-2 D2Former standardized ablation. full_d2former rows "
                           "reuse the committed seed-42 standardized checkpoints "
                           "(full_d2former/<ds>/provenance.json). CICDDoS2019 x CTGAN "
                           "unavailable (missing classes). Parameter counts are exact, "
                           "from the instantiated nn.Module (param_counts.json). NOT "
                           "merged with final_eval_canonical_best.csv."}, f, indent=2)

    done = sum(1 for r in rows if r["status"] == "COMPLETE")
    print(f"{done}/{len(rows)} cells COMPLETE")
    for r in rows:
        print(f"  {r['dataset']:12s} {r['variant']:24s} {r['status']:9s} "
              f"valBA={str(r['selected_val_balanced_accuracy'])[:8]:8s} "
              f"TRTR={str(r['trtr_balanced_accuracy'])[:8]:8s} "
              f"meanTRTS={str(r['mean_trts'])[:8]:8s} "
              f"worst={str(r['worst_trts'])[:6]:6s}({r['worst_trts_generator']}) "
              f"params(total/train)={r['total_param_count']}/{r['trainable_param_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
