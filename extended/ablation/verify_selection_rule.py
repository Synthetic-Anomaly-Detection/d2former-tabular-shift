# -*- coding: utf-8 -*-
"""Pure-JSON (no torch) independent check of the checkpoint-selection rule for
every tagged ablation cell. Safe to run anywhere, anytime.

For each tagged cell reads training_history.json + model_meta.json and verifies:
  * every history["val_loss"] value is in [-0.5, 1.05]  (=> the field is
    1 - balanced_accuracy, NOT a cross-entropy / predictive loss);
  * best_epoch  = FIRST index of min(history["val_loss"]) + 1
                = FIRST argmax(validation balanced accuracy)   [strict-'<' tie rule]
    and equals model_meta["best_epoch"];
  * 1 - min(history["val_loss"])  equals model_meta["best_val_balanced_accuracy"];
  * (if present) model_meta["best_val_balanced_accuracy_recomputed"] -- the
    torch empirical recompute done at tagging time -- also equals it.

Writes extended/ablation/selection_rule_audit.json and prints a table.
Exit 1 on any mismatch for a tagged cell.
"""
from __future__ import annotations
import json
import os
import sys

import ablation_lib as L


def check(ds, v):
    o = L.output_dir(ds, v)
    mp = os.path.join(o, "model_meta.json")
    hp = os.path.join(o, "training_history.json")
    if not os.path.exists(mp):
        return {"tagged": False, "state": "no model_meta"}
    m = json.load(open(mp))
    if not m.get("ablation_tagged"):
        return {"tagged": False, "state": "training done, not tagged" if m.get("training_complete")
                else "training incomplete"}
    h = json.load(open(hp))
    vl = [float(x) for x in h.get("val_loss", [])]
    errs = []
    if not vl:
        errs.append("empty val_loss")
        return {"tagged": True, "ok": False, "errors": errs}
    if not all(-0.5 <= x <= 1.05 for x in vl):
        errs.append(f"val_loss range [{min(vl):.5f},{max(vl):.5f}] outside [-0.5,1.05] "
                    f"-> not 1-balanced_accuracy")
    bm = min(vl)
    ep = vl.index(bm) + 1
    bba = 1.0 - bm
    nties = sum(1 for x in vl if x == bm)
    if m.get("selection_metric") != "val_balanced_accuracy":
        errs.append(f"selection_metric={m.get('selection_metric')!r}")
    if m.get("split_source") != "manifest":
        errs.append(f"split_source={m.get('split_source')!r}")
    if m.get("best_epoch") != ep:
        errs.append(f"best_epoch meta={m.get('best_epoch')} independent={ep}")
    if m.get("best_val_balanced_accuracy") is None or abs(m["best_val_balanced_accuracy"] - bba) > 1e-9:
        errs.append(f"best_val_BA meta={m.get('best_val_balanced_accuracy')} independent={bba}")
    rec = m.get("best_val_balanced_accuracy_recomputed")
    if rec is not None and abs(rec - bba) > 1e-4:
        errs.append(f"tagging-time empirical recompute {rec} vs 1-min(val_loss) {bba}")
    return {"tagged": True, "ok": not errs, "errors": errs,
            "independent_best_epoch": ep, "meta_best_epoch": m.get("best_epoch"),
            "independent_best_val_BA": bba, "meta_best_val_BA": m.get("best_val_balanced_accuracy"),
            "val_loss_range": [min(vl), max(vl)], "n_epochs_run": len(vl),
            "n_ties_at_best": nties,
            "tagging_time_empirical_recompute": rec,
            "tagger_recorded_rule": m.get("best_epoch_selection_rule"),
            "correspondence_method": m.get("correspondence_method")}


def main():
    res, fails = {}, []
    print(f"{'idx':>3} {'dataset/variant':30s} {'state':10s} {'indep_ep':>8s} {'meta_ep':>7s} "
          f"{'indep_valBA':>11s} {'vl_range':>20s} {'ties':>5s} {'ok':>5s}")
    for i in range(L.n_cells()):
        ds, v = L.index_to_cell(i)
        r = check(ds, v)
        res[str(i)] = {"dataset": ds, "variant": v, **r}
        if r.get("tagged"):
            if not r["ok"]:
                fails.append(i)
            print(f"{i:>3} {ds+'/'+v:30s} {'TAGGED':10s} "
                  f"{str(r['independent_best_epoch']):>8s} {str(r['meta_best_epoch']):>7s} "
                  f"{r['independent_best_val_BA']:>11.5f} "
                  f"{'['+format(r['val_loss_range'][0],'.4f')+','+format(r['val_loss_range'][1],'.4f')+']':>20s} "
                  f"{r['n_ties_at_best']:>5d} {str(r['ok']):>5s}")
            for e in r.get("errors", []):
                print(f"      !! {e}")
        else:
            print(f"{i:>3} {ds+'/'+v:30s} {r['state']:10s}")

    with open(os.path.join(L.ABL_ROOT, "selection_rule_audit.json"), "w") as f:
        json.dump({"results": res, "failed_tagged_cells": fails,
                   "rule": "best_epoch = first argmin(history['val_loss']) = first "
                           "argmax(validation balanced accuracy); strict '<'; history['val_loss'] "
                           "is 1 - sklearn.balanced_accuracy_score(val_true, model(val_x).argmax(1))"},
                  f, indent=2)
    print(f"\nwrote selection_rule_audit.json  ({len(fails)} tagged-cell failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
