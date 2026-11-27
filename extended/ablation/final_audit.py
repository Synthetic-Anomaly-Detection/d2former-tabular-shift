# -*- coding: utf-8 -*-
"""Comprehensive Stage-2 close-out audit (safeguard 7).

Confirms:
  * all 25 new dataset x variant cells are tagged, evaluated, and COMPLETE
    (or explicitly FAILED and then NOT evaluated -- never a failed/incomplete
    cell with an evaluation);
  * index 10 (CICDDoS2019 / base_transformer) is tagged with
    correspondence_method recording the CICDDoS2019 empirical-recompute skip,
    and has a completed evaluation;
  * the 5 reused full_d2former cells are provenance-verified;
  * correspondence_audit.json has zero failures;
  * ablation_results.csv contains all 30 dataset x variant rows;
  * no ablation output path overlaps any standardized production result tree.

Exit 1 on any failure. Pure stdlib.
"""
from __future__ import annotations
import csv
import json
import os
import sys

import ablation_lib as L

PROD_TREES = []
for _ds in L.DATASETS:
    PROD_TREES.append(os.path.realpath(L.existing_full_output_dir(_ds)))
    PROD_TREES.append(os.path.realpath(L.existing_full_eval_dir(_ds)))
    for _fam in ("MLP", "TabTransformer", "FT-Transformer"):
        PROD_TREES.append(os.path.realpath(os.path.join(
            L.REPO, "core", _ds, "Detector", _fam, "output_ft_transformer_standardized")))


def main():
    errs, warns = [], []
    abl_real = os.path.realpath(L.ABL_ROOT)

    # 1. path isolation
    for t in PROD_TREES:
        if t.startswith(abl_real + os.sep) or abl_real.startswith(t + os.sep):
            errs.append(f"ablation root overlaps production tree {t}")
    for idx in range(L.n_cells()):
        ds, v = L.index_to_cell(idx)
        for p in (L.output_dir(ds, v), L.eval_dir(ds, v)):
            pr = os.path.realpath(p)
            if not pr.startswith(abl_real + os.sep):
                errs.append(f"cell path escapes ablation root: {pr}")
            for t in PROD_TREES:
                if pr == t or pr.startswith(t + os.sep):
                    errs.append(f"cell path {pr} collides with production {t}")

    # 2. per new cell: tagged + evaluated + complete, or failed-and-not-evaluated
    for idx in range(L.n_cells()):
        ds, v = L.index_to_cell(idx)
        mp = os.path.join(L.output_dir(ds, v), "model_meta.json")
        ev = os.path.join(L.eval_dir(ds, v), "final_eval_summary.csv")
        meta = json.load(open(mp)) if os.path.exists(mp) else {}
        tagged = bool(meta.get("ablation_tagged"))
        complete_train = bool(meta.get("training_complete"))
        has_eval = os.path.exists(ev)
        if tagged and complete_train and has_eval:
            continue
        if not complete_train or not tagged:
            if has_eval:
                errs.append(f"idx {idx} {ds}/{v}: incomplete/untagged BUT has an evaluation")
            else:
                errs.append(f"idx {idx} {ds}/{v}: not COMPLETE "
                            f"(training_complete={complete_train}, tagged={tagged}, eval={has_eval})")
        elif not has_eval:
            errs.append(f"idx {idx} {ds}/{v}: tagged but no evaluation")

    # 3. index 10 specifics
    m10p = os.path.join(L.output_dir("CICDDoS2019", "base_transformer"), "model_meta.json")
    if os.path.exists(m10p):
        m10 = json.load(open(m10p))
        if not m10.get("ablation_tagged"):
            errs.append("idx 10: not tagged after recovery")
        cm = m10.get("correspondence_method", "")
        if "skipped" not in cm.lower():
            errs.append(f"idx 10: correspondence_method does not record the empirical skip: {cm!r}")
        else:
            print(f"[idx10] correspondence_method = {cm!r}")
        if not os.path.exists(os.path.join(L.eval_dir("CICDDoS2019", "base_transformer"),
                                           "final_eval_summary.csv")):
            errs.append("idx 10: no evaluation after recovery")
    else:
        errs.append("idx 10: model_meta.json missing")

    # 4. reused full_d2former provenance
    for ds in L.DATASETS:
        p = os.path.join(L.ABL_ROOT, "full_d2former", ds, "provenance.json")
        if not os.path.exists(p):
            errs.append(f"full_d2former/{ds}: provenance.json missing")
        elif not json.load(open(p)).get("verified_ok"):
            errs.append(f"full_d2former/{ds}: provenance verified_ok is false")

    # 5. correspondence audit
    cap = os.path.join(L.ABL_ROOT, "correspondence_audit.json")
    if not os.path.exists(cap):
        errs.append("correspondence_audit.json missing (run verify_correspondence.py)")
    else:
        f = json.load(open(cap)).get("failed_tagged_cells", [])
        if f:
            errs.append(f"correspondence_audit: failed tagged cells {f}")

    # 6. 30-row result table
    rp = os.path.join(L.ABL_ROOT, "ablation_results.csv")
    if not os.path.exists(rp):
        errs.append("ablation_results.csv missing")
    else:
        rows = list(csv.DictReader(open(rp)))
        if len(rows) != 30:
            errs.append(f"ablation_results.csv has {len(rows)} rows, expected 30")
        pend = [f"{r['dataset']}/{r['variant']}" for r in rows if r["status"] != "COMPLETE"]
        if pend:
            errs.append(f"ablation_results.csv non-COMPLETE rows: {pend}")

    # 7. code provenance present
    for f in ("code_provenance/code_provenance.json", "code_provenance/SHA256SUMS",
              "code_provenance/PROVENANCE.md",
              "code_provenance/tag_variant_meta.frozen.FINAL-v3.2.py",
              "code_provenance/tag_variant_meta.reconstructed.v2-cells0-9.py",
              "selection_rule_audit.json", "correspondence_audit.json"):
        if not os.path.exists(os.path.join(L.ABL_ROOT, f)):
            errs.append(f"missing provenance artefact {f}")

    print("\n=== FINAL AUDIT ===")
    if warns:
        for w in warns:
            print(f"  WARN: {w}")
    if errs:
        print("FAIL:")
        for e in errs:
            print(f"  !! {e}")
        return 1
    print("PASS: all 25 new cells tagged+evaluated+COMPLETE; idx 10 recovered with "
          "recorded CIC empirical-skip; 5 reused cells verified; correspondence audit "
          "clean; 30-row table; paths isolated from production; code provenance recorded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
