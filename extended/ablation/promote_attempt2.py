# -*- coding: utf-8 -*-
"""Promote a successful attempt-2 retrain to the canonical cell result.

Runs as the LAST step of run_retrain_cell.sbatch, only reached if train -> tag ->
guard -> eval all succeeded (set -e). Never call this manually on a partial run.

Steps:
  1. hard-verify attempt2/output/model_meta.json has training_complete == True and
     ablation_tagged == True, and attempt2/final_eval/final_eval_summary.csv has
     REAL_TEST_30 + every valid generator;
  2. if <variant>/<dataset>/attempt1_timeout/ does not exist yet, move the
     canonical output/ (+ logs/, + final_eval/ if any) into it -- preserving the
     original timed-out evidence untouched, ONCE;
  3. copy attempt2/output/* -> canonical output/ and attempt2/final_eval/* ->
     canonical final_eval/  (attempt2/ is kept as-is);
  4. write <variant>/<dataset>/promotion_manifest.json with the retrain job id,
     resolved training argv, and SHA-256 of every checkpoint / history / config /
     result / script involved.

Usage:  ABLATION_ATTEMPT_DIR=attempt2 python promote_attempt2.py <DATASET> <VARIANT> <RETRAIN_JOB_ID>
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import shutil
import sys
import time

import ablation_lib as L

GENS = ["ctgan", "tabddpm", "tabdiff", "tabsyn", "tabbyflow"]


def sha(p):
    if not os.path.isfile(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha_tree(d):
    out = {}
    if not os.path.isdir(d):
        return out
    for root, _, files in os.walk(d):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            out[os.path.relpath(p, d)] = sha(p)
    return out


def main():
    dataset, variant, job_id = sys.argv[1], sys.argv[2], sys.argv[3]
    assert os.environ.get("ABLATION_ATTEMPT_DIR") == "attempt2", "run with ABLATION_ATTEMPT_DIR=attempt2"
    a2_out = L.output_dir(dataset, variant)          # .../attempt2/output
    a2_eval = L.eval_dir(dataset, variant)           # .../attempt2/final_eval
    a2_logs = L.log_dir(dataset, variant)            # .../attempt2/logs
    canon_out = L.canonical_output_dir(dataset, variant)
    canon_eval = L.canonical_eval_dir(dataset, variant)
    cell_base = os.path.join(L.ABL_ROOT, variant, dataset)
    a1_dir = os.path.join(cell_base, "attempt1_timeout")

    # ---- 1. verify attempt 2 is a fully successful cell ----
    m = json.load(open(os.path.join(a2_out, "model_meta.json")))
    assert m.get("training_complete") is True, "attempt2 training_complete != True"
    assert m.get("ablation_tagged") is True, "attempt2 not tagged"
    assert m.get("selection_metric") == "val_balanced_accuracy"
    summ = os.path.join(a2_eval, "final_eval_summary.csv")
    gens_present = {r["generator"] for r in csv.DictReader(open(summ))}
    assert "REAL_TEST_30" in gens_present, "attempt2 eval missing REAL_TEST_30"
    valid = set(GENS) - ({"ctgan"} if dataset == "CICDDoS2019" else set())
    missing = valid - {g.lower() for g in gens_present}
    assert not missing, f"attempt2 eval missing generators {missing}"

    # ---- 2. preserve the timed-out attempt-1 evidence, ONCE ----
    archived_now = False
    if not os.path.isdir(a1_dir):
        os.makedirs(a1_dir, exist_ok=True)
        for sub in ("output", "logs", "final_eval"):
            src = os.path.join(cell_base, sub)
            if os.path.isdir(src):
                shutil.move(src, os.path.join(a1_dir, sub))
        with open(os.path.join(a1_dir, "NOTES.md"), "w") as f:
            f.write(f"# {dataset} / {variant} — attempt 1 (TIMEOUT)\n\n"
                    f"Original Stage-2 array 17450554 task "
                    f"{L.cell_to_index(dataset, variant)} hit the 14h SLURM walltime "
                    f"before early stopping (patience 30) triggered. Training was still "
                    f"improving. `output/model_meta.json` has `training_complete: false`; "
                    f"no evaluation was run. Preserved here untouched. The canonical cell "
                    f"result is attempt 2 (see ../promotion_manifest.json).\n")
        archived_now = True

    # ---- 3. copy attempt-2 into the canonical location ----
    for src, dst in ((a2_out, canon_out), (a2_eval, canon_eval)):
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    # ---- 4. promotion manifest ----
    scripts = ["ablation_lib.py", "config_guard.py", "resolve.py", "tag_variant_meta.py",
               "ablation_eval_guard.py", "promote_attempt2.py", "run_retrain_cell.sbatch",
               "collect_ablation_results.py", "verify_correspondence.py",
               "verify_selection_rule.py", "final_audit.py"]
    manifest = {
        "dataset": dataset, "variant": variant,
        "array_index": L.cell_to_index(dataset, variant),
        "canonical_result_is": "attempt2",
        "retrain_job_id": job_id,
        "promoted_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "attempt1_archived_dir": a1_dir,
        "attempt1_archived_now": archived_now,
        "resolved_training_argv": L.train_cmd_str(dataset, variant),
        "walltime_note": ("SLURM --time raised to 2-06:00:00 as a RESOURCE allowance "
                          "only; --epochs 300, --patience 30, seed 42, mixup_alpha, "
                          "class weights/caps, optimizer, val-BA checkpoint rule all "
                          "identical to the committed seed-42 recipe (config_guard PASS)."),
        "attempt2_output_sha256": sha_tree(a2_out),
        "attempt2_final_eval_sha256": sha_tree(a2_eval),
        "canonical_output_sha256": sha_tree(canon_out),
        "canonical_final_eval_sha256": sha_tree(canon_eval),
        "script_sha256": {s: sha(os.path.join(L.ABL_ROOT, s)) for s in scripts},
        "key_model_meta": {k: m.get(k) for k in
                           ("best_epoch", "best_val_balanced_accuracy",
                            "best_epoch_selection_rule", "n_epochs_tied_at_best_val_BA",
                            "correspondence_method", "selection_rule_empirically_verified",
                            "trainable_param_count", "retained_feature_list_sha256",
                            "n_features", "n_classes")},
    }
    mpath = os.path.join(cell_base, "promotion_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[promote] {dataset}/{variant}: attempt-2 promoted to canonical")
    print(f"[promote]   attempt-1 evidence: {a1_dir} (archived_now={archived_now})")
    print(f"[promote]   best_epoch={m.get('best_epoch')} "
          f"best_val_BA={m.get('best_val_balanced_accuracy')} "
          f"n_epochs={m.get('n_epochs_tied_at_best_val_BA')}")
    print(f"[promote]   manifest: {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
