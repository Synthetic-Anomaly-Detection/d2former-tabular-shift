# -*- coding: utf-8 -*-
"""Status + integrity audit of every Stage-2 ablation cell.

Reports, per array index / cell:
  * SLURM state of the training task and the eval task (via sacct if job ids known)
  * training_complete / ablation_tagged flags
  * whether an eval summary exists
  * FAILED / TIMEOUT cells: confirms their log dir is preserved and that no eval
    output was produced for them

Usage:
  python audit_cells.py                     # infer job ids from .submitted_stage2_jobids.txt
  python audit_cells.py <TRAIN_JOBID> <EVAL_JOBID>
"""
from __future__ import annotations
import json
import os
import subprocess
import sys

import ablation_lib as L


def _sacct_states(jobid):
    """array_task_id -> State, from sacct."""
    if not jobid:
        return {}
    try:
        out = subprocess.run(
            ["sacct", "-j", str(jobid), "-n", "-P",
             "--format=JobID,State,ExitCode,Elapsed"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return {}
    st = {}
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 4:
            continue
        jid, state, exitc, elapsed = parts[0], parts[1], parts[2], parts[3]
        if ".batch" in jid or ".extern" in jid or "_" not in jid:
            continue
        try:
            tid = int(jid.split("_")[-1].split(".")[0])
        except ValueError:
            continue
        st[tid] = (state, exitc, elapsed)
    return st


def main():
    if len(sys.argv) >= 3:
        train_id, eval_id = sys.argv[1], sys.argv[2]
    else:
        f = os.path.join(L.ABL_ROOT, ".submitted_stage2_jobids.txt")
        train_id = eval_id = None
        if os.path.exists(f):
            kv = dict(line.split("=", 1) for line in open(f).read().splitlines()
                      if "=" in line)
            train_id = kv.get("TRAIN_JOBID", "").strip() or None
            eval_id = kv.get("EVAL_JOBID", "").strip() or None

    tstate = _sacct_states(train_id)
    estate = _sacct_states(eval_id)

    buckets = {"COMPLETED": [], "RUNNING": [], "FAILED": [], "TIMEOUT": [],
               "PENDING": [], "CANCELLED": [], "OTHER": []}
    problems = []
    print(f"train_array={train_id}  eval_array={eval_id}\n")
    print(f"{'idx':>3}  {'dataset/variant':30s}  {'train':12s}  {'tagged':7s}  "
          f"{'eval':12s}  {'eval_csv':8s}")
    for idx in range(L.n_cells()):
        ds, v = L.index_to_cell(idx)
        out_dir = L.output_dir(ds, v)
        meta_p = os.path.join(out_dir, "model_meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        complete = meta.get("training_complete")
        tagged = meta.get("ablation_tagged")
        eval_csv = os.path.exists(os.path.join(L.eval_dir(ds, v), "final_eval_summary.csv"))
        log_root = L.log_dir(ds, v)
        logs_present = os.path.isdir(log_root) and any(os.scandir(log_root))

        ts = tstate.get(idx, ("?", "", ""))[0]
        es = estate.get(idx, ("?", "", ""))[0]
        b = ("COMPLETED" if ts.startswith("COMPLETED") else
             "RUNNING" if ts in ("RUNNING", "CONFIGURING") else
             "FAILED" if ts.startswith("FAILED") or ts.startswith("NODE_FAIL") else
             "TIMEOUT" if ts.startswith("TIMEOUT") else
             "CANCELLED" if ts.startswith("CANCELLED") else
             "PENDING" if ts in ("PENDING", "?") else "OTHER")
        buckets[b].append(idx)

        print(f"{idx:>3}  {ds+'/'+v:30s}  {ts:12s}  {str(bool(tagged)):7s}  "
              f"{es:12s}  {'yes' if eval_csv else 'no':8s}")

        if b in ("FAILED", "TIMEOUT"):
            if not logs_present:
                problems.append(f"idx {idx} {ds}/{v}: {b} but NO logs preserved at {log_root}")
            else:
                print(f"        -> {b}: logs preserved at {log_root}")
            if eval_csv:
                problems.append(f"idx {idx} {ds}/{v}: {b} training but an eval summary EXISTS "
                                f"-- must not happen")
            if tagged:
                problems.append(f"idx {idx} {ds}/{v}: {b} training but ablation_tagged=True")

    print("\nSUMMARY (array indices):")
    for k, v in buckets.items():
        if v:
            print(f"  {k:10s}: {v}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  !! {p}")
        return 1
    print("\nno integrity problems detected "
          "(no FAILED/TIMEOUT cell has an evaluation; all logs preserved).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
