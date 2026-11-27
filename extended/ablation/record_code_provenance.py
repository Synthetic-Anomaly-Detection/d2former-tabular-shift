# -*- coding: utf-8 -*-
"""Freeze + record the SHA-256 of every ablation script and, per cell, the exact
tagging script version used.

Background: tag_variant_meta.py was corrected on 2026-09-04 (after array 17450554
was already running) to (1) add a checkpoint-identity check, (2) skip the
memory-heavy empirical val-BA recompute for the 20M-row CICDDoS2019 canonical,
(3) add the `correspondence_method` metadata field. Cells tagged BEFORE the
correction carry no `correspondence_method` key; cells tagged AFTER do.

Writes:
  code_provenance/code_provenance.json   full record
  code_provenance/SHA256SUMS             sha256sum-format digest of every *.py here
  code_provenance/PROVENANCE.md          human-readable summary (created once; not overwritten)

Frozen copies kept in code_provenance/:
  tag_variant_meta.frozen.FINAL-v3.2.py                    (cells 10-24 + idx-10 recovery)
  tag_variant_meta.frozen.v3.1-selection-rule.SUPERSEDED.py (0 cells)
  tag_variant_meta.frozen.v3.0-oom-fix.NEVER-USED.py        (0 cells)
  tag_variant_meta.reconstructed.v2-cells0-9.py             (cells 0-9; reconstructed from the
                                                     documented edit sequence -- exact original
                                                     bytes not saved: dir not under VCS)
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time

import ablation_lib as L

CP = os.path.join(L.ABL_ROOT, "code_provenance")
CORRECTION_EPOCH = time.mktime(time.strptime("2026-09-04 08:21:05", "%Y-%m-%d %H:%M:%S"))
# FINAL tagger (v3.2): OOM-safe + explicit checkpoint-selection rule
# (best_epoch = first argmin(history['val_loss']) = first argmax(val BA); strict
# '<' tie handling; val_loss range guard; field semantics + selection provenance
# recorded; empirical val-BA recompute INTENTIONALLY skipped for CICDDoS2019).
# Used for array indices 10-24 + the idx-10 recovery.
V3_SHA = "fb1553de7df0d43f3de595c122ea0d93bc2644c29c93a5bbb73a74dd69a9f08b"
V3_LABEL = "FINAL-v3.2"
V3_FROZEN = "code_provenance/tag_variant_meta.frozen.FINAL-v3.2.py"
# Superseded intermediates that tagged ZERO cells (kept frozen for the lineage):
#   v3.0-oom-fix         157694f2... no wait -> 4dbad5a7...
#   v3.1-selection-rule  157694f2...
V30_SHA_NEVER_USED = "4dbad5a798c7588c6561f583dbb6ff2f9a14daedd3a5e08b2775c45679798080"
V31_SHA_SUPERSEDED = "157694f2bf709f88c26d6b9aede89b60786a1152e6f9ac3682dedced2ebddf7a"
# v2 = pre-correction tagger. Used for cells 0-9 (APA, SDN). Exact bytes not
# preserved (dir not under VCS); hash is of the documented reconstruction.
V2_SHA_RECON = "600a4d1bce0210c5841cbe2cf6094230422e3ccba249a27a141ec04380862d89"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    os.makedirs(CP, exist_ok=True)

    # 1. hash every script in the ablation package (top level + code_provenance + stability)
    scripts = {}
    for root, _, files in os.walk(L.ABL_ROOT):
        if os.sep + "logs" in root or os.sep + "_smoke" in root:
            continue
        for fn in sorted(files):
            if fn.endswith((".py", ".sbatch")):
                p = os.path.join(root, fn)
                scripts[os.path.relpath(p, L.ABL_ROOT)] = sha256(p)
    with open(os.path.join(CP, "SHA256SUMS"), "w") as f:
        for rel, h in sorted(scripts.items()):
            f.write(f"{h}  {rel}\n")

    live_tagger_sha = scripts.get("tag_variant_meta.py")

    # 2. per-cell tagging-script version
    cells = {}
    for idx in range(L.n_cells()):
        ds, v = L.index_to_cell(idx)
        mp = os.path.join(L.output_dir(ds, v), "model_meta.json")
        rec = {"array_index": idx, "dataset": ds, "variant": v,
               "tagged": False, "tagger_version": None, "tagger_sha256": None,
               "model_meta_mtime": None, "has_correspondence_method": None}
        if os.path.exists(mp):
            meta = json.load(open(mp))
            if meta.get("ablation_tagged"):
                mt = os.path.getmtime(mp)
                has_cm = "correspondence_method" in meta
                rec.update({
                    "tagged": True,
                    "model_meta_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)),
                    "has_correspondence_method": has_cm,
                })
                if has_cm or mt >= CORRECTION_EPOCH:
                    rec["tagger_version"] = V3_LABEL
                    rec["tagger_sha256"] = V3_SHA
                    rec["tagger_frozen_copy"] = V3_FROZEN
                else:
                    rec["tagger_version"] = "v2-pre-correction (reconstructed)"
                    rec["tagger_sha256"] = V2_SHA_RECON
                    rec["tagger_frozen_copy"] = "code_provenance/tag_variant_meta.reconstructed.v2-cells0-9.py"
                    rec["tagger_sha256_note"] = ("exact original bytes not preserved (dir not "
                                                 "version-controlled); hash is of the documented "
                                                 "reconstruction. Behaviourally identical for these "
                                                 "small-canonical cells; see verify_correspondence.py "
                                                 "for a version-independent re-check.")
        cells[str(idx)] = rec

    reused = {}
    vprov = os.path.join(L.ABL_ROOT, "verify_full_d2former_provenance.py")
    for ds in L.DATASETS:
        reused[ds] = {
            "variant": "full_d2former",
            "tagged_by": "verify_full_d2former_provenance.py",
            "script_sha256": sha256(vprov) if os.path.exists(vprov) else None,
            "provenance_file": f"full_d2former/{ds}/provenance.json",
            "note": "reused committed seed-42 checkpoint; not tagged by tag_variant_meta.py",
        }

    out = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "correction_time": "2026-09-04 08:21:05 CEST (tagger v2 -> v3.0); "
                           "v3.0 -> v3.1 selection-rule fix same day, before array index 11 tagged",
        "live_tag_variant_meta_sha256": live_tagger_sha,
        "tagger_versions": {
            "v2_pre_correction": {"sha256": V2_SHA_RECON, "cells": "array idx 0-9 (APA, SDN)",
                                  "frozen": "code_provenance/tag_variant_meta.reconstructed.v2-cells0-9.py",
                                  "note": "reconstructed; exact bytes not preserved (no VCS)"},
            "v3.0_oom_fix_NEVER_USED": {"sha256": V30_SHA_NEVER_USED, "cells": "none",
                                        "frozen": "code_provenance/tag_variant_meta.frozen.v3.0-oom-fix.NEVER-USED.py",
                                        "note": "transient; superseded before any cell tagged"},
            "v3.1_selection_rule_SUPERSEDED": {"sha256": V31_SHA_SUPERSEDED, "cells": "none",
                                               "frozen": "code_provenance/tag_variant_meta.frozen.v3.1-selection-rule.SUPERSEDED.py",
                                               "note": "correct selection rule; superseded by v3.2 (only wording of the "
                                                       "CIC skip message changed) before array index 11 was tagged"},
            "FINAL_v3.2": {"sha256": V3_SHA, "cells": "array idx 10-24 + idx-10 recovery",
                           "frozen": V3_FROZEN},
        },
        "functional_difference_v2_to_v3.1": [
            "v3.1 computes best_epoch as FIRST argmin(history['val_loss']) and "
            "best_val_balanced_accuracy as 1 - min(history['val_loss']) -- directly "
            "mirroring the training loop's 'monitor_val < best_metric' on monitor_val "
            "= 1 - val_BA. (v2 computed argmax over [1 - v for v in val_loss], which is "
            "the same epoch and same value; v3.1 makes the equivalence explicit and "
            "operates on the stored field.)",
            "v3.1 HARD-FAILS unless selection_metric == 'val_balanced_accuracy' AND "
            "split_source == 'manifest' AND every history['val_loss'] value is in "
            "[-0.5, 1.05] (consistent with 1 - balanced_accuracy, NOT a CE/predictive loss).",
            "v3.1 records history_val_loss_field_semantics, best_epoch_tie_handling, "
            "n_epochs_tied_at_best_val_BA, selection_rule_empirically_verified.",
            "v3.x adds an explicit model_best.pt == checkpoint_best.pt identity assertion.",
            "v3.x skips the empirical val-BA recompute when the canonical has >3,000,000 "
            "rows (only CICDDoS2019, ~20.36M) and records correspondence_method with the reason.",
            "For cells 0-9 (APA 151k / SDN 104k rows) v3.1 selects the identical epoch and "
            "value v2 selected -- independently re-verified: see correspondence_audit.json.",
        ],
        "new_cells": cells,
        "reused_full_d2former_cells": reused,
        "all_script_sha256": scripts,
    }
    with open(os.path.join(CP, "code_provenance.json"), "w") as f:
        json.dump(out, f, indent=2)

    tagged = sum(1 for c in cells.values() if c["tagged"])
    v2 = sum(1 for c in cells.values() if c["tagged"] and c["tagger_version"].startswith("v2"))
    v3 = sum(1 for c in cells.values() if c["tagged"] and c["tagger_version"].startswith("v3"))
    print(f"code provenance recorded: {tagged}/25 new cells tagged  (v2={v2}, v3={v3})")
    print(f"  v3 frozen sha256 = {V3_SHA}")
    print(f"  v2 reconstructed sha256 = {V2_SHA_RECON}")
    for idx in range(L.n_cells()):
        c = cells[str(idx)]
        print(f"  idx {idx:>2} {c['dataset']:12s} {c['variant']:24s} "
              f"{'tagged '+c['tagger_version'] if c['tagged'] else 'not tagged'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
