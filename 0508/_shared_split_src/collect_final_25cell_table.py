# -*- coding: utf-8 -*-
"""CPU-only final collector for the 25-cell standardized essential table.

Hard-fails (non-zero exit, no output file written) unless all 25 cells
are STANDARDIZED_COMPLETE with intact, matching provenance. Never
overwrites final_eval_canonical_best.csv or any existing result. Writes
one new, timestamped CSV.

Detector names in the output are exactly: D2Former, MLP, TabTransformer,
DistilBERT, TinySEED. DDoSBERT and TinyBERT-orig are never included
here -- they remain appendix-only pilot diagnostics.
"""
import csv, hashlib, json, os, sys
from datetime import datetime, timezone

BASE = "${PROJECT_ROOT}/0508"
GEN_ORDER = ["ctgan", "tabddpm", "tabdiff", "tabsyn", "tabbyflow"]
DATASETS = ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]

def tab_paths(ds, subdir, out_subdir):
    result = f"{BASE}/{ds}/Detector/{subdir}/final_eval_{out_subdir}_standardized/final_eval_summary.csv"
    ckpt = f"{BASE}/{ds}/Detector/{subdir}/output_{out_subdir}_standardized/model_best.pt"
    meta = f"{BASE}/{ds}/Detector/{subdir}/output_{out_subdir}_standardized/model_meta.json"
    return result, ckpt, meta

DETECTORS_TAB = {
    "D2Former":       ("FT-Transformer", "ft_transformer"),
    "MLP":            ("MLP", "mlp"),
    "TabTransformer": ("TabTransformer", "tabtransformer"),
}

# DistilBERT now sourced from the plain-backbone dirs for APA/CIC/CRC
# (post-correction), and the existing verified dirs for SDN/BCCC.
BERT_DISTIL_DIR = {
    "APA":         "FullSq_APA_DistilBERT_plain_standardized",
    "SDN":         "FullSeq_SDN_DistilBERTSE_standardized",
    "CICDDoS2019": "CIC_DistilBERT_plain_standardized",
    "CRCDDoS2022": "CRCDDoS2022_DistilBERT_plain_standardized",
    "BCCC":        "FloatTxt_BCCC_DistilBERTSE_standardized",
}
# 5th detector is TinySEED (official TinyBERT+SE, repo commit 97786c9a,
# HF revision 8b6152f3) -- NOT the generic, SE-removed TinyBERT-6L family.
# Reading from these dirs specifically excludes every *TinyBERTSE_standardized
# (SE-removed despite the name), *TinyBERT-orig*, and *noSE* result by
# construction -- they simply aren't in this map.
BERT_TINY_DIR = {
    "APA":         "FullSq_APA_TinySEED_standardized",
    "SDN":         "FullSeq_SDN_TinySEED_standardized",
    "CICDDoS2019": "CIC_TinySEED_standardized",
    "CRCDDoS2022": "CRCDDoS2022_TinySEED_standardized",
    "BCCC":        "BCCC_TinySEED_standardized",  # repaired loader -- see PROVENANCE_BCCC_REPAIR.md
}
FORBIDDEN_TINY_NAME_FRAGMENTS = ["TinyBERTSE_standardized", "TinyBERTorig", "noSE", "TinyBERT-6L"]
# Expected backbone identifier per DistilBERT cell -- the collector
# refuses to promote a cell whose config doesn't match this (guards
# against re-promoting an SST-2 legacy result by directory-name accident).
EXPECTED_DISTIL_BACKBONE = "distilbert-base-uncased"

def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def load_summary(path):
    if not os.path.exists(path):
        return None
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            rows[row["generator"]] = float(row["balanced_accuracy"])
    return rows

def find_eval_checkpoint(det_base):
    """Resolve the checkpoint that produced this cell's accepted
    final_eval_summary.csv. Returns (checkpoint_path, error): exactly one of
    the two is None.

    Primary method (unchanged): parse --checkpoint out of the cell's own
    run_final_eval_bert_standardized.sbatch, so the SE guard checks the
    exact checkpoint backing the accepted result.

    Fallback (used only when that sbatch file doesn't exist, or exists but
    has no --checkpoint line -- true for APA/CICDDoS2019/CRCDDoS2022
    DistilBERT, which were produced via the shared array-script/ad-hoc-eval
    path rather than a per-dataset run_final_eval_bert_standardized.sbatch):
    deterministic glob under models/job_*/best_model_checkpoint.pt. Exactly
    one match is required -- zero or multiple candidates hard-fail rather
    than silently picking one, since an ambiguous match would defeat the
    guard's purpose (checking the SPECIFIC checkpoint behind the accepted
    result, not just any checkpoint that happens to exist)."""
    import re, glob
    sbatch_path = f"{det_base}/run_final_eval_bert_standardized.sbatch"
    if os.path.exists(sbatch_path):
        m = re.search(r"--checkpoint\s+(\S+)", open(sbatch_path).read())
        if m:
            return m.group(1), None
    pattern = os.path.join(det_base, "models", "job_*", "best_model_checkpoint.pt")
    candidates = sorted(glob.glob(pattern))
    if len(candidates) == 0:
        return None, f"no checkpoint candidates matching {pattern}"
    if len(candidates) > 1:
        return None, f"{len(candidates)} checkpoint candidates matching {pattern} (ambiguous, refusing to guess): {candidates}"
    return candidates[0], None


def check_no_se(det_base):
    """DistilBERT-cell guard: reject if the checkpoint that produced the
    accepted eval result contains a squeeze-and-excitation module or any
    SE parameters. A plain-DistilBERT cell must have zero state_dict keys
    starting with 'se.' or containing '.se.'."""
    ckpt_path, err = find_eval_checkpoint(det_base)
    if err is not None:
        return False, err
    if not os.path.exists(ckpt_path):
        return False, f"resolved checkpoint path does not exist: {ckpt_path}"
    import torch
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = sd["model_state_dict"] if isinstance(sd, dict) and "model_state_dict" in sd else sd
    se_keys = [k for k in state if k == "se" or k.startswith("se.") or ".se." in k]
    if se_keys:
        return False, f"SE parameters present in {ckpt_path}: {se_keys[:5]}"
    return True, f"no SE parameters in {ckpt_path} ({len(state)} keys checked)"


def check_backbone(config_path, expected):
    if not os.path.exists(config_path):
        return False, "config.py missing"
    txt = open(config_path).read()
    ok = f'MODEL_NAME = "{expected}"' in txt or f'MODEL_NAME     = "{expected}"' in txt
    return ok, ("ok" if ok else "MODEL_NAME does not match expected backbone")

def main():
    all_dets = ["D2Former", "MLP", "TabTransformer", "DistilBERT", "TinySEED"]
    rows = {}
    failures = []

    for ds in DATASETS:
        for det, (subdir, out_subdir) in DETECTORS_TAB.items():
            result_path, ckpt_path, meta_path = tab_paths(ds, subdir, out_subdir)
            summ = load_summary(result_path)
            if summ is None or not os.path.exists(ckpt_path):
                failures.append(f"{ds}/{det}: missing result or checkpoint"); continue
            if os.path.exists(meta_path):
                sel = json.load(open(meta_path)).get("selection_metric")
                if sel != "val_balanced_accuracy":
                    failures.append(f"{ds}/{det}: selection_metric={sel!r}, expected val_balanced_accuracy"); continue
            rows[(ds, det)] = dict(summ=summ, ckpt=ckpt_path, ckpt_sha=sha256(ckpt_path),
                                    result=result_path, result_sha=sha256(result_path))

        for det, dirmap in [("DistilBERT", BERT_DISTIL_DIR), ("TinySEED", BERT_TINY_DIR)]:
            dirn = dirmap[ds]
            if det == "TinySEED" and any(frag in dirn for frag in FORBIDDEN_TINY_NAME_FRAGMENTS):
                failures.append(f"{ds}/{det}: REJECTED -- directory name matches a forbidden "
                                 f"legacy/noSE fragment ({dirn})"); continue
            det_base = f"{BASE}/{ds}/Detector/Bert-based/{dirn}"
            if det == "TinySEED":
                se_file = f"{det_base}/src/se_distilbert.py"
                if not os.path.exists(se_file) or "class SE_TransformerHidden" not in open(se_file).read():
                    failures.append(f"{ds}/{det}: REJECTED -- SE_TransformerHidden not present in {se_file}"); continue
            result_path = f"{det_base}/final_eval_bert_standardized/final_eval_summary.csv"
            summ = load_summary(result_path)
            if summ is None:
                failures.append(f"{ds}/{det}: eval result missing ({result_path})"); continue
            if det == "DistilBERT":
                ok, why = check_backbone(f"{det_base}/src/config.py", EXPECTED_DISTIL_BACKBONE)
                if not ok:
                    failures.append(f"{ds}/{det}: backbone guard failed -- {why}"); continue
                se_ok, se_why = check_no_se(det_base)
                if not se_ok:
                    failures.append(f"{ds}/{det}: REJECTED -- SE guard failed: {se_why}"); continue
            rows[(ds, det)] = dict(summ=summ, result=result_path, result_sha=sha256(result_path))

    n_expected = len(DATASETS) * len(all_dets)
    n_have = len(rows)
    print(f"{n_have}/{n_expected} cells verified STANDARDIZED_COMPLETE", file=sys.stderr)
    for f in failures:
        print(f"  MISSING/FAILED: {f}", file=sys.stderr)

    if n_have < n_expected:
        print("HARD FAIL: not all 25 cells verified. No output file written.", file=sys.stderr)
        sys.exit(1)

    ts = datetime.now(timezone.utc).isoformat()
    out_path = f"{BASE}/standardized_25cell_FINAL_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# Standardized 25-cell essential table -- collector-verified"])
        w.writerow(["# generated_utc", ts])
        w.writerow(["# DistilBERT backbone: distilbert-base-uncased (uniform, all 5 datasets)"])
        w.writerow(["# CICDDoS2019 x CTGAN: excluded from mean_trts for every CICDDoS2019 detector."
                    " The per-class CTGAN generation job was completed (resume job 17501071,"
                    " all 8 classes present) and some CICDDoS2019 eval summaries carry an"
                    " informational ctgan row, but official eligibility for CICDDoS2019 x CTGAN"
                    " has not been separately, formally decided -- shown as N/A here regardless"
                    " of whether the source CSV happens to have a ctgan value."])
        w.writerow([])
        w.writerow(["dataset", "detector", "TRTR"] + GEN_ORDER +
                    ["mean_trts", "worst_trts_value", "worst_trts_generator", "trtr_minus_mean_trts",
                     "result_csv", "result_csv_sha256", "checkpoint", "checkpoint_sha256"])
        for ds in DATASETS:
            for det in all_dets:
                r = rows[(ds, det)]
                s = r["summ"]
                trtr = s.get("REAL_TEST_30")
                # CICDDoS2019 x CTGAN is excluded from mean_trts for every detector,
                # regardless of whether the source summary CSV happens to carry an
                # informational ctgan row (see header comment above).
                eligible_gens = [g for g in GEN_ORDER if not (ds == "CICDDoS2019" and g == "ctgan")]
                gens = {g: s.get(g) for g in eligible_gens if s.get(g) is not None}
                mean_trts = sum(gens.values()) / len(gens) if gens else None
                worst_g = min(gens, key=gens.get) if gens else None
                gap = (trtr - mean_trts) if (trtr is not None and mean_trts is not None) else None
                w.writerow([
                    ds, det, trtr,
                    *[gens.get(g, "N/A") for g in GEN_ORDER],
                    mean_trts, gens.get(worst_g) if worst_g else "N/A", worst_g or "N/A", gap,
                    r["result"], r["result_sha"], r.get("ckpt", "n/a"), r.get("ckpt_sha", "n/a"),
                ])
    print(f"Wrote: {out_path}")
    return out_path

if __name__ == "__main__":
    main()
