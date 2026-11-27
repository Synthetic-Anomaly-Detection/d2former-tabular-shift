# -*- coding: utf-8 -*-
"""Build the common-per-class-budget TRTS evaluation subsets.

For each dataset, for each class c in that dataset's canonical label set
(the trained checkpoints' classes.pkl), computes

    n_c = min over ELIGIBLE generators g of (constraint-valid row count for
          class c in generator g's output_perclass synthetic CSV)

then samples EXACTLY n_c rows per class from every eligible generator
(seed=42, without replacement, uniform over that class's rows in
file-appearance order) and writes one subset CSV per (dataset, generator)
to trts_eval_subsets/<dataset>/<generator>.csv. Every detector for that
dataset evaluates against this SAME saved subset -- sampling happens once
here, not per-detector-run.

Rows whose normalized label is NOT in the dataset's canonical class set are
dropped unconditionally before sampling (this is what removes CRCDDoS2022's
single "0"-labeled artifact row, generically -- not a CRC-specific special
case in the code).

CICDDoS2019's CTGAN file is excluded entirely (missing UDP/UDPLag classes
outright -- no amount of subsampling fixes a class that isn't present) and
is not included in the n_c computation for that dataset.

Uses normalize_numeric_labels()/detect_label_col() from detector_common.py
directly (not a reimplementation) so label interpretation here is
guaranteed identical to what the eval scripts do downstream.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

SPLIT_SRC = "/path/to/repo/0508/_shared_split_src"  # [fix] original split src for imports
SHARED_DET_SRC = os.path.join(os.path.dirname(SPLIT_SRC), "_shared_detector_src")
if SHARED_DET_SRC not in sys.path:
    sys.path.insert(0, SHARED_DET_SRC)
from detector_common import detect_label_col, normalize_numeric_labels  # noqa: E402

GEN_ROOT = "/path/to/repo/0508"
OUT_ROOT = "/path/to/repo/extended/fix_generation/trts_eval_subsets_fixed"  # [fix]

DATASETS = {
    "APA": {
        "canonical_classes": ["Benign", "DDoS-ACK", "DDoS-PSH-ACK"],
        "generators": {
            "ctgan":     f"{GEN_ROOT}/APA/Generator/CTGAN/output_perclass/synthetic_apa_ctgan_perclass.csv",
            "tabddpm":   f"{GEN_ROOT}/APA/Generator/TabDDPM/output_perclass/synthetic_apa_tabddpm_perclass.csv",
            "tabdiff":   "/path/to/repo/extended/fix_generation/output/APA/tabdiff/synthetic_apa_tabdiff_perclass_nocopy.csv",
            "tabsyn":    "/path/to/repo/extended/fix_generation/output/APA/tabsyn/synthetic_apa_tabsyn_perclass_nocopy.csv",
            "tabbyflow": f"{GEN_ROOT}/APA/Generator/TabbyFlow-OT/output_perclass/synthetic_apa_tabbyflow_perclass.csv",
        },
        "excluded": {},
    },
    "SDN": {
        "canonical_classes": ["Attack", "Benign"],
        "generators": {
            "ctgan":     f"{GEN_ROOT}/SDN/Generator/CTGAN/output_perclass/synthetic_sdn_ctgan_perclass.csv",
            "tabddpm":   f"{GEN_ROOT}/SDN/Generator/TabDDPM/output_perclass/synthetic_sdn_tabddpm_perclass.csv",
            "tabdiff":   "/path/to/repo/extended/fix_generation/output/SDN/tabdiff/synthetic_sdn_tabdiff_perclass_nocopy.csv",
            "tabsyn":    "/path/to/repo/extended/fix_generation/output/SDN/tabsyn/synthetic_sdn_tabsyn_perclass_nocopy.csv",
            "tabbyflow": f"{GEN_ROOT}/SDN/Generator/TabbyFlow-OT/output_perclass/synthetic_sdn_tabbyflow_perclass.csv",
        },
        "excluded": {},
    },
    "CICDDoS2019": {
        "canonical_classes": ["BENIGN", "LDAP", "MSSQL", "NetBIOS", "Portmap", "Syn", "UDP", "UDPLag"],
        "generators": {
            # ctgan re-added 2026-09-11: the original per-class CTGAN job
            # (17186059) timed out at its 24h wall after 6/8 classes; the
            # resume run (17501071) trained the remaining UDP + UDPLag, so
            # the file now has all 8 canonical classes at full common budget
            # (30000/class, UDPLag 1873 -- verified equal to the existing
            # n_c, so the other four subsets rebuild byte-identically).
            "ctgan":     f"{GEN_ROOT}/CICDDoS2019/Generator/CTGAN/output_perclass/synthetic_cic_ctgan_perclass.csv",
            "tabddpm":   f"{GEN_ROOT}/CICDDoS2019/Generator/TabDDPM/output_perclass/synthetic_cic_tabddpm_perclass.csv",
            "tabdiff":   "/path/to/repo/extended/fix_generation/output/CICDDoS2019/tabdiff/synthetic_cic_tabdiff_perclass_nocopy.csv",
            "tabsyn":    "/path/to/repo/extended/fix_generation/output/CICDDoS2019/tabsyn/synthetic_cic_tabsyn_perclass_nocopy.csv",
            "tabbyflow": f"{GEN_ROOT}/CICDDoS2019/Generator/TabbyFlow-OT/output_perclass/synthetic_cic_tabbyflow_perclass.csv",
        },
        "excluded": {},
    },
    "CRCDDoS2022": {
        "canonical_classes": ["DDos Attack", "Normal"],
        "generators": {
            "ctgan":     f"{GEN_ROOT}/CRCDDoS2022/Generator/CTGAN/output_perclass/synthetic_crc_ctgan_perclass.csv",
            "tabddpm":   f"{GEN_ROOT}/CRCDDoS2022/Generator/TabDDPM/output_perclass/synthetic_crc_tabddpm_perclass.csv",
            "tabdiff":   "/path/to/repo/extended/fix_generation/output/CRCDDoS2022/tabdiff/synthetic_crc_tabdiff_perclass_nocopy.csv",
            "tabsyn":    "/path/to/repo/extended/fix_generation/output/CRCDDoS2022/tabsyn/synthetic_crc_tabsyn_perclass_nocopy.csv",
            "tabbyflow": f"{GEN_ROOT}/CRCDDoS2022/Generator/TabbyFlow-OT/output_perclass/synthetic_crc_tabbyflow_perclass.csv",
        },
        "excluded": {},
    },
    "BCCC": {
        "canonical_classes": ["Attack", "Benign", "Suspicious"],
        "generators": {
            "ctgan":     f"{GEN_ROOT}/BCCC/Generator/CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv",
            "tabddpm":   f"{GEN_ROOT}/BCCC/Generator/TabDDPM/output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv",
            "tabdiff":   "/path/to/repo/extended/fix_generation/output/BCCC/tabdiff/synthetic_bccc_tabdiff_perclass_nocopy.csv",
            "tabsyn":    "/path/to/repo/extended/fix_generation/output/BCCC/tabsyn/synthetic_bccc_tabsyn_perclass_nocopy.csv",
            "tabbyflow": f"{GEN_ROOT}/BCCC/Generator/TabbyFlow-OT/output_tabbyflow_perclass/synthetic_bccc_tabbyflow_perclass.csv",
        },
        "excluded": {},
    },
}

CHUNK = 500_000


def _label_col_of(path):
    hdr = pd.read_csv(path, nrows=0)
    return detect_label_col(hdr)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pass1_count_classes(path, label_col, canonical_classes):
    """Stream the file once, return {class: count} restricted to canonical
    classes (rows with any other normalized label are simply not counted --
    they will also not be selected in pass 2)."""
    counts = {c: 0 for c in canonical_classes}
    canon_set = set(canonical_classes)
    n_dropped_noncanonical = 0
    total_rows = 0
    for chunk in pd.read_csv(path, usecols=[label_col], chunksize=CHUNK, low_memory=False):
        norm = normalize_numeric_labels(chunk[label_col])
        total_rows += len(chunk)
        vc = norm.value_counts()
        for k, v in vc.items():
            if k in canon_set:
                counts[k] += int(v)
            else:
                n_dropped_noncanonical += int(v)
    return counts, total_rows, n_dropped_noncanonical


def pass2_write_subset_impl(path, label_col, canonical_classes, total_counts,
                             n_c_per_class, seed, out_path):
    """Stream the file again; for each canonical class, keep exactly the
    n_c_per_class[class]-sized uniform random subset (seed=42) of that
    class's occurrences (0-indexed occurrence order within the file);
    non-canonical-label rows are always dropped. Writes the ORIGINAL row
    content (not the normalized label) so the subset stays a faithful,
    directly-inspectable slice of the source file."""
    rng = np.random.default_rng(seed)
    keep_positions = {}
    for c in canonical_classes:
        tot = total_counts[c]
        n = n_c_per_class[c]
        if n > tot:
            raise ValueError(f"requested {n} rows for class {c!r} but only {tot} available in {path}")
        if n == tot:
            keep_positions[c] = None  # keep all -- no need for a lookup set
        else:
            chosen = rng.choice(tot, size=n, replace=False)
            keep_positions[c] = np.zeros(tot, dtype=bool)
            keep_positions[c][chosen] = True

    occurrence_counter = {c: 0 for c in canonical_classes}
    canon_set = set(canonical_classes)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_written = 0
    first_chunk = True
    for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
        norm = normalize_numeric_labels(chunk[label_col])
        keep_mask = np.zeros(len(chunk), dtype=bool)
        norm_arr = norm.to_numpy()
        for i, lbl in enumerate(norm_arr):
            if lbl not in canon_set:
                continue
            pos = occurrence_counter[lbl]
            occurrence_counter[lbl] += 1
            kp = keep_positions[lbl]
            if kp is None or (pos < len(kp) and kp[pos]):
                keep_mask[i] = True
        out_chunk = chunk.loc[keep_mask]
        out_chunk.to_csv(out_path, mode="w" if first_chunk else "a",
                          header=first_chunk, index=False)
        first_chunk = False
        n_written += len(out_chunk)
    return n_written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]
    canonical_classes = cfg["canonical_classes"]
    eligible = cfg["generators"]
    excluded = cfg["excluded"]

    print(f"=== {args.dataset} ===")
    print(f"canonical classes: {canonical_classes}")
    print(f"eligible generators: {sorted(eligible.keys())}")
    if excluded:
        print(f"excluded generators: {excluded}")

    per_gen_counts = {}
    per_gen_meta = {}
    for gen, path in eligible.items():
        label_col = _label_col_of(path)
        counts, total_rows, n_dropped = pass1_count_classes(path, label_col, canonical_classes)
        per_gen_counts[gen] = counts
        per_gen_meta[gen] = {
            "source_path": path,
            "source_sha256": _sha256(path),
            "source_total_rows": total_rows,
            "source_label_col": label_col,
            "constraint_valid_class_counts": counts,
            "rows_dropped_noncanonical_label": n_dropped,
        }
        print(f"  [{gen}] total={total_rows} valid_class_counts={counts} dropped_noncanonical={n_dropped}")

    n_c = {c: min(per_gen_counts[g][c] for g in eligible) for c in canonical_classes}
    print(f"common per-class budget n_c: {n_c}  (sum={sum(n_c.values())})")

    out_dir = os.path.join(OUT_ROOT, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        "dataset": args.dataset,
        "seed": args.seed,
        "canonical_classes": canonical_classes,
        "common_budget_per_class": n_c,
        "excluded_generators": excluded,
        "generators": {},
    }
    for gen, path in eligible.items():
        out_path = os.path.join(out_dir, f"{gen}.csv")
        label_col = per_gen_meta[gen]["source_label_col"]
        n_written = pass2_write_subset_impl(
            path, label_col, canonical_classes,
            per_gen_counts[gen], n_c, args.seed, out_path,
        )
        out_sha = _sha256(out_path)
        manifest["generators"][gen] = {
            **per_gen_meta[gen],
            "output_path": out_path,
            "output_rows": n_written,
            "output_sha256": out_sha,
        }
        print(f"  wrote [{gen}] {n_written} rows -> {out_path}  sha256={out_sha[:16]}...")

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
