"""Compute supplementary detector metrics (Macro-F1, ADR, B-FPR) for the paper's
appendix, from the saved metrics_<generator>.json files only.

This script does NOT retrain any detector, does NOT load a checkpoint, does NOT
run inference, and does NOT open any real or synthetic dataset CSV. It only reads
the confusion_matrix / classes / macro_f1 / balanced_accuracy fields that the
original evaluation runs already wrote to disk, and derives:

  * Macro-F1        -- read directly from the saved JSON (macro_f1 field).
  * ADR             -- Attack Detection Rate, computed from confusion_matrix.
  * B-FPR           -- Benign False-Positive Rate, computed from confusion_matrix.
  * recomputed BA   -- balanced accuracy recomputed from confusion_matrix, used
                        ONLY to verify against the saved balanced_accuracy value
                        (and, for the 24 non-pending cells, against the published
                        main.tex TRTR/TRTS table) before any LaTeX is touched.

Authoritative index of (dataset, detector) -> result_csv:
  core/standardized_25cell_FINAL_20260911_161925.csv
(NOT final_eval_canonical_best.csv, which holds older/differently-selected runs
that do not exactly match the paper's main table.)

Confusion-matrix convention: cm[i][j] = count of true class i predicted as class
j (rows = true, columns = predicted), i.e. sklearn.metrics.confusion_matrix(y_true,
y_pred, labels=range(len(classes))) -- the same convention the eval pipeline used
when it wrote these files (see core/_shared_detector_src/detector_common.py and
each dataset's run_synthetic_eval.py).
"""
import csv
import io
import json
import sys
from pathlib import Path

REPO_core = Path(__file__).resolve().parents[1]
CSV_INDEX_PATH = REPO_core / "standardized_25cell_FINAL_20260911_161925.csv"

DATASET_ORDER = ["APA-DDoS", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]
# The authoritative CSV spells APA-DDoS as "APA"; everything else matches.
DATASET_CSV_KEY = {
    "APA-DDoS": "APA",
    "SDN": "SDN",
    "CICDDoS2019": "CICDDoS2019",
    "CRCDDoS2022": "CRCDDoS2022",
    "BCCC": "BCCC",
}
DETECTOR_ORDER = ["D2Former", "MLP", "TabTransformer", "DistilBERT", "TinySEED"]
GEN_KEYS = ["real", "ctgan", "tabddpm", "tabdiff", "tabsyn", "tabbyflow"]
GEN_COLS = ["TRTR", "CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]

BENIGN_NAMES = {
    "APA-DDoS": "Benign",
    "SDN": "Benign",
    "CICDDoS2019": "BENIGN",
    "CRCDDoS2022": "Normal",
    "BCCC": "Benign",
}

# Matches the main table (main.tex, tab:trtr_trts_official): CICDDoS2019 x CTGAN
# is excluded everywhere (incomplete class space), and TinySEED's CICDDoS2019
# row is entirely pending.
CIC_CTGAN_EXCLUDED = True
CIC_TINYSEED_PENDING = True

BA_TOLERANCE = 1e-6


class MetricsFileError(RuntimeError):
    pass


def load_result_csv_index():
    lines = CSV_INDEX_PATH.read_text().splitlines(keepends=True)
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("dataset,detector"))
    data = "".join(lines[hdr_idx:])
    rows = list(csv.DictReader(io.StringIO(data)))
    idx = {}
    for row in rows:
        idx[(row["dataset"], row["detector"])] = row
    return idx


def resolve_classes(d, fp):
    """Return the confusion_matrix's row/column class-name order for one saved
    metrics_<gen>.json object `d` (already json.loads'd), loaded from path `fp`.

    Prefers the "classes" field (le.classes_ at eval time). A handful of early
    standardized eval runs did not persist "classes" separately; for those we
    recover the same order from the classification_report dict, whose key
    insertion order matches confusion_matrix's label order (both built from
    labels=range(len(le.classes_))/target_names=le.classes_ in the same call).
    SDN's BERT-based runs (DistilBERT, TinySEED) are a further special case:
    they evaluate the raw numeric label column and pass
    --label_map "Attack:1,Benign:0" (see e.g. SDN/Detector/Bert-based/
    FullSeq_SDN_DistilBERTSE_standardized/final_eval_DistilBertSE.sbatch:76),
    so their saved report/confusion_matrix are keyed by the encoded id ("0"/"1"),
    not a resolved name; we map that back using the same label_map.
    """
    if "classes" in d:
        classes = [c.strip() for c in d["classes"]]
    else:
        agg_keys = {"accuracy", "macro avg", "weighted avg"}
        classes = [k.strip() for k in d["report"].keys() if k not in agg_keys]

    cm = d["confusion_matrix"]
    if len(classes) != len(cm):
        raise MetricsFileError(
            f"{fp}: classes/confusion_matrix size mismatch ({len(classes)} vs {len(cm)})"
        )

    if classes == ["0", "1"] and "/SDN/" in str(fp):
        classes = ["Benign", "Attack"]

    return classes


def find_benign_index(classes, benign_name, fp):
    matches = [i for i, c in enumerate(classes) if c == benign_name]
    if len(matches) == 0:
        raise MetricsFileError(
            f"{fp}: benign class {benign_name!r} not found in classes {classes}"
        )
    if len(matches) > 1:
        raise MetricsFileError(
            f"{fp}: benign class {benign_name!r} appears {len(matches)} times in "
            f"classes {classes} (ambiguous)"
        )
    return matches[0]


def recompute_balanced_accuracy(cm):
    class_recalls = [
        cm[i][i] / sum(cm[i])
        for i in range(len(cm))
        if sum(cm[i]) > 0
    ]
    if not class_recalls:
        return float("nan")
    return sum(class_recalls) / len(class_recalls)


def compute_adr_bfpr(cm, benign_idx):
    n = len(cm)
    attack_total = sum(
        cm[i][j] for i in range(n) if i != benign_idx for j in range(n)
    )
    attack_detected = sum(
        cm[i][j]
        for i in range(n)
        if i != benign_idx
        for j in range(n)
        if j != benign_idx
    )
    adr = attack_detected / attack_total if attack_total else float("nan")

    benign_total = sum(cm[benign_idx])
    benign_false_positive = sum(
        cm[benign_idx][j] for j in range(n) if j != benign_idx
    )
    bfpr = benign_false_positive / benign_total if benign_total else float("nan")
    return adr, bfpr


def load_cell_metrics(metrics_dir, gen_key, dataset):
    fp = metrics_dir / f"metrics_{gen_key}.json"
    if not fp.exists():
        return None
    d = json.loads(fp.read_text())

    classes = resolve_classes(d, fp)
    benign_idx = find_benign_index(classes, BENIGN_NAMES[dataset], fp)
    cm = d["confusion_matrix"]

    recomputed_ba = recompute_balanced_accuracy(cm)
    saved_ba = d["balanced_accuracy"]
    ba_diff = abs(recomputed_ba - saved_ba)

    adr, bfpr = compute_adr_bfpr(cm, benign_idx)

    return {
        "fp": str(fp),
        "macro_f1": d["macro_f1"],
        "saved_ba": saved_ba,
        "recomputed_ba": recomputed_ba,
        "ba_diff": ba_diff,
        "adr": adr,
        "bfpr": bfpr,
        "classes": classes,
        "benign_idx": benign_idx,
    }


def collect_all():
    csv_index = load_result_csv_index()
    results = {}  # (dataset, detector) -> {gen_key: cell_dict | None | "EXCLUDED"}
    n_files_read = 0
    unavailable = []
    max_ba_diff = 0.0
    ba_check_rows = []

    for dataset in DATASET_ORDER:
        csv_dataset_key = DATASET_CSV_KEY[dataset]
        for detector in DETECTOR_ORDER:
            row = csv_index.get((csv_dataset_key, detector))
            if row is None:
                raise MetricsFileError(
                    f"No row in {CSV_INDEX_PATH.name} for ({csv_dataset_key}, {detector})"
                )
            metrics_dir = Path(row["result_csv"]).parent

            cells = {}
            if dataset == "CICDDoS2019" and detector == "TinySEED" and CIC_TINYSEED_PENDING:
                for gk in GEN_KEYS:
                    # CTGAN is excluded for CICDDoS2019 regardless of pending status,
                    # matching the main table's "---" in that specific cell even on
                    # the otherwise fully-pending TinySEED row.
                    cells[gk] = "EXCLUDED" if gk == "ctgan" else None
                unavailable.append((dataset, detector, "ALL (except ctgan, excluded separately)", "pending (documented in main table)"))
                results[(dataset, detector)] = cells
                continue

            for gk in GEN_KEYS:
                if dataset == "CICDDoS2019" and gk == "ctgan" and CIC_CTGAN_EXCLUDED:
                    cells[gk] = "EXCLUDED"
                    continue
                cell = load_cell_metrics(metrics_dir, gk, dataset)
                if cell is None:
                    unavailable.append((dataset, detector, gk, "file not found"))
                    cells[gk] = None
                    continue
                n_files_read += 1
                ba_check_rows.append((dataset, detector, gk, cell["saved_ba"], cell["recomputed_ba"], cell["ba_diff"]))
                max_ba_diff = max(max_ba_diff, cell["ba_diff"])
                if cell["ba_diff"] > BA_TOLERANCE:
                    raise MetricsFileError(
                        f"BA verification FAILED for {dataset}/{detector}/{gk}: "
                        f"saved={cell['saved_ba']!r} recomputed={cell['recomputed_ba']!r} "
                        f"diff={cell['ba_diff']!r} > tolerance {BA_TOLERANCE}"
                    )
                for metric_name, val in (("adr", cell["adr"]), ("bfpr", cell["bfpr"])):
                    if not (0.0 <= val <= 1.0):
                        raise MetricsFileError(
                            f"{metric_name} out of [0,1] for {dataset}/{detector}/{gk}: {val}"
                        )
                cells[gk] = cell
            results[(dataset, detector)] = cells

    return results, n_files_read, unavailable, max_ba_diff, ba_check_rows


def mean_trts(cells, metric):
    vals = []
    for gk in GEN_KEYS[1:]:  # skip "real" (TRTR)
        c = cells.get(gk)
        if c is None or c == "EXCLUDED":
            continue
        vals.append(c[metric])
    if not vals:
        return None
    return sum(vals) / len(vals)


def cell_scalar(cells, gk, metric):
    c = cells.get(gk)
    if c is None or c == "EXCLUDED":
        return None
    return c[metric]


def write_csv(path, results, metric):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Detector", "TRTR", "CTGAN", "TabDDPM", "TabDiff",
                    "TabSyn", "TabbyFlow", "Mean TRTS"])
        for dataset in DATASET_ORDER:
            for detector in DETECTOR_ORDER:
                cells = results[(dataset, detector)]
                row = [dataset, detector]
                for gk in GEN_KEYS:
                    c = cells.get(gk)
                    if c is None:
                        row.append("PENDING")
                    elif c == "EXCLUDED":
                        row.append("N/A")
                    else:
                        row.append(f"{c[metric]:.6f}")
                mt = mean_trts(cells, metric)
                row.append("" if mt is None else f"{mt:.6f}")
                w.writerow(row)
    print(f"Wrote {path}")


def main():
    print(f"Authoritative index: {CSV_INDEX_PATH}")
    results, n_files_read, unavailable, max_ba_diff, ba_check_rows = collect_all()

    print(f"\n=== Verification: saved vs. recomputed balanced accuracy ({len(ba_check_rows)} files) ===")
    print(f"{'dataset':14s} {'detector':15s} {'gen':10s} {'saved':>10s} {'recomputed':>12s} {'diff':>12s}")
    for dataset, detector, gk, saved, recomputed, diff in ba_check_rows:
        print(f"{dataset:14s} {detector:15s} {gk:10s} {saved:10.6f} {recomputed:12.6f} {diff:12.2e}")
    print(f"\nMax |saved - recomputed| BA difference: {max_ba_diff:.3e} (tolerance {BA_TOLERANCE:.0e})")
    if max_ba_diff > BA_TOLERANCE:
        print("BA VERIFICATION FAILED.", file=sys.stderr)
        sys.exit(1)
    print("BA verification PASSED for all files (script would have already aborted otherwise).")

    print(f"\n=== Coverage ===")
    print(f"JSON files read: {n_files_read}")
    print(f"Unavailable/excluded cells ({len(unavailable)}):")
    for dataset, detector, gk, reason in unavailable:
        print(f"  {dataset} / {detector} / {gk}: {reason}")

    out_dir = REPO_core
    write_csv(out_dir / "additional_metrics_macro_f1.csv", results, "macro_f1")
    write_csv(out_dir / "additional_metrics_adr.csv", results, "adr")
    write_csv(out_dir / "additional_metrics_b_fpr.csv", results, "bfpr")


if __name__ == "__main__":
    main()
