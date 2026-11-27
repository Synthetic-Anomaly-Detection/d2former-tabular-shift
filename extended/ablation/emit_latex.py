# -*- coding: utf-8 -*-
"""Emit LaTeX tables for the Stage-2 ablation.

Writes (under extended/ablation/ ONLY -- never the paper source):
  ablation_table_primary.tex             the 4-variant 2x2 ablation, per dataset
  ablation_table_featnorm_controls.tex   the 2 --no_feat_norm controls, per dataset
  ablation_table_params.tex              exact total/trainable parameter counts

Reads ablation_results.json. Pure stdlib. Cells not yet COMPLETE render as '--'.
"""
from __future__ import annotations
import json
import os
import sys

import ablation_lib as L

VLABEL = {
    "base_transformer": r"Base Transformer",
    "qpl_only": r"\;+\,QPL",
    "stats_only": r"\;+\,stat.\ agg.\ w/ fusion",
    "full_d2former": r"Full D\textsuperscript{2}Former",
    "featnorm_ctrl_cls_only": r"Base Transformer, no FeatureNorm",
    "featnorm_ctrl_stats": r"stat.\ agg.\ w/ fusion, no FeatureNorm",
}
DS_LABEL = {"APA": "APA-DDoS", "SDN": "SDN", "CICDDoS2019": "CICDDoS2019",
            "CRCDDoS2022": "CRCDDoS2022", "BCCC": "BCCC"}


def _f(x, p=3):
    try:
        return f"{float(x):.{p}f}"
    except (TypeError, ValueError):
        return "--"


def _pm(x):
    try:
        return f"{int(x):,}".replace(",", r"\,")
    except (TypeError, ValueError):
        return "--"


def _rows_by(rows, variants):
    idx = {(r["dataset"], r["variant"]): r for r in rows}
    return idx


def table_metrics(rows, variants, caption, label):
    idx = _rows_by(rows, variants)
    out = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Dataset & Variant & Val.\ BA & TRTR & Mean TRTS & Worst TRTS & Gap & Params \\",
        r"\midrule",
    ]
    for ds in L.DATASETS:
        first = True
        for v in variants:
            r = idx.get((ds, v), {})
            dcell = DS_LABEL[ds] if first else ""
            first = False
            worst = _f(r.get("worst_trts"))
            wg = r.get("worst_trts_generator") or ""
            worst_cell = f"{worst}" + (rf"\,\tiny({wg})" if wg else "")
            out.append(
                f"{dcell} & {VLABEL[v]} & {_f(r.get('selected_val_balanced_accuracy'))} & "
                f"{_f(r.get('trtr_balanced_accuracy'))} & {_f(r.get('mean_trts'))} & "
                f"{worst_cell} & {_f(r.get('trtr_minus_mean_trts'))} & "
                f"{_pm(r.get('total_param_count'))} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def table_params(rows):
    idx = {(r["dataset"], r["variant"]): r for r in rows}
    variants = ["base_transformer", "qpl_only", "stats_only", "full_d2former",
                "featnorm_ctrl_cls_only", "featnorm_ctrl_stats"]
    out = [
        r"\begin{table}[t]", r"\centering", r"\scriptsize",
        r"\caption{Exact parameter counts (total / trainable) per dataset and ablation "
        r"variant, computed from the instantiated model. QPL's growth is intrinsic to the "
        r"$[F\times T\times d]$ piecewise-linear weight ($T{=}128$); statistical aggregation "
        r"with fusion adds a fixed $\mathrm{LayerNorm}(4d)+\mathrm{Linear}(4d\to d)$.}",
        r"\label{tab:d2former-ablation-params}",
        r"\begin{tabular}{ll" + "r" * len(variants) + r"}",
        r"\toprule",
        r"Dataset & & " + " & ".join(
            {"base_transformer": "Base", "qpl_only": "+QPL", "stats_only": "+stat.agg.",
             "full_d2former": "Full", "featnorm_ctrl_cls_only": "Base\\,(no FN)",
             "featnorm_ctrl_stats": "stat.agg.\\,(no FN)"}[v] for v in variants) + r" \\",
        r"\midrule",
    ]
    for ds in L.DATASETS:
        tot = " & ".join(_pm(idx.get((ds, v), {}).get("total_param_count")) for v in variants)
        tr = " & ".join(_pm(idx.get((ds, v), {}).get("trainable_param_count")) for v in variants)
        out.append(rf"{DS_LABEL[ds]} & total & {tot} \\")
        out.append(rf" & trainable & {tr} \\")
        out.append(r"\addlinespace")
    out[-1] = r"\bottomrule"
    out += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def main():
    j = json.load(open(os.path.join(L.ABL_ROOT, "ablation_results.json")))
    rows = j["rows"]

    files = {
        "ablation_table_primary.tex": table_metrics(
            rows, ["base_transformer", "qpl_only", "stats_only", "full_d2former"],
            r"D\textsuperscript{2}Former standardized ablation (seed 42). Each row trains on "
            r"real traffic only; checkpoint selected by validation balanced accuracy; TRTR on "
            r"the real 30\% test partition, TRTS on the common-per-class-budget synthetic "
            r"subsets. \emph{Gap} $=$ TRTR $-$ Mean TRTS. \texttt{full\_d2former} reuses the "
            r"committed seed-42 checkpoint.",
            "tab:d2former-ablation-primary"),
        "ablation_table_featnorm_controls.tex": table_metrics(
            rows, ["featnorm_ctrl_cls_only", "featnorm_ctrl_stats"],
            r"FeatureNorm sensitivity analysis (standard tokenizer, \texttt{--no\_feat\_norm}). "
            r"Reported separately from the primary ablation: QPL structurally bypasses the "
            r"per-sample FeatureNorm that the standard tokenizer applies by default, so these "
            r"two cells isolate that normalisation's effect. Not part of the $2\times2$.",
            "tab:d2former-ablation-featnorm"),
        "ablation_table_params.tex": table_params(rows),
    }
    for name, txt in files.items():
        p = os.path.join(L.ABL_ROOT, name)
        with open(p, "w") as f:
            f.write("% AUTOGENERATED by extended/ablation/emit_latex.py -- do not hand-edit.\n")
            f.write("% Copy into the paper manually; this script never touches paper source.\n")
            f.write(txt)
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
