# -*- coding: utf-8 -*-
"""Stage-2 analysis: 2x2 factorial effects, pairwise contrasts, ranks, consistency.

Reads ablation_results.json (from collect_ablation_results.py); emits:
  ablation_analysis.json
  ablation_analysis.txt              human-readable summary
  ablation_table_analysis.tex        macro Mean TRTS / worst-gen TRTS / gap / avg rank per variant
  ablation_table_factorial.tex       2x2 factorial effects (QPL main, stat-agg main, interaction)
  ablation_table_contributions.tex   simple pairwise contrasts vs Base + consistency flags

Metric orientation:
  * Mean TRTS, worst-generator TRTS : higher = better real-to-synthetic transfer
  * transfer gap (TRTR - Mean TRTS) : lower = better (less degradation on synthetic)
  TRTS = "train real, test synthetic": the detector is trained on real traffic and
  evaluated on generator output, so TRTS measures REAL-TO-SYNTHETIC transfer.

2x2 factorial (factors: tokenizer {standard, QPL}, aggregation {CLS-only, stat-agg+fusion}):
    QPL main effect         = 1/2 * [ (QPL only - Base) + (Full - Stat-agg only) ]
    Stat-agg main effect    = 1/2 * [ (Stat-agg only - Base) + (Full - QPL only) ]
    Interaction effect      = Full + Base - QPL only - Stat-agg only
Computed per dataset and macro-averaged over datasets with all 4 primary cells COMPLETE,
separately for Mean TRTS, worst-generator TRTS, and transfer gap.

The simple pairwise contrasts (QPL only - Base, Stat-agg only - Base, Full - Base) are
ALSO reported, but are explicitly NOT the factorial main effects.

Everything here is descriptive at seed 42. No significance testing, no universal-superiority
claim. Per-dataset results are preserved so heterogeneous effects stay visible.
Pure stdlib.
"""
from __future__ import annotations
import json
import os
import statistics
import sys

import ablation_lib as L

BASE, QPL, STAT, FULL = "base_transformer", "qpl_only", "stats_only", "full_d2former"
PRIMARY = [BASE, QPL, STAT, FULL]
PLABEL = {BASE: "Base Transformer", QPL: "QPL only",
          STAT: "Statistical aggregation only", FULL: "Full D2Former"}
METRICS = [("mean_trts", "Mean TRTS", "higher-better"),
           ("worst_trts", "Worst-generator TRTS", "higher-better"),
           ("gap", "Transfer gap (TRTR - Mean TRTS)", "lower-better")]
EPS = 5e-4


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fractional_ranks(scores):
    have = {k: v for k, v in scores.items() if v is not None}
    order = sorted(have, key=lambda k: -have[k])
    ranks, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(have[order[j + 1]] - have[order[i]]) < 1e-12:
            j += 1
        avg = (i + j) / 2 + 1
        for k in order[i:j + 1]:
            ranks[k] = avg
        i = j + 1
    return ranks


def _consistency(vals, lower_better=False, neutral=False):
    xs = [v for v in vals if v is not None]
    if not xs:
        return "no data"
    signs = set("+" if x > EPS else "-" if x < -EPS else "0" for x in xs)
    nz = signs - {"0"}
    if not nz:
        return "negligible on every dataset (|effect| < 5e-4)"
    if neutral:  # for the interaction term: report additivity, not better/worse
        if nz == {"+"}:
            return "consistently super-additive"
        if nz == {"-"}:
            return "consistently sub-additive"
        return "DATASET-DEPENDENT (interaction sign differs across datasets)"
    improve = "-" if lower_better else "+"
    worsen = "+" if lower_better else "-"
    if nz == {improve}:
        return "consistently improves"
    if nz == {worsen}:
        return "consistently worsens"
    return "DATASET-DEPENDENT (sign differs across datasets)"


def main():
    j = json.load(open(os.path.join(L.ABL_ROOT, "ablation_results.json")))
    rows = {(r["dataset"], r["variant"]): r for r in j["rows"]}

    complete = [ds for ds in L.DATASETS
                if all(rows.get((ds, v), {}).get("status") == "COMPLETE" for v in PRIMARY)]
    incomplete = [ds for ds in L.DATASETS if ds not in complete]

    # per-dataset raw metric values
    val = {}   # (ds, variant) -> {metric: value}
    for ds in L.DATASETS:
        for v in PRIMARY:
            r = rows.get((ds, v), {})
            val[(ds, v)] = {
                "mean_trts": _num(r.get("mean_trts")),
                "worst_trts": _num(r.get("worst_trts")),
                "worst_trts_generator": r.get("worst_trts_generator") or None,
                "gap": _num(r.get("trtr_minus_mean_trts")),
                "trtr": _num(r.get("trtr_balanced_accuracy")),
                "val_ba": _num(r.get("selected_val_balanced_accuracy")),
                "total_params": r.get("total_param_count"),
                "trainable_params": r.get("trainable_param_count"),
            }

    # ranks by Mean TRTS
    ranks = {ds: fractional_ranks({v: val[(ds, v)]["mean_trts"] for v in PRIMARY})
             for ds in complete}

    # ---- macro summary per variant (item 7 + 8) ----
    macro = {}
    for v in PRIMARY:
        g = lambda m: [val[(ds, v)][m] for ds in complete if val[(ds, v)][m] is not None]
        macro[v] = {
            "macro_mean_trts": statistics.fmean(g("mean_trts")) if g("mean_trts") else None,
            "macro_worst_generator_trts": statistics.fmean(g("worst_trts")) if g("worst_trts") else None,
            "macro_trtr": statistics.fmean(g("trtr")) if g("trtr") else None,
            "macro_transfer_gap": statistics.fmean(g("gap")) if g("gap") else None,
            "avg_rank_by_mean_trts": statistics.fmean([ranks[ds][v] for ds in complete]) if complete else None,
            "n_datasets": len(g("mean_trts")),
        }

    # ---- 2x2 factorial effects (item: proper main effects + interaction) ----
    def eff(ds, metric):
        b, q, s, f = (val[(ds, BASE)][metric], val[(ds, QPL)][metric],
                      val[(ds, STAT)][metric], val[(ds, FULL)][metric])
        if None in (b, q, s, f):
            return None
        return {
            "qpl_main": 0.5 * ((q - b) + (f - s)),
            "statagg_main": 0.5 * ((s - b) + (f - q)),
            "interaction": (f + b) - q - s,
        }

    factorial = {"per_dataset": {}, "macro": {}, "consistency": {}}
    for mkey, mname, orient in METRICS:
        lower_better = (orient == "lower-better")
        pd_eff = {ds: eff(ds, mkey) for ds in complete}
        factorial["per_dataset"][mkey] = pd_eff
        for comp in ("qpl_main", "statagg_main", "interaction"):
            xs = [pd_eff[ds][comp] for ds in complete if pd_eff[ds]]
            factorial["macro"].setdefault(mkey, {})[comp] = statistics.fmean(xs) if xs else None
            factorial["macro"].setdefault(mkey, {})[comp + "_range"] = [min(xs), max(xs)] if xs else None
            factorial["consistency"].setdefault(mkey, {})[comp] = _consistency(
                xs, lower_better=lower_better, neutral=(comp == "interaction"))

    # ---- simple pairwise contrasts vs Base (NOT factorial main effects) ----
    contrasts = {}
    for v in (QPL, STAT, FULL):
        contrasts[v] = {"per_dataset": {}, "macro": {}, "consistency": {}}
        for mkey, mname, orient in METRICS:
            lower_better = (orient == "lower-better")
            pd_c = {}
            for ds in complete:
                a, b = val[(ds, v)][mkey], val[(ds, BASE)][mkey]
                pd_c[ds] = (a - b) if (a is not None and b is not None) else None
            contrasts[v]["per_dataset"][mkey] = pd_c
            xs = [x for x in pd_c.values() if x is not None]
            contrasts[v]["macro"][mkey] = statistics.fmean(xs) if xs else None
            contrasts[v]["macro"][mkey + "_range"] = [min(xs), max(xs)] if xs else None
            contrasts[v]["consistency"][mkey] = _consistency(xs, lower_better=lower_better)

    analysis = {
        "complete_datasets": complete,
        "incomplete_datasets": incomplete,
        "metric_orientation": {m[0]: m[2] for m in METRICS},
        "trts_definition": "train real, test synthetic -> TRTS measures real-to-synthetic transfer",
        "per_dataset_values": {f"{ds}|{v}": val[(ds, v)] for ds in L.DATASETS for v in PRIMARY},
        "ranks_by_mean_trts_per_dataset": ranks,
        "macro_per_variant": macro,
        "factorial_2x2": {
            "definitions": {
                "qpl_main_effect": "0.5 * [ (QPL only - Base) + (Full - Stat-agg only) ]",
                "statagg_main_effect": "0.5 * [ (Stat-agg only - Base) + (Full - QPL only) ]",
                "interaction_effect": "Full + Base - QPL only - Stat-agg only",
            },
            "per_dataset": factorial["per_dataset"],
            "macro": factorial["macro"],
            "consistency": factorial["consistency"],
        },
        "simple_pairwise_contrasts_vs_base": {
            "note": "These are NOT the 2x2 factorial main effects; they are single-cell "
                    "differences and confound the two factors when both change.",
            "data": contrasts,
        },
        "caveats": [
            "Seed 42 only; all effects are descriptive point estimates.",
            "No significance testing is performed or implied.",
            "This ablation identifies which components help real-to-synthetic transfer and "
            "on which datasets; it does NOT establish universal superiority of D2Former.",
            "Datasets flagged DATASET-DEPENDENT show a sign change of the effect across datasets; "
            "per-dataset numbers are retained so this heterogeneity stays visible.",
        ],
    }
    with open(os.path.join(L.ABL_ROOT, "ablation_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2)

    _write_txt(analysis, complete, incomplete, val, ranks, macro, factorial, contrasts)
    _write_latex(macro, factorial, contrasts, complete)
    return 0


def _f(x, p=4):
    return "--" if x is None else f"{x:+.{p}f}" if isinstance(x, float) else str(x)


def _fp(x, p=3):
    return "--" if x is None else f"{x:.{p}f}"


def _write_txt(a, complete, incomplete, val, ranks, macro, factorial, contrasts):
    o = []
    o.append("D2Former standardized ablation - Stage 2 analysis (seed 42, descriptive)")
    o.append("=" * 72)
    o.append(f"complete datasets : {complete}")
    if incomplete:
        o.append(f"INCOMPLETE (excluded from macro/factorial): {incomplete}")
    o.append("TRTS = train real / test synthetic  =>  measures REAL-TO-SYNTHETIC transfer.")
    o.append("Mean TRTS, Worst-gen TRTS: higher better.  Transfer gap: lower better.")
    o.append("")
    o.append("[per-dataset raw values]")
    for ds in L.DATASETS:
        o.append(f"  {ds}")
        for v in PRIMARY:
            d = val[(ds, v)]
            rk = ranks.get(ds, {}).get(v)
            o.append(f"    {PLABEL[v]:30s} valBA={_fp(d['val_ba'])} TRTR={_fp(d['trtr'])} "
                     f"MeanTRTS={_fp(d['mean_trts'])} WorstTRTS={_fp(d['worst_trts'])}"
                     f"({d['worst_trts_generator']}) gap={_fp(d['gap'])} "
                     f"rank={_fp(rk,1) if rk else '--'}")
    o.append("")
    o.append("[7/8] macro over complete datasets")
    o.append(f"  {'variant':30s} {'MeanTRTS':>9s} {'WorstTRTS':>10s} {'TRTR':>7s} {'gap':>7s} {'avgRank':>8s}")
    for v in PRIMARY:
        m = macro[v]
        o.append(f"  {PLABEL[v]:30s} {_fp(m['macro_mean_trts']):>9s} "
                 f"{_fp(m['macro_worst_generator_trts']):>10s} {_fp(m['macro_trtr']):>7s} "
                 f"{_fp(m['macro_transfer_gap']):>7s} {_fp(m['avg_rank_by_mean_trts'],2):>8s}")
    o.append("")
    o.append("[2x2 FACTORIAL EFFECTS]  (per dataset ; macro [min,max])")
    o.append("  QPL main      = 1/2 [ (QPL only - Base) + (Full - Stat-agg only) ]")
    o.append("  Stat-agg main = 1/2 [ (Stat-agg only - Base) + (Full - QPL only) ]")
    o.append("  Interaction   = Full + Base - QPL only - Stat-agg only")
    for mkey, mname, orient in METRICS:
        o.append(f"  --- {mname}  ({orient}) ---")
        for comp, clab in [("qpl_main", "QPL main effect"),
                           ("statagg_main", "Stat-agg main effect"),
                           ("interaction", "Interaction effect")]:
            per = "  ".join(f"{ds}:{_f(factorial['per_dataset'][mkey][ds][comp]) if factorial['per_dataset'][mkey].get(ds) else '--'}"
                            for ds in complete)
            mac = factorial["macro"][mkey][comp]
            rng = factorial["macro"][mkey][comp + "_range"]
            cons = factorial["consistency"][mkey][comp]
            o.append(f"    {clab:22s} macro={_f(mac)}  range={[round(x,4) for x in rng] if rng else '--'}  [{cons}]")
            o.append(f"        {per}")
    o.append("")
    o.append("[SIMPLE PAIRWISE CONTRASTS vs Base]  (NOT factorial main effects; confounded)")
    for v in (QPL, STAT, FULL):
        o.append(f"  {PLABEL[v]} - Base:")
        for mkey, mname, orient in METRICS:
            c = contrasts[v]
            per = "  ".join(f"{ds}:{_f(c['per_dataset'][mkey][ds])}" for ds in complete)
            o.append(f"    {mname:34s} macro={_f(c['macro'][mkey])} "
                     f"range={[round(x,4) for x in c['macro'][mkey+'_range']] if c['macro'][mkey+'_range'] else '--'} "
                     f"[{c['consistency'][mkey]}]")
            o.append(f"        {per}")
    o.append("")
    o.append("[10] Consistency vs dataset-dependence -- see the bracketed flags above.")
    o.append("")
    for c in a["caveats"]:
        o.append(f"CAVEAT: {c}")
    txt = "\n".join(o)
    with open(os.path.join(L.ABL_ROOT, "ablation_analysis.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


def _write_latex(macro, factorial, contrasts, complete):
    P = {BASE: "Base Transformer", QPL: "QPL only", STAT: "Stat.\\ agg.\\ only",
         FULL: "Full D\\textsuperscript{2}Former"}
    hdr = "% AUTOGENERATED by analyze_ablation.py -- copy manually; never touches paper source.\n"

    a = [hdr, r"\begin{table}[t]\centering\small",
         r"\caption{Ablation summary, macro-averaged over the " + str(len(complete)) +
         r" datasets with all four primary variants complete (seed 42, descriptive). "
         r"Mean TRTS / worst-generator TRTS higher is better (real-to-synthetic transfer); "
         r"gap $=$ TRTR $-$ Mean TRTS, lower is better; rank by Mean TRTS, ties averaged.}",
         r"\label{tab:d2former-ablation-summary}",
         r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Variant & Macro Mean TRTS & Macro Worst TRTS & Macro Gap & Avg.\ rank \\", r"\midrule"]
    for v in PRIMARY:
        m = macro[v]
        a.append(f"{P[v]} & {_fp(m['macro_mean_trts'])} & {_fp(m['macro_worst_generator_trts'])} "
                 f"& {_fp(m['macro_transfer_gap'])} & {_fp(m['avg_rank_by_mean_trts'],2)} \\\\")
    a += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # factorial table
    fr = [hdr, r"\begin{table}[t]\centering\small",
          r"\caption{$2\times2$ factorial effects (seed 42, descriptive; no significance "
          r"testing). Factors: numerical tokenizer (standard vs QPL) and aggregation "
          r"(CLS-only vs statistical aggregation with fusion). "
          r"QPL main $=\tfrac12[(\text{QPL only}-\text{Base})+(\text{Full}-\text{stat.\ agg.\ only})]$; "
          r"stat.\ agg.\ main $=\tfrac12[(\text{stat.\ agg.\ only}-\text{Base})+(\text{Full}-\text{QPL only})]$; "
          r"interaction $=\text{Full}+\text{Base}-\text{QPL only}-\text{stat.\ agg.\ only}$. "
          r"For Mean/Worst TRTS, $+$ is better; for the gap, $-$ is better.}",
          r"\label{tab:d2former-ablation-factorial}",
          r"\begin{tabular}{ll" + "r" * len(complete) + r"r}", r"\toprule",
          r"Metric & Effect & " + " & ".join(complete) + r" & Macro \\", r"\midrule"]
    for mkey, mname, orient in METRICS:
        for i, (comp, clab) in enumerate([("qpl_main", "QPL main"),
                                          ("statagg_main", "stat.\\ agg.\\ main"),
                                          ("interaction", "interaction")]):
            mcell = mname if i == 0 else ""
            cells = []
            for ds in complete:
                e = factorial["per_dataset"][mkey].get(ds)
                cells.append(_f(e[comp]) if e else "--")
            fr.append(f"{mcell} & {clab} & " + " & ".join(cells) +
                      f" & {_f(factorial['macro'][mkey][comp])} \\\\")
        fr.append(r"\addlinespace")
    fr[-1] = r"\bottomrule"
    fr += [r"\end{tabular}", r"\end{table}", ""]

    # pairwise contrasts table
    ct = [hdr, r"\begin{table}[t]\centering\small",
          r"\caption{Simple pairwise contrasts against the Base Transformer "
          r"(\emph{not} the $2\times2$ factorial main effects: each changes one cell only "
          r"and, for \text{Full}$-$\text{Base}, both factors at once). Mean TRTS shown; "
          r"seed 42, descriptive. Last column flags whether the sign holds across datasets.}",
          r"\label{tab:d2former-ablation-contrast}",
          r"\begin{tabular}{l" + "r" * len(complete) + r"l}", r"\toprule",
          r"Contrast ($\Delta$ Mean TRTS) & " + " & ".join(complete) + r" & Consistency \\", r"\midrule"]
    for v, tag in [(QPL, "QPL only $-$ Base"), (STAT, "stat.\\ agg.\\ only $-$ Base"),
                   (FULL, "Full $-$ Base")]:
        cells = [_f(contrasts[v]["per_dataset"]["mean_trts"].get(ds)) for ds in complete]
        cons = contrasts[v]["consistency"]["mean_trts"].replace("_", r"\_")
        ct.append(f"{tag} & " + " & ".join(cells) + f" & {cons} \\\\")
    ct += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    for name, body in [("ablation_table_analysis.tex", a),
                       ("ablation_table_factorial.tex", fr),
                       ("ablation_table_contributions.tex", ct)]:
        with open(os.path.join(L.ABL_ROOT, name), "w") as f:
            f.write("\n".join(body))
    print("wrote ablation_table_analysis.tex, ablation_table_factorial.tex, "
          "ablation_table_contributions.tex")


if __name__ == "__main__":
    sys.exit(main())
