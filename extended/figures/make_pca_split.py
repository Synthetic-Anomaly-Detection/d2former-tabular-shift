"""PCA figure for the DSN paper, split into two single-column panels.

Keeps the original format of pca_two_regimes.pdf exactly (same rcParams theme from
plot_fidelity, same _kde2d density rendering, colours, title + AUROC line, axis
labels, framing rule); only the layout changes: each panel becomes its own
3.5 in wide figure with its own legend, so the two can be stacked in one column.
Uses the cached joint-PCA coordinates of the fixed generators (no data reload).

Run with: /path/to/env/bin/python make_pca_split.py
"""
import importlib.util, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = Path("/path/to/repo")
FIX = R / "extended/fix_generation/fidelity"
OUT = R / "0508/paper_draft/v_dsn2027/figures"
spec = importlib.util.spec_from_file_location("config", FIX / "config.py")
cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg); sys.modules["config"] = cfg
sys.path.insert(0, str(R / "0508/generation_verification"))
import plot_pca_tworegimes as pc
from plot_fidelity import _kde2d, REAL_COLOR

pc.CACHE_PATH = FIX / "figures/cache_pca_two_regimes_fixed.npz"
au = pd.read_csv(FIX / "results/fidelity_results.csv").set_index(["dataset", "generator"]).detection_auroc
NAMES = {"APA": "pca_apa_tabdiff", "BCCC": "pca_bccc_tabddpm"}

for s in pc.PANELS:
    s["auroc"] = float(au[(s["dataset"], s["target"])])
    p = pc.build_panel(s, use_cache=True)
    r2d, g2d, ev = p["real_2d"], p["gen_2d"], p["ev"]
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    fig.patch.set_facecolor("white")
    _kde2d(ax, r2d[:, 0], r2d[:, 1], REAL_COLOR, fill_alpha=0.10, line_alpha=0.70, ls="--", lw=0.9)
    _kde2d(ax, g2d[:, 0], g2d[:, 1], s["color"], fill_alpha=0.18, line_alpha=0.90, ls="-", lw=1.1)
    ax.set_title(s["title"], pad=13, fontweight="bold")
    ax.text(0.5, 1.012, f"AUROC = {s['auroc']:.3f}", transform=ax.transAxes, ha="center", va="bottom",
            fontweight="normal", fontsize=8.5, color="#333333")
    ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}%)"); ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}%)")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("white")
    for sp in ax.spines.values(): sp.set_visible(False)
    x0, x1, y0, y1 = pc._contour_bbox(ax)
    px, py = (x1 - x0) * 0.08, (y1 - y0) * 0.08
    view = ((x0 - px, x1 + px), (y0 - py, y1 + py))
    ax.set_xlim(*view[0]); ax.set_ylim(*view[1]); ax.set_autoscale_on(False)
    ax.legend(handles=[Line2D([0], [0], color=REAL_COLOR, lw=1.2, ls="--", label="Real"),
                       Line2D([0], [0], color=s["color"], lw=1.4, ls="-", label=s["target"])],
              loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False,
              handlelength=2.2, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.canvas.draw(); ax.set_xlim(*view[0]); ax.set_ylim(*view[1])
    for coll in ax.collections:
        for path in coll.get_paths():
            v = path.vertices
            if len(v):
                assert v[:, 0].min() >= view[0][0] and v[:, 0].max() <= view[0][1] \
                    and v[:, 1].min() >= view[1][0] and v[:, 1].max() <= view[1][1], "contour outside panel"
    fig.savefig(OUT / f"{NAMES[s['dataset']]}.pdf"); fig.savefig(OUT / f"{NAMES[s['dataset']]}.png", dpi=220)
    plt.close(fig); print("saved", NAMES[s["dataset"]], "AUROC", s["auroc"])
