"""
plot_pca_tworegimes.py
----------------------
Main-paper two-panel PCA figure for the subsection
"Synthetic Fidelity Depends on the Dataset and Generator".

  (a) APA-DDoS / TabDiff   — discriminator AUROC = 0.548 (indistinguishable)
  (b) BCCC     / TabDDPM   — discriminator AUROC = 1.000 (perfectly separable)

This figure is built with the EXACT plotting pipeline of the full appendix PCA
figures (plot_fidelity.plot_pca_scatter → _scatter_panels → _kde2d):

  * data loading / subsampling : plot_fidelity._load_dataset  (real → 30k rows,
    every generator → 30k rows) then plot_fidelity._prep_scatter (→ 3k rows each,
    seed 42, shared numeric feature set).
  * PCA fitting rule           : ONE PCA fitted jointly to the real sample and
    ALL FIVE generators within each dataset — X_all = vstack([real] + [every
    generator]); one MinMaxScaler on that combined matrix; one PCA(2, seed 42).
    Each panel then only *displays* the real and the selected generator slices
    of that shared projection. (This is the same rule the appendix pca_APA.pdf
    / pca_BCCC.pdf use — NOT a separate PCA per real-generator pair.)
  * density rendering          : plot_fidelity._kde2d, called with the identical
    arguments used in _scatter_panels (real: dashed, fill_alpha 0.10,
    line_alpha 0.70, lw 0.9; generated: solid, fill_alpha 0.18, line_alpha
    0.90, lw 1.1). The Nature-Methods rcParams theme is inherited by importing
    plot_fidelity.

Only the generator contour colour is overridden (APA TabDiff → #009E73,
BCCC TabDDPM → #0072B2) and the panels are relabelled; nothing else about the
appearance departs from the appendix figures.

Outputs (overwritten):
  results/figures/pca_two_regimes.pdf
  results/figures/pca_two_regimes.preview.png

Usage
-----
  python plot_pca_tworegimes.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASETS
# Importing plot_fidelity applies its publication rcParams theme and gives us
# the very same density-rendering / data-prep code the appendix figures use.
import plot_fidelity as pf
from plot_fidelity import _kde2d, _load_dataset, _prep_scatter, N_PCA_POINTS, REAL_COLOR, FIG_DPI

# All five generators participate in the joint PCA fit (appendix rule).
ALL_GENERATORS = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]

PANELS = [
    {"dataset": "APA",  "target": "TabDiff", "color": "#009E73", "auroc": 0.548,
     "title": "(a) APA-DDoS / TabDiff"},
    {"dataset": "BCCC", "target": "TabDDPM", "color": "#0072B2", "auroc": 1.000,
     "title": "(b) BCCC / TabDDPM"},
]

FIGURES_ROOT = Path(__file__).parent / "results" / "figures"
CACHE_PATH = Path(__file__).parent / "results" / "cache" / "pca_two_regimes_joint.npz"
OUT_PDF = FIGURES_ROOT / "pca_two_regimes.pdf"
OUT_PNG = FIGURES_ROOT / "pca_two_regimes.preview.png"


def build_panel(spec: dict, use_cache: bool = True) -> dict:
    """Load one dataset, fit ONE joint PCA over real + all five generators
    (identical to plot_fidelity.plot_pca_scatter), and return the projected
    real and selected-generator point clouds plus the explained variance.

    The (multi-GB) load + joint PCA is cached per
    (dataset, target, generators, N_PCA_POINTS); layout-only reruns are instant.
    """
    key = f"{spec['dataset']}_{spec['target']}_{'-'.join(ALL_GENERATORS)}_n{N_PCA_POINTS}"
    if use_cache and CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=True) as d:
            if f"{key}__real2d" in d.files:
                meta = json.loads(str(d[f"{key}__meta"]))
                return {"spec": spec, "real_2d": d[f"{key}__real2d"],
                        "gen_2d": d[f"{key}__gen2d"], "ev": d[f"{key}__ev"], **meta}

    cfg = DATASETS[spec["dataset"]]
    real_sub, gen_dfs, num_cols, label_col = _load_dataset(cfg, ALL_GENERATORS)
    missing = [g for g in ALL_GENERATORS if g not in gen_dfs]
    if missing:
        raise RuntimeError(f"{spec['dataset']}: generators not loaded: {missing} "
                           f"— joint PCA would not match the appendix figure.")

    r_arr, g_arrs, valid = _prep_scatter(real_sub, gen_dfs, num_cols, N_PCA_POINTS)
    if r_arr is None:
        raise RuntimeError(f"{spec['dataset']}: <2 shared numeric features.")

    # ── joint PCA over real + ALL generators (appendix rule) ──────────────
    X_all = np.vstack([r_arr] + list(g_arrs.values()))
    X_scaled = MinMaxScaler().fit_transform(X_all)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    ev = pca.explained_variance_ratio_

    n_r = len(r_arr)
    cursor, gen_2d = n_r, None
    for g, arr in g_arrs.items():
        seg = X_2d[cursor: cursor + len(arr)]
        cursor += len(arr)
        if g == spec["target"]:
            gen_2d = seg
    if gen_2d is None:
        raise RuntimeError(f"{spec['dataset']}: target {spec['target']} missing.")

    meta = {"n_features": len(valid), "n_generators": len(g_arrs),
            "n_real": int(n_r), "n_gen": int(len(gen_2d)), "features": list(valid)}

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=True) as d:
            cached = {k: d[k] for k in d.files}
    cached[f"{key}__real2d"] = X_2d[:n_r]
    cached[f"{key}__gen2d"] = gen_2d
    cached[f"{key}__ev"] = ev
    cached[f"{key}__meta"] = json.dumps(meta)
    np.savez(CACHE_PATH, **cached)

    return {"spec": spec, "real_2d": X_2d[:n_r], "gen_2d": gen_2d, "ev": ev, **meta}


def _contour_bbox(ax):
    xs, ys = [], []
    for coll in ax.collections:
        coll.sticky_edges.x[:] = []
        coll.sticky_edges.y[:] = []
        for path in coll.get_paths():
            v = path.vertices
            if len(v):
                xs.append(v[:, 0]); ys.append(v[:, 1])
    if not xs:
        return None
    x = np.concatenate(xs); y = np.concatenate(ys)
    return x.min(), x.max(), y.min(), y.max()


def render(panels: list[dict]) -> None:
    # figsize matches _scatter_panels for a two-panel row (3.6 in / panel),
    # set to the exact 7.16 in text width; extra height holds the shared legend.
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 3.7),
                             dpi=FIG_DPI, squeeze=False)
    fig.patch.set_facecolor("white")

    for ax, p in zip(axes[0], panels):
        spec = p["spec"]
        r2d, g2d, ev = p["real_2d"], p["gen_2d"], p["ev"]

        # ── identical density rendering to _scatter_panels ───────────────
        _kde2d(ax, r2d[:, 0], r2d[:, 1], REAL_COLOR,
               fill_alpha=0.10, line_alpha=0.70, ls="--", lw=0.9)
        _kde2d(ax, g2d[:, 0], g2d[:, 1], spec["color"],
               fill_alpha=0.18, line_alpha=0.90, ls="-", lw=1.1)

        ax.set_title(spec["title"], pad=13, fontweight="bold")
        ax.text(0.5, 1.012, f"AUROC = {spec['auroc']:.3f}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontweight="normal", fontsize=8.5, color="#333333")
        ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}%)")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Requirement: every outer contour closes inside the panel. _kde2d's
        # filled QuadContourSets carry sticky edges that a later draw-time
        # autoscale snaps to, so frame explicitly on the drawn-contour bbox
        # plus ~6% padding and lock autoscaling off.
        bb = _contour_bbox(ax)
        if bb is not None:
            x0, x1, y0, y1 = bb
            px, py = (x1 - x0) * 0.08, (y1 - y0) * 0.08
            ax.set_xlim(x0 - px, x1 + px)
            ax.set_ylim(y0 - py, y1 + py)
        ax.set_autoscale_on(False)
        p["_view"] = (ax.get_xlim(), ax.get_ylim())

    real_h = Line2D([0], [0], color=REAL_COLOR, lw=1.2, ls="--", label="Real")
    gen_hs = [Line2D([0], [0], color=PANELS[0]["color"], lw=1.4, ls="-", label="TabDiff"),
              Line2D([0], [0], color=PANELS[1]["color"], lw=1.4, ls="-", label="TabDDPM")]
    fig.legend(handles=[real_h] + gen_hs, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.99), frameon=False,
               handlelength=2.2, columnspacing=1.8)

    fig.tight_layout(h_pad=1.0, w_pad=0.8, rect=(0, 0, 1, 0.87))

    # Re-assert the framed view (tight_layout / legend / draw can disturb it)
    # and verify no contour path escapes its panel.
    fig.canvas.draw()
    for ax, p in zip(axes[0], panels):
        (x0, x1), (y0, y1) = p["_view"]
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        for coll in ax.collections:
            for path in coll.get_paths():
                v = path.vertices
                if len(v):
                    assert (v[:, 0].min() >= x0 and v[:, 0].max() <= x1 and
                            v[:, 1].min() >= y0 and v[:, 1].max() <= y1), (
                                f"contour outside panel {p['spec']['title']}")

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    panels = []
    for spec in PANELS:
        print(f"\n══ {spec['dataset']} — joint PCA over real + {ALL_GENERATORS} ══")
        p = build_panel(spec)
        panels.append(p)
        ev = p["ev"]
        print(f"   shared numeric features : {p['n_features']}")
        print(f"   points per source       : real {p['n_real']:,} / "
              f"{spec['target']} {p['n_gen']:,}  ({p['n_generators']} gens in fit)")
        print(f"   PC1 / PC2 explained var : {ev[0]*100:.1f}% / {ev[1]*100:.1f}%")

    render(panels)
    w_in = 7.16
    print(f"\nSaved {OUT_PDF}")
    print(f"Saved {OUT_PNG}")
    print(f"\nPCA fitting rule: (a) ONE PCA fitted jointly to the real sample "
          f"and all five generators within each dataset — same as pca_APA.pdf / "
          f"pca_BCCC.pdf.")


if __name__ == "__main__":
    main()
