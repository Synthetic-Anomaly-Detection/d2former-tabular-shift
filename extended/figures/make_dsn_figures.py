"""All data figures for the DSN 2027 paper, drawn with ONE shared style.

Every figure is drawn at its exact printed width (IEEE two-column: text width 7.16in,
column width 3.5in), so the font sizes below are the sizes that appear in print:
  panel titles 7.5pt bold, axis and tick labels 6.5pt, cell values 6.5pt bold,
  colorbar ticks and legends 6pt, font DejaVu Sans, white cell borders.
Fidelity heatmaps use YlOrRd; label agreement uses Blues (different quantity, different colours).

Outputs (figures/):
  fidelity_heatmaps.pdf   text width, 3 panels (W1, PCD, discriminator AUROC)
  label_agreement.pdf     column width (pitfall 3)
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

R = Path("/path/to/repo")
FID = R / "extended/fix_generation/fidelity/results/fidelity_results.csv"
ORACLE = R / "extended/results/oracle_agreement.csv"
PCA = R / "extended/fix_generation/fidelity/figures/cache_pca_two_regimes_fixed.npz"
OUT = R / "core/paper_draft/v_dsn2027/figures"; OUT.mkdir(exist_ok=True)

# ---- shared style -------------------------------------------------------------
TEXTW, COLW = 7.16, 3.5
TITLE, LABEL, CELL, SMALL = 7.5, 6.5, 6.5, 6
INK, MUTED = "#222222", "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": LABEL, "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "axes.linewidth": 0.6})
DS = ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]
DSL = ["APA-DDoS", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]
GEN = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]


def heatmap(ax, M, vmin, vmax, cmap, fmt, ylabels=True):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    N = (np.clip(M, vmin, vmax) - vmin) / (vmax - vmin)
    if cmap.endswith("_r"): N = 1 - N
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=CELL, fontweight="bold",
                    color="white" if N[i, j] > 0.62 else INK)
    ax.set_xticks(range(len(GEN))); ax.set_xticklabels(GEN, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(DS))); ax.set_yticklabels(DSL if ylabels else [])
    ax.set_xticks(np.arange(-.5, len(GEN)), minor=True); ax.set_yticks(np.arange(-.5, len(DS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2); ax.tick_params(which="both", length=0, pad=2)
    for s in ax.spines.values(): s.set_visible(False)
    return im


def colorbar(fig, im, ax, label=None):
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, aspect=28)
    cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=SMALL, length=2, width=0.5)
    if label: cb.set_label(label, fontsize=SMALL)
    return cb


def save(fig, name):
    # no bbox cropping: the PDF keeps its exact printed width, so LaTeX does not rescale it
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


# ---- Fig: fidelity heatmaps (text width) --------------------------------------
d = pd.read_csv(FID).set_index(["dataset", "generator"])
def grid(col): return np.array([[d.loc[(ds, g), col] for g in GEN] for ds in DS])
H = 2.0; fig = plt.figure(figsize=(TEXTW, H))
L, PW, CB, GAP, BOT, PH = 0.72, 1.66, 0.07, 0.34, 0.47, 1.28   # inches: left margin, panel, colorbar, gap
panels = [("w1", r"(a) Median normalized $\widehat{W}_1$", 0, 0.13, lambda v: f"{v:.3f}".lstrip("0")),
          ("pcd", "(b) PCD", 0, 0.27, lambda v: f"{v:.3f}".lstrip("0")),
          ("detection_auroc", "(c) Discriminator AUROC", 0.5, 1.0, lambda v: f"{v:.3f}".lstrip("0"))]
for k, (col, title, lo, hi, fmt) in enumerate(panels):
    x = L + k * (PW + 0.05 + CB + GAP)
    ax = fig.add_axes([x / TEXTW, BOT / H, PW / TEXTW, PH / H])
    cax = fig.add_axes([(x + PW + 0.05) / TEXTW, BOT / H, CB / TEXTW, PH / H])
    im = heatmap(ax, grid(col), lo, hi, "YlOrRd", fmt, ylabels=(k == 0))
    ax.set_title(title, fontsize=TITLE, fontweight="bold", color=INK, pad=4)
    cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=SMALL, length=2, width=0.5)
save(fig, "fidelity_heatmaps")

# ---- Fig: label agreement (column width) --------------------------------------
o = pd.read_csv(ORACLE); o = o[o.subsets == "fixed_subsets"]
gmap = {g.lower(): g for g in GEN}; o["generator"] = o.generator.map(gmap)
A = o.pivot(index="dataset", columns="generator", values="agreement").loc[DS, GEN].values * 100
fig, ax = plt.subplots(figsize=(COLW, 1.75), constrained_layout=True)
im = heatmap(ax, A, 40, 100, "Blues", lambda v: f"{v:.0f}")
colorbar(fig, im, ax, "Agreement (%)")
save(fig, "label_agreement")

# PCA figures: see make_pca_split.py (keeps the original PCA format, split into two column-width panels)
print("written:", sorted(p.name for p in OUT.iterdir()))
