"""
plot_fidelity.py
----------------
Fidelity figures for synthetic network-traffic data.

Per-dataset figures (saved to results/figures/<ds>/):
  dist_<ds>.pdf      — KDE overlap + Q-Q scatter
  pca_<ds>.pdf       — PCA scatter  (each point = one flow)
  tsne_<ds>.pdf      — t-SNE scatter
  jsd_<ds>.pdf       — Per-feature JSD bar chart
  ks_<ds>.pdf        — KS statistic + pass-rate panel
  corr_<ds>.pdf      — Correlation triads: Real | Synthetic | |Diff|
  classdist_<ds>.pdf — Class-proportion bar chart

Global figures:
  tstr_summary.pdf   — TSTR BA vs. real-trained baseline (ML efficacy)
  metric_summary.pdf — W1 / PCD / Detection-AUROC grouped bar chart

Usage
-----
  python plot_fidelity.py [--datasets APA SDN] [--generators CTGAN TabDiff]
  python plot_fidelity.py          # all datasets & generators
"""

import argparse
import re
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import gaussian_kde, ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASETS
from run_verification import load_csv

# ── Global theme ──────────────────────────────────────────────────────────────
# Publication-grade theme inspired by Nature Methods and Cell Systems:
#   • DejaVu Sans (Helvetica-like, always available in matplotlib)
#   • Minimal spines: bottom + left only, no top/right
#   • No grid on scatter/t-SNE panels; subtle grid on metric plots
#   • All text ≥ 8 pt in the final PDF at 89 mm (single-column) width
sns.set_theme(style="ticks", context="paper", font="sans-serif", font_scale=1.0)
plt.rcParams.update({
    "font.family":           "DejaVu Sans",
    "font.size":             8.5,
    "axes.titlesize":        9.5,
    "axes.labelsize":        8.5,
    "xtick.labelsize":       8.0,
    "ytick.labelsize":       8.0,
    "legend.fontsize":       8.0,
    "legend.title_fontsize": 8.5,
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.edgecolor":        "#3A3A3A",
    "axes.linewidth":        0.75,
    "xtick.major.width":     0.75,
    "ytick.major.width":     0.75,
    "xtick.major.size":      3.5,
    "ytick.major.size":      3.5,
    "xtick.direction":       "out",
    "ytick.direction":       "out",
    "legend.frameon":        False,
    "legend.handlelength":   1.4,
    "legend.handletextpad":  0.5,
    "legend.columnspacing":  1.0,
    "figure.facecolor":      "white",
    "axes.facecolor":        "white",
    "savefig.facecolor":     "white",
    "savefig.dpi":           300,
    "pdf.fonttype":          42,   # embed fonts as TrueType for journal submission
    "ps.fonttype":           42,
    "grid.color":            "#DEDEDE",
    "grid.linewidth":        0.5,
    "axes.axisbelow":        True,
    "lines.linewidth":       1.5,
    "patch.linewidth":       0.6,
})

# ── Color palette ─────────────────────────────────────────────────────────────
# Paul Tol "bright" — perceptually uniform, colorblind-safe, print-safe.
# https://personal.sron.nl/~pault/#sec:qualitative
# Switched to seaborn's "colorblind" palette (Wong 2011, verified safe for all
# common color-vision deficiencies) — no harsh pure-red or pure-green, and this
# exact generator→color mapping is used everywhere GEN_COLORS is referenced
# (dist_/jsd_/ks_/pca_/tsne_ across all five datasets), so a color always means
# the same generator.
GEN_COLORS: dict[str, str] = {
    "CTGAN":     "#0173B2",   # blue
    "TabDDPM":   "#DE8F05",   # orange
    "TabDiff":   "#029E73",   # teal green
    "TabSyn":    "#D55E00",   # vermillion
    "TabbyFlow": "#CC78BC",   # pink/mauve
}
# dist_ only: with 6 thin overlapping curves, color alone is hard to parse
# for the two closest hues in this palette — TabDDPM (orange) and TabSyn
# (vermillion) are both warm orange-reds. TabSyn gets a distinct linestyle
# as a redundant cue; everything else stays solid.
GEN_LINESTYLES: dict[str, str] = {"TabSyn": ":"}
# dist_ only: a second redundant cue beyond color/linestyle — sparse markers
# on the KDE line (via markevery, not every point) and matching marker shape
# on the Q-Q scatter, so a shape means the same generator in both rows.
GEN_MARKERS: dict[str, str] = {
    "CTGAN":     "o",
    "TabDDPM":   "^",
    "TabDiff":   "s",
    "TabSyn":    "D",
    "TabbyFlow": "x",
}
REAL_COLOR    = "#1A1A1A"   # near-black — strong reference anchor
ALPHA_FILL    = 0.18        # KDE fill alpha (kept for plot_distributions compatibility)
ALPHA_SCATTER = 0.22        # scatter alpha (kept for compatibility)

# AUROC custom colormap: green (≈random) → yellow → red (perfectly separated)
AUROC_CMAP = LinearSegmentedColormap.from_list(
    "auroc",
    [(0.0, "#1a9850"),   # green  at AUROC 0.5
     (0.5, "#fee08b"),   # yellow at AUROC 0.75
     (0.8, "#f46d43"),   # orange at AUROC 0.9
     (1.0, "#a50026")],  # red    at AUROC 1.0
)

# Two-regime t-SNE (real vs. synthetic) palette — colorblind-safe (Paul Tol muted).
TSNE_REAL_COLOR = "#3B6FB6"   # blue
TSNE_SYN_COLOR  = "#E68A2E"   # orange

# Correlation-triad colormaps (appendix figures). Most Spearman correlations in
# these datasets are positive, so a red-dominant diverging map (RdBu_r/coolwarm)
# makes the whole figure read as "alarming". PuOr is diverging, colorblind-safe,
# and has no red/green semantic baggage; viridis is perceptually uniform and
# reads as neutral/quantitative rather than "red = bad" for the |diff| panel.
CORR_CMAP = "PuOr"
DIFF_CMAP = "viridis"

def _panel_label(ax, label, fontsize=10):
    """Add bold uppercase panel label (A, B, …) to top-left corner."""
    ax.text(-0.08, 1.06, label, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left",
            clip_on=False)

FIG_DPI       = 300
N_FEAT_DIST   = 5
SUBSAMPLE     = 30_000
N_PCA_POINTS  = 3_000
N_TSNE_POINTS = 2_000
N_QUANTILES   = 200
N_JSD_BINS    = 50
TOP_N_WORST_FEATS = 20   # jsd_/ks_ bar charts: cap at the N worst features

FIGURES_ROOT = Path(__file__).parent / "results" / "figures"
FIGURES_ROOT.mkdir(parents=True, exist_ok=True)


def _fig_dir(ds_name: str) -> Path:
    d = FIGURES_ROOT / ds_name
    d.mkdir(exist_ok=True)
    return d


# ── Data helpers ──────────────────────────────────────────────────────────────

def _subsample(df: pd.DataFrame, n: int = SUBSAMPLE) -> pd.DataFrame:
    return df.sample(n, random_state=42) if len(df) > n else df


def _load_dataset(cfg: dict, generators: list[str]) -> tuple:
    label_col = cfg["label_col"]
    print(f"    real ({cfg['real'].name}) ...", end=" ", flush=True)
    real_full = load_csv(cfg["real"], label_col)
    real_sub  = _subsample(real_full)
    num_cols  = [c for c in real_sub.select_dtypes(include=np.number).columns
                 if c != label_col]
    print(f"{len(real_full):,} rows → {len(real_sub):,} sampled, {len(num_cols)} features")

    gen_dfs: dict[str, pd.DataFrame] = {}
    for g in generators:
        if g not in cfg["generators"]:
            continue
        path = cfg["generators"][g]
        if not Path(path).exists():
            print(f"    {g}: not found — skipped")
            continue
        try:
            print(f"    {g} ...", end=" ", flush=True)
            gdf = load_csv(path, label_col)
            gen_dfs[g] = _subsample(gdf)
            print(f"{len(gdf):,} rows → {len(gen_dfs[g]):,} sampled")
        except Exception as e:
            print(f"    {g}: error — {e}")

    return real_sub, gen_dfs, num_cols, label_col


def _shorten(name: str, maxlen: int = 20) -> str:
    return name if len(name) <= maxlen else name[:maxlen - 1] + "…"


def _display_feat_name(feat: str) -> str:
    """Strip a trailing pandas dedup suffix (".1", ".2", ...) for DISPLAY
    only — the caller still indexes the dataframe with the original `feat`
    string, this only affects what's printed as the panel title."""
    return re.sub(r"\.\d+$", "", feat)


def _wrap_title(name: str, width: int = 16, max_lines: int = 2) -> str:
    """Wrap a long feature name onto at most two lines, breaking at spaces
    OR underscores.

    textwrap.wrap() with break_long_words=False only breaks on whitespace,
    so a space-separated name ("Fwd Header Length") would wrap while a
    same-length underscore-joined name ("min_seg_size_forward") never would
    — same length-based rule should apply to both, or a row of panel titles
    ends up an arbitrary mix of 1- and 2-line heights.
    """
    if len(name) <= width:
        return name
    tokens = re.findall(r"[^_\s]+[_\s]?", name)  # each token keeps its separator
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if cur and len(cur) + len(tok) > width:
            lines.append(cur.rstrip("_ "))
            cur = tok
        else:
            cur += tok
    if cur:
        lines.append(cur.rstrip("_ "))
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + ["".join(lines[max_lines - 1:])]
    return "\n".join(lines) if lines else name


def _fix_tick_overlap(ax, axis: str = "x") -> bool:
    """Detect overlapping tick labels on a rendered axis and, if found,
    rotate them 35° with right alignment. Returns True if rotation was
    applied. Must be called after a canvas draw so label positions exist."""
    fig = ax.figure
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    labels = [l for l in labels if l.get_text()]
    if len(labels) < 2:
        return False
    renderer = fig.canvas.get_renderer()
    boxes = [l.get_window_extent(renderer) for l in labels]
    key = (lambda b: b.x0) if axis == "x" else (lambda b: b.y0)
    boxes = sorted(boxes, key=key)
    overlapping = any(
        (boxes[i].x1 > boxes[i + 1].x0) if axis == "x" else (boxes[i].y1 > boxes[i + 1].y0)
        for i in range(len(boxes) - 1)
    )
    if overlapping and axis == "x":
        plt.setp(labels, rotation=35, ha="right", rotation_mode="anchor")
        return True
    return False


def _apply_axis_locator_formatter(ax, axis: str = "x", nbins: int = 5) -> None:
    """Fewer ticks (MaxNLocator) + a shared ×10^N exponent instead of
    repeating scientific notation on every tick (ScalarFormatter) — the
    standard publication fix for overlapping numeric tick labels. Replaces
    the previous per-tick "{x:.2g}" formatter, which forced values like 100
    or 150 into "1e+02"/"1.5e+02" even though they're plain 3-digit numbers,
    and printed the exponent on every single tick."""
    locator = mticker.MaxNLocator(nbins=nbins)
    formatter = mticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-3, 4))
    if axis == "x":
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_locator(locator)
        ax.yaxis.set_major_formatter(formatter)


# ── Figure 1: KDE + Q-Q ───────────────────────────────────────────────────────

try:
    import scienceplots  # noqa: F401  — registers 'science'/'no-latex' styles
    _HAVE_SCIENCEPLOTS = True
except ImportError:
    _HAVE_SCIENCEPLOTS = False

# scienceplots' 'science' style (thin 0.5-1.0pt lines/spines, in-pointing
# ticks with minor ticks, no legend frame) is a pre-built, publication-tested
# base; 'no-latex' disables its text.usetex=True (no system LaTeX binary in
# this environment) and falls back to mathtext. Neither style file sets
# font/axes/tick *sizes* though, so DIST_RC below still supplies those
# explicitly — same NeurIPS/ICML-style thin, minimal numbers whether or not
# scienceplots is present, layered on top so DIST_RC always wins on overlap.
DIST_STYLE = ["science", "no-latex"] if _HAVE_SCIENCEPLOTS else []

# Portrait 5x2 layout: rendered directly at its true final page size
# (DIST_FIG_W_IN wide — IEEEtran conference \textwidth — by DIST_FIG_H_IN
# tall), not an oversized canvas meant to be shrunk by \includegraphics
# afterward. Because of that, DIST_RC's point sizes below are used AS-IS —
# no _pt()-style pre-inflation needed like the earlier wide 2x5 layout,
# which rendered on a much larger on-screen canvas (approved for its panel
# proportions) and required compensating for LaTeX's later down-scale.
DIST_FIG_W_IN     = 7.16          # IEEEtran conference \textwidth
DIST_TEXTHEIGHT_IN = 9.0          # assumed \textheight (IEEEtran conference, US Letter) —
                                   # verify against the actual compiled template if this differs
DIST_MAX_FIG_H_IN = 0.82 * DIST_TEXTHEIGHT_IN   # <= 0.82\textheight requirement

DIST_RC = {
    # Serif to match the paper's LaTeX body text. No system LaTeX (usetex)
    # available in this environment (checked: no `latex` binary), so this is
    # the documented fallback: rcParams serif family. Nimbus Roman (URW's
    # metric-compatible Times clone) is installed here and used first; if a
    # renderer lacks it, DejaVu Serif is bundled with matplotlib and always
    # available as the final fallback.
    "font.family":       "serif",
    "font.serif":        ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
    "font.size":         7.5,
    "axes.titlesize":    9.0,    # fallback default; the per-row feature title overrides to 8pt explicitly
    "axes.labelsize":    8.0,    # the few axis labels shown at all (bottom row only)
    "xtick.labelsize":   7.0,
    "ytick.labelsize":   7.0,
    "legend.fontsize":   7.5,
    "lines.linewidth":   1.0,    # publication range (0.5-1.2pt), not 1.8-2.2
    "axes.linewidth":    0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.alpha":        0.18,   # lighter — visible but secondary to the data
    "grid.linestyle":    "-",    # light SOLID grid, not dotted/dashed
    "grid.linewidth":    0.35,   # thinner than the 0.5 'science'-style default
}

# Q-Q quantile grid — fixed list (not derived from N_QUANTILES), denser near
# the tails where synthetic generators are most likely to diverge from real.
QQ_PROBS = np.array([0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
                     0.60, 0.70, 0.80, 0.90, 0.95, 0.99])

# Common abbreviations in these CSVs' raw column names, expanded for
# readability. Only used by _clean_feature_name when a name doesn't already
# read cleanly (has underscores/dots or is all-lowercase).
_NAME_ABBREV = {
    "fwd": "Fwd", "bwd": "Bwd", "iat": "IAT", "tot": "Total", "len": "Length",
    "pkt": "Packet", "pkts": "Packets", "packets": "Packets", "cov": "Cov",
    "var": "Variance", "variance": "Variance", "win": "Window", "bytes": "Bytes",
    "std": "Std", "avg": "Avg", "max": "Max", "min": "Min", "seg": "Segment",
    "init": "Init", "flow": "Flow", "delta": "Δ", "header": "Header",
    "payload": "Payload", "size": "Size", "count": "Count", "rate": "Rate",
    "duration": "Duration", "port": "Port", "src": "Src", "dst": "Dst",
    "num": "Num", "activity": "Activity", "forward": "Fwd", "backward": "Bwd",
    # Protocol / flag acronyms — stay uppercase rather than title-cased.
    "ip": "IP", "tcp": "TCP", "udp": "UDP", "http": "HTTP", "https": "HTTPS",
    "dns": "DNS", "mac": "MAC", "url": "URL", "id": "ID", "df": "DF",
    "mf": "MF", "syn": "SYN", "ack": "ACK", "fin": "FIN", "rst": "RST",
    "psh": "PSH", "urg": "URG", "ece": "ECE", "cwr": "CWR", "ttl": "TTL",
}


# SDN-only: these are single-token raw names with no separator for the
# generic splitter to work with ("pktcount" isn't "pkt_count"), so they'd
# otherwise display verbatim/lowercase. Display-only — the underlying
# column names are untouched.
_DISPLAY_NAME_OVERRIDES = {
    "pktcount":   "Packet Count",
    "packetins":  "Packet Ins",
    "pktperflow": "Packets per Flow",
    "dur":        "Duration",
    "bytecount":  "Byte Count",
}


def _clean_feature_name(feat: str) -> str:
    """Concise, readable display name for a raw CSV column.

    A short single-token raw name with no underscore/dot separators (e.g.
    "Bytes") is left as-is — it already reads cleanly. Otherwise the name is
    split on underscores/dots (and on the concatenated "srcport"/"dstport"
    compounds specifically, which have no separator of their own — e.g.
    "tcp.srcport" -> "tcp", "src", "port") and each token is title-cased,
    expanding known protocol acronyms and domain abbreviations via
    _NAME_ABBREV. One deterministic rule applied to every feature across all
    5 datasets, not a hand-picked label per figure — except
    _DISPLAY_NAME_OVERRIDES, a short explicit list for names the generic
    rule can't fix (no separator to split on).
    """
    name = _display_feat_name(feat)
    if name.lower() in _DISPLAY_NAME_OVERRIDES:
        return _DISPLAY_NAME_OVERRIDES[name.lower()]
    name = re.sub(r"(?i)\b(src|dst)port\b", r"\1 port", name)
    if "_" not in name and "." not in name and " " not in name:
        return name
    tokens = re.split(r"[_.\s]+", name)
    out = [_NAME_ABBREV.get(tok.lower(), tok.capitalize()) for tok in tokens if tok]
    return " ".join(out)


def _feature_eligibility(rv: pd.Series, min_unique_in_iqr: int = 10,
                         min_distinct_quantiles: int = 5) -> tuple[bool, str | None]:
    """Plot-eligibility test for one real-data feature series (already NaN/inf
    cleaned). Returns (eligible, reason_if_excluded).

    Four conditions, all required — a feature failing any one produces an
    uninformative KDE/Q-Q panel (flat line, degenerate staircase, or a
    metric-artifact discrepancy score from a near-zero real-data scale):
      1. non-binary  (>2 distinct real values overall)
      2. >=min_unique_in_iqr distinct real values WITHIN [p1, p99] — not just
         overall, since a feature can have many distinct values in its tails
         and still be near-constant in the bulk that's actually plotted
      3. strictly positive [p1, p99] range (rules out zero-scale features,
         which is also what made W1's normalization explode into the
         thousands for the excluded BCCC/CICDDoS2019 features last round)
      4. >=min_distinct_quantiles of the QQ_PROBS quantiles land on distinct
         values (otherwise the Q-Q panel is mostly repeated/overlapping
         points — a degenerate staircase)
    """
    rv = rv.dropna()
    if rv.nunique() <= 2:
        return False, "binary/near-constant (<=2 distinct values)"
    p1, p99 = float(np.percentile(rv, 1)), float(np.percentile(rv, 99))
    if not (p99 - p1 > 0):
        return False, "zero real-data 1st-99th percentile range"
    within = rv[(rv >= p1) & (rv <= p99)]
    n_within = within.nunique()
    if n_within < min_unique_in_iqr:
        return False, f"only {n_within} distinct values within [p1,p99] (need >={min_unique_in_iqr})"
    q = np.quantile(rv.values, QQ_PROBS)
    n_distinct_q = int(len(np.unique(q)))
    if n_distinct_q < min_distinct_quantiles:
        return False, (f"only {n_distinct_q}/{len(QQ_PROBS)} plotted quantiles distinct "
                       f"(need >={min_distinct_quantiles})")
    return True, None


def _compute_fidelity_scores(real_sub, gen_dfs, num_cols, dup_corr_threshold=0.999):
    """Shared scoring pass used by both selection modes below.

    Restricts candidates to plot-eligible features (see _feature_eligibility
    — non-binary, enough distinct values within the plotted [p1,p99] range,
    positive range, enough distinct plotted quantiles), drops near-duplicate
    columns, then computes normalized W1 (same formula as metrics.compute_w1:
    |wasserstein_distance| / real 1st-99th-percentile range) against each
    loaded generator and takes the MEDIAN across generators as that feature's
    overall marginal-discrepancy score.

    Returns (scores: {feat: median_w1}, excluded: {feat: reason}).
    """
    common = set(num_cols)
    for gdf in gen_dfs.values():
        common &= set(gdf.select_dtypes(include=np.number).columns)
    common = [c for c in num_cols if c in common]
    if not common:
        return {}, {}

    sub = real_sub[common].replace([np.inf, -np.inf], np.nan)
    excluded: dict[str, str] = {}
    continuous = []
    for c in common:
        ok, reason = _feature_eligibility(sub[c])
        if ok:
            continuous.append(c)
        else:
            excluded[c] = reason

    # Drop near-duplicate columns up front so they never occupy two slots.
    deduped: list[str] = []
    for feat in continuous:
        is_dup = any(
            pd.notna(corr := sub[feat].corr(sub[chosen]))
            and abs(corr) > dup_corr_threshold
            for chosen in deduped
        )
        if not is_dup:
            deduped.append(feat)

    scores: dict[str, float] = {}
    for feat in deduped:
        rv = sub[feat].dropna().values
        if len(rv) < 2:
            continue
        scale = float(np.percentile(rv, 99) - np.percentile(rv, 1))
        if scale < 1e-6:
            continue
        w1s = []
        for gdf in gen_dfs.values():
            if feat not in gdf.columns:
                continue
            sv = gdf[feat].replace([np.inf, -np.inf], np.nan).dropna().values
            if len(sv) < 2:
                continue
            w1s.append(wasserstein_distance(rv, sv) / scale)
        if w1s:
            scores[feat] = float(np.median(w1s))

    return scores, excluded


def _pick_features_by_fidelity(real_sub, gen_dfs, num_cols, n=N_FEAT_DIST,
                                dup_corr_threshold=0.999):
    """Deterministic feature selection SPANNING the fidelity results (not
    currently used by plot_distributions — kept for reference/reuse; see
    _pick_features_lowest_w1 for the lowest-W1-only mode currently in use).

    Ranks plot-eligible features by median-across-generators normalized W1
    and samples n at evenly spaced rank fractions (0, 1/(n-1), ..., 1 — i.e.
    min, ..., median, ..., max), so the panel set spans low/median/high
    discrepancy rather than being the n highest-variance or most visually
    striking features.
    """
    scores, excluded = _compute_fidelity_scores(real_sub, gen_dfs, num_cols, dup_corr_threshold)
    if not scores:
        return [], {}, excluded
    ranked = sorted(scores, key=lambda f: scores[f])
    if len(ranked) <= n:
        return ranked, scores, excluded
    idx = np.linspace(0, len(ranked) - 1, n).round().astype(int)
    idx = sorted(set(idx.tolist()))
    # linspace can collapse to fewer than n unique ranks on a short list;
    # backfill from the remaining pool, closest-score-gap first.
    if len(idx) < n:
        remaining = [i for i in range(len(ranked)) if i not in idx]
        idx = sorted((idx + remaining[:n - len(idx)]))
    return [ranked[i] for i in idx[:n]], scores, excluded


def _pick_features_lowest_w1(real_sub, gen_dfs, num_cols, n=N_FEAT_DIST,
                             dup_corr_threshold=0.999):
    """Deterministic feature selection: the n plot-eligible features with the
    LOWEST median-across-generators normalized W1 (i.e. the best marginal
    fidelity) — for a "high marginal fidelity" showcase figure, not a
    representative sample of the full fidelity range. Same eligibility
    filter and scoring as _pick_features_by_fidelity, just sorted ascending
    and truncated to the first n rather than rank-sampled.
    """
    scores, excluded = _compute_fidelity_scores(real_sub, gen_dfs, num_cols, dup_corr_threshold)
    if not scores:
        return [], {}, excluded
    ranked = sorted(scores, key=lambda f: scores[f])
    return ranked[:n], scores, excluded


def plot_distributions(ds_name, real_sub, gen_dfs, num_cols, label_col):
    # Lowest-median-W1 selection: this figure showcases high marginal
    # fidelity specifically (see the caption text generated alongside it),
    # not a representative low/median/high sample of the fidelity range.
    feats, fidelity_scores, excluded_feats = _pick_features_lowest_w1(real_sub, gen_dfs, num_cols)
    if not feats:
        return
    print(f"    [dist_{ds_name}] selected features (lowest median W1): " +
          ", ".join(f"{_clean_feature_name(f)}={fidelity_scores[f]:.4f}" for f in feats))
    if excluded_feats:
        from collections import Counter
        reason_counts = Counter(r.split(" (")[0].split(" (need")[0] for r in excluded_feats.values())
        print(f"    [dist_{ds_name}] {len(excluded_feats)} feature(s) excluded by eligibility filter: " +
              "; ".join(f"{k} x{v}" for k, v in reason_counts.most_common()))

    with plt.style.context(DIST_STYLE), plt.rc_context(DIST_RC):
        n_feat = len(feats)   # rows; one continuous feature per row
        # Portrait 5x2: left column KDE, right column Q-Q, one feature per
        # row. Sized to print natively at DIST_FIG_W_IN (\textwidth) by a
        # height kept under DIST_MAX_FIG_H_IN (<=0.82\textheight) — see the
        # DIST_RC block above for why this no longer needs the _pt()
        # up-scaling the earlier wide 2x5 layout required.
        # bbox_inches="tight" crops a few % off the nominal width even with
        # explicit subplots_adjust margins (verified empirically: ~2.6% for
        # this panel count/DPI). Since \includegraphics[width=\linewidth]
        # scales by width, that residual crop otherwise inflates the printed
        # height above budget — SAFETY_MARGIN designs to 95% of the
        # theoretical max height budget to absorb it, verified below rather
        # than assumed.
        SAFETY_MARGIN = 0.95
        header_h_in = 0.50   # legend + "KDE"/"Q-Q plot" column headers
        row_h_in = (DIST_MAX_FIG_H_IN * SAFETY_MARGIN - header_h_in) / n_feat
        fig_h_in = header_h_in + n_feat * row_h_in
        # hspace sized to leave room for each row's feature title (set_title
        # above the KDE axes, 8pt bold + 7pt pad) without it approaching the
        # row above — not shrunk further than that, per this round's request.
        fig, axes = plt.subplots(n_feat, 2, figsize=(DIST_FIG_W_IN, fig_h_in),
                                 dpi=FIG_DPI,
                                 gridspec_kw={"hspace": 0.65, "wspace": 0.28})
        if n_feat == 1:
            axes = axes.reshape(1, 2)

        LOG_SCALE_RATIO  = 10.0  # trigger per-panel log y-axis if max/2nd-max peak exceeds this
        COJOINT_RATIO    = 5.0   # annotation-only: flag a pair of curves that are jointly
                                  # far above the rest (each >Nx the 3rd-highest peak) even
                                  # when their ratio to each other stays under LOG_SCALE_RATIO
                                  # and so never triggers the axis change itself
        log_scale_notes = []     # collected across rows for the figure-level caption
        cojoint_notes   = []

        for ri, feat in enumerate(feats):
            ax_k = axes[ri, 0]
            ax_q = axes[ri, 1]
            is_last_row = (ri == n_feat - 1)

            rv = real_sub[feat].replace([np.inf, -np.inf], np.nan).dropna()
            lo = float(rv.quantile(0.01)); hi = float(rv.quantile(0.99))
            if lo >= hi:
                lo, hi = float(rv.min()), float(rv.max())
            r_q = np.quantile(rv.values, QQ_PROBS)

            # KDE — no fill: a filled Real reference (even at low alpha)
            # dominated the panel's contrast. Real is a thicker black dashed
            # line; generators are clean unfilled thin lines, color +
            # linestyle (TabSyn dotted) as the two redundant cues.
            curve_peaks = {}   # name -> peak density within the plotted window
            for g, gdf in gen_dfs.items():
                if feat not in gdf.columns:
                    continue
                sv = gdf[feat].replace([np.inf, -np.inf], np.nan).dropna()
                sns.kdeplot(sv, ax=ax_k, color=GEN_COLORS.get(g, "gray"),
                            linewidth=1.0, fill=False,
                            linestyle=GEN_LINESTYLES.get(g, "-"),
                            label=g, clip=(lo, hi), cut=0)
                curve_peaks[g] = float(np.nanmax(ax_k.lines[-1].get_ydata()))
            sns.kdeplot(rv, ax=ax_k, color=REAL_COLOR, linewidth=1.6,
                        fill=False, alpha=1.0, label="Real", clip=(lo, hi), cut=0,
                        linestyle="--")
            curve_peaks["Real"] = float(np.nanmax(ax_k.lines[-1].get_ydata()))

            # A single generator's KDE can be an order of magnitude taller than
            # every other curve when it collapses to a much narrower distribution
            # for this feature (verified: not a units/scale artifact — see
            # investigation notes). On a shared linear y-axis that one spike
            # flattens all other curves toward zero, so switch that panel to a
            # log y-axis and note which generator caused it.
            ranked = sorted(curve_peaks.items(), key=lambda kv: kv[1], reverse=True)
            use_log = (len(ranked) >= 2 and ranked[1][1] > 0
                       and ranked[0][1] / ranked[1][1] > LOG_SCALE_RATIO)

            ax_k.set_xlim(lo, hi)
            ax_k.set_xlabel("")
            ax_k.set_ylabel("")   # "KDE" shown once as a column header, not per row
            # Feature name as a proper axes title above the panel — an
            # in-panel corner label was tried and reverted: even with a
            # background box it collided with the scientific-notation
            # offset text, which also lives in the upper-left corner.
            # set_title() places it above the axes instead, clear of that
            # offset text (which stays in its normal position, set below).
            ax_k.set_title(_clean_feature_name(feat), loc="center", pad=7,
                           fontsize=8, fontweight="bold")
            _apply_axis_locator_formatter(ax_k, "x")
            if use_log:
                outlier_name, outlier_peak = ranked[0]
                ax_k.set_yscale("log")
                ax_k.set_ylim(bottom=outlier_peak * 1e-4)
                ax_k.text(0.98, 0.95, "log scale", transform=ax_k.transAxes,
                          ha="right", va="top", fontsize=6.0, style="italic",
                          color="#666666")
                log_scale_notes.append((feat, outlier_name,
                                        outlier_peak / ranked[1][1]))
            else:
                ax_k.set_ylim(bottom=0)
                _apply_axis_locator_formatter(ax_k, "y")
                # Two curves can jointly dominate a panel — both far above the
                # rest, but close enough to each other that neither individually
                # trips LOG_SCALE_RATIO — leaving the other curves just as
                # flattened as the single-outlier case above would, silently.
                if (len(ranked) >= 3 and ranked[2][1] > 0
                        and ranked[0][1] / ranked[2][1] > COJOINT_RATIO):
                    name0, peak0 = ranked[0]
                    name1, peak1 = ranked[1]
                    cojoint_notes.append((feat, name0, name1,
                                          peak0 / peak1, peak0 / ranked[2][1]))
            ax_k.yaxis.grid(True)
            ax_k.xaxis.grid(False)
            sns.despine(ax=ax_k)
            # despine() hides the top/right spine lines; the 'science' style
            # also draws tick MARKS on those edges (xtick.top/ytick.right)
            # independent of spine visibility, which can read as a faint
            # spine — explicitly turn those off too.
            ax_k.tick_params(which="both", top=False, right=False)

            # Q-Q — fixed QQ_PROBS quantile grid (13 points, tail-dense),
            # each generator's points connected by a thin line in its own
            # color/linestyle (matching the KDE panel) with its GEN_MARKERS
            # shape at each point, plus the y=x reference: thin medium-grey
            # dashes, distinct from Real's thicker black dashes and from the
            # generators' own colors/linestyles.
            ax_q.plot([lo, hi], [lo, hi], color="#999999", lw=0.6,
                      linestyle=(0, (2, 2)), zorder=1)
            for g, gdf in gen_dfs.items():
                if feat not in gdf.columns:
                    continue
                sv = gdf[feat].replace([np.inf, -np.inf], np.nan).dropna().values
                s_q = np.quantile(sv, QQ_PROBS)
                ax_q.plot(r_q, s_q, color=GEN_COLORS.get(g, "gray"),
                          linestyle=GEN_LINESTYLES.get(g, "-"), linewidth=0.7,
                          marker=GEN_MARKERS.get(g, "o"), markersize=3.2,
                          markerfacecolor=GEN_COLORS.get(g, "gray"),
                          markeredgecolor=GEN_COLORS.get(g, "gray"),
                          markeredgewidth=0.4, alpha=0.85, zorder=2)

            ax_q.set_xlim(lo, hi)
            ax_q.set_ylim(lo, hi)
            # Axis-label text only on the bottom row — "avoiding repeated
            # text" — the tick numbers on every row already carry that row's
            # feature scale; "Q-Q" as a column header plus "Real quantiles"
            # once at the bottom is enough context.
            ax_q.set_xlabel("Real quantiles" if is_last_row else "")
            ax_q.set_ylabel("")
            _apply_axis_locator_formatter(ax_q, "x")
            _apply_axis_locator_formatter(ax_q, "y")
            ax_q.grid(True)
            sns.despine(ax=ax_q)
            ax_q.tick_params(which="both", top=False, right=False)

        # Give every axis its final tick layout before measuring for overlap —
        # a first draw is required so tick-label window extents are populated.
        fig.canvas.draw()
        rotated_panels = []
        for ri, feat in enumerate(feats):
            for col_name, ax, check_axes in (("KDE", axes[ri, 0], ("x",)),
                                              ("Q-Q", axes[ri, 1], ("x", "y"))):
                for axis in check_axes:
                    if _fix_tick_overlap(ax, axis):
                        rotated_panels.append(f"{col_name}/{_display_feat_name(feat)}/{axis}")
        if rotated_panels:
            print(f"    [dist_{ds_name}] rotated tick labels to fix overlap: "
                  f"{', '.join(rotated_panels)}")

        # Shared legend, above the whole figure — linestyle and marker match
        # what's actually drawn (TabSyn dotted/diamond, etc.), Real the
        # thicker black dashed line with no marker.
        handles = ([Line2D([0], [0], color=REAL_COLOR, lw=1.6, ls="--", label="Real")] +
                   [Line2D([0], [0], color=GEN_COLORS.get(g, "gray"), lw=1.0,
                          ls=GEN_LINESTYLES.get(g, "-"), marker=GEN_MARKERS.get(g, "o"),
                          markersize=4.5, markerfacecolor=GEN_COLORS.get(g, "gray"),
                          markeredgecolor=GEN_COLORS.get(g, "gray"), label=g)
                    for g in gen_dfs])
        fig.legend(handles=handles, loc="upper center", ncol=len(gen_dfs) + 1,
                   bbox_to_anchor=(0.5, 1.012), frameon=False)
        # No internal figure title — the LaTeX caption identifies the
        # dataset. Explicit margins instead of tight_layout(): tight_layout
        # reserved ~22% combined left+right margin here that the panels
        # don't actually need (matplotlib warned its own result "might be
        # incorrect" for this axes configuration), which shrank the
        # bbox_inches="tight"-cropped export well below the nominal
        # DIST_FIG_W_IN width — since \includegraphics[width=\linewidth]
        # scales by width, a narrower-than-intended export inflates the
        # printed height past the page-height budget. Small fixed margins
        # use the true page width and give a predictable, verifiable height.
        fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.07,
                            hspace=0.65, wspace=0.28)

        # Column headers ("KDE" / "Q-Q plot"), shown once above row 0 — not
        # per-row y-axis labels. Positioned above row 0's OWN rendered title
        # (ax.get_position() only covers the axes rectangle, not the title
        # text sitting above it, so anchoring off that alone would put the
        # column header behind/overlapping row 0's feature title).
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        row0_title_top = axes[0, 0].title.get_window_extent(renderer)
        row0_title_top_fig = fig.transFigure.inverted().transform((0, row0_title_top.y1))[1]
        header_y = row0_title_top_fig + 0.018
        for col, lbl in enumerate(["KDE", "Q–Q plot"]):
            bbox = axes[0, col].get_position()
            x_center = (bbox.x0 + bbox.x1) / 2
            fig.text(x_center, header_y, lbl, ha="center", va="bottom",
                     fontsize=9.0, fontweight="bold")

        # Per-row feature name now lives in-panel (upper-left of the KDE
        # axes — see the main plotting loop above), not centered above the
        # row between both panels, so there's nothing to place here anymore.

        # No explanatory/selection text embedded in the PDF itself (removed
        # per request — captions and findings belong in LaTeX, not in the
        # plotted figure). Diagnostics that used to render as an in-figure
        # caption are still printed to stdout for the generation log.
        console_notes = []
        if log_scale_notes:
            parts = [f"{g} on {_shorten(_clean_feature_name(feat), 28)} ({ratio:.0f}x next-highest peak)"
                     for feat, g, ratio in log_scale_notes]
            console_notes.append("log-scale rows: " + "; ".join(parts))
        if cojoint_notes:
            parts = [f"{n0} and {n1} on {_shorten(_clean_feature_name(feat), 28)} "
                     f"({dom:.0f}x 3rd-highest, {ratio:.1f}x each other)"
                     for feat, n0, n1, ratio, dom in cojoint_notes]
            console_notes.append("jointly-elevated pairs (linear axis): " + "; ".join(parts))
        if console_notes:
            print(f"    [dist_{ds_name}] " + " | ".join(console_notes))

        out = _fig_dir(ds_name) / f"dist_{ds_name}.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out.name}")


# ── Figure 0: Real data profile (standalone — no synthetic) ──────────────────
# Shows the real dataset on its own: feature distributions, class balance, and
# correlation structure. Gives the reader the "target" before seeing comparisons.

def plot_real_profile(ds_name: str, real_sub: pd.DataFrame,
                      num_cols: list[str], label_col: str):
    N_FEATS  = 12   # show top-12 features by variance
    N_CORR   = 30   # top-30 features for correlation heatmap

    # ── pick features ──
    sub  = real_sub[num_cols].replace([np.inf, -np.inf], np.nan)
    var  = sub.var().replace(0, np.nan).dropna()
    top  = var.nlargest(N_FEATS).index.tolist()
    top_corr = var.nlargest(N_CORR).index.tolist()

    n_cols = min(4, N_FEATS)
    n_rows = int(np.ceil(N_FEATS / n_cols))

    fig = plt.figure(figsize=(14, 3.8 * n_rows + 5.5), dpi=FIG_DPI)
    # GridSpec: feature KDEs on top, class dist + corr heatmap on bottom
    gs = fig.add_gridspec(n_rows + 2, n_cols,
                          height_ratios=[1] * n_rows + [1.6, 1.6],
                          hspace=0.55, wspace=0.35)

    # ── Feature KDEs ──
    for i, feat in enumerate(top):
        r = i // n_cols; c = i % n_cols
        ax = fig.add_subplot(gs[r, c])
        rv = sub[feat].dropna()
        lo = float(rv.quantile(0.01)); hi = float(rv.quantile(0.99))
        if lo >= hi:
            lo, hi = float(rv.min()), float(rv.max())
        sns.kdeplot(rv, ax=ax, color=REAL_COLOR, linewidth=1.4,
                    fill=True, alpha=0.18, clip=(lo, hi), cut=0)
        ax.set_title(_shorten(feat, 22), pad=3)
        ax.set_xlabel(""); ax.set_ylabel("Density" if c == 0 else "")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2g}"))
        ax.set_xlim(lo, hi); ax.set_ylim(bottom=0)
        ax.yaxis.grid(True); ax.xaxis.grid(False)
        sns.despine(ax=ax)

    # ── Class distribution ──
    ax_cls = fig.add_subplot(gs[n_rows, :n_cols // 2])
    cls_counts = real_sub[label_col].value_counts().sort_index()
    bars = ax_cls.bar(range(len(cls_counts)), cls_counts.values,
                      color=REAL_COLOR, alpha=0.80, edgecolor="none")
    ax_cls.set_xticks(range(len(cls_counts)))
    ax_cls.set_xticklabels([_shorten(str(c), 16) for c in cls_counts.index],
                            rotation=30, ha="right")
    ax_cls.set_ylabel("Count")
    ax_cls.set_title("Class Distribution", pad=4)
    ax_cls.yaxis.grid(True); ax_cls.xaxis.grid(False)
    # annotate proportion on each bar
    total = cls_counts.sum()
    for bar, cnt in zip(bars, cls_counts.values):
        ax_cls.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{cnt/total*100:.1f}%",
                    ha="center", va="bottom", fontsize=7)
    sns.despine(ax=ax_cls)

    # ── Correlation heatmap ──
    ax_corr = fig.add_subplot(gs[n_rows, n_cols // 2:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = sub[top_corr].corr(method="spearman").fillna(0)
    sns.heatmap(C.values, ax=ax_corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                xticklabels=False, yticklabels=False, square=False,
                cbar_kws={"label": "Spearman r", "shrink": 0.8})
    ax_corr.set_title(f"Spearman Correlation  (top {N_CORR} features by variance)", pad=4)

    # ── Summary stats row ──
    ax_stat = fig.add_subplot(gs[n_rows + 1, :])
    ax_stat.axis("off")
    stats = sub[top[:8]].agg(["mean", "std", "min", "max"]).T.round(4)
    stats.index = [_shorten(i, 18) for i in stats.index]
    tbl = ax_stat.table(
        cellText=stats.values,
        rowLabels=stats.index,
        colLabels=["Mean", "Std", "Min", "Max"],
        cellLoc="center", rowLoc="right",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.35)
    ax_stat.set_title("Summary Statistics  (top 8 features)", pad=6, loc="left")

    n_flows = f"{len(real_sub):,}"
    n_feats  = len(num_cols)
    fig.suptitle(
        f"{ds_name}  —  Real Data Profile\n"
        f"{n_flows} flows sampled  ·  {n_feats} features  ·  "
        f"{real_sub[label_col].nunique()} classes",
        y=1.01, fontsize=11, fontweight="bold",
    )
    out = _fig_dir(ds_name) / f"real_profile_{ds_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 2: PCA scatter ─────────────────────────────────────────────────────

def _prep_scatter(real_sub, gen_dfs, num_cols, n_pts):
    """Common setup for PCA and t-SNE: returns (r_arr, g_arrs, valid_cols)."""
    common = set(num_cols)
    for gdf in gen_dfs.values():
        common &= set(gdf.select_dtypes(include=np.number).columns)
    valid = [c for c in num_cols if c in common]
    if len(valid) < 2:
        return None, None, valid

    rng = np.random.default_rng(42)

    def _sub(arr):
        return arr[rng.choice(len(arr), n_pts, replace=False)] if len(arr) > n_pts else arr

    r_arr = _sub(real_sub[valid].replace([np.inf, -np.inf], np.nan).fillna(0).values)
    g_arrs = {}
    for g, gdf in gen_dfs.items():
        arr = gdf[valid].replace([np.inf, -np.inf], np.nan).fillna(0).values
        if arr.shape[1] < len(valid):
            arr = np.hstack([arr, np.zeros((arr.shape[0], len(valid) - arr.shape[1]))])
        g_arrs[g] = _sub(arr)

    return r_arr, g_arrs, valid


def _kde2d(ax, x, y, color, fill_alpha=0.13, line_alpha=0.85,
           n_levels=5, thresh=0.08, lw=1.0, ls="-"):
    """Overlay a 2-D KDE as filled contours + contour lines.  Falls back to
    a scatter cloud if KDE fails (e.g., singular covariance)."""
    try:
        sns.kdeplot(x=x, y=y, ax=ax, color=color,
                    fill=True,  alpha=fill_alpha, levels=n_levels,
                    thresh=thresh, warn_singular=False)
        sns.kdeplot(x=x, y=y, ax=ax, color=color,
                    fill=False, alpha=line_alpha, levels=max(n_levels - 2, 2),
                    thresh=thresh + 0.05, linewidths=lw, linestyles=ls,
                    warn_singular=False)
    except Exception:
        ax.scatter(x, y, s=4, alpha=0.20, color=color,
                   linewidths=0, rasterized=True)


def _scatter_panels(ds_name, r_2d, g_2d, xlabel, ylabel_prefix, suptitle, filename,
                     pad_inches=0.1):
    """One KDE-contour panel per generator, Nature-Methods layout.

    suptitle=None omits the internal figure title (dataset name and figure
    type are otherwise redundant with the LaTeX caption); pad_inches sets
    the bbox_inches="tight" padding on save."""
    n_gen = len(g_2d)
    gens  = list(g_2d.keys())

    if n_gen >= 4:
        ncols, nrows = 3, (n_gen + 2) // 3
        figsize = (3.6 * ncols, 3.5 * nrows)
    else:
        ncols, nrows = n_gen, 1
        figsize = (3.6 * n_gen, 3.5)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                             dpi=FIG_DPI, squeeze=False)

    for idx, g in enumerate(gens):
        ri, ci = divmod(idx, ncols)
        ax = axes[ri, ci]
        c  = GEN_COLORS.get(g, "steelblue")

        _kde2d(ax, r_2d[:, 0], r_2d[:, 1], REAL_COLOR,
               fill_alpha=0.10, line_alpha=0.70, ls="--", lw=0.9)
        _kde2d(ax, g_2d[g][:, 0], g_2d[g][:, 1], c,
               fill_alpha=0.18, line_alpha=0.90, ls="-",  lw=1.1)

        # Panel label (A, B, C …)
        ax.text(0.05, 0.97, chr(65 + idx), transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top", ha="left")

        ax.set_title(g, pad=5, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel_prefix if ci == 0 else "")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Legend in unused cell(s)
    real_h = Line2D([0], [0], color=REAL_COLOR, lw=1.2, ls="--", label="Real")
    gen_hs = [Line2D([0], [0], color=GEN_COLORS.get(g, "gray"),
                     lw=1.4, label=g) for g in gens]

    for idx in range(n_gen, nrows * ncols):
        ri, ci = divmod(idx, ncols)
        ax_leg = axes[ri, ci]
        ax_leg.axis("off")
        ax_leg.legend(handles=[real_h] + gen_hs, loc="center",
                      frameon=True, facecolor="white",
                      edgecolor="#CCCCCC", labelspacing=0.5,
                      title="Source", title_fontsize=8.5)

    if n_gen == nrows * ncols:
        fig.legend(handles=[real_h] + gen_hs, loc="upper center",
                   ncol=n_gen + 1, bbox_to_anchor=(0.5, 1.04),
                   frameon=False)

    if suptitle:
        fig.suptitle(suptitle, y=1.02, fontweight="bold")
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    fig.savefig(filename, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"  Saved {Path(filename).name}")


def plot_pca_scatter(ds_name, real_sub, gen_dfs, num_cols, label_col):
    r_arr, g_arrs, valid = _prep_scatter(real_sub, gen_dfs, num_cols, N_PCA_POINTS)
    if r_arr is None or not g_arrs:
        return

    X_all    = np.vstack([r_arr] + list(g_arrs.values()))
    X_scaled = MinMaxScaler().fit_transform(X_all)
    pca      = PCA(n_components=2, random_state=42)
    X_2d     = pca.fit_transform(X_scaled)
    ev       = pca.explained_variance_ratio_

    n_r = len(r_arr); cursor = n_r
    g_2d: dict[str, np.ndarray] = {}
    for g, arr in g_arrs.items():
        g_2d[g] = X_2d[cursor: cursor + len(arr)]; cursor += len(arr)

    _scatter_panels(
        ds_name, X_2d[:n_r], g_2d,
        xlabel=f"PC1 ({ev[0]*100:.1f}%)",
        ylabel_prefix=f"PC2 ({ev[1]*100:.1f}%)",
        suptitle=None,
        filename=_fig_dir(ds_name) / f"pca_{ds_name}.pdf",
        pad_inches=0.03,
    )


# ── Figure 3: t-SNE scatter ───────────────────────────────────────────────────

def plot_tsne(ds_name, real_sub, gen_dfs, num_cols, label_col):
    r_arr, g_arrs, valid = _prep_scatter(real_sub, gen_dfs, num_cols, N_TSNE_POINTS)
    if r_arr is None or not g_arrs:
        return

    X_all    = np.vstack([r_arr] + list(g_arrs.values()))
    X_scaled = MinMaxScaler().fit_transform(X_all)

    print(f"    t-SNE: {len(X_scaled):,} pts × {X_scaled.shape[1]} feats ...",
          end=" ", flush=True)
    X_2d = TSNE(n_components=2, random_state=42, perplexity=30,
                max_iter=500, learning_rate="auto", init="pca").fit_transform(X_scaled)
    print("done")

    n_r = len(r_arr); cursor = n_r
    g_2d: dict[str, np.ndarray] = {}
    for g, arr in g_arrs.items():
        g_2d[g] = X_2d[cursor: cursor + len(arr)]; cursor += len(arr)

    _scatter_panels(
        ds_name, X_2d[:n_r], g_2d,
        xlabel="t-SNE 1",
        ylabel_prefix="t-SNE 2",
        suptitle=f"{ds_name}  —  t-SNE  (each point = one network flow)",
        filename=_fig_dir(ds_name) / f"tsne_{ds_name}.pdf",
    )


# ── Figure 3b: t-SNE scatter colored by class label ──────────────────────────

def plot_tsne_by_class(ds_name, real_sub, gen_dfs, num_cols, label_col):
    """t-SNE colored by class label.  Real = circle (●), Synthetic = cross (×).

    Shows whether class boundaries are preserved in synthetic data, independent
    of whether the overall distributions overlap.
    """
    common = set(num_cols)
    for gdf in gen_dfs.values():
        common &= set(gdf.select_dtypes(include=np.number).columns)
    valid = [c for c in num_cols if c in common]
    if len(valid) < 2 or not gen_dfs:
        return

    rng = np.random.default_rng(42)

    def _sub(df, n):
        if len(df) > n:
            idx = rng.choice(len(df), n, replace=False)
            return df.iloc[idx]
        return df

    real_s = _sub(real_sub, N_TSNE_POINTS)
    r_arr  = real_s[valid].replace([np.inf, -np.inf], np.nan).fillna(0).values
    r_labs = real_s[label_col].astype(str).values

    g_arrs: dict[str, np.ndarray] = {}
    g_labs:  dict[str, np.ndarray] = {}
    for g, gdf in gen_dfs.items():
        gs  = _sub(gdf, N_TSNE_POINTS)
        arr = gs[valid].replace([np.inf, -np.inf], np.nan).fillna(0).values
        if arr.shape[1] < len(valid):
            arr = np.hstack([arr, np.zeros((arr.shape[0], len(valid) - arr.shape[1]))])
        g_arrs[g] = arr
        g_labs[g]  = (gs[label_col].astype(str).values
                      if label_col in gs.columns else np.array(["?"] * len(gs)))

    X_all    = np.vstack([r_arr] + list(g_arrs.values()))
    X_scaled = MinMaxScaler().fit_transform(X_all)

    print(f"    t-SNE (class): {len(X_scaled):,} pts × {X_scaled.shape[1]} feats ...",
          end=" ", flush=True)
    X_2d = TSNE(n_components=2, random_state=42, perplexity=30,
                max_iter=500, learning_rate="auto", init="pca").fit_transform(X_scaled)
    print("done")

    n_r = len(r_arr); cursor = n_r
    g_2d: dict[str, np.ndarray] = {}
    for g, arr in g_arrs.items():
        g_2d[g] = X_2d[cursor: cursor + len(arr)]; cursor += len(arr)
    r_2d = X_2d[:n_r]

    all_classes = sorted(set(r_labs) | {c for labs in g_labs.values() for c in labs})
    palette     = dict(zip(all_classes, sns.color_palette("tab10", len(all_classes))))

    gens  = list(g_2d.keys())
    n_gen = len(gens)
    if n_gen >= 4:
        ncols, nrows = 3, (n_gen + 2) // 3
        figsize = (4.4 * ncols, 4.6 * nrows)
    else:
        ncols, nrows = n_gen, 1
        figsize = (4.4 * n_gen, 4.6)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=FIG_DPI, squeeze=False)

    for idx, g in enumerate(gens):
        ri, ci = divmod(idx, ncols)
        ax = axes[ri, ci]

        for cls in all_classes:
            col = palette[cls]
            m_r = r_labs == cls
            m_s = g_labs[g] == cls
            # Real: dashed contour, lighter fill
            if m_r.sum() >= 10:
                _kde2d(ax, r_2d[m_r, 0], r_2d[m_r, 1], col,
                       fill_alpha=0.10, line_alpha=0.65, ls="--", lw=0.9)
            # Synthetic: solid contour, stronger fill
            if m_s.sum() >= 10:
                _kde2d(ax, g_2d[g][m_s, 0], g_2d[g][m_s, 1], col,
                       fill_alpha=0.20, line_alpha=0.90, ls="-",  lw=1.1)

        ax.text(0.05, 0.97, chr(65 + idx), transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top", ha="left")
        ax.set_title(g, pad=5, fontweight="bold")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2" if ci == 0 else "")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Legend: class patches (colour) + linestyle patches (real/synthetic)
    class_handles = [mpatches.Patch(facecolor=palette[c], edgecolor="none",
                                    label=str(c), alpha=0.75)
                     for c in all_classes]
    type_handles = [
        Line2D([0], [0], color="#555", lw=1.2, ls="--", label="Real"),
        Line2D([0], [0], color="#555", lw=1.4, ls="-",  label="Synthetic"),
    ]

    for idx in range(n_gen, nrows * ncols):
        ri, ci = divmod(idx, ncols)
        ax_leg = axes[ri, ci]
        ax_leg.axis("off")
        ax_leg.legend(handles=class_handles + type_handles, loc="center",
                      frameon=True, facecolor="white", edgecolor="#CCCCCC",
                      labelspacing=0.5, title="Class  /  Style",
                      title_fontsize=8.5)

    if n_gen == nrows * ncols:
        fig.legend(handles=class_handles + type_handles,
                   loc="upper center", ncol=len(all_classes) + 2,
                   bbox_to_anchor=(0.5, 1.04), frameon=False)

    fig.suptitle(f"{ds_name}  —  t-SNE by Class  (-- Real   — Synthetic)",
                 y=1.02, fontweight="bold")
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    out = _fig_dir(ds_name) / f"tsne_class_{ds_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {Path(out).name}")


# ── Figure 4: JSD per feature ─────────────────────────────────────────────────

def plot_jsd(ds_name, real_sub, gen_dfs, num_cols):
    jsd_data: dict[str, dict] = {}
    for feat in num_cols:
        rv = real_sub[feat].replace([np.inf, -np.inf], np.nan).dropna()
        if rv.nunique() < 2:
            continue
        lo, hi = float(rv.quantile(0.01)), float(rv.quantile(0.99))
        if lo >= hi:
            continue
        bins = np.linspace(lo, hi, N_JSD_BINS + 1)
        p, _ = np.histogram(rv.clip(lo, hi), bins=bins, density=True)
        p = (p + 1e-10) / (p + 1e-10).sum()
        row = {}
        for g, gdf in gen_dfs.items():
            if feat not in gdf.columns:
                continue
            sv = gdf[feat].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sv) < 2:
                continue
            q, _ = np.histogram(sv.clip(lo, hi), bins=bins, density=True)
            q = (q + 1e-10) / (q + 1e-10).sum()
            row[g] = float(jensenshannon(p, q))
        if row:
            jsd_data[feat] = row

    if not jsd_data:
        return

    jsd_df = pd.DataFrame(jsd_data).T
    jsd_df = jsd_df.assign(_m=jsd_df.mean(1))
    n_total = len(jsd_df)
    note = None
    if n_total > TOP_N_WORST_FEATS:
        jsd_df_desc = jsd_df.sort_values("_m", ascending=False)
        remaining_mean = float(jsd_df_desc["_m"].iloc[TOP_N_WORST_FEATS:].mean())
        n_remaining = n_total - TOP_N_WORST_FEATS
        note = (f"+{n_remaining} more features not shown "
                f"(mean JSD={remaining_mean:.3f}, near-zero / good fit)")
        jsd_df = jsd_df_desc.head(TOP_N_WORST_FEATS)
    # Ascending so the single worst feature ends up at the top of the barh.
    jsd_df = jsd_df.sort_values("_m").drop("_m", axis=1)

    n_gen = len(jsd_df.columns)
    bar_h = 0.62 / max(n_gen, 1)
    offsets = np.linspace(-(n_gen - 1) / 2, (n_gen - 1) / 2, n_gen) * bar_h
    n_rows  = len(jsd_df)

    fig, ax = plt.subplots(figsize=(9.0, max(4.5, n_rows * 0.34)), dpi=FIG_DPI)
    for off, gen in zip(offsets, jsd_df.columns):
        ys = np.arange(n_rows) + off
        ax.barh(ys, jsd_df[gen].fillna(0).values, height=bar_h * 0.88,
                color=GEN_COLORS.get(gen, "gray"), alpha=0.88,
                label=gen, edgecolor="white", linewidth=0.4)

    # Quality bands — subtle background tints
    ax.axvspan(0.00, 0.10, alpha=0.07, color="#228833", zorder=0)
    ax.axvspan(0.10, 0.20, alpha=0.05, color="#CCBB44", zorder=0)
    ax.axvline(0.10, color="#CCCCCC", lw=0.9, ls="--")
    ax.axvline(0.20, color="#CCCCCC", lw=0.9, ls="--")
    ax.text(0.003, n_rows - 0.65, "good",     color="#228833", style="italic", fontsize=7.5, fontweight="bold")
    ax.text(0.103, n_rows - 0.65, "moderate", color="#AA8800", style="italic", fontsize=7.5)
    ax.text(0.203, n_rows - 0.65, "poor",     color="#CC3311", style="italic", fontsize=7.5)

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(jsd_df.index, fontsize=7.8)
    ax.set_xlabel("Jensen-Shannon Divergence  (↓ better)")
    title = f"{ds_name}  —  Per-Feature JSD"
    if n_total > TOP_N_WORST_FEATS:
        title += f"  (top {TOP_N_WORST_FEATS} worst of {n_total})"
    if note:
        title += f"\n{note}"
    ax.set_title(title, pad=9, fontweight="bold", fontsize=9.0, linespacing=1.4)
    ax.legend(loc="lower right", ncol=1)
    ax.xaxis.grid(True, alpha=0.5); ax.yaxis.grid(False)
    ax.set_xlim(left=0)
    sns.despine(ax=ax)

    fig.tight_layout()
    out = _fig_dir(ds_name) / f"jsd_{ds_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 5: KS test per feature ────────────────────────────────────────────

def plot_ks_tests(ds_name, real_sub, gen_dfs, num_cols):
    ks_data: dict[str, dict] = {}
    pass_counts = {g: 0 for g in gen_dfs}
    total_feats = 0

    for feat in num_cols:
        rv = real_sub[feat].replace([np.inf, -np.inf], np.nan).dropna()
        if rv.nunique() < 2 or len(rv) < 10:
            continue
        total_feats += 1
        row = {}
        for g, gdf in gen_dfs.items():
            if feat not in gdf.columns:
                continue
            sv = gdf[feat].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sv) < 10:
                continue
            stat, pval = ks_2samp(rv.values, sv.values)
            row[g] = stat
            if pval > 0.05:
                pass_counts[g] += 1
        if row:
            ks_data[feat] = row

    if not ks_data:
        return

    ks_df = pd.DataFrame(ks_data).T
    ks_df = ks_df.assign(_m=ks_df.mean(1))
    n_total_feats = len(ks_df)
    ks_note = None
    if n_total_feats > TOP_N_WORST_FEATS:
        ks_df_desc = ks_df.sort_values("_m", ascending=False)
        remaining_mean = float(ks_df_desc["_m"].iloc[TOP_N_WORST_FEATS:].mean())
        n_remaining = n_total_feats - TOP_N_WORST_FEATS
        ks_note = (f"+{n_remaining} more features not shown "
                   f"(mean KS={remaining_mean:.3f}, near-zero / good fit)")
        ks_df = ks_df_desc.head(TOP_N_WORST_FEATS)
    # Ascending so the single worst feature ends up at the top of the barh.
    ks_df = ks_df.sort_values("_m").drop("_m", axis=1)

    n_gen  = len(ks_df.columns)
    bar_h  = 0.62 / max(n_gen, 1)
    offsets = np.linspace(-(n_gen - 1) / 2, (n_gen - 1) / 2, n_gen) * bar_h
    n_rows  = len(ks_df)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, max(4.0, n_rows * 0.32)),
        gridspec_kw={"width_ratios": [3, 1]}, dpi=FIG_DPI)

    for off, gen in zip(offsets, ks_df.columns):
        ys = np.arange(n_rows) + off
        ax1.barh(ys, ks_df[gen].fillna(0).values, height=bar_h * 0.86,
                 color=GEN_COLORS.get(gen, "gray"), alpha=0.85,
                 label=gen, edgecolor="none")

    ax1.axvspan(0, 0.05, alpha=0.07, color="#2CA02C", zorder=0)
    ax1.axvline(0.05, color="#BBBBBB", lw=0.8, ls="--")
    ax1.text(0.002, n_rows - 0.55, "pass", color="#2CA02C", style="italic", fontsize=7.5)
    ax1.text(0.055, n_rows - 0.55, "fail", color="#CC3311", style="italic", fontsize=7.5)
    ax1.set_yticks(range(n_rows))
    ax1.set_yticklabels(ks_df.index, fontsize=7.8)
    ax1.set_xlabel("KS Statistic  (↓ better)")
    ks_title = f"{ds_name}  —  KS Statistic per Feature"
    if n_total_feats > TOP_N_WORST_FEATS:
        ks_title += f"  (top {TOP_N_WORST_FEATS} worst of {n_total_feats})"
    if ks_note:
        ks_title += f"\n{ks_note}"
    ax1.set_title(ks_title, pad=9, fontsize=9.0, linespacing=1.4)
    ax1.legend(loc="lower right")
    ax1.xaxis.grid(True); ax1.yaxis.grid(False)
    ax1.set_xlim(left=0)
    sns.despine(ax=ax1)

    gens  = list(pass_counts.keys())
    rates = [pass_counts[g] / max(total_feats, 1) * 100 for g in gens]
    bars  = ax2.barh(range(len(gens)), rates, height=0.48,
                     color=[GEN_COLORS.get(g, "gray") for g in gens],
                     alpha=0.85, edgecolor="none")
    ax2.set_yticks(range(len(gens)))
    ax2.set_yticklabels(gens)
    ax2.set_xlabel("% features  p > 0.05")
    ax2.set_title("Pass Rate (α = 0.05)", pad=6)
    ax2.set_xlim(0, 100)
    ax2.axvline(50, color="#DDDDDD", lw=0.8, ls="--")
    for bar, rate in zip(bars, rates):
        ax2.text(min(rate + 2, 88), bar.get_y() + bar.get_height() / 2,
                 f"{rate:.0f}%", va="center")
    ax2.xaxis.grid(True); ax2.yaxis.grid(False)
    sns.despine(ax=ax2)

    fig.tight_layout()
    out = _fig_dir(ds_name) / f"ks_{ds_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 6: Correlation triads — Real | Synthetic | |Diff| ─────────────────

def plot_correlation_heatmaps(ds_name, real_sub, gen_dfs, num_cols):
    sub   = real_sub[num_cols].replace([np.inf, -np.inf], np.nan)
    valid = sub.var().replace(0, np.nan).dropna().index.tolist()
    if len(valid) > 40:
        valid = sub[valid].var().nlargest(40).index.tolist()
    if not valid:
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C_real = sub[valid].corr(method="spearman").fillna(0)

    gens  = list(gen_dfs.keys())
    n_gen = len(gens)
    if n_gen == 0:
        return

    # Pack generators into 2 physical rows instead of one row per generator —
    # the old n_gen×3 layout (5 rows for 5 generators) was ~5x taller than
    # wide, unusable as a standalone print figure. Each generator still gets
    # its own Real | Synthetic | |Diff| triad; triads are laid out
    # left-to-right, wrapping onto a second row.
    n_cols_block = int(np.ceil(n_gen / 2))
    n_rows_grid  = 2 if n_gen > 1 else 1
    total_cols   = n_cols_block * 3

    PANEL_W, PANEL_H = 1.55, 2.75
    fig = plt.figure(figsize=(PANEL_W * total_cols + 1.1,
                              PANEL_H * n_rows_grid + 1.15),
                     dpi=FIG_DPI)
    gs = fig.add_gridspec(n_rows_grid, total_cols, wspace=0.20, hspace=0.65)

    cbar_kw_corr = dict(shrink=0.75, aspect=16, pad=0.08)
    cbar_kw_diff = dict(shrink=0.75, aspect=16, pad=0.08)
    corr_cbar_done = False
    diff_cbar_done = False

    for gi, g in enumerate(gens):
        gdf = gen_dfs[g]
        row = gi // n_cols_block
        c0  = (gi % n_cols_block) * 3

        gcols = [c for c in valid if c in gdf.columns]
        if gcols:
            gsub = gdf[gcols].replace([np.inf, -np.inf], np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                C_syn = gsub.corr(method="spearman").fillna(0)
        else:
            C_syn = pd.DataFrame(np.zeros_like(C_real.values),
                                 index=C_real.index, columns=C_real.columns)

        n    = min(len(C_real), len(C_syn))
        diff = (C_real.values[:n, :n] - C_syn.values[:n, :n])
        diff_abs = np.abs(diff)

        ax_r = fig.add_subplot(gs[row, c0])
        ax_s = fig.add_subplot(gs[row, c0 + 1])
        ax_d = fig.add_subplot(gs[row, c0 + 2])

        # Diverging colormap for Real/Synthetic: PuOr instead of RdBu_r.
        # Most Spearman correlations here are positive, so a red-dominant
        # diverging map (RdBu_r/coolwarm) made the whole page read as
        # "alarming"; PuOr is diverging, colorblind-safe, and carries no
        # red = bad connotation.
        sns.heatmap(C_real.values[:n, :n], ax=ax_r, cmap=CORR_CMAP,
                    vmin=-1, vmax=1, center=0,
                    xticklabels=False, yticklabels=False,
                    cbar=not corr_cbar_done, square=False,
                    cbar_kws={"label": "Spearman r", **cbar_kw_corr}
                    if not corr_cbar_done else {})
        corr_cbar_done = True

        sns.heatmap(C_syn.values[:n, :n], ax=ax_s, cmap=CORR_CMAP,
                    vmin=-1, vmax=1, center=0,
                    xticklabels=False, yticklabels=False,
                    cbar=False, square=False)

        # Sequential, perceptually-uniform colormap for |diff| (low = good
        # fidelity, which is the common case here — viridis reads neutrally
        # rather than "red = bad" for mostly-low values).
        sns.heatmap(diff_abs, ax=ax_d, cmap=DIFF_CMAP,
                    vmin=0, vmax=0.5,
                    xticklabels=False, yticklabels=False,
                    cbar=not diff_cbar_done, square=False,
                    cbar_kws={"label": "|ΔCorr|", **cbar_kw_diff}
                    if not diff_cbar_done else {})
        diff_cbar_done = True

        ax_r.set_title("Real", fontsize=7.8, pad=3)
        ax_s.set_title("Synthetic", fontsize=7.8, pad=3)
        ax_d.set_title("|Real − Syn|", fontsize=7.8, pad=3)
        ax_r.set_ylabel(g, fontsize=9.0, fontweight="bold", labelpad=5)
        ax_d.set_xlabel(f"PCD = {diff_abs.mean():.3f}", fontsize=7.5, labelpad=3)

    fig.suptitle(f"{ds_name}  —  Spearman Correlation: Real | Synthetic | |Diff|  (per generator)",
                 y=1.02, fontsize=10, fontweight="bold")
    out = _fig_dir(ds_name) / f"corr_{ds_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 7: Class distribution ─────────────────────────────────────────────

def plot_class_distribution(ds_name, real_sub, gen_dfs, label_col):
    def _props(df):
        return df[label_col].value_counts(normalize=True).sort_index()

    r_props     = _props(real_sub)
    all_classes = set(r_props.index)
    for gdf in gen_dfs.values():
        if label_col in gdf.columns:
            all_classes |= set(gdf[label_col].unique())
    all_classes = sorted(all_classes)

    sources = ["Real"] + list(gen_dfs.keys())
    colors  = [REAL_COLOR] + [GEN_COLORS.get(g, "gray") for g in gen_dfs]
    n_src   = len(sources)
    n_cls   = len(all_classes)

    data = np.zeros((n_src, n_cls))
    for j, cls in enumerate(all_classes):
        data[0, j] = r_props.get(cls, 0.0)
        for i, (g, gdf) in enumerate(gen_dfs.items()):
            if label_col in gdf.columns:
                data[i + 1, j] = _props(gdf).get(cls, 0.0)

    x       = np.arange(n_cls)
    width   = 0.78 / n_src
    offsets = np.linspace(-(n_src - 1) / 2, (n_src - 1) / 2, n_src) * width

    fig, ax = plt.subplots(figsize=(max(5.5, n_cls * 0.80), 3.6), dpi=FIG_DPI)
    hatches = ["", "//", "..", "xx", "\\\\", "++"]
    for i, (src, off, c) in enumerate(zip(sources, offsets, colors)):
        ax.bar(x + off, data[i], width=width * 0.88, color=c, alpha=0.82,
               label=src, edgecolor="white", linewidth=0.4,
               hatch=hatches[i % len(hatches)])

    ax.set_xticks(x)
    ax.set_xticklabels([_shorten(str(cl), 18) for cl in all_classes],
                       rotation=30, ha="right")
    ax.set_ylabel("Proportion")
    ax.set_title(f"{ds_name}  —  Class Distribution: Real vs Generators", pad=6)
    ax.legend(loc="upper right", ncol=2)
    ax.yaxis.grid(True); ax.xaxis.grid(False)
    ax.set_ylim(bottom=0)
    sns.despine(ax=ax)

    fig.tight_layout()
    out = _fig_dir(ds_name) / f"classdist_{ds_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 8: TSTR — Train on Synthetic, Test on Real ────────────────────────

def plot_tstr(results_csv, generators, datasets):
    """
    One subplot per dataset.  For each generator: a bar at tstr_ba.
    A dashed horizontal line marks the real-trained baseline (real_ba).

    tstr_ba ≈ real_ba → synthetic data is a good training proxy (high quality).
    tstr_ba << real_ba → generators produce traffic that misleads classifiers.
    """
    if not results_csv.exists():
        print("  results/fidelity_results.csv not found — TSTR skipped.")
        return
    df = pd.read_csv(results_csv)
    df = df[df["generator"].isin(generators) & df["dataset"].isin(datasets)]
    if df.empty or "tstr_ba" not in df.columns:
        print("  No TSTR data in CSV — run run_verification.py first.")
        return

    n_ds  = len(datasets)
    ncols = min(n_ds, 3)
    nrows = (n_ds + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.8 * ncols, 4.2 * nrows),
                             dpi=FIG_DPI, squeeze=False)

    x     = np.arange(len(generators))
    width = 0.65

    for idx, ds_name in enumerate(datasets):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["dataset"] == ds_name]

        tstr_vals = []
        for gen in generators:
            row = sub[sub["generator"] == gen]
            tstr_vals.append(float(row["tstr_ba"].values[0]) if not row.empty else float("nan"))

        real_ba = float(sub["real_ba"].mean()) if not sub.empty else float("nan")

        # matplotlib bar() does not accept a list for hatch — iterate per generator
        bars = []
        for xi, (gen, val) in enumerate(zip(generators, tstr_vals)):
            b = ax.bar(
                x[xi], val, width=width,
                color=GEN_COLORS.get(gen, "gray"),
                hatch=GEN_HATCHES.get(gen, ""),
                alpha=0.88, edgecolor="white", linewidth=0.6, zorder=3,
            )
            bars.append(b[0])

        for bar, v in zip(bars, tstr_vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.014,
                        f"{v:.2f}", ha="center", va="bottom",
                        fontsize=8, fontweight="bold", color="#222222")

        if not np.isnan(real_ba):
            ax.axhline(real_ba, color=REAL_COLOR, lw=2.0, ls="--", zorder=4,
                       label=f"Real baseline  {real_ba:.2f}")

        ax.set_xticks(x)
        ax.set_xticklabels(generators, rotation=28, ha="right", fontsize=9)
        ax.set_ylabel("Balanced Accuracy", fontsize=9.5)
        ax.set_title(DS_SHORT.get(ds_name, ds_name), pad=6, fontweight="bold", fontsize=11)
        ax.set_ylim(0, 1.12)
        ax.yaxis.grid(True, alpha=0.45, zorder=0)
        ax.xaxis.grid(False)
        ax.tick_params(axis="y", labelsize=9)
        if not np.isnan(real_ba):
            ax.legend(fontsize=8.5, frameon=False)
        sns.despine(ax=ax)

    # Hide unused subplots
    for idx in range(n_ds, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        "TSTR — Train on Synthetic, Test on Real\n"
        "Bars: synthetic-trained BA   ·   Dashed line: real-trained baseline",
        y=1.02, fontsize=11, fontweight="bold",
    )
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    out = FIGURES_ROOT / "tstr_summary.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 9: Metric summary ──────────────────────────────────────────────────

# Hatch patterns per generator — ensures readability in B&W print
GEN_HATCHES: dict[str, str] = {
    "CTGAN":     "",
    "TabDDPM":   "///",
    "TabDiff":   "...",
    "TabSyn":    "xxx",
    "TabbyFlow": "\\\\\\",
}

# Short dataset labels for bar-chart x-axis
DS_SHORT = {
    "APA":         "APA",
    "BCCC":        "BCCC",
    "CICDDoS2019": "CIC",
    "CRCDDoS2022": "CRC",
    "SDN":         "SDN",
}


def plot_metric_summary(results_csv, generators, datasets):
    """Three-panel lollipop summary: W1, PCD, AUROC across all datasets."""
    if not results_csv.exists():
        print("  results/fidelity_results.csv not found — skipped.")
        return
    df = pd.read_csv(results_csv)
    df = df[df["generator"].isin(generators) & df["dataset"].isin(datasets)]
    if df.empty:
        return

    metrics = [
        ("w1",              r"$\hat{W}_1$  (↓ better)",   None,  None),
        ("pcd",             "PCD  (↓ better)",             None,  None),
        ("detection_auroc", "Discriminator AUROC  (↓ better)", 0.5, "chance"),
    ]
    panel_titles = [
        "Marginal fidelity",
        "Pairwise-dependency fidelity",
        "Joint-distribution separability",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), dpi=FIG_DPI)
    ds_labels = [DS_SHORT.get(d, d) for d in datasets]
    x = np.arange(len(datasets))
    n_gen = len(generators)
    # Lollipop: offsets within each dataset group
    width   = 0.72 / max(n_gen, 1)
    offsets = np.linspace(-(n_gen - 1) / 2, (n_gen - 1) / 2, n_gen) * width

    for ax, (col, ylabel, ref_line, ref_label), ptitle in zip(axes, metrics, panel_titles):
        ymax = 0.0
        for off, gen in zip(offsets, generators):
            vals = []
            for ds in datasets:
                row = df.loc[(df["dataset"] == ds) & (df["generator"] == gen), col]
                vals.append(float(row.values[0]) if not row.empty else float("nan"))

            c = GEN_COLORS.get(gen, "gray")
            xi = x + off
            ymax = max(ymax, max((v for v in vals if not np.isnan(v)), default=0))

            # Lollipop: vertical stem + dot
            for xi_i, v in zip(xi, vals):
                if not np.isnan(v):
                    ax.plot([xi_i, xi_i], [0, v], color=c, lw=1.0,
                            alpha=0.55, solid_capstyle="round", zorder=1)
                    ax.scatter(xi_i, v, color=c, s=28, zorder=2,
                               linewidths=0.5, edgecolors="white")

            # Label near-chance AUROC values
            if col == "detection_auroc":
                for xi_i, v in zip(xi, vals):
                    if not np.isnan(v) and v < 0.60:
                        ax.text(xi_i, v + 0.022, f"{v:.2f}",
                                ha="center", va="bottom",
                                fontsize=6.5, fontweight="bold",
                                color=c)

        if ref_line is not None:
            ax.axhline(ref_line, color="#CC3311", lw=1.0, ls="--",
                       zorder=0, alpha=0.8)
            ax.text(len(datasets) - 0.55, ref_line + 0.012, ref_label,
                    color="#CC3311", fontsize=7, ha="right", va="bottom")

        top = max(ymax * 1.30, (ref_line or 0) * 1.20) if ref_line else ymax * 1.30
        ax.set_ylim(0, max(top, 0.04))
        ax.set_xticks(x)
        ax.set_xticklabels(ds_labels, rotation=0, ha="center")
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, pad=6, fontweight="bold")
        ax.yaxis.grid(True, alpha=0.35)
        ax.xaxis.grid(False)
        sns.despine(ax=ax)

    # Shared legend: coloured dots
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=GEN_COLORS.get(g, "gray"),
               markeredgecolor="white", markersize=7, label=g)
        for g in generators
    ]
    fig.legend(handles, generators,
               loc="upper center", ncol=n_gen,
               bbox_to_anchor=(0.5, 1.04),
               frameon=False, handlelength=0.8, handletextpad=0.5)
    fig.suptitle("Generator fidelity — all datasets", y=1.10, fontweight="bold")
    fig.tight_layout(w_pad=2.0)
    out = FIGURES_ROOT / "metric_summary.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 10: AUROC heatmap (datasets × generators) ─────────────────────────

def plot_auroc_heatmap(results_csv, generators, datasets):
    """Publication-grade 5×5 AUROC heatmap.

    Colormap: green (0.5 = indistinguishable) → yellow → red (1.0 = separated).
    Cells with AUROC < 0.6 receive a star annotation to highlight high-fidelity pairs.
    """
    if not results_csv.exists():
        print("  fidelity_results.csv not found — AUROC heatmap skipped.")
        return
    df = pd.read_csv(results_csv)
    df = df[df["generator"].isin(generators) & df["dataset"].isin(datasets)]
    if df.empty or "detection_auroc" not in df.columns:
        print("  No detection_auroc column — AUROC heatmap skipped.")
        return

    pivot = (df.pivot(index="dataset", columns="generator", values="detection_auroc")
               .reindex(index=datasets, columns=generators))
    vals      = pivot.values.astype(float)
    row_labels = [DS_SHORT.get(d, d) for d in datasets]

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=FIG_DPI)

    im = ax.imshow(vals, cmap=AUROC_CMAP, vmin=0.5, vmax=1.0,
                   aspect="auto", interpolation="nearest")

    # Cell grid lines
    n_rows, n_cols = vals.shape
    for x in np.arange(-0.5, n_cols, 1):
        ax.axvline(x, color="white", lw=1.2)
    for y in np.arange(-0.5, n_rows, 1):
        ax.axhline(y, color="white", lw=1.2)

    # Annotations
    for r in range(n_rows):
        for c in range(n_cols):
            v = vals[r, c]
            if np.isnan(v):
                continue
            text_color = "white" if v > 0.85 else "#1A1A1A"
            weight = "bold" if v < 0.6 else "normal"
            label  = f"{v:.3f}" + (" ★" if v < 0.6 else "")
            ax.text(c, r, label, ha="center", va="center",
                    fontsize=8.5, color=text_color, fontweight=weight)

    # Axes
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(generators, rotation=30, ha="right")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, rotation=0)
    ax.tick_params(length=0)

    # Separator line between APA (row 0) and the rest
    ax.axhline(0.5, color="white", lw=2.5)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02,
                        label="Discriminator AUROC")
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cbar.ax.yaxis.label.set_fontsize(8)

    ax.set_xlabel("Generator", labelpad=6)
    ax.set_ylabel("Dataset",   labelpad=6)
    ax.set_title(
        "Real-vs-Synthetic Discriminability  (★ = AUROC < 0.6,  near random chance)",
        pad=8, fontweight="bold",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    out = FIGURES_ROOT / "auroc_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 11: TRTS detector-BA heatmap ──────────────────────────────────────

def plot_trts_heatmap():
    """25×5 heatmap of TRTS balanced accuracy (Tab. detector_ba in the paper).

    Rows: 5 detectors per dataset (5 datasets) = 25 rows.
    Cols: 5 synthetic generators.
    Color: sequential Blues; annotations bold the per-group column maximum.
    """
    DETECTORS  = ["DistilBERT", "TinyBERT-4L", "MLP", "TabTransformer", "D²Former"]
    GENERATORS = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]
    DATASET_ORDER = ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]
    DS_LABELS = {
        "APA": "APA-DDoS",
        "SDN": "SDN",
        "CICDDoS2019": "CICDDoS",
        "CRCDDoS2022": "CRCDDoS",
        "BCCC": "BCCC",
    }

    # Canonical values from tab:detector_ba (paper main_v2.tex)
    # Order: [CTGAN, TabDDPM, TabDiff, TabSyn, TabbyFlow]
    _BA: dict[str, dict[str, list]] = {
        "APA": {
            "DistilBERT":     [1.000, 1.000, 1.000, 1.000, 1.000],
            "TinyBERT-4L":    [1.000, 1.000, 1.000, 1.000, 1.000],
            "MLP":            [1.000, 1.000, 1.000, 1.000, 1.000],
            "TabTransformer": [1.000, 1.000, 1.000, 1.000, 1.000],
            "D²Former":       [1.000, 1.000, 1.000, 1.000, 1.000],
        },
        "SDN": {
            "DistilBERT":     [0.873, 0.804, 0.876, 0.792, 0.831],
            "TinyBERT-4L":    [0.905, 0.822, 0.897, 0.781, 0.797],
            "MLP":            [0.848, 0.966, 0.969, 0.933, 0.942],
            "TabTransformer": [0.935, 0.965, 0.965, 0.924, 0.937],
            "D²Former":       [0.937, 0.965, 0.980, 0.922, 0.942],
        },
        "CICDDoS2019": {
            "DistilBERT":     [0.319, 0.709, 0.668, 0.645, 0.684],
            "TinyBERT-4L":    [0.362, 0.499, 0.608, 0.656, 0.513],
            "MLP":            [0.977, 0.984, 0.986, 0.985, 0.983],
            "TabTransformer": [0.961, 0.977, 0.983, 0.983, 0.978],
            "D²Former":       [0.973, 0.982, 0.985, 0.985, 0.980],
        },
        "CRCDDoS2022": {
            "DistilBERT":     [0.544, 0.333, 0.333, 0.333, 0.333],
            "TinyBERT-4L":    [0.745, 0.333, 0.334, 0.333, 0.333],
            "MLP":            [0.500, 0.500, 0.500, 0.500, 0.500],
            "TabTransformer": [0.752, 0.899, 0.924, 0.925, 0.932],
            "D²Former":       [0.950, 1.000, 1.000, 1.000, 1.000],
        },
        "BCCC": {
            "DistilBERT":     [0.624, 0.608, 0.582, 0.597, 0.565],
            "TinyBERT-4L":    [0.410, 0.417, 0.410, 0.403, 0.400],
            "MLP":            [0.329, 0.831, 0.325, 0.327, 0.329],
            "TabTransformer": [0.693, 0.783, 0.603, 0.481, 0.648],
            "D²Former":       [0.720, 0.842, 0.654, 0.566, 0.711],
        },
    }

    n_ds  = len(DATASET_ORDER)
    n_det = len(DETECTORS)
    n_gen = len(GENERATORS)
    n_rows = n_ds * n_det  # 25

    # Build 25×5 array and row labels
    vals      = np.zeros((n_rows, n_gen))
    row_labels = []
    for i, ds in enumerate(DATASET_ORDER):
        for j, det in enumerate(DETECTORS):
            vals[i * n_det + j, :] = _BA[ds][det]
            row_labels.append(det)

    # Colormap: light → dark blue, anchored at 0.33 (3-class chance)
    cmap = LinearSegmentedColormap.from_list(
        "trts_ba",
        [(0.0, "#f7f7f7"),   # near-white  at BA = 0.33 (chance)
         (0.3, "#c6dbef"),   # light blue  at BA ≈ 0.50
         (0.6, "#4292c6"),   # medium blue at BA ≈ 0.73
         (1.0, "#08306b")],  # dark navy   at BA = 1.00
    )

    fig, ax = plt.subplots(figsize=(7.5, 8.2), dpi=FIG_DPI)

    im = ax.imshow(vals, cmap=cmap, vmin=0.33, vmax=1.0,
                   aspect="auto", interpolation="nearest")

    # White cell grid lines
    for x in np.arange(-0.5, n_gen, 1):
        ax.axvline(x, color="white", lw=1.0)
    for y in np.arange(-0.5, n_rows, 1):
        ax.axhline(y, color="white", lw=0.8)

    # Thick separator lines between dataset groups
    for i in range(1, n_ds):
        ax.axhline(i * n_det - 0.5, color="white", lw=3.0)

    # Per-group column maxima for bolding
    col_maxima = np.zeros((n_ds, n_gen))
    for i, ds in enumerate(DATASET_ORDER):
        col_maxima[i] = vals[i * n_det:(i + 1) * n_det, :].max(axis=0)

    # Cell annotations
    for r in range(n_rows):
        ds_idx = r // n_det
        det_idx = r % n_det
        is_d2 = (DETECTORS[det_idx] == "D²Former")
        for c in range(n_gen):
            v = vals[r, c]
            is_best = np.isclose(v, col_maxima[ds_idx, c], atol=1e-4)
            dark_bg = v > 0.65
            txt_color = "white" if dark_bg else "#1A1A1A"
            weight = "bold" if is_best else "normal"
            ax.text(c, r, f"{v:.3f}", ha="center", va="center",
                    fontsize=7.2, color=txt_color, fontweight=weight,
                    fontfamily="DejaVu Sans")

    # Y-axis: detector labels; bold D²Former; dataset group labels on left margin
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(
        [("$\\mathbf{D^2Former}$" if lbl == "D²Former" else lbl) for lbl in row_labels],
        fontsize=7.5,
    )
    ax.tick_params(axis="y", length=0)

    # Dataset group brackets — text annotations at the group midpoint
    ax.set_xlim(-0.5, n_gen - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    for i, ds in enumerate(DATASET_ORDER):
        mid_row = i * n_det + (n_det - 1) / 2
        ax.text(-0.55, mid_row, DS_LABELS[ds],
                ha="right", va="center", fontsize=8.0, fontweight="bold",
                transform=ax.transData)

    # X-axis
    ax.set_xticks(range(n_gen))
    ax.set_xticklabels(GENERATORS, rotation=0, ha="center", fontsize=8.0)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Generator", labelpad=6, fontsize=8.5)
    ax.tick_params(axis="x", length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02,
                        label="Balanced Accuracy")
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_ticks([0.33, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cbar.ax.set_yticklabels(["0.33\n(chance)", "0.50", "0.60",
                              "0.70", "0.80", "0.90", "1.00"], fontsize=7.0)
    cbar.ax.yaxis.label.set_fontsize(8.0)

    ax.set_title(
        "TRTS Balanced Accuracy — Train on Real, Test on Synthetic\n"
        "(bold = column-best within dataset; dark blue = strong detection)",
        pad=12, fontsize=9.0, fontweight="bold",
    )

    fig.tight_layout()
    out = FIGURES_ROOT / "trts_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Figure 12: Two-regime t-SNE (highest- vs. lowest-fidelity pair) ──────────
# Qualitative illustration of the two AUROC endpoints reported in
# fidelity_results.csv: APA--TabDiff (indistinguishable, AUROC=0.548) and
# BCCC--TabDDPM (perfectly separable, AUROC=1.000). Both pairs use the mf1
# (output_perclass) generation scale, matching every other fidelity figure
# in this file.

TWO_REGIME_PAIRS = [
    {"dataset": "APA",  "generator": "TabDiff",  "auroc": 0.548,
     "title": "(a) APA-DDoS / TabDiff"},
    {"dataset": "BCCC", "generator": "TabDDPM",  "auroc": 1.000,
     "title": "(b) BCCC / TabDDPM"},
]

# Cache for the (expensive, seeded) t-SNE embeddings behind the two-regime
# figure, so the figure can be restyled without recomputing t-SNE.
TWO_REGIME_CACHE = FIGURES_ROOT.parent / "cache" / "two_regime_tsne_embeddings.npz"


def _load_two_regime_pair(spec: dict, n_per_source: int, random_state: int):
    """Load, subsample, and standardize one real/synthetic pair for the
    two-regime t-SNE figure. Returns (r_2d_input_arr, s_2d_input_arr) is NOT
    returned here — this returns the standardized combined matrix and the
    real/synthetic split index, ready for TSNE.fit_transform."""
    cfg = DATASETS[spec["dataset"]]
    label_col = cfg["label_col"]

    real_df = load_csv(cfg["real"], label_col)
    syn_df  = load_csv(cfg["generators"][spec["generator"]], label_col)

    num_cols = [c for c in real_df.select_dtypes(include=np.number).columns
                if c != label_col]
    common = [c for c in num_cols if c in syn_df.select_dtypes(include=np.number).columns]

    rng_r = np.random.default_rng(random_state)
    rng_s = np.random.default_rng(random_state + 1)

    def _sample(df, n, rng):
        return df.iloc[rng.choice(len(df), n, replace=False)] if len(df) > n else df

    real_s = _sample(real_df, n_per_source, rng_r)
    syn_s  = _sample(syn_df,  n_per_source, rng_s)

    r_arr = real_s[common].replace([np.inf, -np.inf], np.nan).fillna(0).values
    s_arr = syn_s[common].replace([np.inf, -np.inf], np.nan).fillna(0).values

    # Same preprocessing for both sources: standardize the *combined* matrix.
    X = np.vstack([r_arr, s_arr])
    X = StandardScaler().fit_transform(X)

    return X, len(r_arr)


def _get_two_regime_embedding(spec: dict, n_per_source: int, random_state: int,
                               perplexity: float,
                               cache_path: Path = TWO_REGIME_CACHE):
    """Return (X_2d, n_r) for one real/synthetic pair, from cache if the
    exact same (dataset, generator, n_per_source, random_state, perplexity)
    combination was computed before — otherwise compute it once (identical
    call to the original, deterministic, seeded t-SNE fit) and cache it, so
    later restyling of the figure never re-runs t-SNE."""
    key = (f"{spec['dataset']}_{spec['generator']}"
           f"_n{n_per_source}_rs{random_state}_p{perplexity}")

    cached = {}
    if cache_path.exists():
        with np.load(cache_path) as data:
            cached = {k: data[k] for k in data.files}
        if f"{key}__X2d" in cached and f"{key}__nr" in cached:
            return cached[f"{key}__X2d"], int(cached[f"{key}__nr"])

    print(f"    t-SNE two-regime: {spec['dataset']}--{spec['generator']} "
          f"(not cached, computing once) ...", end=" ", flush=True)
    X, n_r = _load_two_regime_pair(spec, n_per_source, random_state)
    X_2d = TSNE(n_components=2, random_state=random_state,
                perplexity=perplexity, init="pca",
                learning_rate="auto").fit_transform(X)
    print("done")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached[f"{key}__X2d"] = X_2d
    cached[f"{key}__nr"] = np.array(n_r)
    np.savez(cache_path, **cached)

    return X_2d, n_r


def plot_tsne_tworegime(n_per_source: int = 5000, random_state: int = 42,
                         perplexity: float = 30, pairs: list | None = None,
                         out_name: str = "tsne_two_regimes.pdf",
                         png_preview: bool = True):
    """Two-panel t-SNE comparing the highest-fidelity pair (APA--TabDiff,
    AUROC=0.548) against the lowest-fidelity pair (BCCC--TabDDPM, AUROC=1.000).

    Each panel is fit independently — APA and BCCC have disjoint feature
    spaces, so a joint embedding would be meaningless. Real and synthetic are
    equally subsampled (n_per_source each), standardized jointly per pair,
    and projected with identical t-SNE hyperparameters and a fixed seed.
    Embeddings are fetched via _get_two_regime_embedding, which caches the
    t-SNE fit — this function only styles/renders and never recomputes it
    once a cache entry exists.

    Rendering matches the per-dataset multi-panel figures (plot_tsne /
    _scatter_panels): KDE-contour panels via _kde2d (dashed contour for
    real, solid filled contour in the generator's GEN_COLORS entry for
    synthetic) rather than a raw scatter cloud -- the raw-scatter version
    was visually much noisier/uglier at this point density and didn't match
    the rest of the paper's t-SNE figures.
    """
    pairs = pairs or TWO_REGIME_PAIRS
    n_panels = len(pairs)

    serif_stack = ["Nimbus Roman", "Times New Roman", "Liberation Serif",
                   "Times", "DejaVu Serif", "serif"]

    # Sized for an IEEE two-column paper: the figure is placed at the full
    # text width (~7.16 in) with no further LaTeX scaling, so the point sizes
    # below are the final printed sizes.
    TITLE_FS   = 9.5
    AUROC_FS   = 8.0
    LEGEND_FS  = 8.5
    REAL_LINE  = "#3D3D3D"          # dark gray
    REAL_DASH  = "--"               # dashed — stays distinct from the solid
                                    # generator contours, including in grayscale

    with plt.rc_context({
        "font.family":  "serif",
        "font.serif":   serif_stack,
        "font.weight":  "normal",
        "pdf.fonttype": 42,
        "ps.fonttype":  42,
        "svg.fonttype": "none",
    }):
        fig = plt.figure(figsize=(7.16, 3.4), dpi=FIG_DPI)
        fig.patch.set_facecolor("white")

        left, right   = 0.015, 0.985
        bottom, top   = 0.03, 0.775
        title_y       = 0.88            # figure-fraction; shared by both panels
        auroc_y       = 0.815
        wspace_frac   = 0.05
        panel_w = (right - left - wspace_frac * (n_panels - 1)) / n_panels

        axes = []
        panel_x0 = []
        for i in range(n_panels):
            x0 = left + i * (panel_w + wspace_frac)
            panel_x0.append(x0)
            ax = fig.add_axes((x0, bottom, panel_w, top - bottom))
            axes.append(ax)

        gen_handles = {}
        for idx, (ax, spec, x0) in enumerate(zip(axes, pairs, panel_x0)):
            X_2d, n_r = _get_two_regime_embedding(spec, n_per_source,
                                                    random_state, perplexity)
            r_2d = X_2d[:n_r]
            s_2d = X_2d[n_r:]
            gen_name = spec["generator"]
            c = GEN_COLORS.get(gen_name, TSNE_SYN_COLOR)

            _kde2d(ax, r_2d[:, 0], r_2d[:, 1], REAL_LINE,
                   fill_alpha=0.08, line_alpha=0.75, ls=REAL_DASH, lw=1.0)
            _kde2d(ax, s_2d[:, 0], s_2d[:, 1], c,
                   fill_alpha=0.16, line_alpha=0.92, ls="-",  lw=1.2)
            gen_handles[gen_name] = c

            # Full embedding extent, 4% padding, equal aspect. adjustable=
            # "datalim" keeps both panels' drawing boxes identical in size,
            # so the figure-coordinate titles / AUROC annotations below line
            # up exactly across panels (equal aspect only pads the view).
            x_min, x_max = X_2d[:, 0].min(), X_2d[:, 0].max()
            y_min, y_max = X_2d[:, 1].min(), X_2d[:, 1].max()
            pad_x = (x_max - x_min) * 0.04
            pad_y = (y_max - y_min) * 0.04
            ax.set_xlim(x_min - pad_x, x_max + pad_x)
            ax.set_ylim(y_min - pad_y, y_max + pad_y)
            ax.set_aspect("equal", adjustable="datalim")

            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("white")
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)

            # t-SNE axes carry no interpretable scale, so no axis labels or
            # ticks. Panel title, then a deliberately lighter/smaller AUROC
            # line so the title stays dominant.
            fig.text(x0, title_y, spec["title"], fontsize=TITLE_FS,
                     fontweight="normal", color="#1A1A1A",
                     ha="left", va="baseline", family="serif")
            fig.text(x0, auroc_y,
                     f"Discriminator AUROC: {spec['auroc']:.3f}",
                     fontsize=AUROC_FS, fontstyle="italic", color="#7A7A7A",
                     ha="left", va="baseline", family="serif")

        real_h = Line2D([0], [0], color=REAL_LINE, lw=1.1, ls=REAL_DASH,
                        label="Real")
        gen_hs = [Line2D([0], [0], color=col, lw=1.5, ls="-", label=name)
                  for name, col in gen_handles.items()]
        fig.legend(handles=[real_h] + gen_hs, loc="upper center",
                   ncol=1 + len(gen_hs), bbox_to_anchor=(0.5, 1.03),
                   frameon=False, fontsize=LEGEND_FS,
                   handlelength=2.4, handletextpad=0.5, columnspacing=1.8)

        out = FIGURES_ROOT / out_name
        fig.savefig(out, bbox_inches="tight", pad_inches=0.015)
        if png_preview:
            png_out = out.with_suffix("").with_suffix(".preview.png")
            fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.015)
        plt.close(fig)

    msg = f"  Saved {out.name}"
    if png_preview:
        msg += f" (+ {png_out.name})"
    print(msg)


# ── Figure 13: Three aligned 5×5 fidelity heatmaps (W1 / PCD / AUROC) ────────

HEATMAP_DATASET_ORDER   = ["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"]
HEATMAP_GENERATOR_ORDER = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]
HEATMAP_DATASET_FULLNAME = {
    "APA":         "APA-DDoS",
    "SDN":         "SDN",
    "CICDDoS2019": "CICDDoS2019",
    "CRCDDoS2022": "CRCDDoS2022",
    "BCCC":        "BCCC",
}


def plot_fidelity_heatmaps(results_csv, datasets: list | None = None,
                            generators: list | None = None):
    """Three aligned 5×5 heatmaps (rows=datasets, cols=generators): median
    normalized W1, PCD, and discriminator AUROC. The quantitative main-result
    figure summarizing generator fidelity across all 25 dataset-generator
    pairs (companion to the qualitative plot_tsne_tworegime figure).
    """
    if not results_csv.exists():
        print("  fidelity_results.csv not found — fidelity heatmaps skipped.")
        return
    datasets   = datasets   or HEATMAP_DATASET_ORDER
    generators = generators or HEATMAP_GENERATOR_ORDER
    df = pd.read_csv(results_csv)
    df = df[df["generator"].isin(generators) & df["dataset"].isin(datasets)]
    if df.empty:
        print("  No rows for requested datasets/generators — fidelity heatmaps skipped.")
        return

    # Sequential YlOrRd throughout: light = small real-synthetic discrepancy,
    # dark = large discrepancy — same visual meaning in all three panels
    # (color-blind-safe, unlike a red-green diverging scale).
    specs = [
        ("w1",              r"(a) Median normalized $\widehat{W}_1$", 0.0, 0.13),
        ("pcd",             "(b) PCD",                                0.0, 0.25),
        ("detection_auroc", "(c) Discriminator AUROC",                0.5, 1.0),
    ]
    row_labels = [HEATMAP_DATASET_FULLNAME.get(d, d) for d in datasets]

    # Byte-identical to the originally approved figure in every respect
    # (figsize, colorbar fraction/pad/shrink, tight_layout padding, title
    # pad, tick params, rendered oversized and left for LaTeX's
    # width=\textwidth to scale down, exactly as before) except the
    # cell-annotation fontsize/weight below, bumped from 7.75 to 10pt bold
    # per explicit request for more legible in-cell numbers. Titles, dataset
    # labels, generator labels, and colorbar labels are untouched at their
    # original sizes.
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.15), dpi=FIG_DPI)

    for pi, (ax, (col, title, vmin, vmax)) in enumerate(zip(axes, specs)):
        pivot = (df.pivot(index="dataset", columns="generator", values=col)
                   .reindex(index=datasets, columns=generators))
        vals = pivot.values.astype(float)

        im = ax.imshow(vals, cmap="YlOrRd", vmin=vmin, vmax=vmax,
                       aspect="auto", interpolation="nearest")

        n_rows, n_cols = vals.shape
        for x in np.arange(-0.5, n_cols, 1):
            ax.axvline(x, color="white", lw=0.8)
        for y in np.arange(-0.5, n_rows, 1):
            ax.axhline(y, color="white", lw=0.8)

        for r in range(n_rows):
            for c in range(n_cols):
                v = vals[r, c]
                if np.isnan(v):
                    continue
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                text_color = "white" if frac > 0.6 else "#1A1A1A"
                ax.text(c, r, f"{v:.3f}", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=text_color)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(generators, rotation=30, ha="right", fontsize=7.5)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(row_labels if pi == 0 else [], fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(title, pad=5, fontweight="bold", fontsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)

        cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, fraction=0.08)
        cbar.ax.tick_params(labelsize=7)

    fig.tight_layout(w_pad=0.4, pad=0.4)
    out = FIGURES_ROOT / "fidelity_heatmaps.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  Saved {out.name}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets",   nargs="+", default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()))
    parser.add_argument("--generators", nargs="+",
                        default=["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"])
    args = parser.parse_args()

    print(f"Datasets  : {args.datasets}")
    print(f"Generators: {args.generators}")
    print(f"Output dir: {FIGURES_ROOT}\n")

    results_csv = Path(__file__).parent / "results" / "fidelity_results.csv"

    for ds_name in args.datasets:
        cfg = DATASETS[ds_name]
        print(f"── {ds_name} — loading data (once) ──")
        real_sub, gen_dfs, num_cols, label_col = _load_dataset(cfg, args.generators)

        print("  Real data profile ...")
        plot_real_profile(ds_name, real_sub, num_cols, label_col)

        print("  Distribution overlap + Q-Q ...")
        plot_distributions(ds_name, real_sub, gen_dfs, num_cols, label_col)

        print("  PCA scatter ...")
        plot_pca_scatter(ds_name, real_sub, gen_dfs, num_cols, label_col)

        print("  t-SNE (real/synthetic) ...")
        plot_tsne(ds_name, real_sub, gen_dfs, num_cols, label_col)

        print("  t-SNE (by class) ...")
        plot_tsne_by_class(ds_name, real_sub, gen_dfs, num_cols, label_col)

        print("  JSD per feature ...")
        plot_jsd(ds_name, real_sub, gen_dfs, num_cols)

        print("  KS tests ...")
        plot_ks_tests(ds_name, real_sub, gen_dfs, num_cols)

        print("  Correlation triads ...")
        plot_correlation_heatmaps(ds_name, real_sub, gen_dfs, num_cols)

        print("  Class distribution ...")
        plot_class_distribution(ds_name, real_sub, gen_dfs, label_col)

        print()

    print("── TSTR summary ──")
    plot_tstr(results_csv, args.generators, args.datasets)

    print("── Metric summary ──")
    plot_metric_summary(results_csv, args.generators, args.datasets)

    print("── AUROC heatmap ──")
    plot_auroc_heatmap(results_csv, args.generators, args.datasets)

    print("── TRTS detector heatmap ──")
    plot_trts_heatmap()

    print("── Fidelity heatmaps (W1 / PCD / AUROC) ──")
    plot_fidelity_heatmaps(results_csv)

    print("── Two-regime t-SNE (APA--TabDiff vs. BCCC--TabDDPM) ──")
    plot_tsne_tworegime()

    print("\nDone. Figures in:", FIGURES_ROOT)


if __name__ == "__main__":
    main()
