"""SupplyRisk 360 visual design system for matplotlib.

One source of truth for colours, type and chart furniture so every notebook
figure looks like it belongs to the same product as the Power BI report.

Rules encoded here
------------------
* Red / amber / green are reserved for risk classes (High / Medium / Low).
* Blue and violet carry analytical series (model A vs B, actual vs rolling).
* Continuous rates use a sequential dark->sky ramp, never the risk colours.
* No chart borders, y-only hairline grid, left-aligned titles, source chip.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

# --------------------------------------------------------------------------- tokens
BG = "#080B12"
BG2 = "#0D1420"
CARD = "#111B2A"
RAISED = "#162235"
BORDER = "#253247"
ACCENT = "#38BDF8"
ACCENT2 = "#818CF8"
HIGH = "#F04452"
MEDIUM = "#F5A623"
LOW = "#22C55E"
TEXT = "#F1F5F9"
TEXT2 = "#94A3B8"
MUTED = "#64748B"

RISK = {"High": HIGH, "Medium": MEDIUM, "Low": LOW}
# Analytical categorical family: blues, violets, slates (never risk hues).
CATEGORICAL = [ACCENT, ACCENT2, "#CBD5E1", MUTED, "#7DD3FC", "#A5B4FC", "#475569", "#E0E7FF"]
MODEL_COLORS = {"Logistic Regression": "#CBD5E1", "Random Forest": ACCENT2, "XGBoost": ACCENT}

SEQUENTIAL = LinearSegmentedColormap.from_list("sr_seq", [CARD, "#12395A", "#1E6FA0", ACCENT, "#E0F2FE"])
DIVERGING = LinearSegmentedColormap.from_list("sr_div", ["#A5B4FC", ACCENT2, "#2B3156", CARD, "#0F3A55", ACCENT, "#BAE6FD"])

HEAD_FONT = "Space Grotesk"
BODY_FONT = "Inter"

_FONT_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"
_applied = False


def register_fonts() -> None:
    """Register the bundled Inter / Space Grotesk TTFs (OFL) with matplotlib."""
    global HEAD_FONT, BODY_FONT
    if _FONT_DIR.exists():
        for ttf in _FONT_DIR.glob("*.ttf"):
            font_manager.fontManager.addfont(str(ttf))
    names = {f.name for f in font_manager.fontManager.ttflist}
    if "Inter" not in names:
        BODY_FONT = "DejaVu Sans"
    if "Space Grotesk" not in names:
        HEAD_FONT = BODY_FONT


def apply() -> None:
    """Apply the SupplyRisk rcParams globally (idempotent)."""
    global _applied
    register_fonts()
    mpl.rcParams.update({
        "figure.facecolor": CARD,
        "axes.facecolor": CARD,
        "savefig.facecolor": CARD,
        "font.family": BODY_FONT,
        "font.size": 9.5,
        "text.color": TEXT,
        "axes.edgecolor": BORDER,
        "axes.labelcolor": TEXT2,
        "axes.labelsize": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "grid.color": BORDER,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": TEXT2,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "patch.edgecolor": CARD,
        "image.cmap": "sr_seq",
        "figure.dpi": 110,
        "savefig.dpi": 200,
    })
    for cmap in (SEQUENTIAL, DIVERGING):
        try:
            mpl.colormaps.register(cmap)
        except ValueError:
            pass
    _applied = True


def new_figure(title: str, subtitle: str | None = None, *, source: str | None = None,
               simulated: bool = False, nrows: int = 1, ncols: int = 1,
               figsize: tuple[float, float] = (11, 5.2), sharex=False, sharey=False,
               width_ratios=None, height_ratios=None, hspace=0.45, wspace=0.28):
    """Create a figure with the product header (title, subtitle) and footer chips.

    Returns (fig, axes) where axes is a single Axes or an ndarray like plt.subplots.
    """
    if not _applied:
        apply()
    fig = plt.figure(figsize=figsize)
    w, h = figsize
    top = 1 - (1.32 if subtitle else 1.0) / h
    bottom = 0.62 / h
    gs = fig.add_gridspec(nrows, ncols, left=0.75 / w, right=1 - 0.3 / w, top=top, bottom=bottom,
                          width_ratios=width_ratios, height_ratios=height_ratios,
                          hspace=hspace, wspace=wspace)
    axes = gs.subplots(sharex=sharex, sharey=sharey, squeeze=True)
    fig.text(0.3 / w, 1 - 0.32 / h, title, fontfamily=HEAD_FONT, fontsize=14.5,
             fontweight="bold", color=TEXT, va="top")
    if subtitle:
        fig.text(0.3 / w, 1 - 0.62 / h, subtitle, fontsize=9.5, color=TEXT2, va="top")
    _footer(fig, source, simulated)
    return fig, axes


def _chip(fig, x, y, text, color, *, ha="left"):
    t = fig.text(x, y, text, fontsize=7.5, color=color, ha=ha, va="center", fontweight="semibold",
                 bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.5", fc=CARD, ec=color, lw=0.8))
    return t


def _footer(fig, source, simulated):
    w, h = fig.get_size_inches()
    y = 0.24 / h
    x = 0.3 / w
    if source:
        _chip(fig, x, y, f"SOURCE · {source.upper()}", TEXT2)
    if simulated:
        _chip(fig, 1 - 0.3 / w, y, "SIMULATED DATA", ACCENT2, ha="right")
    fig.text(0.5, y, "SUPPLYRISK 360", fontfamily=HEAD_FONT, fontsize=7.5, color=MUTED,
             ha="center", va="center", fontweight="bold")


def style_axis(ax, grid: str = "y", *, percent_y=False, percent_x=False):
    """Apply product styling to an axis after plotting."""
    ax.grid(False)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=BORDER, lw=0.6, alpha=0.7)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=BORDER, lw=0.6, alpha=0.7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    if percent_y:
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    if percent_x:
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    return ax


def panel_title(ax, title, subtitle=None):
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="semibold", color=TEXT, pad=18 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8, color=TEXT2, va="bottom")


def annotate_bars(ax, bars, fmt="{:.0%}", inside=False, color=TEXT, fontsize=8, horizontal=False):
    for b in bars:
        if horizontal:
            v = b.get_width()
            ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center",
                    ha="left", fontsize=fontsize, color=color)
        else:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom",
                    fontsize=fontsize, color=color)


def kpi(ax, label, value, sub=None, color=TEXT):
    """Draw a KPI tile inside an axis (used for notebook summary panels)."""
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04",
                                transform=ax.transAxes, fc=RAISED, ec=BORDER, lw=0.8))
    ax.text(0.07, 0.78, label.upper(), transform=ax.transAxes, fontsize=7.5, color=TEXT2,
            fontweight="semibold")
    ax.text(0.07, 0.40, value, transform=ax.transAxes, fontsize=20, color=color,
            fontfamily=BODY_FONT, fontweight="semibold", va="center")
    if sub:
        ax.text(0.07, 0.14, sub, transform=ax.transAxes, fontsize=7.5, color=TEXT2)


def save(fig, path: str | Path, close: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    if close:
        plt.close(fig)
    return path
