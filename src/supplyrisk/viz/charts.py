"""Reusable, design-system charts used by every notebook."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import theme as T


def rate_bars(ax, rates: pd.Series, counts: pd.Series | None = None, *, horizontal=True,
              color=T.ACCENT, highlight_top: int = 0, overall: float | None = None, fmt="{:.0%}", sort: bool = True):
    """Disruption rate per category, sorted, with optional volume annotation and overall line."""
    rates = rates.sort_values(ascending=horizontal) if sort else (rates.iloc[::-1] if horizontal else rates)
    colors = [color] * len(rates)
    if highlight_top:
        colors = [T.MUTED] * len(rates)
        for i in range(1, highlight_top + 1):
            colors[-i if horizontal else i - 1] = color
    pos = np.arange(len(rates))
    if horizontal:
        bars = ax.barh(pos, rates.values, color=colors, height=0.62)
        ax.set_yticks(pos, rates.index)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        T.style_axis(ax, grid="x")
        ax.spines["bottom"].set_visible(False)
        for b, v, k in zip(bars, rates.values, rates.index):
            label = fmt.format(v) + (f"   n={counts[k]:,}" if counts is not None else "")
            ax.text(v, b.get_y() + b.get_height() / 2, "  " + label, va="center", fontsize=8,
                    color=T.TEXT)
        ax.set_xlim(0, max(rates.max() * 1.32, 0.05))
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= 1.0001])
        if overall is not None:
            ax.axvline(overall, color=T.TEXT2, lw=0.9, ls=(0, (3, 3)))
            ax.text(overall, len(rates) - 0.35, f" overall {overall:.0%}", color=T.TEXT2, fontsize=7.5)
    else:
        bars = ax.bar(pos, rates.values, color=colors, width=0.62)
        ax.set_xticks(pos, rates.index)
        T.style_axis(ax, percent_y=True)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(b.get_height()),
                    ha="center", va="bottom", fontsize=8, color=T.TEXT)
        if overall is not None:
            ax.axhline(overall, color=T.TEXT2, lw=0.9, ls=(0, (3, 3)))
    return ax


def trend(ax, x, ys: dict, *, colors=None, widths=None, fill_first=False, percent=True, date_fmt="%b %y"):
    colors = colors or [T.MUTED, T.ACCENT, T.ACCENT2, T.TEXT2]
    widths = widths or [1.0, 2.0, 2.0, 1.4]
    for i, (label, y) in enumerate(ys.items()):
        ax.plot(x, y, color=colors[i % len(colors)], lw=widths[i % len(widths)], label=label,
                alpha=0.55 if i == 0 and len(ys) > 1 else 1)
        if fill_first and i == 0:
            ax.fill_between(x, y, color=colors[0], alpha=0.08)
    T.style_axis(ax, percent_y=percent)
    if np.issubdtype(np.asarray(x).dtype, np.datetime64):
        ax.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    leg = ax.legend(loc="upper left", ncols=len(ys), bbox_to_anchor=(0, 1.12), handlelength=1.6,
                    columnspacing=1.4)
    return ax


def heatmap(ax, mat: pd.DataFrame, *, cmap=None, fmt="{:.0%}", vmin=None, vmax=None, annotate=True,
            center=None, cbar=False, text_threshold=None):
    cmap = cmap or T.SEQUENTIAL
    data = mat.to_numpy(dtype=float)
    if center is not None:
        lim = np.nanmax(np.abs(data - center))
        vmin, vmax = center - lim, center + lim
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=35, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, mat.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, mat.shape[0]), minor=True)
    ax.grid(which="minor", color=T.CARD, lw=1.5)
    ax.tick_params(which="minor", length=0)
    if annotate:
        lo, hi = im.get_clim()
        thr = text_threshold if text_threshold is not None else lo + 0.62 * (hi - lo)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = data[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color=T.BG if (center is None and v > thr) else T.TEXT)
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=T.TEXT2, labelsize=7.5)
    return im


def confusion_matrix(ax, cm: np.ndarray, labels=("No disruption", "Disruption")):
    total = cm.sum()
    ax.imshow(cm, cmap=T.SEQUENTIAL, vmin=0, vmax=cm.max() * 1.15)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels, rotation=90, va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() * 0.6
            c = T.BG if dark else T.TEXT
            ax.text(j, i - 0.08, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15,
                    fontweight="semibold", color=c)
            ax.text(j, i + 0.2, f"{names[i][j]} · {cm[i, j] / total:.0%}", ha="center", va="center",
                    fontsize=7.5, color=T.BG if dark else T.TEXT2)


def roc_pr(ax_roc, ax_pr, curves: dict, base_rate: float):
    """curves: label -> (fpr, tpr, auc, recall, precision, ap, color)"""
    ax_roc.plot([0, 1], [0, 1], color=T.BORDER, lw=1, ls=(0, (3, 3)))
    ax_pr.axhline(base_rate, color=T.BORDER, lw=1, ls=(0, (3, 3)))
    ax_pr.text(1, base_rate, f"base rate {base_rate:.0%} ", ha="right", va="bottom", fontsize=7.5,
               color=T.TEXT2)
    for label, (fpr, tpr, auc, rec, prec, ap, color) in curves.items():
        ax_roc.plot(fpr, tpr, color=color, lw=1.8, label=f"{label}  {auc:.3f}")
        ax_pr.plot(rec, prec, color=color, lw=1.8, label=f"{label}  {ap:.3f}")
    for ax, xl, yl, t in ((ax_roc, "False positive rate", "True positive rate", "ROC curve · AUC"),
                          (ax_pr, "Recall", "Precision", "Precision–recall · AP")):
        T.style_axis(ax, grid="both")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(t)
        ax.legend(loc="lower right" if ax is ax_roc else "lower left", fontsize=8)


def shap_bar(ax, imp: pd.DataFrame, top=12):
    d = imp.head(top).iloc[::-1]
    colors = [T.ACCENT2 if t.startswith("Temporal") else T.ACCENT for t in d.feature_type]
    bars = ax.barh(d.feature_label, d.mean_abs_shap * 100, color=colors, height=0.62)
    for b, v in zip(bars, d.mean_abs_shap * 100):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.1f}", va="center", fontsize=8, color=T.TEXT)
    T.style_axis(ax, grid="x")
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Mean |SHAP| · probability points")
    ax.set_xlim(0, d.mean_abs_shap.max() * 100 * 1.2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=T.ACCENT, label="Static (shipment)"),
                       Patch(color=T.ACCENT2, label="Temporal (history)")],
              loc="lower right", fontsize=8)


def shap_beeswarm(ax, sv: pd.DataFrame, X: pd.DataFrame, order: list[str], labels: dict, top=10, seed=0):
    """Beeswarm: x = SHAP pts, colour = feature value (low violet -> high sky). Categoricals grey."""
    rng = np.random.default_rng(seed)
    feats = order[:top][::-1]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("bee", [T.ACCENT2, "#3B4A6B", T.ACCENT])
    for i, f in enumerate(feats):
        x = sv[f].to_numpy() * 100
        col = X[f]
        if pd.api.types.is_numeric_dtype(col):
            v = col.to_numpy(float)
            lo, hi = np.nanpercentile(v, [5, 95])
            c = cmap(np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1))
        else:
            c = T.TEXT2
        # density-based vertical jitter
        hist, edges = np.histogram(x, bins=50)
        dens = hist[np.clip(np.digitize(x, edges) - 1, 0, len(hist) - 1)] / max(hist.max(), 1)
        y = i + rng.uniform(-1, 1, len(x)) * 0.36 * dens
        ax.scatter(x, y, s=5, c=c, alpha=0.75, linewidths=0, rasterized=True)
    ax.axvline(0, color=T.BORDER, lw=1)
    ax.set_yticks(range(len(feats)), [labels.get(f, f) for f in feats])
    T.style_axis(ax, grid="x")
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("SHAP value · probability points (← lowers risk · raises risk →)")
    sm = mpl.cm.ScalarMappable(cmap=cmap)
    cb = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=T.TEXT2, labelsize=7.5)
    cb.set_label("Feature value (grey = categorical)", color=T.TEXT2, fontsize=7.5)


def waterfall(ax, contributions: pd.Series, base: float, labels: dict, values: dict, top=8):
    """Local explanation: base -> top contributions -> prediction, in probability points."""
    c = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    head = c.iloc[:top]
    rest = c.iloc[top:].sum()
    items = list(head.items()) + ([("__rest__", rest)] if len(c) > top else [])
    pos = base
    for i, (f, v) in enumerate(items):
        color = T.HIGH if v > 0 else T.LOW
        ax.barh(len(items) - i, v * 100, left=pos * 100, color=color, height=0.6, alpha=0.9)
        name = "Other features" if f == "__rest__" else f"{labels.get(f, f)} = {values.get(f, '')}"
        ax.text(-0.02, len(items) - i, name, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=8, color=T.TEXT2)
        ax.text((pos + v) * 100 + (0.6 if v > 0 else -0.6), len(items) - i, f"{v * 100:+.1f}",
                va="center", ha="left" if v > 0 else "right", fontsize=8, color=T.TEXT)
        pos += v
    ax.axvline(base * 100, color=T.TEXT2, lw=0.9, ls=(0, (3, 3)))
    ax.axvline(pos * 100, color=T.ACCENT, lw=1.2)
    ax.text(base * 100, len(items) + 0.75, f"average {base:.0%}", ha="center", fontsize=8, color=T.TEXT2)
    ax.text(pos * 100, len(items) + 0.75, f"this shipment {pos:.0%}", ha="center", fontsize=8,
            color=T.ACCENT, fontweight="semibold")
    ax.set_yticks([])
    ax.set_ylim(0.3, len(items) + 1.2)
    T.style_axis(ax, grid="x")
    ax.set_xlabel("Disruption probability (%)")
    # Risk colours are legitimate here: red raises risk, green lowers it.


def probability_hist(ax, p, y, threshold):
    bins = np.linspace(0, 1, 26)
    ax.hist(p[y == 0], bins=bins, color=T.ACCENT2, alpha=0.75, label="Actually not disrupted")
    ax.hist(p[y == 1], bins=bins, color=T.ACCENT, alpha=0.75, label="Actually disrupted")
    ax.axvline(threshold, color=T.TEXT, lw=1, ls=(0, (3, 3)))
    ax.text(threshold, ax.get_ylim()[1] * 0.95, f"  threshold {threshold:.2f}", fontsize=7.5, color=T.TEXT)
    T.style_axis(ax)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Predicted disruption probability")
    ax.set_ylabel("Records")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncols=2)


def risk_donut(ax, counts: dict, center_label: str):
    order = [k for k in ("High", "Medium", "Low") if k in counts]
    vals = [counts[k] for k in order]
    ax.pie(vals, colors=[T.RISK[k] for k in order], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.22, edgecolor=T.CARD, linewidth=2))
    total = sum(vals)
    ax.text(0, 0.08, f"{total:,}", ha="center", va="center", fontsize=17, fontweight="semibold")
    ax.text(0, -0.2, center_label, ha="center", va="center", fontsize=8, color=T.TEXT2)
    ax.legend([f"{k}  {counts[k]:,} · {counts[k] / total:.0%}" for k in order], loc="center left",
              bbox_to_anchor=(1.0, 0.5), fontsize=8.5, handlelength=0.8)
    for txt in ax.get_legend().get_texts():
        txt.set_color(T.TEXT)
