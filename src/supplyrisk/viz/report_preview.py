"""Render design previews of the six Power BI pages from the exported CSVs.

These are faithful design renders (same grid, tokens and data as the Power BI build), NOT
screenshots of Power BI. They let the design be reviewed before/without Power BI Desktop.
"""
from __future__ import annotations

import textwrap

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config
from . import layout as L
from . import theme as T

EXP = config.EXPORTS
OUT = config.FIGURES
_cache: dict[str, pd.DataFrame] = {}


def tbl(name, **kw) -> pd.DataFrame:
    if name not in _cache:
        _cache[name] = pd.read_csv(EXP / f"{name}.csv", **kw)
    return _cache[name]


def meta(key):
    m = tbl("meta_report").set_index("Key")["Value"]
    return m.get(key, "")


# --------------------------------------------------------------------------- helpers
def ax_for(fig, card, pad_left=None, pad_bottom=0, pad_top=0, pad_right=0):
    """Axes inside a card's content box. pad_* in canvas px; default left pad leaves room for y labels."""
    pad_left = 34 if pad_left is None else pad_left
    x, y, w, h = L.content_box(card)
    return fig.add_axes([x + pad_left / L.W, y + pad_bottom / L.H, w - (pad_left + pad_right) / L.W,
                         h - (pad_bottom + pad_top) / L.H])


def small(ax, fs=7):
    ax.tick_params(labelsize=fs)
    return ax


def kpi_value(fig, card, value, sub=None, color=T.TEXT, delta=None, delta_good=None):
    L._text(fig, card.x + 18, card.y + 36, value, 27, color, "semibold")
    if sub:
        L._text(fig, card.x + 18, card.y + 72, sub, 8.5, T.TEXT2)
    if delta is not None:
        col = T.TEXT2 if delta_good is None else (T.LOW if delta_good else T.HIGH)
        L._text(fig, card.x + card.w - 16, card.y + 16, delta, 8.5, col, "semibold", ha="right")


def hbars(ax, labels, vals, *, color=T.ACCENT, fmt="{:.0%}", ref=None, highlight=None, xmax=None, fs=7.5):
    y = np.arange(len(vals))[::-1]
    cols = [color if (highlight is None or i < highlight) else T.MUTED for i in range(len(vals))]
    ax.barh(y, vals, color=cols, height=0.62)
    ax.set_yticks(y, labels)
    for yi, v in zip(y, vals):
        ax.text(v, yi, "  " + fmt.format(v), va="center", fontsize=fs, color=T.TEXT)
    ax.set_xlim(0, xmax or max(vals) * 1.3)
    ax.set_xticks([])
    if ref is not None:
        ax.axvline(ref, color=T.TEXT2, lw=0.8, ls=(0, (2, 2)))
    T.style_axis(ax, grid="none")
    ax.spines["bottom"].set_visible(False)
    small(ax, fs)


def table(ax, df: pd.DataFrame, widths, *, fs=7.5, header_color=T.TEXT2, row_h=None, color_cols=None,
          align=None, bar_cols=None):
    """Minimal table: header row, hairline separators, optional coloured dots / data bars."""
    ax.axis("off")
    n = len(df)
    row_h = row_h or 1 / (n + 1)
    xs = np.cumsum([0] + list(widths[:-1]))
    align = align or ["left"] * len(widths)
    for j, col in enumerate(df.columns):
        ha = align[j]
        xx = xs[j] + (widths[j] if ha == "right" else 0)
        if (color_cols and col in color_cols) or (bar_cols and col in bar_cols):
            xx += 0.03
        ax.text(xx, 1 - row_h * 0.5, col.upper(), fontsize=fs - 1, color=header_color, fontweight="semibold",
                va="center", ha=ha, transform=ax.transAxes)
    ax.plot([0, 1], [1 - row_h, 1 - row_h], color=T.BORDER, lw=0.8, transform=ax.transAxes)
    for i, (_, r) in enumerate(df.iterrows()):
        yc = 1 - row_h * (i + 1.5)
        for j, col in enumerate(df.columns):
            v = r[col]
            ha = align[j]
            xx = xs[j] + (widths[j] if ha == "right" else 0)
            if bar_cols and col in bar_cols:
                frac, label = v
                ax.add_patch(plt.Rectangle((xs[j] + 0.03, yc - row_h * 0.22), widths[j] * 0.55 * frac, row_h * 0.44,
                                           transform=ax.transAxes, color=bar_cols[col], alpha=0.85, lw=0))
                ax.text(xs[j] + 0.04 + widths[j] * 0.56, yc, label, fontsize=fs, va="center", transform=ax.transAxes)
                continue
            if color_cols and col in color_cols:
                c = color_cols[col].get(v, T.TEXT2)
                ax.scatter([xs[j] + 0.03], [yc], s=22, color=c, transform=ax.transAxes, clip_on=False)
                ax.text(xs[j] + 0.046, yc, str(v), fontsize=fs, va="center", transform=ax.transAxes, color=T.TEXT)
                continue
            ax.text(xx, yc, str(v), fontsize=fs, va="center", ha=ha, transform=ax.transAxes, color=T.TEXT)
        if i < n - 1:
            ax.plot([0, 1], [yc - row_h / 2] * 2, color=T.BORDER, lw=0.5, alpha=0.6, transform=ax.transAxes)


def meta_chips(fig, page_key):
    if page_key in ("overview", "network"):
        period = meta("GlobalPeriod")
    elif page_key == "supplier":
        period = meta("CaSRAPeriod")
    elif page_key == "temporal":
        period = f"{meta('GlobalPeriod')}"
    else:
        period = "Test periods per task"
    s = f"{period}   ·   Refreshed {meta('RefreshTimestamp')}"
    L._text(fig, 1256 - 14 - 6.3 * len(L.PAGES[0].dataset_chip) - 120, 26.5, s, 8.5, T.TEXT2, ha="right")


def card(page, cid):
    return next(c for c in page.cards if c.id == cid)


def draw_slicers(fig, page, values: dict):
    for s in page.slicers:
        L._text(fig, s.x + 10, s.y + 6, s.title.upper(), 6.5, T.MUTED, "semibold")
        L._text(fig, s.x + 10, s.y + 18, values.get(s.id, "All"), 9, T.TEXT)
        cx, cy = (s.x + s.w - 16) / L.W, 1 - (s.y + s.h / 2) / L.H
        fig.add_artist(mpl.lines.Line2D([cx - 4 / L.W, cx, cx + 4 / L.W], [cy + 2 / L.H, cy - 2 / L.H, cy + 2 / L.H],
                                        transform=fig.transFigure, color=T.TEXT2, lw=1.1))


# --------------------------------------------------------------------------- page 1
def page_overview(page):
    fig = L.draw_background(page)
    gs, gp = tbl("global_shipments", parse_dates=["Date"]), tbl("global_predictions")
    total, dis = len(gs), int(gs.Disrupted.sum())
    rate = dis / total
    last = gs[gs.Date >= gs.Date.max() - pd.DateOffset(months=6)]
    prev = gs[(gs.Date < gs.Date.max() - pd.DateOffset(months=6)) & (gs.Date >= gs.Date.max() - pd.DateOffset(months=12))]
    d_pts = (last.Disrupted.mean() - prev.Disrupted.mean()) * 100
    high = int((gp.RiskTier == "High").sum())
    kpi_value(fig, card(page, "kpi_total"), f"{total:,}", f"{gs.Date.min():%b %Y} – {gs.Date.max():%b %Y}")
    kpi_value(fig, card(page, "kpi_disrupted"), f"{dis:,}", f"{total - dis:,} delivered without disruption")
    kpi_value(fig, card(page, "kpi_rate"), f"{rate:.1%}", "Last 6 months vs previous 6",
              delta=f"{d_pts:+.1f} pts")
    kpi_value(fig, card(page, "kpi_high"), f"{high:,}", f"of {len(gp):,} scored test shipments ({high/len(gp):.0%})",
              color=T.HIGH)
    # trend
    c = card(page, "trend")
    ax = ax_for(fig, c, pad_left=30, pad_bottom=6, pad_right=24)
    m = gs.groupby(pd.to_datetime(gs.MonthStart)).Disrupted.agg(["size", "mean"])
    ax.bar(m.index, m["size"], width=20, color=T.RAISED, edgecolor=T.BORDER, lw=0.5)
    ax.set_ylim(0, m["size"].max() * 1.5)
    T.style_axis(ax)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    ax2 = ax.twinx()
    ax2.plot(m.index, m["mean"], color=T.ACCENT, lw=2, marker="o", ms=2.5)
    ax2.set_ylim(0.3, 0.85)
    ax2.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, 0))
    ax2.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(colors=T.ACCENT, labelsize=7, length=0)
    ax2.grid(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    small(ax, 7)
    # risk mix
    c = card(page, "risk_mix")
    ax = ax_for(fig, c)
    ax.set_position([ax.get_position().x0 - 0.02, ax.get_position().y0, 0.18, ax.get_position().height])
    counts = gp.RiskTier.value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
    ax.pie(counts.values, colors=[T.RISK[k] for k in counts.index], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.2, edgecolor=T.CARD, linewidth=2))
    ax.text(0, 0.1, f"{counts.sum():,}", ha="center", va="center", fontsize=15, fontweight="semibold")
    ax.text(0, -0.2, "scored", ha="center", fontsize=7, color=T.TEXT2)
    for i, (k, v) in enumerate(counts.items()):
        y = c.y + 92 + i * 38
        L._rect(fig, c.x + 250, y + 3, 10, 10, T.RISK[k], radius=2)
        L._text(fig, c.x + 268, y, k, 10, T.TEXT, "semibold")
        L._text(fig, c.x + 268, y + 15, f"{v:,} shipments · {v / counts.sum():.0%}", 8.5, T.TEXT2)
        actual = gp.loc[gp.RiskTier == k, "Actual"].mean()
        L._text(fig, c.x + c.w - 16, y + 2, f"{actual:.0%} disrupted", 8.5, T.TEXT2, ha="right")
    # mode & category
    for cid, col in (("mode", "Transport_Mode"), ("category", "Product_Category")):
        c = card(page, cid)
        ax = ax_for(fig, c, pad_left=70)
        r = gs.groupby(col).Disrupted.mean().sort_values(ascending=False)
        hbars(ax, r.index, r.values, ref=rate, highlight=1, xmax=0.95)
    # insights
    c = card(page, "insights")
    ins = tbl("insights")
    ins = ins[ins.Page.astype(str).str.zfill(2) == "01"].head(3)
    y = c.y + 50
    for _, r in ins.iterrows():
        L._rect(fig, c.x + 16, y + 2, 3, 40, T.ACCENT, radius=0)
        L._text(fig, c.x + 28, y, r.Title, 10, T.TEXT, "semibold")
        L._text(fig, c.x + 28, y + 16, "\n".join(textwrap.wrap(r.Text, 62)[:2]), 8.5, T.TEXT2, linespacing=1.35)
        y += 56
    draw_slicers(fig, page, {"s_period": f"{gs.Date.min():%d %b %Y} – {gs.Date.max():%d %b %Y}"})
    meta_chips(fig, page.key)
    return fig


# --------------------------------------------------------------------------- page 2
def page_temporal(page):
    fig = L.draw_background(page)
    gd = tbl("global_daily", parse_dates=["Date"])
    c = card(page, "rolling")
    ax = ax_for(fig, c, pad_left=30, pad_bottom=4, pad_top=4)
    ax.plot(gd.Date, gd.Rate, color=T.MUTED, lw=0.5, alpha=0.35, label="Daily")
    ax.plot(gd.Date, gd.Roll7Rate, color=T.ACCENT, lw=1.6, label="7-day rolling")
    ax.plot(gd.Date, gd.Roll30Rate, color=T.ACCENT2, lw=2.2, label="30-day rolling")
    ax.set_ylim(0.2, 1.0)
    T.style_axis(ax, percent_y=True)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(loc="upper right", ncols=3, bbox_to_anchor=(1, 1.2), fontsize=7.5)
    small(ax, 7)
    gs = tbl("global_shipments", parse_dates=["Date"])
    c = card(page, "qoq")
    ax = ax_for(fig, c, pad_bottom=4)
    q = gs.groupby("Quarter").Disrupted.mean()
    bars = ax.bar(range(len(q)), q.values, color=T.ACCENT, width=0.6)
    for i, (b, v) in enumerate(zip(bars, q.values)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=7)
        if i:
            dv = (v - q.values[i - 1]) * 100
            ax.text(b.get_x() + b.get_width() / 2, 0.04, f"{dv:+.1f}", ha="center", fontsize=6.5, color=T.BG)
    ax.set_xticks(range(len(q)), [f"{s[-2:]} {s[2:4]}" for s in q.index])
    ax.set_ylim(0, 0.85)
    T.style_axis(ax, percent_y=True)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    small(ax, 6.5)
    c = card(page, "weekday")
    ax = ax_for(fig, c, pad_left=30, pad_bottom=14)
    wk = gs.pivot_table(index="Weekday", columns="Transport_Mode", values="Disrupted", aggfunc="mean")
    wk = wk.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    from .charts import heatmap
    heatmap(ax, wk, vmin=0.45, vmax=0.75)
    ax.tick_params(axis="x", rotation=0)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("center")
    small(ax, 7)
    dm = tbl("dataco_daily_by_mode", parse_dates=["Date"])
    c = card(page, "delay")
    ax = ax_for(fig, c, pad_bottom=4)
    for i, (m, part) in enumerate(dm.groupby("ShippingMode")):
        ax.plot(part.Date, part.Roll30Rate, color=T.CATEGORICAL[i], lw=1.4, label=m)
    ax.set_ylim(0, 1.05)
    T.style_axis(ax, percent_y=True)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.25))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", ncols=2, fontsize=6.5, bbox_to_anchor=(0, -0.02))
    small(ax, 7)
    draw_slicers(fig, page, {"s_period": f"{gd.Date.min():%d %b %Y} – {gd.Date.max():%d %b %Y}"})
    meta_chips(fig, page.key)
    return fig


# --------------------------------------------------------------------------- page 3
def page_supplier(page):
    fig = L.draw_background(page)
    cs = tbl("casra_supplier_summary").sort_values("RiskRank")
    c = card(page, "ranking")
    ax = ax_for(fig, c, pad_left=0)
    arrows = {"Increasing": "▲ rising", "Decreasing": "▼ easing", "Stable": "■ stable"}
    df = pd.DataFrame({
        "#": cs.RiskRank.astype(str),
        "Supplier": cs.Supplier,
        "Mean risk score": list(zip(cs.MeanRisk / cs.MeanRisk.max(), [f"{v:.0%}" for v in cs.MeanRisk])),
        "High-risk days": [f"{v:.0%}" for v in cs.HighRiskDaysShare],
        "14-day trend": [f"{arrows[t]} {d*100:+.1f}" for t, d in zip(cs.Trend, cs.TrendDelta)],
        "Tier": cs.RiskTier,
    })
    table(ax, df, [0.06, 0.16, 0.3, 0.16, 0.2, 0.12], fs=7.5, color_cols={"Tier": T.RISK},
          bar_cols={"Mean risk score": T.ACCENT})
    cd = tbl("casra_supplier_daily", parse_dates=["Date"])
    c = card(page, "sup_trend")
    ax = ax_for(fig, c, pad_bottom=4, pad_top=22)
    for i, s in enumerate(cs.Supplier.head(5)):
        part = cd[cd.Supplier == s]
        ax.plot(part.Date, part.RiskScore7d, color=T.CATEGORICAL[i], lw=1.6, label=s)
    T.style_axis(ax, percent_y=True)
    ax.set_ylim(0.5, 1.0)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="lower left", ncols=5, fontsize=6.5, bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    small(ax, 7)
    gs = tbl("global_shipments")
    rate = gs.Disrupted.mean()
    c = card(page, "carrier")
    ax = ax_for(fig, c, pad_bottom=4)
    r = gs.groupby("CarrierReliabilityBand").Disrupted.mean()
    bars = ax.bar(range(len(r)), r.values, color=T.ACCENT, width=0.55)
    for b, v in zip(bars, r.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=7)
    ax.set_xticks(range(len(r)), r.index)
    ax.axhline(rate, color=T.TEXT2, lw=0.8, ls=(0, (2, 2)))
    ax.set_ylim(0, 0.85)
    T.style_axis(ax, percent_y=True)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    small(ax, 7)
    c = card(page, "weather")
    ax = ax_for(fig, c, pad_left=56)
    r = gs.groupby("Weather_Condition").Disrupted.mean().sort_values(ascending=False)
    hbars(ax, r.index, r.values, ref=rate, highlight=2, xmax=1.3, fs=7)
    c = card(page, "geo")
    ax = ax_for(fig, c, pad_bottom=4)
    r = gs.groupby("GeoRiskBand").Disrupted.mean()
    bars = ax.bar(range(len(r)), r.values, color=T.ACCENT2, width=0.6)
    for b, v in zip(bars, r.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(r)), r.index)
    ax.set_ylim(0, 0.95)
    ax.set_yticks([])
    T.style_axis(ax, grid="none")
    small(ax, 6.5)
    ci = tbl("casra_indicators")
    c = card(page, "alerts")
    ax = ax_for(fig, c, pad_left=96, pad_bottom=2)
    mat = ci.pivot_table(index="Indicator", columns="Supplier", values="Active", aggfunc="mean")[cs.Supplier]
    from .charts import heatmap
    heatmap(ax, mat, vmin=0, vmax=max(0.25, mat.values.max()), fmt="{:.0%}")
    ax.tick_params(axis="x", rotation=0)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("center")
    small(ax, 6.5)
    draw_slicers(fig, page, {})
    meta_chips(fig, page.key)
    return fig


# --------------------------------------------------------------------------- page 4
def page_network(page):
    fig = L.draw_background(page)
    gs, gp = tbl("global_shipments"), tbl("global_predictions")
    rate = gs.Disrupted.mean()
    c = card(page, "mode_risk")
    ax = ax_for(fig, c, pad_left=40, pad_bottom=2, pad_top=24)
    a = gs.groupby("Transport_Mode").Disrupted.mean()
    p = gp.groupby("Transport_Mode").Probability.mean().reindex(a.index)
    y = np.arange(len(a))
    ax.barh(y + 0.18, a.values, 0.34, color=T.ACCENT, label="Actual disruption rate")
    ax.barh(y - 0.18, p.values, 0.34, color=T.ACCENT2, label="Avg predicted risk (test)")
    for yi, v1, v2 in zip(y, a.values, p.values):
        ax.text(v1, yi + 0.18, f" {v1:.0%}", va="center", fontsize=7)
        ax.text(v2, yi - 0.18, f" {v2:.0%}", va="center", fontsize=7, color=T.TEXT2)
    ax.set_yticks(y, a.index)
    ax.set_xlim(0, 0.95)
    ax.set_xticks([])
    T.style_axis(ax, grid="none")
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower left", fontsize=6.5, bbox_to_anchor=(-0.12, 1.0), ncols=2, borderaxespad=0.3)
    small(ax, 7.5)
    c = card(page, "od")
    ax = ax_for(fig, c, pad_left=62, pad_bottom=12)
    od = gs.pivot_table(index="Origin_Port", columns="Destination_Port", values="Disrupted", aggfunc="mean")
    from .charts import heatmap
    heatmap(ax, od, vmin=0.35, vmax=0.85, fmt="{:.0%}")
    ax.tick_params(axis="x", rotation=0)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("center")
    small(ax, 6.5)
    c = card(page, "routes")
    ax = ax_for(fig, c, pad_left=0)
    rr = gp.groupby("Route").agg(n=("Probability", "size"), risk=("Probability", "mean"),
                                 high=("RiskTier", lambda s: (s == "High").sum()))
    rr = rr[rr.n >= 5]
    allr = gs.groupby("Route").Disrupted.agg(["size", "mean"])
    rr = rr.join(allr).sort_values("risk", ascending=False).head(7)
    df = pd.DataFrame({"Route": rr.index, "Shipments": [f"{v:,}" for v in rr["size"]],
                       "Disrupted": [f"{v:.0%}" for v in rr["mean"]],
                       "Avg predicted risk": list(zip(rr.risk / rr.risk.max(), [f"{v:.0%}" for v in rr.risk])),
                       "High-risk (test)": [f"{int(v)} / {int(n)}" for v, n in zip(rr.high, rr.n)]})
    table(ax, df, [0.30, 0.13, 0.13, 0.28, 0.16], fs=7.3, bar_cols={"Avg predicted risk": T.HIGH},
          align=["left", "right", "right", "left", "right"])
    c = card(page, "cat_risk")
    ax = ax_for(fig, c, pad_left=86)
    r = gs.groupby("Product_Category").Disrupted.mean().sort_values(ascending=False)
    hbars(ax, r.index, r.values, ref=rate, highlight=1, xmax=0.95, fs=7)
    do = tbl("dataco_orders", usecols=["Market", "Late", "IsCancelled"])
    do = do[~do.IsCancelled]
    c = card(page, "region")
    ax = ax_for(fig, c, pad_left=66)
    r = do.groupby("Market").Late.mean().sort_values(ascending=False)
    hbars(ax, r.index, r.values, ref=do.Late.mean(), color=T.ACCENT2, xmax=0.85, fs=7)
    draw_slicers(fig, page, {})
    meta_chips(fig, page.key)
    return fig


# --------------------------------------------------------------------------- page 5
def page_models(page, task):
    fig = L.draw_background(page)
    dt = tbl("dim_task").set_index("TaskKey")
    mx = tbl("ml_experiments")
    sel = mx[(mx.TaskKey == task) & (mx.Selected)].iloc[0]
    ml = tbl("ml_metrics")
    base = ml[(ml.TaskKey == task) & (ml.Model == "Majority baseline")].set_index("Metric").Value
    kpi_value(fig, card(page, "kpi_model"), sel.Model, f"{sel.FeatureSet} features · {sel.Strategy.replace('_', ' ')}")
    fig.texts[-2].set_fontsize(L.pt(20))
    kpi_value(fig, card(page, "kpi_roc"), f"{sel.TestROCAUC:.3f}", f"95% CI {sel.TestROCAUC_CI_Low:.3f} – {sel.TestROCAUC_CI_High:.3f}")
    kpi_value(fig, card(page, "kpi_pr"), f"{sel.TestPRAUC:.3f}", f"Base rate {base['PR-AUC']:.3f} · lift ×{sel.TestPRAUC / base['PR-AUC']:.2f}")
    kpi_value(fig, card(page, "kpi_recall"), f"{sel.TestRecall:.0%}", f"Precision {sel.TestPrecision:.0%} · threshold {sel.Threshold:.2f}")
    # metric matrix
    c = card(page, "metrics")
    ax = ax_for(fig, c, pad_left=0)
    t = ml[ml.TaskKey == task].pivot_table(index="Model", columns="Metric", values="Value")
    cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Brier"]
    t = t.reindex(["Logistic Regression", "Random Forest", "XGBoost", "Majority baseline"])[cols]
    ax.axis("off")
    n = len(t)
    for j, col in enumerate(["Model"] + cols):
        x = 0 if j == 0 else 0.3 + (j - 1) * 0.1
        ax.text(x + (0.09 if j else 0), 0.93, col.upper() + (" ↓" if col == "Brier" else ""), fontsize=6.3,
                color=T.TEXT2, fontweight="semibold", ha="right" if j else "left", transform=ax.transAxes)
    ax.plot([0, 1], [0.86, 0.86], color=T.BORDER, lw=0.8, transform=ax.transAxes)
    for i, (m, r) in enumerate(t.iterrows()):
        y = 0.75 - i * 0.2
        is_sel = m == sel.Model
        ax.text(0, y, ("● " if is_sel else "") + m, fontsize=7.5, va="center", transform=ax.transAxes,
                color=T.ACCENT if is_sel else (T.TEXT2 if m == "Majority baseline" else T.TEXT),
                fontweight="semibold" if is_sel else "normal")
        for j, col in enumerate(cols):
            v = r[col]
            best = t[col].iloc[:3].min() if col == "Brier" else t[col].iloc[:3].max()
            ax.text(0.39 + j * 0.1, y, f"{v:.3f}", fontsize=7.5, ha="right", va="center", transform=ax.transAxes,
                    color=T.TEXT if m != "Majority baseline" else T.MUTED,
                    fontweight="bold" if (np.isclose(v, best) and m != "Majority baseline") else "normal")
        if i < n - 1:
            ax.plot([0, 1], [y - 0.1] * 2, color=T.BORDER, lw=0.5, alpha=0.6, transform=ax.transAxes)
    roc, pr = tbl("ml_roc"), tbl("ml_pr")
    for cid, df, xcol, ycol in (("roc", roc, "FPR", "TPR"), ("pr", pr, "Recall", "Precision")):
        c = card(page, cid)
        ax = ax_for(fig, c, pad_left=24, pad_bottom=10, pad_right=8)
        for m in ("Logistic Regression", "Random Forest", "XGBoost"):
            part = df[(df.TaskKey == task) & (df.Model == m)]
            ax.plot(part[xcol], part[ycol], color=T.MODEL_COLORS[m], lw=1.5, label=m.replace("Logistic Regression", "LogReg"))
        if cid == "roc":
            ax.plot([0, 1], [0, 1], color=T.BORDER, ls=(0, (2, 2)), lw=0.8)
        else:
            ax.axhline(base["PR-AUC"], color=T.BORDER, ls=(0, (2, 2)), lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        T.style_axis(ax, grid="both")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.legend(fontsize=6, loc="lower right" if cid == "roc" else "lower left")
        small(ax, 6.5)
    cf = tbl("ml_confusion")
    cf = cf[(cf.TaskKey == task) & (cf.Model == sel.Model)]
    c = card(page, "confusion")
    ax = ax_for(fig, c, pad_left=40, pad_bottom=14)
    m = cf.pivot_table(index="Actual", columns="Predicted", values="Count").reindex(
        index=["No disruption", "Disruption"], columns=["No disruption", "Disruption"]).values
    ax.imshow(m, cmap=T.SEQUENTIAL, vmin=0, vmax=m.max() * 1.15)
    for i in range(2):
        for j in range(2):
            dark = m[i, j] > m.max() * 0.6
            ax.text(j, i, f"{int(m[i, j]):,}", ha="center", va="center", fontsize=11, fontweight="semibold",
                    color=T.BG if dark else T.TEXT)
    ax.set_xticks([0, 1], ["Pred. no", "Pred. yes"])
    ax.set_yticks([0, 1], ["Actual no", "Actual yes"], rotation=90, va="center")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    small(ax, 6.5)
    pdist = tbl("ml_probability_distribution")
    pdist = pdist[(pdist.TaskKey == task) & (pdist.Model == sel.Model)]
    c = card(page, "probdist")
    ax = ax_for(fig, c, pad_left=40, pad_bottom=6, pad_top=20)
    ax.bar(pdist.BinStart, pdist.ActualNegative, width=0.045, align="edge", color=T.ACCENT2, label="Actual: no")
    ax.bar(pdist.BinStart, pdist.ActualPositive, width=0.045, align="edge", bottom=pdist.ActualNegative,
           color=T.ACCENT, label="Actual: yes")
    ax.axvline(sel.Threshold, color=T.TEXT, lw=0.8, ls=(0, (2, 2)))
    T.style_axis(ax)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, 0))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    ax.legend(fontsize=6.5, loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    small(ax, 6.5)
    im = tbl("ml_imbalance")
    im = im[(im.TaskKey == task) & (im.FeatureSet == sel.FeatureSet)]
    c = card(page, "imbalance")
    ax = ax_for(fig, c, pad_left=36, pad_bottom=6, pad_top=20)
    cols_s = {"none": T.MUTED, "class_weight": T.ACCENT2, "smote": T.ACCENT}
    for i, s in enumerate(["none", "class_weight", "smote"]):
        v = im[im.Strategy == s].set_index("Model").TestPRAUC.reindex(["Logistic Regression", "Random Forest", "XGBoost"])
        ax.bar(np.arange(3) + (i - 1) * 0.26, v.values, 0.24, color=cols_s[s], label=s.replace("_", " "))
    ax.set_xticks(range(3), ["LogReg", "Random Forest", "XGBoost"])
    lo = im.TestPRAUC.min()
    ax.set_ylim(max(0, lo - 0.08), min(1, im.TestPRAUC.max() + 0.06))
    T.style_axis(ax)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.legend(fontsize=6.5, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    small(ax, 6.5)
    draw_slicers(fig, page, {"s_task": dt.loc[task, "TaskName"] + ("  ·  SIMULATED" if dt.loc[task, "IsSimulated"] else "")})
    meta_chips(fig, page.key)
    return fig


# --------------------------------------------------------------------------- page 6
def page_xai(page, task):
    fig = L.draw_background(page)
    dt = tbl("dim_task").set_index("TaskKey")
    xi = tbl("xai_importance")
    xi = xi[xi.TaskKey == task].sort_values("Rank")
    c = card(page, "importance")
    ax = ax_for(fig, c, pad_left=150, pad_bottom=2)
    top = xi.head(10)
    y = np.arange(len(top))[::-1]
    ax.barh(y, top.MeanAbsShapPts, color=[T.ACCENT2 if t.startswith("Temporal") else T.ACCENT for t in top.FeatureType], height=0.62)
    ax.set_yticks(y, [textwrap.shorten(s, 34, placeholder="…") for s in top.FeatureLabel])
    for yi, v in zip(y, top.MeanAbsShapPts):
        ax.text(v, yi, f"  {v:.1f}", va="center", fontsize=7)
    ax.set_xlim(0, top.MeanAbsShapPts.max() * 1.25)
    ax.set_xticks([])
    T.style_axis(ax, grid="none")
    ax.spines["bottom"].set_visible(False)
    small(ax, 7)
    c = card(page, "temporal_share")
    ax = ax_for(fig, c, pad_bottom=60)
    sh = xi.groupby("FeatureType").Share.sum().reindex(["Static (shipment)", "Temporal (history)"]).fillna(0)
    ax.pie(sh.values, colors=[T.ACCENT, T.ACCENT2], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.22, edgecolor=T.CARD, linewidth=2))
    ax.text(0, 0.05, f"{sh.iloc[1]:.0%}", ha="center", va="center", fontsize=15, fontweight="semibold", color=T.ACCENT2)
    ax.text(0, -0.25, "from history", ha="center", fontsize=7, color=T.TEXT2)
    if sh.iloc[1] == 0:
        L._text(fig, c.x + 24, c.y + c.h - 78, "Explained model uses the baseline feature set (no history inputs)", 8, T.MUTED)
    for i, (k, v) in enumerate(sh.items()):
        L._rect(fig, c.x + 24, c.y + c.h - 52 + i * 20, 9, 9, [T.ACCENT, T.ACCENT2][i], radius=2)
        L._text(fig, c.x + 40, c.y + c.h - 54 + i * 20, f"{k.split(' (')[0]} fields  {v:.0%}" if i == 0 else f"History features  {v:.0%}", 8.5, T.TEXT)
    c = card(page, "momentum")
    ax = ax_for(fig, c, pad_left=0, pad_bottom=14)
    rm = tbl("risk_momentum")
    rm = rm[rm.TaskKey == task].sort_values("ChangePts", ascending=False).head(7)
    if len(rm):
        df = pd.DataFrame({"Segment": [textwrap.shorten(s, 22, placeholder="…") for s in rm.Segment],
                           "Prior": [f"{v:.0%}" for v in rm.PriorRate], "Last 30d": [f"{v:.0%}" for v in rm.RecentRate],
                           "Change pts": [f"{v:+.1f}" for v in rm.ChangePts], "Signal": rm.Signal.map(
                               {"Increasing": "Rising", "Decreasing": "Falling", "No significant change": "Noise"}).fillna("Noise")})
        table(ax, df, [0.36, 0.12, 0.15, 0.16, 0.21], fs=7,
              color_cols={"Signal": {"Rising": T.HIGH, "Falling": T.LOW, "Noise": T.MUTED}},
              align=["left", "right", "right", "right", "left"])
        L._text(fig, c.x + 16, c.y + c.h - 20, "Rising / Falling = significant change (|z| > 1.96); Noise = within sampling error", 7.5, T.MUTED)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Not applicable: CaSRA supplier trends\nare shown on page 03", ha="center", va="center",
                fontsize=8.5, color=T.TEXT2, transform=ax.transAxes)
    xh = tbl("xai_high_risk")
    xh = xh[xh.TaskKey == task].sort_values("Probability", ascending=False).head(5)
    c = card(page, "high_risk")
    ax = ax_for(fig, c, pad_left=0)
    df = pd.DataFrame({"Record": xh.RecordId.astype(str), "Risk": [f"{v:.0%}" for v in xh.Probability],
                       "Tier": xh.RiskTier,
                       "Top drivers": [textwrap.shorten(s, 82, placeholder="…") for s in xh.TopDrivers]})
    table(ax, df, [0.17, 0.07, 0.12, 0.64], fs=6.8, color_cols={"Tier": T.RISK}, align=["left", "right", "left", "left"])
    xc = tbl("xai_contributions")
    xc = xc[xc.TaskKey == task]
    rec = xh.RecordId.astype(str).iloc[0]
    part = xc[xc.RecordId.astype(str) == rec].copy()
    part = part.reindex(part.ShapPts.abs().sort_values(ascending=False).index).head(7)
    c = card(page, "waterfall")
    ax = ax_for(fig, c, pad_left=170, pad_bottom=10, pad_right=8)
    y = np.arange(len(part))[::-1]
    ax.barh(y, part.ShapPts, color=[T.HIGH if v > 0 else T.LOW for v in part.ShapPts], height=0.6)
    ax.axvline(0, color=T.TEXT2, lw=0.8)
    labels = [textwrap.shorten(f"{l} = {v}", 38, placeholder="…") for l, v in zip(part.FeatureLabel, part.FeatureValue)]
    ax.set_yticks(y, labels)
    for yi, v in zip(y, part.ShapPts):
        ax.text(v, yi, f" {v:+.1f} " if v > 0 else f" {v:+.1f} ", va="center", ha="left" if v > 0 else "right", fontsize=7)
    lim = part.ShapPts.abs().max() * 1.35
    ax.set_xlim(-lim, lim)
    T.style_axis(ax, grid="x")
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    small(ax, 6.5)
    draw_slicers(fig, page, {"s_task": dt.loc[task, "TaskName"] + ("  ·  SIMULATED" if dt.loc[task, "IsSimulated"] else ""),
                             "s_record": rec})
    meta_chips(fig, page.key)
    return fig


RENDERERS = {"overview": page_overview, "temporal": page_temporal, "supplier": page_supplier,
             "network": page_network}


def render_all(out_dir=OUT):
    _cache.clear()
    T.apply()
    paths = []
    for page in L.PAGES:
        if page.key in RENDERERS:
            figs = {"": RENDERERS[page.key](page)}
        elif page.key == "models":
            figs = {f"_{t}": page_models(page, t) for t in config.TASKS}
        else:
            figs = {f"_{t}": page_xai(page, t) for t in config.TASKS}
        for suffix, fig in figs.items():
            p = out_dir / f"powerbi_preview_{page.number:02d}_{page.key}{suffix}.png"
            fig.savefig(p, dpi=200, facecolor=T.BG)
            plt.close(fig)
            paths.append(p)
    return paths


def render_backgrounds(out_dir=config.POWERBI / "backgrounds"):
    """Static page backgrounds for Power BI (frames + titles), 2560 × 1440 PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    T.apply()
    paths = []
    for page in L.PAGES:
        fig = L.draw_background(page)
        p = out_dir / f"page{page.number:02d}_{page.key}.png"
        fig.savefig(p, dpi=200, facecolor=T.BG)
        plt.close(fig)
        paths.append(p)
    return paths
