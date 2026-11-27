"""Single source of truth for the six Power BI pages.

Coordinates are Power BI canvas pixels on a 1280 × 720 page (16:9). The same spec drives
  * the page background PNGs   (powerbi/backgrounds/)
  * the BUILD_GUIDE tables       (exact X / Y / W / H per visual)
  * the Python design previews   (reports/figures/powerbi_preview_*.png)

Grid: 64 px navigation rail · 64 px header · 36 px filter strip · content x 88–1256,
y 120–692 · 16 px gutters · 8 px card radius · footer note at y 700.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from . import theme as T

W, H = 1280, 720
RAIL = 64
HEADER = 64
CONTENT_X0, CONTENT_X1 = 88, 1256
CONTENT_Y0, CONTENT_Y1 = 120, 692
GUTTER = 16


@dataclass
class Card:
    id: str
    title: str
    x: int
    y: int
    w: int
    h: int
    visual: str                      # Power BI visual type
    fields: str = ""                 # fields / measures to bind
    subtitle: str = ""
    kind: str = "card"               # card | kpi | slicer | text
    simulated: bool = False


@dataclass
class Page:
    number: int
    key: str
    nav: str
    title: str
    subtitle: str
    dataset_chip: str
    cards: list[Card] = field(default_factory=list)
    slicers: list[Card] = field(default_factory=list)
    footer: str = ""


def _kpis(y, h, items, x0=CONTENT_X0, x1=CONTENT_X1):
    n = len(items)
    w = (x1 - x0 - GUTTER * (n - 1)) // n
    return [Card(i, t, x0 + k * (w + GUTTER), y, w, h, "Card (new)", f, sub, kind="kpi")
            for k, (i, t, f, sub) in enumerate(items)]


PAGES: list[Page] = [
    Page(1, "overview", "Overview", "Executive Risk Overview",
         "Shipment disruption across the global network", "Global · synthetic",
         cards=_kpis(120, 92, [
             ("kpi_total", "Total shipments", "[Total Shipments]", "All shipments in period"),
             ("kpi_disrupted", "Disrupted shipments", "[Disrupted Shipments]", "Disruption_Occurred = 1"),
             ("kpi_rate", "Disruption rate", "[Disruption Rate]", "vs previous period"),
             ("kpi_high", "High-risk shipments", "[High-Risk Shipments]", "Model score ≥ 70% · test period"),
         ]) + [
             Card("trend", "Monthly disruption trend", 88, 228, 720, 228, "Line and clustered column chart",
                  "X: global_shipments[MonthStart] · Columns: [Total Shipments] · Line: [Disruption Rate]",
                  "Volume (columns) and disruption rate (line)"),
             Card("risk_mix", "Risk-level distribution", 824, 228, 432, 228, "Donut chart",
                  "Legend: global_predictions[RiskTier] · Values: [Scored Shipments]",
                  "Model risk tier · out-of-sample test period"),
             Card("mode", "Transport-mode comparison", 88, 472, 368, 220, "Clustered bar chart",
                  "Y: Transport_Mode · X: [Disruption Rate] · tooltip [Total Shipments]", "Disruption rate by mode"),
             Card("category", "Shipment category analysis", 472, 472, 368, 220, "Clustered bar chart",
                  "Y: Product_Category · X: [Disruption Rate]", "Disruption rate by product category"),
             Card("insights", "Critical operational insights", 856, 472, 400, 220, "Multi-row card / Table",
                  "insights[Title], insights[Text] · filter Page = \"01\"", "Computed from the data at refresh"),
         ],
         slicers=[Card("s_period", "Period", 88, 76, 260, 36, "Slicer (between)", "global_shipments[Date]", kind="slicer"),
                  Card("s_mode", "Transport mode", 364, 76, 200, 36, "Slicer (dropdown)", "global_shipments[Transport_Mode]", kind="slicer"),
                  Card("s_cat", "Category", 580, 76, 200, 36, "Slicer (dropdown)", "global_shipments[Product_Category]", kind="slicer")],
         footer="Global dataset is synthetic (Kaggle). Risk tiers come from the selected model on the held-out test period only."),

    Page(2, "temporal", "Temporal", "Temporal Risk Intelligence",
         "How risk moves over time — rolling, quarterly and weekday views", "Global · DataCo",
         cards=[
             Card("rolling", "Daily disruption rate with 7- and 30-day rolling rates", 88, 120, 1168, 250, "Line chart",
                  "X: global_daily[Date] · Y: [Daily Rate], [Rolling 7d Rate], [Rolling 30d Rate]",
                  "Global · rolling values shown only when the window holds ≥ 20 shipments"),
             Card("qoq", "Quarter-over-quarter", 88, 386, 372, 306, "Clustered column chart",
                  "X: global_shipments[Quarter] · Y: [Disruption Rate] · tooltip [QoQ Change pts]", "Global · disruption rate"),
             Card("weekday", "Weekday risk pattern", 476, 386, 372, 306, "Matrix (heat-map formatting)",
                  "Rows: Weekday (sort WeekdayNo) · Columns: Transport_Mode · Values: [Disruption Rate]",
                  "Global · weekday × transport mode"),
             Card("delay", "Historical delay trend", 864, 386, 392, 306, "Line chart",
                  "X: dataco_daily_by_mode[Date] · Y: Roll30Rate · Legend: ShippingMode",
                  "DataCo 2015–18 · 30-day late-shipment rate by shipping mode"),
         ],
         slicers=[Card("s_period", "Period (Global)", 88, 76, 260, 36, "Slicer (between)", "global_daily[Date]", kind="slicer"),
                  Card("s_mode", "Transport mode", 364, 76, 200, 36, "Slicer (dropdown)", "global_shipments[Transport_Mode]", kind="slicer")],
         footer="Global and DataCo cover different periods (2024–25 vs 2015–18) and are never combined."),

    Page(3, "supplier", "Suppliers", "Supplier & Carrier Intelligence",
         "Supplier risk (CaSRA, simulated) and carrier / external risk (Global)", "CaSRA · Global",
         cards=[
             Card("ranking", "Supplier risk ranking", 88, 120, 560, 300, "Table (data bars + icons)",
                  "casra_supplier_summary: RiskRank, Supplier, MeanRisk, HighRiskDaysShare, Trend, RiskTier",
                  "Mean high-disruption score · Jan–Mar 2025", simulated=True),
             Card("sup_trend", "Supplier historical risk trend", 88, 436, 560, 256, "Line chart",
                  "X: casra_supplier_daily[Date] · Y: RiskScore7d · Legend: Supplier (top 5 by rank)",
                  "Trailing 7-day mean score", simulated=True),
             Card("carrier", "Carrier reliability", 664, 120, 592, 190, "Clustered column chart",
                  "X: global_shipments[CarrierReliabilityBand] · Y: [Disruption Rate]",
                  "Global · disruption rate by carrier reliability score"),
             Card("weather", "Weather risk indicators", 664, 326, 288, 190, "Clustered bar chart",
                  "Y: Weather_Condition · X: [Disruption Rate]", "Global · disruption rate"),
             Card("geo", "Geopolitical risk indicators", 968, 326, 288, 190, "Clustered column chart",
                  "X: GeoRiskBand · Y: [Disruption Rate]", "Global · by risk score band"),
             Card("alerts", "External alert exposure", 664, 532, 592, 160, "Matrix (heat-map formatting)",
                  "Rows: casra_indicators[Supplier] · Columns: Indicator · Values: [Alert Day Share]",
                  "Share of days each alert was active", simulated=True),
         ],
         slicers=[Card("s_sup", "Supplier", 88, 76, 260, 36, "Slicer (dropdown)", "casra_supplier_summary[Supplier]", kind="slicer"),
                  Card("s_tier", "Risk tier", 364, 76, 200, 36, "Slicer (tiles)", "casra_supplier_summary[RiskTier]", kind="slicer")],
         footer="CaSRA supplier data is SIMULATED (10 suppliers × 60 days). Global and DataCo contain no supplier identifiers."),

    Page(4, "network", "Network", "Transportation & Geographical Intelligence",
         "Where risk concentrates across modes, lanes, regions and products", "Global · DataCo",
         cards=[
             Card("mode_risk", "Transportation-mode risk", 88, 120, 372, 280, "Clustered bar chart",
                  "Y: Transport_Mode · X: [Disruption Rate], [Avg Predicted Risk]", "Global · actual vs predicted (test)"),
             Card("od", "Origin versus destination", 476, 120, 780, 280, "Matrix (heat-map formatting)",
                  "Rows: Origin_Port · Columns: Destination_Port · Values: [Disruption Rate]",
                  "Global · disruption rate per lane · ~70 shipments per cell"),
             Card("routes", "High-risk routes", 88, 416, 560, 276, "Table",
                  "Route, [Total Shipments], [Disruption Rate], [Avg Predicted Risk], [High-Risk Shipments]",
                  "Global · ranked by test-period predicted risk (≥ 5 scored shipments)"),
             Card("cat_risk", "Product category risk", 664, 416, 288, 276, "Clustered bar chart",
                  "Y: Product_Category · X: [Disruption Rate]", "Global"),
             Card("region", "Region-level risk", 968, 416, 288, 276, "Clustered bar chart",
                  "Y: dataco_orders[Market] · X: [Late Rate]", "DataCo · late-shipment rate by market"),
         ],
         slicers=[Card("s_mode", "Transport mode", 88, 76, 200, 36, "Slicer (dropdown)", "global_shipments[Transport_Mode]", kind="slicer"),
                  Card("s_origin", "Origin port", 304, 76, 200, 36, "Slicer (dropdown)", "global_shipments[Origin_Port]", kind="slicer"),
                  Card("s_market", "Market (DataCo)", 520, 76, 200, 36, "Slicer (dropdown)", "dataco_orders[Market]", kind="slicer")],
         footer="A lane matrix replaces a map: the Global data holds 9 port cities, too few for a meaningful map."),

    Page(5, "models", "Models", "Machine Learning Performance",
         "Out-of-sample results per task · each task is evaluated on its own", "Per selected task",
         cards=_kpis(120, 92, [
             ("kpi_model", "Selected model", "[Selected Model]", "Chosen on validation PR-AUC"),
             ("kpi_roc", "Test ROC-AUC", "[Selected ROC-AUC]", "95% bootstrap CI"),
             ("kpi_pr", "Test PR-AUC", "[Selected PR-AUC]", "vs base rate"),
             ("kpi_recall", "Recall at threshold", "[Selected Recall]", "Threshold set on validation"),
         ]) + [
             Card("metrics", "Model comparison", 88, 228, 576, 236, "Matrix",
                  "Rows: ml_metrics[Model] · Columns: Metric (sort MetricOrder) · Values: Value",
                  "Best configuration of each model · test period"),
             Card("roc", "ROC curves", 680, 228, 280, 236, "Line chart (or scatter)",
                  "X: ml_roc[FPR] · Y: TPR · Legend: Model", "Ranking quality"),
             Card("pr", "Precision–recall curves", 976, 228, 280, 236, "Line chart (or scatter)",
                  "X: ml_pr[Recall] · Y: Precision · Legend: Model", "Performance on the positive class"),
             Card("confusion", "Confusion matrix", 88, 480, 280, 212, "Matrix",
                  "Rows: ml_confusion[Actual] · Columns: Predicted · Values: [Confusion Count (Selected)]", "Selected model"),
             Card("probdist", "Predicted probability distribution", 384, 480, 424, 212, "Stacked column chart",
                  "X: ml_probability_distribution[BinStart] · Y: [Actual Negative (Selected)], [Actual Positive (Selected)]", "Selected model · by true class"),
             Card("imbalance", "Imbalance strategy comparison", 824, 480, 432, 212, "Clustered column chart",
                  "X: ml_imbalance[Model] · Y: TestPRAUC · Legend: Strategy · filter FeatureSet = temporal",
                  "Test PR-AUC · same hyper-parameters"),
         ],
         slicers=[Card("s_task", "Prediction task", 88, 76, 560, 36, "Slicer (tiles, single select)", "dim_task[TaskName]", kind="slicer")],
         footer="Never compare scores across tasks: populations, targets and base rates differ."),

    Page(6, "xai", "Explain", "Explainable AI Intelligence",
         "What the model relies on, and why individual records are flagged", "Per selected task",
         cards=[
             Card("importance", "What the model relies on", 88, 120, 480, 300, "Clustered bar chart",
                  "Y: xai_importance[FeatureLabel] (Top N = 10 by MeanAbsShapPts) · X: MeanAbsShapPts · Legend: FeatureType",
                  "Mean |SHAP| · probability points"),
             Card("temporal_share", "History vs record fields", 584, 120, 280, 300, "Donut chart",
                  "Legend: xai_importance[FeatureType] · Values: Share", "Share of attribution"),
             Card("momentum", "Increasing historical risk", 880, 120, 376, 300, "Table",
                  "risk_momentum: Segment, RecentRate, PriorRate, ChangePts, Signal (sort ChangePts desc)",
                  "Known-outcome rate: last 30 days vs prior 90"),
             Card("high_risk", "High-risk records and their drivers", 88, 436, 672, 256, "Table",
                  "xai_high_risk: RecordId, Probability, RiskTier, TopDrivers (sort Probability desc)",
                  "Plain-English top three drivers per record"),
             Card("waterfall", "Individual prediction explanation", 776, 436, 480, 256, "Clustered bar chart",
                  "Y: xai_contributions[FeatureLabel] · X: ShapPts · filter by selected RecordId",
                  "Probability points added (+) or removed (−)"),
         ],
         slicers=[Card("s_task", "Prediction task", 88, 76, 560, 36, "Slicer (tiles, single select)", "dim_task[TaskName]", kind="slicer"),
                  Card("s_record", "Record", 664, 76, 260, 36, "Slicer (dropdown, search)", "xai_contributions[RecordId]", kind="slicer")],
         footer="SHAP shows how the model uses each factor — not what causes disruptions. Explained model: XGBoost."),
]


# --------------------------------------------------------------------------- drawing
def px_to_fig(x, y, w, h):
    return x / W, 1 - (y + h) / H, w / W, h / H


def pt(px: float) -> float:
    """Power BI text px → matplotlib points at 100 dpi."""
    return px * 0.72


def _rect(fig, x, y, w, h, fc, ec=None, lw=0.0, radius=8, z=0):
    fx, fy, fw, fh = px_to_fig(x, y, w, h)
    if radius:
        p = FancyBboxPatch((fx, fy), fw, fh, boxstyle=f"round,pad=0,rounding_size={radius / W}",
                           transform=fig.transFigure, fc=fc, ec=ec or fc, lw=lw, zorder=z,
                           mutation_aspect=W / H)
    else:
        p = Rectangle((fx, fy), fw, fh, transform=fig.transFigure, fc=fc, ec=ec or fc, lw=lw, zorder=z)
    fig.add_artist(p)
    return p


def _text(fig, x, y, s, size, color=T.TEXT, weight="normal", family=None, ha="left", va="top", **kw):
    return fig.text(x / W, 1 - y / H, s, fontsize=pt(size), color=color, fontweight=weight,
                    fontfamily=family or T.BODY_FONT, ha=ha, va=va, **kw)


def _glyph(fig, cx, cy, number, active):
    color = T.ACCENT if active else T.TEXT2
    _text(fig, cx, cy - 9, f"{number:02d}", 13, color, "bold", T.HEAD_FONT, ha="center")


def draw_background(page: Page, *, with_titles=True, with_frames=True):
    """Draw the static layer of a page (also exported as the Power BI background image)."""
    T.apply()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(T.BG)
    # navigation rail
    _rect(fig, 0, 0, RAIL, H, T.BG2, radius=0)
    _rect(fig, RAIL - 1, 0, 1, H, T.BORDER, radius=0)
    _text(fig, RAIL / 2, 18, "SR", 15, T.ACCENT, "bold", T.HEAD_FONT, ha="center")
    _text(fig, RAIL / 2, 38, "360", 8, T.TEXT2, "bold", T.HEAD_FONT, ha="center")
    for i, p in enumerate(PAGES):
        cy = 96 + i * 72
        active = p.number == page.number
        if active:
            _rect(fig, 8, cy - 22, RAIL - 16, 56, T.RAISED, radius=8)
            _rect(fig, 0, cy - 14, 3, 40, T.ACCENT, radius=0)
        _glyph(fig, RAIL / 2, cy + 4, p.number, active)
        _text(fig, RAIL / 2, cy + 14, p.nav.upper(), 7.5, T.TEXT if active else T.MUTED, "semibold", ha="center")
    # header
    _rect(fig, RAIL, HEADER - 1, W - RAIL, 1, T.BORDER, radius=0)
    _text(fig, 88, 14, "SUPPLYRISK 360", 10, T.ACCENT, "bold", T.HEAD_FONT)
    _text(fig, 186, 14, f"/ {page.number:02d}", 10, T.MUTED, "bold", T.HEAD_FONT)
    _text(fig, 88, 30, page.title, 20, T.TEXT, "bold", T.HEAD_FONT)
    # dataset chip (static) – the dynamic period / refresh chips are card visuals on top
    chip_w = 14 + 6.3 * len(page.dataset_chip)
    _rect(fig, 1256 - chip_w, 20, chip_w, 24, T.BG, ec=T.BORDER, lw=0.8, radius=12)
    _text(fig, 1256 - chip_w / 2, 26.5, page.dataset_chip.upper(), 8, T.TEXT2, "semibold", ha="center")
    # cards
    if with_frames:
        for c in page.cards:
            _rect(fig, c.x, c.y, c.w, c.h, T.CARD, ec=T.BORDER, lw=0.8, radius=8)
            if c.kind == "kpi":
                _rect(fig, c.x, c.y + 12, 2, c.h - 24, T.ACCENT, radius=0)
            if with_titles:
                if c.kind == "kpi":
                    _text(fig, c.x + 18, c.y + 14, c.title.upper(), 9, T.TEXT2, "semibold")
                else:
                    _text(fig, c.x + 16, c.y + 14, c.title, 12.5, T.TEXT, "semibold")
                    if c.subtitle:
                        _text(fig, c.x + 16, c.y + 32, c.subtitle, 9, T.TEXT2)
                if c.simulated:
                    _rect(fig, c.x + c.w - 92, c.y + 12, 80, 18, T.CARD, ec=T.ACCENT2, lw=0.8, radius=9)
                    _text(fig, c.x + c.w - 52, c.y + 16.5, "SIMULATED", 7.5, T.ACCENT2, "bold", ha="center")
        for s in page.slicers:
            _rect(fig, s.x, s.y, s.w, s.h, T.BG2, ec=T.BORDER, lw=0.8, radius=6)
    # footer
    if page.footer:
        _text(fig, 88, 701, page.footer, 8.5, T.MUTED)
    return fig


def content_box(c: Card):
    """Axes rectangle (figure fraction) for a card's visual area, below its title block."""
    top = 52 if (c.subtitle and c.kind != "kpi") else 40
    return px_to_fig(c.x + 14, c.y + top, c.w - 28, c.h - top - 12)
