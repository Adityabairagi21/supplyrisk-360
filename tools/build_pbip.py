"""Generate a Power BI Project (PBIP: TMDL semantic model + PBIR report) from the exports.

Output: powerbi/pbip/SupplyRisk360.pbip  (open in Power BI Desktop → File › Save as → .pbix)

The model loads every CSV in powerbi/exports through one Power Query parameter (ExportsPath),
adds the relationships and all measures from powerbi/dax/measures.dax. The report places each
visual at the coordinates in src/supplyrisk/viz/layout.py on top of the page backgrounds.
Usage:  python tools/build_pbip.py [--exports-path D:\\path\\to\\exports\\]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import pandas as pd  # noqa: E402

from supplyrisk import config  # noqa: E402
from supplyrisk.viz import layout as L  # noqa: E402
from build_powerbi_package import RELATIONSHIPS, visual_box  # noqa: E402

NAME = "SupplyRisk360"
OUT = config.POWERBI / "pbip"
EXPORTS = config.EXPORTS
NS = uuid.UUID("6f1c2b8e-3d5a-4e7f-9a10-5b2c7d8e9f01")

SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition"


def guid(*parts) -> str:
    return str(uuid.uuid5(NS, "/".join(map(str, parts))))


def wjson(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# =========================================================================== semantic model
TEXT_COLUMNS = {"Page", "RecordId", "InsightId", "Params", "Segment", "AsOf"}
TEXT_BY_TABLE = {"meta_report": {"Key", "Value"}}
DATE_COLUMNS = {"Date", "MonthStart", "ForecastFor"}
DATETIME_COLUMNS = {"OrderDate", "ShipDate"}
SORT_BY = {"Weekday": "WeekdayNo", "Quarter": "QuarterIndex", "Metric": "MetricOrder", "TaskName": "SortOrder"}
PERCENT_HINT = re.compile(r"(Rate|Share|Risk$|RiskScore|Probability|Precision$|Recall$|MeanRisk|Active$)")


def column_types(df: pd.DataFrame, table: str = "") -> dict[str, tuple[str, str]]:
    """column -> (TMDL dataType, M type)."""
    out = {}
    for c in df.columns:
        s = df[c]
        if c in TEXT_COLUMNS or c in TEXT_BY_TABLE.get(table, set()):
            out[c] = ("string", "type text")
        elif c in DATETIME_COLUMNS:
            out[c] = ("dateTime", "type datetime")
        elif c in DATE_COLUMNS:
            out[c] = ("dateTime", "type date")
        elif pd.api.types.is_bool_dtype(s):
            out[c] = ("boolean", "type logical")
        elif pd.api.types.is_integer_dtype(s):
            out[c] = ("int64", "Int64.Type")
        elif pd.api.types.is_float_dtype(s):
            out[c] = ("double", "type number")
        else:
            out[c] = ("string", "type text")
    return out


def q(name: str) -> str:
    """Quote a TMDL object name when needed."""
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else "'" + name.replace("'", "''") + "'"


def m_string(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def table_tmdl(name: str, df: pd.DataFrame) -> str:
    types = column_types(df, name)
    lines = [f"table {q(name)}", f"\tlineageTag: {guid('t', name)}", ""]
    for c, (dt, _) in types.items():
        lines += [f"\tcolumn {q(c)}", f"\t\tdataType: {dt}"]
        if dt == "double" and re.search(r"(Pts|Delta)", c):
            lines.append("\t\tformatString: +0.0;-0.0;0.0")
        elif dt == "double" and PERCENT_HINT.search(c):
            lines.append("\t\tformatString: 0.0%")
        elif dt == "double":
            lines.append("\t\tformatString: 0.000")
        elif dt == "int64":
            lines.append("\t\tformatString: 0")
        elif dt == "dateTime":
            lines.append("\t\tformatString: " + ("yyyy-mm-dd hh:nn" if c in DATETIME_COLUMNS else "dd mmm yyyy"))
        lines += [f"\t\tlineageTag: {guid('c', name, c)}", "\t\tsummarizeBy: none", f"\t\tsourceColumn: {c}"]
        if c in SORT_BY and SORT_BY[c] in types:
            lines.append(f"\t\tsortByColumn: {q(SORT_BY[c])}")
        lines += ["", "\t\tannotation SummarizationSetBy = User", ""]
    type_list = ", ".join("{" + m_string(c) + ", " + mt + "}" for c, (_, mt) in types.items())
    lines += [
        f"\tpartition {q(name)} = m",
        "\t\tmode: import",
        "\t\tsource =",
        "\t\t\t\tlet",
        f"\t\t\t\t    Source = Csv.Document(File.Contents(ExportsPath & \"{name}.csv\"), "
        "[Delimiter=\",\", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),",
        "\t\t\t\t    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),",
        f"\t\t\t\t    Typed = Table.TransformColumnTypes(Promoted, {{{type_list}}}, \"en-US\")",
        "\t\t\t\tin",
        "\t\t\t\t    Typed",
        "",
    ]
    return "\n".join(lines)


DAX_LEADS = {"VAR", "RETURN", "CALCULATE", "IF", "SWITCH", "FORMAT", "DIVIDE", "MAXX", "TOPN", "SELECTEDVALUE",
              "LOOKUPVALUE", "SUM", "AVERAGE", "COUNTROWS", "INT", "MIN", "MAX"}


def parse_measures(dax_path: Path) -> list[tuple[str, str]]:
    """Parse 'Name = expression' blocks (blank-line separated, // comments ignored)."""
    text = dax_path.read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if not l.strip().startswith("//")]
    blocks, cur = [], []
    for l in lines + [""]:
        if not l.strip():
            if cur:
                blocks.append(cur)
            cur = []
            continue
        first_tok = re.split(r"[\s(]", l.strip(), maxsplit=1)[0]
        is_dax_line = first_tok in DAX_LEADS
        if cur and not is_dax_line and re.match(r"^[A-Za-z][^=\n]*?=", l) and not l.startswith((" ", "\t")):
            blocks.append(cur)
            cur = []
        cur.append(l.rstrip())
    out = []
    for b in blocks:
        head = b[0]
        name, _, first = head.partition("=")
        body = [first.strip()] + b[1:] if first.strip() else b[1:]
        expr = "\n".join(x for x in body if x is not None).strip()
        expr = re.sub(r"\s+//[^\n\"]*$", "", expr, flags=re.M)  # trailing comments
        out.append((name.strip(), expr))
    return out


def measure_format(name: str) -> str | None:
    n = name.lower()
    if n.endswith(" period") or any(k in n for k in ("label", "subtitle", "header", "refreshed", "record", "model",
                                                       "color", "detail", " ci")):
        return None
    if n == "metric value":
        return "0.000"
    if "pts" in n:
        return "+0.0;-0.0;0.0"
    if any(k in n for k in ("roc-auc", "pr-auc", "threshold", "lift")) and "subtitle" not in n:
        return "0.000"
    if any(k in n for k in ("shipments", "lines", "count", "negative", "positive", "hours")):
        return "#,0"
    if any(k in n for k in ("rate", "share", "risk", "recall", "precision", "tpr")):
        return "0.0%"
    return None


def measures_tmdl(measures) -> str:
    lines = ["table _Measures", f"\tlineageTag: {guid('t', '_Measures')}", ""]
    for name, expr in measures:
        body = expr.splitlines()
        if len(body) == 1:
            lines.append(f"\tmeasure {q(name)} = {body[0]}")
        else:
            lines.append(f"\tmeasure {q(name)} =")
            lines += ["\t\t\t" + x for x in body]
        fmt = measure_format(name)
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines += [f"\t\tlineageTag: {guid('m', name)}", ""]
    lines += ["\tcolumn Value", "\t\tdataType: int64", "\t\tisHidden", "\t\tformatString: 0",
              f"\t\tlineageTag: {guid('c', '_Measures', 'Value')}", "\t\tsummarizeBy: none",
              "\t\tisNameInferred", "\t\tsourceColumn: [Value]", "",
              "\t\tannotation SummarizationSetBy = Automatic", "",
              "\tpartition _Measures = calculated", "\t\tmode: import", "\t\tsource = ROW(\"Value\", 0)", ""]
    return "\n".join(lines)


def build_model(exports_path: str):
    sm = OUT / f"{NAME}.SemanticModel"
    d = sm / "definition"
    wjson(sm / "definition.pbism", {"version": "4.0", "settings": {}})
    wjson(sm / ".platform", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": guid("sm")}})
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "database.tmdl").write_text("database\n\tcompatibilityLevel: 1600\n", encoding="utf-8")
    names = sorted(p.stem for p in EXPORTS.glob("*.csv"))
    model = ["model Model", "\tculture: en-US", "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
             "\tdiscourageImplicitMeasures", "\tsourceQueryCulture: en-US", "\tdataAccessOptions",
             "\t\tlegacyRedirects", "\t\treturnErrorValuesAsNull", "",
             "annotation PBI_QueryOrder = " + json.dumps(["ExportsPath"] + names), "",
             "annotation __PBI_TimeIntelligenceEnabled = 0", ""]
    model += [f"ref table {q(n)}" for n in names + ["_Measures"]]
    (d / "model.tmdl").write_text("\n".join(model) + "\n", encoding="utf-8")
    (d / "expressions.tmdl").write_text(
        f"expression ExportsPath = {m_string(exports_path)} meta [IsParameterQuery=true, Type=\"Text\", "
        f"IsParameterQueryRequired=true]\n\tlineageTag: {guid('e', 'ExportsPath')}\n\n"
        "\tannotation PBI_ResultType = Text\n", encoding="utf-8")
    for n in names:
        df = pd.read_csv(EXPORTS / f"{n}.csv", low_memory=False, nrows=50000)
        (d / "tables" / f"{n}.tmdl").write_text(table_tmdl(n, df), encoding="utf-8")
    measures = parse_measures(config.POWERBI / "dax" / "measures.dax")
    (d / "tables" / "_Measures.tmdl").write_text(measures_tmdl(measures), encoding="utf-8")
    rel = []
    for a, b, *_ in RELATIONSHIPS:
        fa = a.replace("[", ".").rstrip("]")
        fb = b.replace("[", ".").rstrip("]")
        rel += [f"relationship {guid('r', fa, fb)}", f"\tfromColumn: {fa}", f"\ttoColumn: {fb}", ""]
    (d / "relationships.tmdl").write_text("\n".join(rel), encoding="utf-8")
    return names, measures


# =========================================================================== report helpers
def lit(v):
    if isinstance(v, bool):
        return {"expr": {"Literal": {"Value": "true" if v else "false"}}}
    if isinstance(v, (int, float)):
        return {"expr": {"Literal": {"Value": f"{v}D"}}}
    return {"expr": {"Literal": {"Value": "'" + str(v).replace("'", "''") + "'"}}}


def color(hex_):
    return {"solid": {"color": lit(hex_)}}


def col(table, column):
    return {"Column": {"Expression": {"SourceRef": {"Entity": table}}, "Property": column}}


def mea(name, table="_Measures"):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": table}}, "Property": name}}


def proj(field):
    kind = "Column" if "Column" in field else "Measure"
    t = field[kind]["Expression"]["SourceRef"]["Entity"]
    p = field[kind]["Property"]
    return {"field": field, "queryRef": f"{t}.{p}", "nativeQueryRef": p}


def C(t, c):
    return col(t, c)


def M(n):
    return mea(n)


def props(**kw):
    return {"properties": {k: (v if isinstance(v, dict) else lit(v)) for k, v in kw.items()}}


def in_filter(fid, table, column, values):
    return {"name": fid, "field": col(table, column), "type": "Categorical",
            "filter": {"Version": 2, "From": [{"Name": "x", "Entity": table, "Type": 0}],
                       "Where": [{"Condition": {"In": {
                           "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "x"}}, "Property": column}}],
                           "Values": [[{"Literal": {"Value": "'" + v + "'"}}] for v in values]}}}]}}


def slicer_default(table, column, value):
    return {"general": [{"properties": {"filter": {"filter": {
        "Version": 2, "From": [{"Name": "x", "Entity": table, "Type": 0}],
        "Where": [{"Condition": {"In": {
            "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "x"}}, "Property": column}}],
            "Values": [[{"Literal": {"Value": "'" + value + "'"}}]]}}}]}}}}]}


HIDE_CONTAINER = {
    "title": [props(show=False)],
    "background": [props(show=False)],
    "border": [props(show=False)],
    "dropShadow": [props(show=False)],
}


def measure_fill(name):
    return {"properties": {"fill": {"solid": {"color": {"expr": mea(name)}}}},
            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}}


def series_fill(field_ref, hex_):
    return {"properties": {"fill": color(hex_)}, "selector": {"metadata": field_ref}}


def category_fill(table, column, value, hex_):
    return {"properties": {"fill": color(hex_)}, "selector": {"data": [{"scopeId": {"Comparison": {
        "ComparisonKind": 0, "Left": col(table, column), "Right": {"Literal": {"Value": "'" + value + "'"}}}}}]}}


def gradient_back(measure_name, lo="#111B2A", hi="#38BDF8"):
    return {"properties": {"backColor": {"solid": {"color": {"expr": {"FillRule": {
        "Input": mea(measure_name),
        "FillRule": {"linearGradient2": {
            "min": {"color": {"Literal": {"Value": f"'{lo}'"}}},
            "max": {"color": {"Literal": {"Value": f"'{hi}'"}}},
            "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}}}}}}}}}},
        "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}], "metadata": f"_Measures.{measure_name}"}}


def font_color_measure(field_ref, measure_name):
    return {"properties": {"fontColor": {"solid": {"color": {"expr": mea(measure_name)}}}},
            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}], "metadata": field_ref}}


class Page:
    def __init__(self, spec: L.Page):
        self.spec = spec
        self.name = f"p{spec.number:02d}{spec.key}"
        self.visuals = []

    def add(self, vid, vtype, box, roles=None, objects=None, vc=None, filters=None, sort=None, z=None,
            container_extra=None):
        x, y, w, h = box
        roles = roles or {}
        visual = {"visualType": vtype}
        if roles:
            qs = {role: {"projections": [proj(f) for f in fields]} for role, fields in roles.items()}
            visual["query"] = {"queryState": qs}
            if sort:
                f, direction = sort
                visual["query"]["sortDefinition"] = {"sort": [{"field": f, "direction": direction}],
                                                     "isDefaultSort": False}
        if vtype == "tableEx":
            objects = dict(objects or {})
            objects.setdefault("total", [props(totals=False)])
        if objects:
            visual["objects"] = objects
        vco = dict(HIDE_CONTAINER)
        if vc:
            vco.update(vc)
        visual["visualContainerObjects"] = vco
        v = {"$schema": f"{SCHEMA}/visualContainer/1.0.0/schema.json", "name": vid,
             "position": {"x": x, "y": y, "z": z if z is not None else 1000 + len(self.visuals) * 10,
                          "width": w, "height": h, "tabOrder": len(self.visuals) * 10},
             "visual": visual}
        if filters:
            v["filterConfig"] = {"filters": filters}
        self.visuals.append(v)


def card_value(page, card, measure, *, size=26, fg="#F1F5F9"):
    x, y, w, h = card.x + 12, card.y + 30, card.w - 24, 40
    page.add(f"{card.id}_v", "card", (x, y, w, h), {"Values": [M(measure)]},
             {"labels": [props(fontSize=size, color=color(fg), fontFamily="'Inter SemiBold', 'Segoe UI Semibold', sans-serif")],
              "categoryLabels": [props(show=False)]})


def card_sub(page, card, measure, *, size=8.5, y_off=64, align="left"):
    page.add(f"{card.id}_s", "card", (card.x + 12, card.y + y_off, card.w - 24, 24), {"Values": [M(measure)]},
             {"labels": [props(fontSize=size, color=color("#94A3B8"), fontFamily="'Inter', 'Segoe UI', sans-serif")],
              "categoryLabels": [props(show=False)]})


def slicer(page, s: L.Card, table, column, *, dropdown=True, single=False, default=None, between=False):
    objects = {"data": [props(mode="'Between'" if between else ("'Dropdown'" if dropdown else "'Basic'"))],
               "header": [props(show=True, text=s.title.upper(), fontColor=color("#64748B"), textSize=7)],
               "items": [props(fontColor=color("#F1F5F9"), background=color("#0D1420"), textSize=9)]}
    objects["data"] = [{"properties": {"mode": lit("Between" if between else ("Dropdown" if dropdown else "Basic"))}}]
    if single:
        objects["selection"] = [props(singleSelect=True, strictSingleSelect=True)]
    if default:
        objects.update(slicer_default(table, column, default))
    page.add(s.id, "slicer", (s.x + 2, s.y - 4, s.w - 4, s.h + 6), {"Values": [C(table, column)]}, objects)


def nav_buttons(page, pages):
    for i, p in enumerate(pages):
        page.add(f"nav{p.number:02d}", "actionButton", (8, 74 + 72 * i, 48, 56), None,
                 {"icon": [props(show=False)], "outline": [props(show=False)], "fill": [props(show=False)],
                  "text": [props(show=False)]},
                 vc={"visualLink": [props(show=True, type="PageNavigation", navigationSection=f"p{p.number:02d}{p.key}")],
                     "visualTooltip": [props(show=True)]}, z=5000)


def header_chip(page, measure):
    page.add("hdr", "card", (760, 22, 440, 22), {"Values": [M(measure)]},
             {"labels": [props(fontSize=8.5, color=color("#94A3B8"), fontFamily="'Inter', 'Segoe UI', sans-serif")],
              "categoryLabels": [props(show=False)]})


def bars(page, card, vtype, category, measures, *, fill="#38BDF8", sort_desc=True, filters=None, series=None,
         label_fmt=True, extra_objects=None, box=None):
    roles = {"Category": [category], "Y": measures}
    if series:
        roles["Series"] = [series]
    objects = {"dataPoint": [props(fill=color(fill))],
               "labels": [props(show=True, color=color("#F1F5F9"), fontSize=8)],
               "valueAxis": [props(show=False, gridlineShow=False)],
               "categoryAxis": [props(fontSize=8)]}
    if extra_objects:
        for k, v in extra_objects.items():
            objects[k] = v
    page.add(card.id, vtype, box or visual_box(card), roles, objects, filters=filters,
             sort=(measures[0], "Descending") if sort_desc else None)


# =========================================================================== pages
def build_pages():
    P = {p.key: Page(p) for p in L.PAGES}
    card = {p.key: {c.id: c for c in p.cards + p.slicers} for p in L.PAGES}

    # ---- 01 overview
    pg, c = P["overview"], card["overview"]
    card_value(pg, c["kpi_total"], "Total Shipments");            card_sub(pg, c["kpi_total"], "Period Label")
    card_value(pg, c["kpi_disrupted"], "Disrupted Shipments");    card_sub(pg, c["kpi_disrupted"], "Delivered Label")
    card_value(pg, c["kpi_rate"], "Disruption Rate");             card_sub(pg, c["kpi_rate"], "Disruption Rate Change Label")
    card_value(pg, c["kpi_high"], "High-Risk Shipments", fg="#F04452"); card_sub(pg, c["kpi_high"], "High-Risk KPI Subtitle")
    pg.add("trend", "lineClusteredColumnComboChart", visual_box(c["trend"]),
           {"Category": [C("global_shipments", "MonthStart")], "Y": [M("Total Shipments")],
            "Y2": [M("Disruption Rate")]},
           {"dataPoint": [series_fill("_Measures.Total Shipments", "#162235"),
                          series_fill("_Measures.Disruption Rate", "#38BDF8")],
            "lineStyles": [props(strokeWidth=2, showMarker=True)],
            "legend": [props(show=True, position="TopRight")]})
    pg.add("risk_mix", "donutChart", visual_box(c["risk_mix"]),
           {"Category": [C("global_predictions", "RiskTier")], "Y": [M("Scored Shipments")]},
           {"dataPoint": [category_fill("global_predictions", "RiskTier", t, h)
                          for t, h in (("High", "#F04452"), ("Medium", "#F5A623"), ("Low", "#22C55E"))],
            "legend": [props(show=True, position="Right", fontSize=9)],
            "labels": [props(show=False)]})
    bars(pg, c["mode"], "clusteredBarChart", C("global_shipments", "Transport_Mode"), [M("Disruption Rate")])
    bars(pg, c["category"], "clusteredBarChart", C("global_shipments", "Product_Category"), [M("Disruption Rate")])
    pg.add("insights", "tableEx", visual_box(c["insights"]),
           {"Values": [C("insights", "Title"), C("insights", "Text")]},
           {"values": [props(wordWrap=True, fontSize=8)],
            "columnHeaders": [props(wordWrap=True, fontSize=7)],
            "columnWidth": [{"properties": {"value": lit(118)}, "selector": {"metadata": "insights.Title"}},
                            {"properties": {"value": lit(236)}, "selector": {"metadata": "insights.Text"}}]},
           filters=[in_filter("fPage", "insights", "Page", ["01", "1"])])
    slicer(pg, c["s_period"], "global_shipments", "Date", between=True)
    slicer(pg, c["s_mode"], "global_shipments", "Transport_Mode")
    slicer(pg, c["s_cat"], "global_shipments", "Product_Category")
    header_chip(pg, "Header Global")

    # ---- 02 temporal
    pg, c = P["temporal"], card["temporal"]
    pg.add("rolling", "lineChart", visual_box(c["rolling"]),
           {"Category": [C("global_daily", "Date")],
            "Y": [M("Daily Rate"), M("Rolling 7d Rate"), M("Rolling 30d Rate")]},
           {"dataPoint": [series_fill("_Measures.Daily Rate", "#64748B"),
                          series_fill("_Measures.Rolling 7d Rate", "#38BDF8"),
                          series_fill("_Measures.Rolling 30d Rate", "#818CF8")],
            "lineStyles": [props(strokeWidth=2)],
            "legend": [props(show=True, position="TopRight")]})
    pg.add("qoq", "clusteredColumnChart", visual_box(c["qoq"]),
           {"Category": [C("global_shipments", "Quarter")], "Y": [M("Disruption Rate")],
            "Tooltips": [M("QoQ Change pts")]},
           {"dataPoint": [props(fill=color("#38BDF8"))], "labels": [props(show=True, fontSize=8)]})
    pg.add("weekday", "pivotTable", visual_box(c["weekday"]),
           {"Rows": [C("global_shipments", "Weekday")], "Columns": [C("global_shipments", "Transport_Mode")],
            "Values": [M("Disruption Rate")]},
           {"values": [gradient_back("Disruption Rate")], "subTotals": [props(rowSubtotals=False, columnSubtotals=False)]})
    pg.add("delay", "lineChart", visual_box(c["delay"]),
           {"Category": [C("dataco_daily_by_mode", "Date")], "Y": [M("DataCo Roll30 Rate")],
            "Series": [C("dataco_daily_by_mode", "ShippingMode")]},
           {"lineStyles": [props(strokeWidth=1.5)], "legend": [props(show=True, position="BottomLeft")]})
    slicer(pg, c["s_period"], "global_daily", "Date", between=True)
    slicer(pg, c["s_mode"], "global_shipments", "Transport_Mode")
    header_chip(pg, "Header Global")

    # ---- 03 supplier
    pg, c = P["supplier"], card["supplier"]
    top5 = pd.read_csv(EXPORTS / "casra_supplier_summary.csv").sort_values("RiskRank").Supplier.head(5).tolist()
    pg.add("ranking", "tableEx", visual_box(c["ranking"]),
           {"Values": [C("casra_supplier_summary", x) for x in
                       ("RiskRank", "Supplier", "MeanRisk", "HighRiskDaysShare", "Trend", "TrendDelta", "RiskTier")]},
           {"values": [font_color_measure("casra_supplier_summary.RiskTier", "Supplier Tier Color")]},
           sort=(C("casra_supplier_summary", "RiskRank"), "Ascending"))
    pg.add("sup_trend", "lineChart", visual_box(c["sup_trend"]),
           {"Category": [C("casra_supplier_daily", "Date")], "Y": [M("Supplier Mean Risk 7d")],
            "Series": [C("casra_supplier_daily", "Supplier")]},
           {"lineStyles": [props(strokeWidth=2)], "legend": [props(show=True, position="TopLeft")]},
           filters=[in_filter("fTop5", "casra_supplier_daily", "Supplier", top5)])
    bars(pg, c["carrier"], "clusteredColumnChart", C("global_shipments", "CarrierReliabilityBand"),
         [M("Disruption Rate")], sort_desc=False)
    bars(pg, c["weather"], "clusteredBarChart", C("global_shipments", "Weather_Condition"), [M("Disruption Rate")])
    bars(pg, c["geo"], "clusteredColumnChart", C("global_shipments", "GeoRiskBand"), [M("Disruption Rate")],
         fill="#818CF8", sort_desc=False)
    pg.add("alerts", "pivotTable", visual_box(c["alerts"]),
           {"Rows": [C("casra_indicators", "Indicator")], "Columns": [C("casra_indicators", "Supplier")],
            "Values": [M("Alert Day Share")]},
           {"values": [gradient_back("Alert Day Share", hi="#818CF8")],
            "subTotals": [props(rowSubtotals=False, columnSubtotals=False)]})
    slicer(pg, c["s_sup"], "casra_supplier_summary", "Supplier")
    slicer(pg, c["s_tier"], "casra_supplier_summary", "RiskTier")
    header_chip(pg, "Header CaSRA")

    # ---- 04 network
    pg, c = P["network"], card["network"]
    pg.add("mode_risk", "clusteredBarChart", visual_box(c["mode_risk"]),
           {"Category": [C("global_shipments", "Transport_Mode")], "Y": [M("Disruption Rate"), M("Avg Predicted Risk")]},
           {"dataPoint": [series_fill("_Measures.Disruption Rate", "#38BDF8"),
                          series_fill("_Measures.Avg Predicted Risk", "#818CF8")],
            "labels": [props(show=True, fontSize=8)], "valueAxis": [props(show=False)],
            "legend": [props(show=True, position="TopLeft")]})
    pg.add("od", "pivotTable", visual_box(c["od"]),
           {"Rows": [C("global_shipments", "Origin_Port")], "Columns": [C("global_shipments", "Destination_Port")],
            "Values": [M("Disruption Rate")]},
           {"values": [gradient_back("Disruption Rate")], "subTotals": [props(rowSubtotals=False, columnSubtotals=False)]})
    pg.add("routes", "tableEx", visual_box(c["routes"]),
           {"Values": [C("global_shipments", "Route"), M("Total Shipments"), M("Disruption Rate"),
                       M("Avg Predicted Risk (n≥5)"), M("High-Risk Shipments")]},
           {"values": [props(fontSize=9)]},
           sort=(M("Avg Predicted Risk (n≥5)"), "Descending"))
    bars(pg, c["cat_risk"], "clusteredBarChart", C("global_shipments", "Product_Category"), [M("Disruption Rate")])
    bars(pg, c["region"], "clusteredBarChart", C("dataco_orders", "Market"), [M("Late Rate")], fill="#818CF8")
    slicer(pg, c["s_mode"], "global_shipments", "Transport_Mode")
    slicer(pg, c["s_origin"], "global_shipments", "Origin_Port")
    slicer(pg, c["s_market"], "dataco_orders", "Market")
    header_chip(pg, "Header Global")

    # ---- 05 models
    pg, c = P["models"], card["models"]
    card_value(pg, c["kpi_model"], "Selected Model", size=20);   card_sub(pg, c["kpi_model"], "Selected Model Detail")
    card_value(pg, c["kpi_roc"], "Selected ROC-AUC");            card_sub(pg, c["kpi_roc"], "Selected ROC-AUC CI")
    card_value(pg, c["kpi_pr"], "Selected PR-AUC");              card_sub(pg, c["kpi_pr"], "PR-AUC Subtitle")
    card_value(pg, c["kpi_recall"], "Selected Recall");          card_sub(pg, c["kpi_recall"], "Recall Subtitle")
    pg.add("metrics", "pivotTable", visual_box(c["metrics"]),
           {"Rows": [C("ml_metrics", "Model")], "Columns": [C("ml_metrics", "Metric")], "Values": [M("Metric Value")]},
           {"subTotals": [props(rowSubtotals=False, columnSubtotals=False)], "values": [props(fontSize=9)]})
    model_colors = (("Logistic Regression", "#CBD5E1"), ("Random Forest", "#818CF8"), ("XGBoost", "#38BDF8"))
    for vid, tbl, xcol, meas in (("roc", "ml_roc", "FPR", "ROC TPR"), ("pr", "ml_pr", "Recall", "PR Precision")):
        pg.add(vid, "lineChart", visual_box(c[vid]),
               {"Category": [C(tbl, xcol)], "Y": [M(meas)], "Series": [C(tbl, "Model")]},
               {"dataPoint": [category_fill(tbl, "Model", m, h) for m, h in model_colors],
                "categoryAxis": [props(axisType="Scalar")], "legend": [props(show=True, position="BottomRight")],
                "lineStyles": [props(strokeWidth=1.5)]})
    pg.add("confusion", "pivotTable", visual_box(c["confusion"]),
           {"Rows": [C("ml_confusion", "Actual")], "Columns": [C("ml_confusion", "Predicted")],
            "Values": [M("Confusion Count (Selected)")]},
           {"values": [gradient_back("Confusion Count (Selected)"), props(fontSize=11)],
            "subTotals": [props(rowSubtotals=False, columnSubtotals=False)]})
    pg.add("probdist", "columnChart", visual_box(c["probdist"]),
           {"Category": [C("ml_probability_distribution", "BinStart")],
            "Y": [M("Actual Negative (Selected)"), M("Actual Positive (Selected)")]},
           {"dataPoint": [series_fill("_Measures.Actual Negative (Selected)", "#818CF8"),
                          series_fill("_Measures.Actual Positive (Selected)", "#38BDF8")],
            "legend": [props(show=True, position="TopLeft")]})
    pg.add("imbalance", "clusteredColumnChart", visual_box(c["imbalance"]),
           {"Category": [C("ml_imbalance", "Model")], "Y": [M("Imbalance PR-AUC")], "Series": [C("ml_imbalance", "Strategy")]},
           {"dataPoint": [category_fill("ml_imbalance", "Strategy", s, h)
                          for s, h in (("none", "#64748B"), ("class_weight", "#818CF8"), ("smote", "#38BDF8"))],
            "legend": [props(show=True, position="TopLeft")], "labels": [props(show=True, fontSize=7)]})
    slicer(pg, c["s_task"], "dim_task", "TaskName", dropdown=False, single=True, default="Shipment disruption")
    header_chip(pg, "Header Models")

    # ---- 06 xai
    pg, c = P["xai"], card["xai"]
    pg.add("importance", "clusteredBarChart", visual_box(c["importance"]),
           {"Category": [C("xai_importance", "FeatureLabel")], "Y": [M("Mean |SHAP| pts")],
            "Series": [C("xai_importance", "FeatureType")]},
           {"dataPoint": [category_fill("xai_importance", "FeatureType", "Static (shipment)", "#38BDF8"),
                          category_fill("xai_importance", "FeatureType", "Temporal (history)", "#818CF8")],
            "labels": [props(show=True, fontSize=8)], "valueAxis": [props(show=False)],
            "legend": [props(show=True, position="BottomRight")]},
           sort=(M("Mean |SHAP| pts"), "Descending"))
    pg.add("temporal_share", "donutChart", visual_box(c["temporal_share"]),
           {"Category": [C("xai_importance", "FeatureType")], "Y": [M("Attribution Share")]},
           {"dataPoint": [category_fill("xai_importance", "FeatureType", "Static (shipment)", "#38BDF8"),
                          category_fill("xai_importance", "FeatureType", "Temporal (history)", "#818CF8")],
            "legend": [props(show=True, position="Bottom")]})
    pg.add("momentum", "tableEx", visual_box(c["momentum"]),
           {"Values": [C("risk_momentum", x) for x in ("Segment", "PriorRate", "RecentRate", "ChangePts", "Signal")]},
           {"values": [font_color_measure("risk_momentum.Signal", "Momentum Color")]},
           sort=(C("risk_momentum", "ChangePts"), "Descending"))
    pg.add("high_risk", "tableEx", visual_box(c["high_risk"]),
           {"Values": [C("xai_high_risk", x) for x in ("RecordId", "Probability", "RiskTier", "TopDrivers")]},
           {"values": [props(wordWrap=True, fontSize=8.5), font_color_measure("xai_high_risk.RiskTier", "XAI Tier Color")]},
           sort=(C("xai_high_risk", "Probability"), "Descending"))
    pg.add("waterfall", "clusteredBarChart", visual_box(c["waterfall"]),
           {"Category": [C("xai_contributions", "FeatureLabel")], "Y": [M("SHAP pts (Explained)")]},
           {"dataPoint": [measure_fill("SHAP Bar Color (Explained)")], "labels": [props(show=True, fontSize=8)]},
           sort=(M("SHAP pts (Explained)"), "Descending"))
    wf = c["waterfall"]
    page_card = L.Card("wf_label", "", wf.x, wf.y, wf.w, wf.h, "card")
    pg.add("wf_label", "card", (wf.x + 300, wf.y + 12, wf.w - 316, 18), {"Values": [M("Explained Record Label")]},
           {"labels": [props(fontSize=8, color=color("#38BDF8"))], "categoryLabels": [props(show=False)]})
    slicer(pg, c["s_task"], "dim_task", "TaskName", dropdown=False, single=True, default="Shipment disruption")
    slicer(pg, c["s_record"], "xai_contributions", "RecordId")
    header_chip(pg, "Header Models")

    for p in P.values():
        nav_buttons(p, L.PAGES)
    return P


ACTIVE = 0


def build_report(pages: dict):
    rep = OUT / f"{NAME}.Report"
    d = rep / "definition"
    wjson(rep / "definition.pbir", {"version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    wjson(rep / ".platform", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "Report", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": guid("report")}})
    res = rep / "StaticResources" / "RegisteredResources"
    res.mkdir(parents=True, exist_ok=True)
    shutil.copy(config.POWERBI / "theme" / "SupplyRisk360.json", res / "SupplyRisk360.json")
    items = [{"name": "SupplyRisk360.json", "path": "SupplyRisk360.json", "type": "CustomTheme"}]
    for p in L.PAGES:
        fn = f"page{p.number:02d}_{p.key}.png"
        shutil.copy(config.POWERBI / "backgrounds" / fn, res / fn)
        items.append({"name": fn, "path": fn, "type": "Image"})
    wjson(d / "version.json", {"$schema": f"{SCHEMA}/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
    wjson(d / "report.json", {
        "$schema": f"{SCHEMA}/report/1.0.0/schema.json",
        "themeCollection": {"customTheme": {"name": "SupplyRisk360.json", "reportVersionAtImport": "5.55",
                                            "type": "RegisteredResources"}},
        "layoutOptimization": "None",
        "resourcePackages": [{"name": "RegisteredResources", "type": "RegisteredResources", "items": items}],
        "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": "AllowSummarized",
                     "defaultDrillFilterOtherVisuals": True, "allowChangeFilterTypes": True},
    })
    order = []
    for key, pg in pages.items():
        sp = pg.spec
        fn = f"page{sp.number:02d}_{sp.key}.png"
        order.append(pg.name)
        wjson(d / "pages" / pg.name / "page.json", {
            "$schema": f"{SCHEMA}/page/1.0.0/schema.json",
            "name": pg.name, "displayName": f"{sp.number:02d} · {sp.nav}",
            "displayOption": "FitToPage", "height": 720, "width": 1280,
            "objects": {
                "background": [{"properties": {
                    "image": {"image": {"name": lit(fn),
                                        "url": {"expr": {"ResourcePackageItem": {"PackageName": "RegisteredResources",
                                                                                 "PackageType": 1, "ItemName": fn}}},
                                        "scaling": lit("Fit")}},
                    "transparency": lit(0)}}],
                "outspace": [{"properties": {"color": color("#080B12"), "transparency": lit(0)}}],
            }})
        for v in pg.visuals:
            wjson(d / "pages" / pg.name / "visuals" / v["name"] / "visual.json", v)
    wjson(d / "pages" / "pages.json", {"$schema": f"{SCHEMA}/pagesMetadata/1.0.0/schema.json",
                                       "pageOrder": order, "activePageName": order[ACTIVE]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports-path", default=str(EXPORTS) + "\\")
    ap.add_argument("--active-page", type=int, default=1, help="page shown when the report opens (1-6)")
    ap.add_argument("--force", action="store_true", help="overwrite a project already saved from Power BI Desktop")
    args = ap.parse_args()
    global ACTIVE
    ACTIVE = args.active_page - 1
    saved = OUT / f"{NAME}.SemanticModel" / ".pbi" / "cache.abf"
    if saved.exists() and not args.force:
        print(f"Skipped: {OUT} was saved from Power BI Desktop (has data cache). Use --force to regenerate.")
        return
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    names, measures = build_model(args.exports_path)
    pages = build_pages()
    build_report(pages)
    wjson(OUT / f"{NAME}.pbip", {"$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
                                 "version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
                                 "settings": {"enableAutoRecovery": True}})
    (OUT / ".gitignore").write_text("**/.pbi/localSettings.json\n**/.pbi/cache.abf\n", encoding="utf-8")
    nvis = sum(len(p.visuals) for p in pages.values())
    print(f"PBIP written to {OUT} · {len(names)} tables · {len(measures)} measures · {len(pages)} pages · {nvis} visuals")


if __name__ == "__main__":
    main()
