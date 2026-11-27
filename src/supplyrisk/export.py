"""Power BI export: tidy CSV tables with declared schemas.

Design choices
* Each dataset gets its own fact tables; they are never related to each other in the model.
* Calendar columns (Year, Quarter, MonthStart, Weekday) are pre-computed in each fact so the
  report needs no shared date table across datasets with non-overlapping periods.
* `Source` and `IsSimulated` columns travel with every row so visuals can label provenance.
* UTF-8, ISO dates, '.' decimal separator.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config


@dataclass(frozen=True)
class TableSpec:
    name: str
    page: str
    description: str
    required: tuple[str, ...]
    keys: tuple[str, ...] = ()


SPECS = {s.name: s for s in [
    TableSpec("meta_report", "All", "Report metadata: refresh time, periods, sources", ("Key", "Value")),
    TableSpec("dim_task", "05–06", "The three prediction tasks (slicer for ML pages)",
              ("TaskKey", "TaskName", "Dataset", "Question", "IsSimulated", "SortOrder"), ("TaskKey",)),
    TableSpec("global_shipments", "01–04", "Global shipments (synthetic), one row per shipment",
              ("Shipment_ID", "Date", "Route", "Transport_Mode", "Weather_Condition", "Disrupted", "Split",
               "MonthStart", "Quarter", "Weekday", "WeekdayNo", "IsSimulated"), ("Shipment_ID",)),
    TableSpec("global_predictions", "01, 04, 06", "Out-of-sample risk scores for the Global test period",
              ("Shipment_ID", "Date", "Probability", "RiskTier", "Predicted", "Actual", "Model"), ("Shipment_ID",)),
    TableSpec("global_daily", "02", "Global daily and rolling disruption rates",
              ("Date", "Volume", "Events", "Rate", "Roll7Rate", "Roll30Rate")),
    TableSpec("dataco_orders", "02, 04", "DataCo order lines (incl. cancelled, flagged)",
              ("OrderItemId", "OrderDate", "ShippingMode", "Market", "OrderRegion", "Late", "IsCancelled",
               "MonthStart", "Quarter", "Weekday"), ("OrderItemId",)),
    TableSpec("dataco_predictions", "04, 06", "Out-of-sample late-shipment scores (DataCo test period)",
              ("OrderItemId", "OrderDate", "Probability", "RiskTier", "Predicted", "Actual", "Model"), ("OrderItemId",)),
    TableSpec("dataco_daily", "02", "DataCo daily and rolling late rates",
              ("Date", "Volume", "Events", "Rate", "Roll7Rate", "Roll30Rate")),
    TableSpec("dataco_daily_by_mode", "02", "DataCo 30-day rolling late rate by shipping mode",
              ("Date", "ShippingMode", "Roll30Rate")),
    TableSpec("casra_supplier_daily", "03", "CaSRA supplier-day log (SIMULATED)",
              ("Date", "Supplier", "RiskScore", "RiskScore7d", "RiskTier", "IsSimulated"), ("Date", "Supplier")),
    TableSpec("casra_supplier_summary", "03", "CaSRA supplier ranking (SIMULATED)",
              ("Supplier", "MeanRisk", "RiskTier", "RiskRank", "Trend", "IsSimulated"), ("Supplier",)),
    TableSpec("casra_indicators", "03", "CaSRA external alert flags, long format (SIMULATED)",
              ("Date", "Supplier", "Indicator", "Active")),
    TableSpec("casra_indicator_effect", "03", "Mean score with vs without each alert (SIMULATED)",
              ("Indicator", "DaysActive", "MeanRiskActive", "MeanRiskInactive")),
    TableSpec("casra_forecasts", "03, 05", "Next-day high-disruption forecasts, test days (SIMULATED)",
              ("Supplier", "Date", "ForecastFor", "Probability", "RiskTier", "Actual")),
    TableSpec("ml_experiments", "05", "Every configuration: validation and test metrics",
              ("TaskKey", "FeatureSet", "Model", "Strategy", "TestROCAUC", "TestPRAUC", "Selected")),
    TableSpec("ml_metrics", "05", "Headline test metrics per task and model (long format)",
              ("TaskKey", "Model", "Metric", "Value")),
    TableSpec("ml_roc", "05", "ROC curve points", ("TaskKey", "Model", "FPR", "TPR")),
    TableSpec("ml_pr", "05", "Precision–recall curve points", ("TaskKey", "Model", "Recall", "Precision")),
    TableSpec("ml_calibration", "05", "Calibration bins", ("TaskKey", "Model", "MeanPredicted", "ObservedRate")),
    TableSpec("ml_confusion", "05", "Confusion matrices", ("TaskKey", "Model", "Actual", "Predicted", "Count")),
    TableSpec("ml_probability_distribution", "05", "Predicted-probability histograms",
              ("TaskKey", "Model", "BinStart", "ActualNegative", "ActualPositive")),
    TableSpec("ml_imbalance", "05", "Imbalance strategy comparison",
              ("TaskKey", "FeatureSet", "Model", "Strategy", "TestPRAUC")),
    TableSpec("ml_feature_sets", "05", "Baseline vs temporal feature-set comparison",
              ("TaskKey", "Model", "BaselineROCAUC", "TemporalROCAUC", "DeltaROCAUC")),
    TableSpec("xai_importance", "06", "SHAP global importance (probability points)",
              ("TaskKey", "Feature", "FeatureLabel", "FeatureType", "MeanAbsShapPts", "Rank")),
    TableSpec("xai_high_risk", "06", "Explained test records with plain-English top drivers",
              ("TaskKey", "RecordId", "Probability", "RiskTier", "TopDrivers")),
    TableSpec("xai_contributions", "06", "Per-feature SHAP for the 100 highest-risk records per task",
              ("TaskKey", "RecordId", "FeatureLabel", "FeatureValue", "ShapPts")),
    TableSpec("risk_momentum", "06", "Segments whose known-outcome rate rose in the last 30 days",
              ("TaskKey", "SegmentType", "Segment", "RecentRate", "PriorRate", "ChangePts", "Signal")),
    TableSpec("insights", "01–06", "Computed narrative insights for text cards",
              ("InsightId", "Page", "Title", "Text")),
]}


def calendar_cols(df: pd.DataFrame, col: str) -> pd.DataFrame:
    ts = pd.to_datetime(df[col])
    df["Year"] = ts.dt.year
    df["Quarter"] = ts.dt.year.astype(str) + " Q" + ts.dt.quarter.astype(str)
    df["QuarterIndex"] = ts.dt.year * 4 + ts.dt.quarter      # sortable; previous quarter = index - 1
    df["MonthStart"] = ts.dt.to_period("M").dt.to_timestamp().dt.date
    df["Weekday"] = ts.dt.day_name().str[:3]
    df["WeekdayNo"] = ts.dt.weekday + 1
    return df


def validate(name: str, df: pd.DataFrame) -> list[str]:
    spec = SPECS[name]
    problems = [f"{name}: missing column {c}" for c in spec.required if c not in df.columns]
    if not problems:
        for k in spec.keys:
            if df[k].isna().any():
                problems.append(f"{name}: null key {k}")
        if spec.keys and df.duplicated(list(spec.keys)).any():
            problems.append(f"{name}: duplicate keys {spec.keys}")
        if len(df) == 0:
            problems.append(f"{name}: empty table")
    return problems


def write(name: str, df: pd.DataFrame) -> dict:
    problems = validate(name, df)
    if problems:
        raise ValueError("; ".join(problems))
    path = config.EXPORTS / f"{name}.csv"
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d") if (out[c].dt.hour == 0).all() else out[c].dt.strftime("%Y-%m-%d %H:%M")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(6)
    out.to_csv(path, index=False, encoding="utf-8")
    return {"table": name, "rows": len(out), "columns": out.shape[1], "page": SPECS[name].page,
            "description": SPECS[name].description, "size_kb": round(path.stat().st_size / 1024, 1)}
