# %% [markdown]
# # 08 · Power BI Export
#
# Writes every table the six-page report needs to `powerbi/exports/`, validates each against its declared
# schema (`supplyrisk.export.SPECS`), and generates the narrative insight cards from computed values
# (no hand-typed numbers). Then renders design previews of the six pages from the exported data.
#
# **Scoring model per task** = the configuration selected on validation PR-AUC (notebook 04).
# Risk scores exist only for the **test period**: they are out-of-sample. Training-period rows are not
# scored, because in-sample scores would look better than the model really is.

# %%
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from IPython.display import display

from supplyrisk import config, evaluate, export, features, supplier

RES = config.RESULTS
manifest = []
sel = {k: json.load(open(RES / f"{k}_selection.json")) for k in config.TASKS}
exp = {k: pd.read_csv(RES / f"{k}_experiments.csv") for k in config.TASKS}


def model_file(name):
    return name.lower().replace(" ", "_")


def score_test(key):
    """Out-of-sample probabilities from the task's selected configuration."""
    td, sp, meta = features.load_processed(key)
    fs, model, strategy = sel[key]["selected"]
    art = joblib.load(config.MODELS / f"{key}_{model_file(model)}.joblib")
    assert (art["feature_set"], art["strategy"]) == (fs, strategy), "saved model is not the selected configuration"
    test = td.frame.loc[sp.test].copy()
    test["Probability"] = art["pipeline"].predict_proba(test[art["categorical"] + art["numeric"]])[:, 1]
    test["Predicted"] = (test.Probability >= art["threshold"]).astype(int)
    test["RiskTier"] = evaluate.risk_tier(test.Probability)
    test["Model"] = f"{model} · {fs} features · {strategy.replace('_', ' ')}"
    return td, sp, test, art

# %% [markdown]
# ## Report metadata and task dimension

# %%
g = pd.read_parquet(config.DATA_INTERIM / "global_clean.parquet")
d_all = pd.read_parquet(config.DATA_INTERIM / "dataco_clean.parquet")
c = pd.read_parquet(config.DATA_INTERIM / "casra_clean.parquet")
refreshed = datetime.now().strftime("%d %b %Y · %H:%M")
meta_rows = [
    ("RefreshTimestamp", refreshed),
    ("GlobalPeriod", f"{g.Date.min():%d %b %Y} – {g.Date.max():%d %b %Y}"),
    ("DataCoPeriod", f"{d_all.event_time.min():%d %b %Y} – {d_all.event_time.max():%d %b %Y}"),
    ("CaSRAPeriod", f"{c.date.min():%d %b %Y} – {c.date.max():%d %b %Y}"),
    ("GlobalSource", config.GLOBAL.dataset + " · Kaggle (synthetic)"),
    ("DataCoSource", config.DATACO.dataset),
    ("CaSRASource", config.CASRA.dataset),
    ("GlobalTestPeriod", f"{pd.Timestamp(sel['global']['test_start']):%d %b %Y} – {g.Date.max():%d %b %Y}"),
    ("DataCoTestPeriod", f"{pd.Timestamp(sel['dataco']['test_start']):%d %b %Y} – {d_all.event_time.max():%d %b %Y}"),
    ("CaSRATestPeriod", f"{pd.Timestamp(sel['casra']['test_start']):%d %b %Y} – {c.date.max():%d %b %Y}"),
    ("Disclaimer", "SHAP shows how the model uses each factor, not what causes disruptions. "
                   "Global and CaSRA data are synthetic/simulated."),
]
manifest.append(export.write("meta_report", pd.DataFrame(meta_rows, columns=["Key", "Value"])))
dim_task = pd.DataFrame([{"TaskKey": t.key, "TaskName": t.name, "Dataset": t.dataset, "Question": t.question,
                          "IsSimulated": t.simulated, "SortOrder": i + 1,
                          "SelectedModel": " · ".join(sel[t.key]["selected"])}
                         for i, t in enumerate(config.TASKS.values())])
manifest.append(export.write("dim_task", dim_task))

# %% [markdown]
# ## Global (synthetic) shipments

# %%
td_g, sp_g, test_g, art_g = score_test("global")
split_col = pd.Series(np.select([sp_g.train, sp_g.val, sp_g.test], ["Train", "Validation", "Test"], "Purged"),
                      index=td_g.frame.index)
gs = td_g.frame[["Shipment_ID", "Date", "Origin_Port", "Destination_Port", "route", "Transport_Mode", "Product_Category",
                 "Distance_km", "Weight_MT", "Fuel_Price_Index", "Geopolitical_Risk_Score", "Weather_Condition",
                 "Carrier_Reliability_Score", "Lead_Time_Days", "target"]].rename(
    columns={"route": "Route", "target": "Disrupted", "Lead_Time_Days": "LeadTimeDaysRealised"})
gs["Split"] = split_col.values
gs["GeoRiskBand"] = pd.cut(gs.Geopolitical_Risk_Score, [-0.01, 2, 4, 6, 8, 10], labels=["0–2", "2–4", "4–6", "6–8", "8–10"]).astype(str)
gs["CarrierReliabilityBand"] = pd.cut(gs.Carrier_Reliability_Score, [0.49, 0.6, 0.7, 0.8, 0.9, 1.0],
                                      labels=["50–60%", "60–70%", "70–80%", "80–90%", "90–100%"]).astype(str)
gs["DistanceBand"] = pd.cut(gs.Distance_km, [0, 3000, 6000, 9000, 12000, 15100],
                            labels=["<3k km", "3–6k km", "6–9k km", "9–12k km", "12k+ km"]).astype(str)
gs = export.calendar_cols(gs, "Date")
gs["Source"], gs["IsSimulated"] = "Global Supply Chain Risk 2024–26 (synthetic)", True
manifest.append(export.write("global_shipments", gs))

gp = test_g[["Shipment_ID", "Date", "route", "Transport_Mode", "Product_Category", "Weather_Condition",
             "Probability", "RiskTier", "Predicted", "target", "Model"]].rename(columns={"route": "Route", "target": "Actual"})
manifest.append(export.write("global_predictions", gp))

gd = pd.read_csv(RES / "global_daily_rolling.csv", parse_dates=["date"]).rename(columns={
    "date": "Date", "volume": "Volume", "events": "Events", "rate": "Rate", "roll7_rate": "Roll7Rate",
    "roll30_rate": "Roll30Rate", "roll7_volume": "Roll7Volume", "roll30_volume": "Roll30Volume"})
manifest.append(export.write("global_daily", gd))

# %% [markdown]
# ## DataCo orders

# %%
td_d, sp_d, test_d, art_d = score_test("dataco")
split_map = pd.Series(np.select([sp_d.train, sp_d.val, sp_d.test], ["Train", "Validation", "Test"], "Purged"),
                      index=td_d.frame["Order Item Id"].values)
do = d_all[["Order Item Id", "Order Id", "event_time", "known_time", "Shipping Mode", "Market", "Order Region",
            "Order Country", "Category Name", "Department Name", "Customer Segment", "Type",
            "Days for shipment (scheduled)", "Days for shipping (real)", "target", "Delivery Status",
            "is_cancelled", "Sales", "Order Item Quantity"]].rename(columns={
    "Order Item Id": "OrderItemId", "Order Id": "OrderId", "event_time": "OrderDate", "known_time": "ShipDate",
    "Shipping Mode": "ShippingMode", "Order Region": "OrderRegion", "Order Country": "OrderCountry",
    "Category Name": "Category", "Department Name": "Department", "Customer Segment": "CustomerSegment",
    "Type": "PaymentType", "Days for shipment (scheduled)": "ScheduledDays", "Days for shipping (real)": "RealDaysRealised",
    "target": "Late", "Delivery Status": "DeliveryStatus", "is_cancelled": "IsCancelled",
    "Order Item Quantity": "Quantity"})
do["Split"] = do.OrderItemId.map(split_map).fillna("Excluded (cancelled)")
do = export.calendar_cols(do, "OrderDate")
do["Source"], do["IsSimulated"] = "DataCo Smart Supply Chain", False
manifest.append(export.write("dataco_orders", do))

dp = test_d[["Order Item Id", "event_time", "Shipping Mode", "Order Region", "Market", "Category Name",
             "Probability", "RiskTier", "Predicted", "target", "Model"]].rename(columns={
    "Order Item Id": "OrderItemId", "event_time": "OrderDate", "Shipping Mode": "ShippingMode",
    "Order Region": "OrderRegion", "Category Name": "Category", "target": "Actual"})
manifest.append(export.write("dataco_predictions", dp))

dd = pd.read_csv(RES / "dataco_daily_rolling.csv", parse_dates=["date"]).rename(columns={
    "date": "Date", "volume": "Volume", "events": "Events", "rate": "Rate", "roll7_rate": "Roll7Rate",
    "roll30_rate": "Roll30Rate", "roll7_volume": "Roll7Volume", "roll30_volume": "Roll30Volume"})
manifest.append(export.write("dataco_daily", dd))
dm = pd.read_csv(RES / "dataco_daily_rolling_by_mode.csv", parse_dates=["date"]).rename(columns={
    "date": "Date", "Shipping Mode": "ShippingMode", "roll30_rate": "Roll30Rate", "volume": "Volume", "events": "Events",
    "rate": "Rate", "roll30_volume": "Roll30Volume"})
manifest.append(export.write("dataco_daily_by_mode", dm))

# %% [markdown]
# ## CaSRA suppliers (SIMULATED)

# %%
cd = pd.read_csv(RES / "casra_supplier_daily.csv", parse_dates=["date"]).rename(columns={
    "date": "Date", "supplier": "Supplier", "high_disruption_p": "RiskScore", "p_roll7": "RiskScore7d",
    "risk_tier": "RiskTier", "downtime_hours": "DowntimeHours", "alerts": "AlertsActive", "kg_score": "KGScore",
    "Em_Score": "EmbeddingScore"})
cd = cd.drop(columns=[x for x in ("is_simulated",) if x in cd])
cd["IsSimulated"] = True
manifest.append(export.write("casra_supplier_daily", cd))
cs = pd.read_csv(RES / "casra_supplier_summary.csv").rename(columns={
    "supplier": "Supplier", "mean_risk": "MeanRisk", "volatility": "Volatility", "peak_risk": "PeakRisk",
    "high_days_share": "HighRiskDaysShare", "mean_downtime_h": "MeanDowntimeHours", "total_downtime_h": "TotalDowntimeHours",
    "alert_days_total": "AlertDays", "recent_mean_risk": "RecentMeanRisk", "prior_mean_risk": "PriorMeanRisk",
    "trend_delta": "TrendDelta", "trend": "Trend", "risk_tier": "RiskTier", "risk_rank": "RiskRank",
    "is_simulated": "IsSimulated", "days": "Days"})
manifest.append(export.write("casra_supplier_summary", cs))
ci = supplier.indicator_long(c).rename(columns={"date": "Date", "supplier": "Supplier", "indicator": "IndicatorCode",
                                                 "indicator_label": "Indicator", "active": "Active",
                                                 "high_disruption_p": "RiskScore", "downtime_hours": "DowntimeHours"})
ci["IsSimulated"] = True
manifest.append(export.write("casra_indicators", ci))
ce = pd.read_csv(RES / "casra_indicator_effect.csv").rename(columns={
    "indicator": "IndicatorCode", "indicator_label": "Indicator", "days_active": "DaysActive",
    "mean_risk_when_active": "MeanRiskActive", "mean_risk_when_inactive": "MeanRiskInactive", "difference": "DifferencePts"})
ce["DifferencePts"] *= 100
manifest.append(export.write("casra_indicator_effect", ce))
cf = pd.read_csv(RES / "casra_forecasts_test.csv", parse_dates=["date", "forecast_for"]).rename(columns={
    "supplier": "Supplier", "date": "Date", "forecast_for": "ForecastFor", "p_high_next_day": "Probability",
    "forecast_tier": "RiskTier", "target": "Actual", "p_next": "ActualScoreNextDay"})
cf["IsSimulated"] = True
manifest.append(export.write("casra_forecasts", cf))

# %% [markdown]
# ## Machine-learning performance tables

# %%
mx = pd.concat(exp.values(), ignore_index=True).rename(columns={
    "task": "TaskKey", "feature_set": "FeatureSet", "model": "Model", "strategy": "Strategy", "params": "Params",
    "threshold": "Threshold", "selected": "Selected", "test_roc_auc": "TestROCAUC", "test_pr_auc": "TestPRAUC",
    "test_accuracy": "TestAccuracy", "test_precision": "TestPrecision", "test_recall": "TestRecall", "test_f1": "TestF1",
    "test_brier": "TestBrier", "val_roc_auc": "ValROCAUC", "val_pr_auc": "ValPRAUC", "roc_auc_lo": "TestROCAUC_CI_Low",
    "roc_auc_hi": "TestROCAUC_CI_High", "pr_auc_lo": "TestPRAUC_CI_Low", "pr_auc_hi": "TestPRAUC_CI_High"})
mx = mx[[c for c in mx.columns if not c.startswith("val_") or c in ("ValROCAUC", "ValPRAUC")]]
manifest.append(export.write("ml_experiments", mx))
ml = pd.read_csv(RES / "eval_metrics_long.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "metric": "Metric", "value": "Value", "feature_set": "FeatureSet",
    "strategy": "Strategy", "selected": "Selected", "dataset": "Dataset"})
ml["MetricOrder"] = ml.Metric.map({m: i for i, m in enumerate(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Brier"])})
manifest.append(export.write("ml_metrics", ml))
manifest.append(export.write("ml_roc", pd.read_csv(RES / "eval_roc_curves.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "fpr": "FPR", "tpr": "TPR"})))
manifest.append(export.write("ml_pr", pd.read_csv(RES / "eval_pr_curves.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "recall": "Recall", "precision": "Precision"})))
manifest.append(export.write("ml_calibration", pd.read_csv(RES / "eval_calibration.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "mean_predicted": "MeanPredicted", "observed_rate": "ObservedRate"})))
manifest.append(export.write("ml_confusion", pd.read_csv(RES / "eval_confusion.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "actual": "Actual", "predicted": "Predicted", "count": "Count"})))
manifest.append(export.write("ml_probability_distribution", pd.read_csv(RES / "eval_probability_distribution.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "bin_start": "BinStart", "bin_end": "BinEnd",
    "actual_negative": "ActualNegative", "actual_positive": "ActualPositive"})))
manifest.append(export.write("ml_imbalance", pd.read_csv(RES / "eval_imbalance.csv").rename(columns={
    "task": "TaskKey", "feature_set": "FeatureSet", "model": "Model", "strategy": "Strategy", "test_pr_auc": "TestPRAUC",
    "test_recall": "TestRecall", "test_precision": "TestPrecision", "test_f1": "TestF1", "test_brier": "TestBrier"})))
manifest.append(export.write("ml_feature_sets", pd.read_csv(RES / "eval_baseline_vs_temporal.csv").rename(columns={
    "task": "TaskKey", "model": "Model", "baseline_test_roc_auc": "BaselineROCAUC", "temporal_test_roc_auc": "TemporalROCAUC",
    "delta_roc_auc": "DeltaROCAUC", "baseline_test_pr_auc": "BaselinePRAUC", "temporal_test_pr_auc": "TemporalPRAUC",
    "delta_pr_auc": "DeltaPRAUC", "temporal_ci_roc": "TemporalROCAUC_CI"})))

# %% [markdown]
# ## Explainability tables

# %%
xi = pd.read_csv(RES / "shap_global_importance.csv").rename(columns={
    "task": "TaskKey", "feature": "Feature", "feature_label": "FeatureLabel", "feature_type": "FeatureType",
    "mean_abs_shap": "MeanAbsShap", "rank": "Rank", "share": "Share"})
xi["MeanAbsShapPts"] = xi.MeanAbsShap * 100
manifest.append(export.write("xai_importance", xi))
xh = pd.read_csv(RES / "shap_local_drivers.csv").rename(columns={
    "task": "TaskKey", "record_id": "RecordId", "probability": "Probability", "top_drivers": "TopDrivers",
    "driver_1": "Driver1", "driver_1_pts": "Driver1Pts"})
xh["RiskTier"] = evaluate.risk_tier(xh.Probability)
xh["ExplainedModel"] = "XGBoost"
xh = xh.drop(columns=[c for c in xh.columns if c == "row"])
manifest.append(export.write("xai_high_risk", xh))
xc = pd.read_csv(RES / "shap_local_long.csv").rename(columns={
    "task": "TaskKey", "record_id": "RecordId", "feature": "Feature", "feature_label": "FeatureLabel",
    "feature_value": "FeatureValue", "shap_value": "ShapValue", "shap_pts": "ShapPts", "feature_type": "FeatureType"})
manifest.append(export.write("xai_contributions", xc))
rm = pd.read_csv(RES / "risk_momentum.csv").rename(columns={
    "task": "TaskKey", "segment_type": "SegmentType", "segment": "Segment", "recent_rate": "RecentRate",
    "prior_rate": "PriorRate", "recent_n": "RecentN", "prior_n": "PriorN", "change_pts": "ChangePts", "z": "ZScore",
    "signal": "Signal", "asof": "AsOf"})
manifest.append(export.write("risk_momentum", rm))

# %% [markdown]
# ## Computed insight cards

# %%
ins = []
def add(page, title, text, value=None):
    ins.append({"InsightId": f"I{len(ins)+1:02d}", "Page": page, "Title": title, "Text": text, "Value": value})

w = g.groupby("Weather_Condition").target.agg(["mean", "size", "sum"]).sort_values("mean", ascending=False)
add("01", "Weather is the sharpest risk signal",
    f"{w.index[0]} shipments were disrupted {w['mean'].iloc[0]:.0%} of the time ({int(w['sum'].iloc[0]):,} of {int(w['size'].iloc[0]):,}); "
    f"{w.index[-1]} shipments {w['mean'].iloc[-1]:.0%}.", float(w["mean"].iloc[0]))
gb = gs.groupby("GeoRiskBand").Disrupted.mean()
add("01", "Geopolitical exposure raises risk steadily",
    f"Disruption rises from {gb['0–2']:.0%} at geopolitical score 0–2 to {gb['8–10']:.0%} at 8–10.", float(gb["8–10"] - gb["0–2"]))
md = g.groupby("Transport_Mode").target.mean().sort_values(ascending=False)
add("01", "Transport mode barely matters here",
    f"Highest: {md.index[0]} {md.iloc[0]:.1%}; lowest: {md.index[-1]} {md.iloc[-1]:.1%} — a {100*(md.iloc[0]-md.iloc[-1]):.1f}-pt spread.",
    float(md.iloc[0]))
for key in config.TASKS:
    r = exp[key][exp[key].selected].iloc[0]
    b = json.load(open(RES / f"{key}_majority_baseline.json"))
    add("05", f"{config.TASKS[key].name}: selected model",
        f"{r.model} ({r.feature_set} features, {r.strategy.replace('_', ' ')}): test ROC-AUC {r.test_roc_auc:.3f} "
        f"[95% CI {r.roc_auc_lo:.3f}–{r.roc_auc_hi:.3f}], PR-AUC {r.test_pr_auc:.3f} vs {b['pr_auc']:.3f} for the base rate.",
        float(r.test_roc_auc))
fsc = pd.read_csv(RES / "eval_baseline_vs_temporal.csv")
for key in config.TASKS:
    part = fsc[fsc.task == key]
    add("02", f"{config.TASKS[key].name}: value of history features",
        f"Adding leakage-safe history features changed test ROC-AUC by {part.delta_roc_auc.min():+.3f} to {part.delta_roc_auc.max():+.3f} across the three models.",
        float(part.delta_roc_auc.mean()))
sm = d_all[~d_all.is_cancelled].groupby("Shipping Mode").target.mean().sort_values(ascending=False)
add("04", "First Class ships late most often",
    f"{sm.index[0]} is late {sm.iloc[0]:.0%} of the time vs {sm.index[-1]} {sm.iloc[-1]:.0%} (DataCo).", float(sm.iloc[0]))
top = cs.sort_values("RiskRank").iloc[0]
inc = cs[cs.Trend == "Increasing"].Supplier.tolist()
add("03", "Highest-risk supplier (simulated)",
    f"{top.Supplier} averages a {top.MeanRisk:.0%} high-disruption score; rising in the last 14 days: {', '.join(inc) if inc else 'none'}.",
    float(top.MeanRisk))
imp_top = xi[xi.Rank == 1].set_index("TaskKey")
for key in config.TASKS:
    add("06", f"{config.TASKS[key].name}: strongest model signal",
        f"{imp_top.loc[key, 'FeatureLabel']} shifts the predicted probability by {imp_top.loc[key, 'MeanAbsShapPts']:.1f} pts on average (association, not cause).",
        float(imp_top.loc[key, "MeanAbsShapPts"]))
ins = pd.DataFrame(ins)
manifest.append(export.write("insights", ins))
display(ins[["InsightId", "Page", "Title", "Text"]])

# %% [markdown]
# ## Export manifest

# %%
man = pd.DataFrame(manifest)
man.to_csv(config.POWERBI / "exports_manifest.csv", index=False)
display(man)
print(f"{len(man)} tables · {man['rows'].sum():,} rows · {man['size_kb'].sum()/1024:.1f} MB")

# %% [markdown]
# ## Design previews of the six report pages
# Rendered in Python from the exported CSVs, using the same layout grid and tokens as the Power BI
# build guide. **These are design previews, not Power BI screenshots** — they show what each page
# should look like once built in Power BI Desktop with `powerbi/BUILD_GUIDE.md`.

# %%
from supplyrisk.viz import report_preview
paths = report_preview.render_all()
for p in paths:
    print(p)
