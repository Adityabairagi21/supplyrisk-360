"""SHAP explanations in probability points, aggregated back to original features.

Explained model: each task's XGBoost pipeline (exact TreeSHAP, interventional, probability
output), so contributions read as "+12 pts of disruption probability". SHAP describes how
the MODEL uses inputs; it is not evidence that an input causes disruption.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import shap

from . import config

PRETTY = {
    "Origin_Port": "Origin port", "Destination_Port": "Destination port",
    "Transport_Mode": "Transport mode", "Product_Category": "Product category",
    "Weather_Condition": "Weather condition", "Distance_km": "Distance (km)",
    "Weight_MT": "Weight (t)", "Fuel_Price_Index": "Fuel price index",
    "Geopolitical_Risk_Score": "Geopolitical risk score",
    "Carrier_Reliability_Score": "Carrier reliability score",
    "cal_weekday": "Day of week", "cal_month": "Month", "cal_hour": "Hour of order",
    "Type": "Payment type", "Shipping Mode": "Shipping mode", "Market": "Market",
    "Order Region": "Order region", "Customer Segment": "Customer segment",
    "Department Name": "Department", "Category Name": "Product category",
    "Days for shipment (scheduled)": "Scheduled shipping days",
    "Order Item Quantity": "Quantity", "Order Item Product Price": "Unit price",
    "Order Item Discount Rate": "Discount rate", "Sales": "Order value",
    "supplier": "Supplier", "kg_score": "KG assessment score", "Em_Score": "Semantic (NLP) score",
    "twitter_alert": "Social-media alert", "weather_risk": "Weather alert",
    "economic_risk": "Economic alert", "geo_risk": "Geopolitical alert", "tech_risk": "Technology alert",
    "downtime_hours": "Downtime today (h)", "alerts_today": "Alerts today",
    "p_today": "Risk score today", "p_lag1": "Risk score yesterday", "p_lag2": "Risk score 2 days ago",
    "p_roll3": "Risk score, 3-day avg", "p_roll7": "Risk score, 7-day avg",
    "p_expanding": "Supplier's historical avg risk", "downtime_roll7": "Downtime, 7-day avg",
    "alerts_roll7": "Alerts, past 7 days",
}
_HIST_GROUP = {"all": "Network", "mode": "Mode", "route": "Route", "origin": "Origin",
               "dest": "Destination", "category": "Category", "shipmode": "Ship-mode",
               "region": "Region", "market": "Market", "shipmode_region": "Ship-mode × region"}


def pretty(name: str) -> str:
    m = re.match(r"hist_(.+)_(rate|n)_(\d+)d$", name)
    if m:
        g, kind, w = m.groups()
        label = _HIST_GROUP.get(g, g)
        return f"{label} {'disruption rate' if kind == 'rate' else 'known outcomes'}, past {w}d"
    return PRETTY.get(name, name)


def is_temporal(name: str) -> bool:
    return name.startswith("hist_") or name in {"p_today", "p_lag1", "p_lag2", "p_roll3", "p_roll7",
                                                 "p_expanding", "downtime_roll7", "alerts_roll7"}


def _transform(pipe, X: pd.DataFrame) -> np.ndarray:
    Z = pipe.named_steps["scale"].transform(X)
    return pipe.named_steps["onehot"].transform(Z)


def shap_values(pipe, X_background: pd.DataFrame, X_explain: pd.DataFrame, categorical: list[str],
                numeric: list[str], *, n_background=100, seed=config.SEED):
    """Return (shap DataFrame over ORIGINAL features, base value, predicted probabilities)."""
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_background), size=min(n_background, len(X_background)), replace=False)
    Zb = _transform(pipe, X_background.iloc[bg_idx])
    Ze = _transform(pipe, X_explain)
    model = pipe.named_steps["model"]
    expl = shap.TreeExplainer(model, data=Zb, feature_perturbation="interventional",
                              model_output="probability")
    sv = expl.shap_values(Ze, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    names = list(pipe.named_steps["onehot"].get_feature_names_out())
    enc = pipe.named_steps["onehot"].named_transformers_["cat"]
    source = {}
    for col, cats in zip(categorical, enc.categories_):
        for c in cats:
            source[f"{col}_{c}"] = col
    cols = [source.get(n, n) for n in names]
    df = pd.DataFrame(sv, columns=names).T.groupby(cols, sort=False).sum().T
    df.index = X_explain.index
    base = float(np.ravel(expl.expected_value)[-1])
    proba = pipe.predict_proba(X_explain)[:, 1]
    return df[categorical + numeric], base, proba


def global_importance(sv: pd.DataFrame) -> pd.DataFrame:
    imp = sv.abs().mean().sort_values(ascending=False)
    out = imp.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    out["feature_label"] = out.feature.map(pretty)
    out["feature_type"] = np.where(out.feature.map(is_temporal), "Temporal (history)", "Static (shipment)")
    out["rank"] = np.arange(1, len(out) + 1)
    out["share"] = out.mean_abs_shap / out.mean_abs_shap.sum()
    return out


def describe_value(X_row: pd.Series, feature: str) -> str:
    v = X_row[feature]
    if isinstance(v, (float, np.floating)):
        if feature.startswith("hist_") and "_rate_" in feature or feature.startswith("p_"):
            return f"{v:.0%}"
        return f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}"
    return str(v)


def local_drivers(sv: pd.DataFrame, X: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Plain-English top drivers per row, e.g. 'Weather condition = Storm (+18 pts)'."""
    rows = []
    for idx in sv.index:
        s = sv.loc[idx]
        order = s.abs().sort_values(ascending=False).index[:top]
        parts = []
        for f in order:
            pts = s[f] * 100
            parts.append(f"{pretty(f)} = {describe_value(X.loc[idx], f)} ({'+' if pts >= 0 else '-'}{abs(pts):.0f} pts)")
        rows.append({"row": idx, "top_drivers": "; ".join(parts),
                     "driver_1": pretty(order[0]), "driver_1_pts": s[order[0]] * 100})
    return pd.DataFrame(rows).set_index("row")


def long_format(sv: pd.DataFrame, X: pd.DataFrame, record_ids: pd.Series, task: str) -> pd.DataFrame:
    long = sv.stack().rename("shap_value").reset_index()
    long.columns = ["row", "feature", "shap_value"]
    long["shap_pts"] = long.shap_value * 100
    long["feature_label"] = long.feature.map(pretty)
    long["feature_value"] = [describe_value(X.loc[r], f) for r, f in zip(long.row, long.feature)]
    long["record_id"] = long.row.map(record_ids)
    long["task"] = task
    long["feature_type"] = np.where(long.feature.map(is_temporal), "Temporal (history)", "Static (shipment)")
    return long.drop(columns="row")
