"""Supplier-level temporal risk analytics on the CaSRA dataset (SIMULATED)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .temporal import CASRA_INDICATORS

INDICATOR_LABELS = {"twitter_alert": "Social-media alert", "weather_risk": "Weather",
                    "economic_risk": "Economic", "geo_risk": "Geopolitical", "tech_risk": "Technology"}


def tier_from_score(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), "Low", dtype=object)
    out[p >= config.RISK_TIERS["Medium"][0]] = "Medium"
    out[p >= config.RISK_TIERS["High"][0]] = "High"
    return out


def daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["supplier", "date"]).copy()
    g = df.groupby("supplier")["high_disruption_p"]
    df["p_roll7"] = g.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["alerts"] = df[CASRA_INDICATORS].sum(axis=1)
    df["risk_tier"] = tier_from_score(df["high_disruption_p"])
    return df


def supplier_summary(df: pd.DataFrame, high_threshold: float, recent_days: int = 14) -> pd.DataFrame:
    """One row per supplier: level, volatility, alert exposure, downtime and recent trend.

    trend_delta = mean score over the last `recent_days` minus the previous `recent_days`;
    'Increasing' if > +0.03, 'Decreasing' if < -0.03 (a descriptive flag, not a forecast).
    """
    end = df["date"].max()
    recent = df[df.date > end - pd.Timedelta(days=recent_days)]
    prior = df[(df.date <= end - pd.Timedelta(days=recent_days)) &
               (df.date > end - pd.Timedelta(days=2 * recent_days))]
    agg = df.groupby("supplier").agg(
        mean_risk=("high_disruption_p", "mean"), volatility=("high_disruption_p", "std"),
        peak_risk=("high_disruption_p", "max"),
        high_days_share=("high_disruption_p", lambda s: (s >= high_threshold).mean()),
        mean_downtime_h=("downtime_hours", "mean"), total_downtime_h=("downtime_hours", "sum"),
        days=("date", "size"),
        **{f"{c}_days": (c, "sum") for c in CASRA_INDICATORS},
    )
    agg["alert_days_total"] = agg[[f"{c}_days" for c in CASRA_INDICATORS]].sum(axis=1)
    agg["recent_mean_risk"] = recent.groupby("supplier")["high_disruption_p"].mean()
    agg["prior_mean_risk"] = prior.groupby("supplier")["high_disruption_p"].mean()
    agg["trend_delta"] = agg.recent_mean_risk - agg.prior_mean_risk
    agg["trend"] = np.select([agg.trend_delta > 0.03, agg.trend_delta < -0.03],
                             ["Increasing", "Decreasing"], "Stable")
    agg["risk_tier"] = tier_from_score(agg.mean_risk)
    agg = agg.sort_values("mean_risk", ascending=False)
    agg["risk_rank"] = np.arange(1, len(agg) + 1)
    agg["is_simulated"] = True
    return agg.reset_index()


def indicator_long(df: pd.DataFrame) -> pd.DataFrame:
    long = df.melt(id_vars=["date", "supplier", "high_disruption_p", "downtime_hours"],
                   value_vars=CASRA_INDICATORS, var_name="indicator", value_name="active")
    long["indicator_label"] = long.indicator.map(INDICATOR_LABELS)
    return long


def indicator_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Mean risk score on days with vs without each alert (descriptive association only)."""
    rows = []
    for c in CASRA_INDICATORS:
        on = df.loc[df[c] == 1, "high_disruption_p"]
        off = df.loc[df[c] == 0, "high_disruption_p"]
        rows.append({"indicator": c, "indicator_label": INDICATOR_LABELS[c], "days_active": int(len(on)),
                     "mean_risk_when_active": on.mean(), "mean_risk_when_inactive": off.mean(),
                     "difference": on.mean() - off.mean()})
    return pd.DataFrame(rows).sort_values("difference", ascending=False)


def formula_diagnostic(df: pd.DataFrame) -> dict:
    """Show that high_disruption_p is (almost) a logistic formula of its own row."""
    cols = ["kg_score", "Em_Score", *CASRA_INDICATORS, "downtime_hours"]
    X = np.column_stack([df[cols].to_numpy(float), np.ones(len(df))])
    p = df["high_disruption_p"].clip(1e-6, 1 - 1e-6).to_numpy()
    y = np.log(p / (1 - p))
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    ac = df.sort_values("date").groupby("supplier")["high_disruption_p"].apply(lambda s: s.autocorr(1))
    return {"logit_r2": float(r2), "coefficients": dict(zip(cols + ["intercept"], coef.round(4))),
            "lag1_autocorr_by_supplier": ac.round(3).to_dict(), "lag1_autocorr_mean": float(ac.mean())}
