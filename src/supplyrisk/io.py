"""Dataset loaders with schema assertions.

Each loader returns the raw columns plus three standard columns:
  event_time  – when the prediction would be made (dispatch / order / end of day)
  known_time  – when the outcome became observable (used for leakage-safe history)
  target      – binary label (1 = disruption / late / high-disruption)
"""
from __future__ import annotations

import pandas as pd

from . import config


class SchemaError(RuntimeError):
    pass


def _require(df: pd.DataFrame, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing expected columns {missing}. "
                          f"Check the file at the configured path.")


def _check_file(task):
    if not task.raw_path.exists():
        raise FileNotFoundError(
            f"{task.dataset}: file not found at {task.raw_path}. See README > Data acquisition.")


GLOBAL_COLUMNS = ["Shipment_ID", "Date", "Origin_Port", "Destination_Port", "Transport_Mode",
                  "Product_Category", "Distance_km", "Weight_MT", "Fuel_Price_Index",
                  "Geopolitical_Risk_Score", "Weather_Condition", "Carrier_Reliability_Score",
                  "Lead_Time_Days", "Disruption_Occurred"]

CASRA_COLUMNS = ["date", "supplier", "kg_score", "Em_Score", "twitter_alert", "weather_risk",
                 "economic_risk", "geo_risk", "tech_risk", "downtime_hours", "high_disruption_p"]


def load_raw(task_key: str) -> pd.DataFrame:
    task = config.TASKS[task_key]
    _check_file(task)
    if task_key == "dataco":
        return pd.read_csv(task.raw_path, encoding="latin-1")
    return pd.read_csv(task.raw_path)


def load_global() -> pd.DataFrame:
    df = load_raw("global")
    _require(df, GLOBAL_COLUMNS, "Global")
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    if df["Shipment_ID"].duplicated().any():
        raise SchemaError("Global: duplicate Shipment_ID values")
    df["event_time"] = df["Date"]
    df["known_time"] = df["Date"] + pd.to_timedelta(df["Lead_Time_Days"], unit="D")
    df["target"] = df["Disruption_Occurred"].astype(int)
    df["route"] = df["Origin_Port"] + " → " + df["Destination_Port"]
    return df.sort_values(["event_time", "Shipment_ID"]).reset_index(drop=True)


def load_dataco(include_cancelled: bool = False) -> pd.DataFrame:
    df = load_raw("dataco")
    t = config.DATACO
    _require(df, [t.target, t.event_time, "shipping date (DateOrders)", "Delivery Status",
                  *t.categorical, *t.numeric], "DataCo")
    df["event_time"] = pd.to_datetime(df[t.event_time], format="%m/%d/%Y %H:%M")
    df["known_time"] = pd.to_datetime(df["shipping date (DateOrders)"], format="%m/%d/%Y %H:%M")
    df["target"] = df[t.target].astype(int)
    df["is_cancelled"] = df["Delivery Status"].eq("Shipping canceled")
    if not include_cancelled:
        df = df.loc[~df["is_cancelled"]].copy()
    return df.sort_values(["event_time", "Order Item Id"]).reset_index(drop=True)


def load_casra() -> pd.DataFrame:
    """Daily supplier log. NOTE: the source is SIMULATED (60 days x 10 suppliers)."""
    df = load_raw("casra")
    _require(df, CASRA_COLUMNS, "CaSRA")
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    if df.duplicated(["supplier", "date"]).any():
        raise SchemaError("CaSRA: duplicate supplier-day rows")
    df["is_simulated"] = True
    return df.sort_values(["supplier", "date"]).reset_index(drop=True)
