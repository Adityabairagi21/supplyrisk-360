"""Leakage-safe temporal features and descriptive rolling analytics.

The key idea: a past shipment's outcome may only be used once it was KNOWN.
A plain `groupby().shift(1).rolling()` on event dates silently uses outcomes of
shipments that were still in transit at prediction time. Here every historical
outcome j is admitted for a query at time t only if  known_time_j < t.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

NEUTRAL_PRIOR = 0.5


def _window_counts(known: np.ndarray, label: np.ndarray, query: np.ndarray, window: np.timedelta64):
    """For each query time t: (n, k) over outcomes with t-window <= known_time < t."""
    order = np.argsort(known, kind="stable")
    ks = known[order]
    cs = np.concatenate([[0], np.cumsum(label[order])])
    hi = np.searchsorted(ks, query, side="left")          # strictly earlier than t
    lo = np.searchsorted(ks, query - window, side="left")
    n = hi - lo
    k = cs[hi] - cs[lo]
    return n, k


def known_outcome_features(df: pd.DataFrame, groups: dict[str, Sequence[str] | None],
                           windows_days: Sequence[int], *, event_col="event_time",
                           known_col="known_time", target_col="target",
                           prior_strength: float = 10.0) -> pd.DataFrame:
    """Historical disruption rates per group, using only outcomes known before each event.

    groups: {"mode": ["Transport_Mode"], "all": None, ...}. Rates for groups are smoothed
    toward the overall known rate over the same window (empirical-Bayes shrinkage), so
    sparse groups don't produce noisy 0%/100% values.
    Returns a DataFrame aligned to df.index with columns hist_<name>_rate_<W>d / _n_<W>d.
    """
    ev = df[event_col].to_numpy("datetime64[ns]")
    kn = df[known_col].to_numpy("datetime64[ns]")
    y = df[target_col].to_numpy(dtype=float)
    out = pd.DataFrame(index=df.index)
    for w in windows_days:
        win = np.timedelta64(int(w * 24 * 3600), "s").astype("timedelta64[ns]")
        n_all, k_all = _window_counts(kn, y, ev, win)
        # overall known rate, itself shrunk toward 0.5 so warm-up days aren't 0% / 100%
        denom = n_all + prior_strength
        prior = np.where(denom > 0, (k_all + prior_strength * NEUTRAL_PRIOR) / np.maximum(denom, 1e-12), NEUTRAL_PRIOR)
        for name, cols in groups.items():
            if cols is None:
                out[f"hist_{name}_rate_{w}d"] = prior
                out[f"hist_{name}_n_{w}d"] = n_all
                continue
            n = np.zeros(len(df))
            k = np.zeros(len(df))
            for _, idx in df.groupby(list(cols), sort=False, observed=True).indices.items():
                gn, gk = _window_counts(kn[idx], y[idx], ev[idx], win)
                n[idx], k[idx] = gn, gk
            d = n + prior_strength
            out[f"hist_{name}_rate_{w}d"] = np.where(d > 0, (k + prior_strength * prior) / np.maximum(d, 1e-12), prior)
            out[f"hist_{name}_n_{w}d"] = n
    return out


def calendar_features(ts: pd.Series, hour: bool = False) -> pd.DataFrame:
    out = pd.DataFrame({"cal_weekday": ts.dt.weekday, "cal_month": ts.dt.month}, index=ts.index)
    if hour:
        out["cal_hour"] = ts.dt.hour
    return out


def daily_rolling_rate(df: pd.DataFrame, *, time_col="event_time", target_col="target",
                       by: str | None = None, windows=(7, 30), min_count: int = 20) -> pd.DataFrame:
    """Descriptive daily disruption rate + trailing rolling rates (sum-of-events / sum-of-volume).

    Rolling values are set to NaN where the window holds fewer than `min_count` events, so the
    dashboard never shows a rate computed from a handful of shipments.
    """
    keys = [pd.Grouper(key=time_col, freq="D")] + ([by] if by else [])
    daily = (df.groupby(keys, observed=True)[target_col].agg(events="sum", volume="size")
             .reset_index().rename(columns={time_col: "date"}))
    frames = []
    for g, part in (daily.groupby(by, observed=True) if by else [(None, daily)]):
        part = part.set_index("date").asfreq("D")
        part[["events", "volume"]] = part[["events", "volume"]].fillna(0)
        if by:
            part[by] = g
        part["rate"] = part["events"] / part["volume"].replace(0, np.nan)
        for w in windows:
            ev = part["events"].rolling(w, min_periods=w).sum()
            vol = part["volume"].rolling(w, min_periods=w).sum()
            part[f"roll{w}_rate"] = np.where(vol >= min_count, ev / vol.replace(0, np.nan), np.nan)
            part[f"roll{w}_volume"] = vol
        frames.append(part.reset_index())
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- CaSRA
CASRA_INDICATORS = ["twitter_alert", "weather_risk", "economic_risk", "geo_risk", "tech_risk"]


def casra_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Supplier-day rows with features known at END of day t and p on day t+1.

    The label threshold is applied later (split-aware) so it is fitted on training days only.
    """
    df = df.sort_values(["supplier", "date"]).copy()
    g = df.groupby("supplier", sort=False)
    df["p_today"] = df["high_disruption_p"]
    df["p_lag1"] = g["high_disruption_p"].shift(1)
    df["p_lag2"] = g["high_disruption_p"].shift(2)
    df["p_roll3"] = g["high_disruption_p"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["p_roll7"] = g["high_disruption_p"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["p_expanding"] = g["high_disruption_p"].transform(lambda s: s.expanding().mean())
    df["downtime_roll7"] = g["downtime_hours"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["alerts_today"] = df[CASRA_INDICATORS].sum(axis=1)
    df["alerts_roll7"] = g["alerts_today"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["p_next"] = g["high_disruption_p"].shift(-1)
    df["event_time"] = df["date"]
    df["known_time"] = df["date"] + pd.Timedelta(days=1)  # outcome (p_{t+1}) known end of t+1
    df = df.dropna(subset=["p_next"]).reset_index(drop=True)
    # First days have no lag history: fill with the expanding mean, which only uses days <= t.
    for c in ("p_lag1", "p_lag2"):
        df[c] = df[c].fillna(df["p_expanding"])
    return df


CASRA_TEMPORAL = ["p_today", "p_lag1", "p_lag2", "p_roll3", "p_roll7", "p_expanding",
                  "downtime_roll7", "alerts_roll7"]
