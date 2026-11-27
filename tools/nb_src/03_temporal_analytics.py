# %% [markdown]
# # 03 · Temporal Risk Analytics & Leakage-Safe History Features
#
# Two jobs:
# 1. **Descriptive temporal analytics** for the dashboards: monthly trend, 7- and 30-day rolling rates,
#    quarter-over-quarter and weekday patterns.
# 2. **Predictive history features** for the models — built so that a shipment's features use only
#    outcomes that were **already known** when that shipment was dispatched.
#
# ### The knowledge-cutoff rule
# A naive rolling feature ("disruption rate of this route over the previous 30 days by dispatch date")
# counts shipments that were dispatched earlier but **still in transit**: their outcome did not exist yet.
# Here an earlier shipment *j* contributes to the features of shipment *i* only if
# `known_time_j < event_time_i`, where `known_time = dispatch date + realised lead time` (Global) or the
# actual shipping timestamp (DataCo). Sparse groups are shrunk toward the network rate
# (empirical-Bayes, strength = 10 outcomes).

# %%
import json
import numpy as np
import pandas as pd
from IPython.display import display

from supplyrisk import config, features, split, temporal
from supplyrisk.viz import theme as T, charts

T.apply()
FIG, RES = config.FIGURES, config.RESULTS
g = pd.read_parquet(config.DATA_INTERIM / "global_clean.parquet")
d_all = pd.read_parquet(config.DATA_INTERIM / "dataco_clean.parquet")
d = d_all.loc[~d_all.is_cancelled].reset_index(drop=True)
c = pd.read_parquet(config.DATA_INTERIM / "casra_clean.parquet")

# %% [markdown]
# ## How much would a naive rolling window leak?

# %%
def naive_vs_known(df, window_days=30):
    """Share of outcomes inside a naive dispatch-date window that were not yet known."""
    ev = df.event_time.to_numpy("datetime64[ns]")
    kn = df.known_time.to_numpy("datetime64[ns]")
    order = np.argsort(ev)
    ev_s, kn_s = ev[order], kn[order]
    w = np.timedelta64(window_days, "D")
    rng = np.random.default_rng(0)
    sample = rng.choice(len(df), size=min(3000, len(df)), replace=False)
    naive_n, unknown_n = 0, 0
    for i in sample:
        t = ev[i]
        lo, hi = np.searchsorted(ev_s, t - w), np.searchsorted(ev_s, t)
        naive_n += hi - lo
        unknown_n += int((kn_s[lo:hi] >= t).sum())
    return unknown_n / max(naive_n, 1)

leak = {"Global": naive_vs_known(g), "DataCo": naive_vs_known(d)}
for k, v in leak.items():
    print(f"{k}: {v:.1%} of outcomes in a naive 30-day window were still unknown at prediction time")

# %% [markdown]
# Those outcomes would be **future information**. The knowledge-cutoff features below exclude them.
#
# ## Build feature tables and chronological splits

# %%
splits = {}
for key, raw in (("global", g), ("dataco", d), ("casra", c)):
    td = features.BUILDERS[key](raw.copy())
    sp = split.chronological_split(td.frame)
    extra = {}
    if key == "casra":
        extra["high_threshold"] = features.casra_label(td.frame, sp.train)
        print(f"CaSRA high-disruption threshold (training 75th percentile): {extra['high_threshold']:.4f}")
    features.save_processed(td, sp, extra)
    splits[key] = (td, sp)
    s = sp.summary(td.frame)
    print(f"\n{config.TASKS[key].dataset}\n  purged rows (outcome unknown at next split start): {s.attrs['purged']}")
    display(s)
    print(f"  features: {len(td.categorical)} categorical, {len(td.baseline_numeric)} baseline numeric, "
          f"{len(td.temporal_numeric)} temporal")

# %% [markdown]
# **Verification** — every history value must be reproducible from outcomes known strictly before the
# event. The check below recomputes one feature by brute force for random rows.

# %%
td, sp = splits["global"]
f = td.frame
rng = np.random.default_rng(1)
max_err = 0.0
for i in rng.choice(len(f), 200, replace=False):
    t, mode = f.event_time[i], f.Transport_Mode[i]
    past = f[(f.known_time < t) & (f.known_time >= t - pd.Timedelta(days=30))]
    prior = (past.target.sum() + 10 * 0.5) / (len(past) + 10)
    grp = past[past.Transport_Mode == mode]
    expected = (grp.target.sum() + 10 * prior) / (len(grp) + 10)
    max_err = max(max_err, abs(expected - f.hist_mode_rate_30d[i]))
print(f"max |brute force − feature| over 200 rows: {max_err:.2e}")
assert max_err < 1e-9

# %% [markdown]
# ## G · Temporal patterns (Global, synthetic)

# %%
daily = temporal.daily_rolling_rate(g, windows=(7, 30), min_count=20)
daily.to_csv(RES / "global_daily_rolling.csv", index=False)
fig, ax = T.new_figure("Network disruption rate holds near 61% with no sustained drift",
                       "Daily rate with trailing 7- and 30-day rates · rolling values shown only when the window holds ≥ 20 shipments",
                       source="Global Supply Chain Risk 2024–26", simulated=True, figsize=(12, 4.8))
charts.trend(ax, daily.date, {"Daily": daily.rate, "7-day rolling": daily.roll7_rate, "30-day rolling": daily.roll30_rate})
ax.set_ylim(0, 1.05)
T.save(fig, FIG / "03_global_rolling.png", close=False)
print("7-day windows valid:", f"{daily.roll7_rate.notna().mean():.0%}", "| 30-day windows valid:", f"{daily.roll30_rate.notna().mean():.0%}")

# %%
g["quarter"] = g.event_time.dt.to_period("Q").astype(str)
g["weekday"] = g.event_time.dt.day_name().str[:3]
q = g.groupby("quarter").target.agg(["mean", "size"])
q["qoq_change_pts"] = q["mean"].diff() * 100
display(q.round(3))
wk = g.groupby("weekday").target.mean().reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
mm = g.groupby(["weekday", "Transport_Mode"]).target.mean().unstack().reindex(wk.index)

fig, axes = T.new_figure("Quarter and weekday patterns are flat",
                         "Disruption rate by quarter (bars) and weekday × mode (heat-map) · differences are within sampling noise",
                         source="Global Supply Chain Risk 2024–26", simulated=True, ncols=2, figsize=(13, 4.8),
                         width_ratios=[1.3, 1], wspace=0.25)
charts.rate_bars(axes[0], q["mean"], horizontal=False, overall=g.target.mean(), sort=False)
axes[0].set_ylim(0, 1)
axes[0].set_title("Quarter")
charts.heatmap(axes[1], mm.T, vmin=0.45, vmax=0.75)
axes[1].set_title("Weekday × transport mode")
T.save(fig, FIG / "03_global_quarter_weekday.png", close=False)
se = np.sqrt(0.61 * 0.39 / q["size"].mean())
print(f"typical quarterly standard error: ±{se*100:.1f} pts")

# %% [markdown]
# ## D · Temporal patterns (DataCo)

# %%
daily_d = temporal.daily_rolling_rate(d, windows=(7, 30), min_count=200)
daily_d.to_csv(RES / "dataco_daily_rolling.csv", index=False)
monthly_d = d.groupby(d.event_time.dt.to_period("M").dt.to_timestamp()).target.agg(["mean", "size"])
fig, ax = T.new_figure("Late-shipment rate is stable across three years",
                       "DataCo daily late rate with trailing 7- and 30-day rates · cancelled orders excluded",
                       source="DataCo Smart Supply Chain", figsize=(12, 4.8))
charts.trend(ax, daily_d.date, {"Daily": daily_d.rate, "7-day rolling": daily_d.roll7_rate,
                                "30-day rolling": daily_d.roll30_rate})
ax.set_ylim(0.3, 0.8)
T.save(fig, FIG / "03_dataco_rolling.png", close=False)

mode_daily = temporal.daily_rolling_rate(d, by="Shipping Mode", windows=(30,), min_count=100)
mode_daily.to_csv(RES / "dataco_daily_rolling_by_mode.csv", index=False)
fig, ax = T.new_figure("Each shipping mode keeps its own late-rate level",
                       "Trailing 30-day late rate by shipping mode",
                       source="DataCo Smart Supply Chain", figsize=(12, 4.8))
for i, (m, part) in enumerate(mode_daily.groupby("Shipping Mode")):
    ax.plot(part.date, part.roll30_rate, color=T.CATEGORICAL[i], lw=1.8, label=m)
T.style_axis(ax, percent_y=True)
ax.legend(loc="upper left", ncols=4, bbox_to_anchor=(0, 1.12))
ax.set_ylim(0, 1.05)
T.save(fig, FIG / "03_dataco_mode_rolling.png", close=False)

dq = d.groupby(d.event_time.dt.to_period("Q").astype(str)).target.agg(["mean", "size"])
dq["qoq_change_pts"] = dq["mean"].diff() * 100
display(dq.round(3))

# %% [markdown]
# ## C · Supplier network trend (CaSRA, simulated)

# %%
net = c.groupby("date").high_disruption_p.mean()
fig, ax = T.new_figure("Average supplier risk score, January–March 2025",
                       "Mean daily high-disruption score across 10 suppliers, with trailing 7-day mean",
                       source="CaSRA supplier dataset", simulated=True, figsize=(12, 4.4))
charts.trend(ax, net.index, {"Daily mean": net, "7-day mean": net.rolling(7, min_periods=7).mean()},
             date_fmt="%d %b")
ax.set_ylim(0.4, 0.95)
T.save(fig, FIG / "03_casra_network_trend.png", close=False)

# %% [markdown]
# ## Do history features carry signal on the training period?
# A first look (training rows only): the correlation between each history feature and the outcome.
# Notebook 05 gives the definitive answer by comparing baseline and temporal models on test data.

# %%
rows = []
for key, (td, sp) in splits.items():
    tr = td.frame.loc[sp.train]
    for col in td.temporal_numeric:
        if "_n_" in col:
            continue
        rows.append({"task": key, "feature": col, "corr_with_target": tr[col].corr(tr["target"])})
sig = pd.DataFrame(rows).sort_values(["task", "corr_with_target"], ascending=[True, False])
display(sig.groupby("task").head(5).round(3))
sig.to_csv(RES / "temporal_feature_signal_train.csv", index=False)
with open(RES / "naive_window_leakage.json", "w") as fh:
    json.dump(leak, fh, indent=2)
