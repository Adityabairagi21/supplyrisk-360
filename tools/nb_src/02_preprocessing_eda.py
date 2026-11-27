# %% [markdown]
# # 02 · Preprocessing & Exploratory Analysis
#
# **What happens here:** typed, validated, cleaned tables per dataset are written to `data/interim/`, and
# the descriptive analysis behind the dashboards is produced.
#
# **What deliberately does *not* happen here:** scaling, encoding, imputation or resampling. Those
# steps learn parameters from data, so they live inside the model pipelines (notebook 04) and are
# fitted on the **training period only**. Doing them on the full table here would leak test-period
# statistics into training.

# %%
import numpy as np
import pandas as pd
from IPython.display import display

from supplyrisk import config, io
from supplyrisk.viz import theme as T, charts

T.apply()
FIG = config.FIGURES
pd.set_option("display.width", 200)

# %% [markdown]
# ## Cleaning and interim tables

# %%
g = io.load_global()
d_all = io.load_dataco(include_cancelled=True)
c = io.load_casra()

g.to_parquet(config.DATA_INTERIM / "global_clean.parquet", index=False)
d_all.to_parquet(config.DATA_INTERIM / "dataco_clean.parquet", index=False)
c.to_parquet(config.DATA_INTERIM / "casra_clean.parquet", index=False)

summary = pd.DataFrame([
    {"dataset": "Global (synthetic)", "unit": "shipment", "rows": len(g), "start": g.event_time.min().date(),
     "end": g.event_time.max().date(), "positive class": "disrupted", "positive rate": g.target.mean()},
    {"dataset": "DataCo", "unit": "order line (shipped)", "rows": int((~d_all.is_cancelled).sum()),
     "start": d_all.event_time.min().date(), "end": d_all.event_time.max().date(), "positive class": "late",
     "positive rate": d_all.loc[~d_all.is_cancelled, "target"].mean()},
    {"dataset": "CaSRA (simulated)", "unit": "supplier-day", "rows": len(c), "start": c.date.min().date(),
     "end": c.date.max().date(), "positive class": "high-disruption next day (defined in NB03)",
     "positive rate": np.nan},
])
display(summary)
print("DataCo cancelled order lines removed from the modelling population:", int(d_all.is_cancelled.sum()))
print("Missing values in modelling columns:")
for t, df in ((config.GLOBAL, g), (config.DATACO, d_all), (config.CASRA, c)):
    cols = list(t.categorical) + list(t.numeric)
    print(f"  {t.key}: {int(df[cols].isna().sum().sum())}")

# %% [markdown]
# Class balance: Global is **positive-majority** (≈61% disrupted) and DataCo is near-balanced (≈57% late),
# so imbalance handling is expected to matter little for those two tasks. It is still compared
# (notebook 05) because the brief requires it — and because a null result is a result.

# %% [markdown]
# ## G · What separates disrupted shipments? (descriptive, not causal)

# %%
overall = g.target.mean()
g["geo_band"] = pd.cut(g.Geopolitical_Risk_Score, [-0.01, 2, 4, 6, 8, 10], labels=["0–2", "2–4", "4–6", "6–8", "8–10"])
g["carrier_band"] = pd.cut(g.Carrier_Reliability_Score, [0.49, 0.6, 0.7, 0.8, 0.9, 1.0],
                           labels=["50–60%", "60–70%", "70–80%", "80–90%", "90–100%"])
fig, axes = T.new_figure("Weather and geopolitical risk dominate the disruption picture",
                         f"Disruption rate by driver · dashed line = overall rate {overall:.0%}",
                         source="Global Supply Chain Risk 2024–26", simulated=True, nrows=2, ncols=2, figsize=(12, 7.2),
                         hspace=0.55, wspace=0.42)
grp = g.groupby("Weather_Condition").target
charts.rate_bars(axes[0, 0], grp.mean(), grp.size(), overall=overall, highlight_top=2)
axes[0, 0].set_title("Weather condition")
grp = g.groupby("geo_band", observed=True).target
charts.rate_bars(axes[0, 1], grp.mean().sort_index(), horizontal=False, overall=overall, sort=False)
axes[0, 1].set_title("Geopolitical risk score")
grp = g.groupby("Transport_Mode").target
charts.rate_bars(axes[1, 0], grp.mean(), grp.size(), overall=overall)
axes[1, 0].set_title("Transport mode")
grp = g.groupby("carrier_band", observed=True).target
charts.rate_bars(axes[1, 1], grp.mean().sort_index(), horizontal=False, overall=overall, sort=False)
axes[1, 1].set_title("Carrier reliability score")
for ax in axes[:, 1]:
    ax.set_ylim(0, 1)
T.save(fig, FIG / "02_global_drivers.png", close=False)

# %%
num = ["Distance_km", "Weight_MT", "Fuel_Price_Index", "Geopolitical_Risk_Score", "Carrier_Reliability_Score",
       "Lead_Time_Days", "target"]
corr = g[num].corr().rename(index={"target": "Disrupted", "Lead_Time_Days": "Lead time (realised)"},
                            columns={"target": "Disrupted", "Lead_Time_Days": "Lead time (realised)"})
corr.index = [i.replace("_", " ") for i in corr.index]
corr.columns = [i.replace("_", " ") for i in corr.columns]
fig, ax = T.new_figure("Numeric drivers are almost independent of each other",
                       "Pearson correlation · realised lead time is shown for context only (it is post-outcome)",
                       source="Global Supply Chain Risk 2024–26", simulated=True, figsize=(9.5, 7))
mask = np.triu(np.ones_like(corr, dtype=bool), 1)
charts.heatmap(ax, corr.where(~mask), cmap=T.DIVERGING, fmt="{:+.2f}", center=0, cbar=True)
T.save(fig, FIG / "02_global_correlation.png", close=False)

# %% [markdown]
# The synthetic generator appears to draw features **independently** (|r| < 0.04 between inputs),
# with disruption driven mainly by weather, geopolitical risk and carrier reliability. Port, route and
# product category carry little signal (every port and category is within ±4 pts of the overall rate).

# %%
od = (g.groupby(["Origin_Port", "Destination_Port"]).target.mean().unstack())
fig, ax = T.new_figure("No origin–destination pair stands out once volume is considered",
                       "Disruption rate by route · about 70 shipments per cell on average",
                       source="Global Supply Chain Risk 2024–26", simulated=True, figsize=(11, 6.2))
charts.heatmap(ax, od, vmin=0.35, vmax=0.85, cbar=True)
ax.set_xlabel("Destination port")
ax.set_ylabel("Origin port")
T.save(fig, FIG / "02_global_route_matrix.png", close=False)
print("route volume range:", g.groupby("route").size().agg(["min", "median", "max"]).to_dict())

# %% [markdown]
# ## D · Late shipments in DataCo

# %%
d = d_all.loc[~d_all.is_cancelled]
overall_d = d.target.mean()
fig, axes = T.new_figure("Shipping mode is the dominant late-delivery signal",
                         f"Late-shipment rate · dashed line = overall {overall_d:.0%} · cancelled orders excluded",
                         source="DataCo Smart Supply Chain", nrows=1, ncols=3, figsize=(13, 4.8), wspace=0.65)
grp = d.groupby("Shipping Mode").target
charts.rate_bars(axes[0], grp.mean(), grp.size(), overall=overall_d, highlight_top=1)
axes[0].set_title("Shipping mode")
grp = d.groupby("Market").target
charts.rate_bars(axes[1], grp.mean(), grp.size(), overall=overall_d)
axes[1].set_title("Market")
grp = d.groupby("Customer Segment").target
charts.rate_bars(axes[2], grp.mean(), grp.size(), overall=overall_d)
axes[2].set_title("Customer segment")
T.save(fig, FIG / "02_dataco_drivers.png", close=False)
display(d.groupby("Shipping Mode")[["Days for shipment (scheduled)", "Days for shipping (real)", "target"]].mean().round(3))

# %% [markdown]
# First Class is scheduled for 1 day and is late ≈95% of the time; Standard Class is scheduled for 4
# days and is late ≈38% of the time. Geography and customer segment barely move the rate. A model will
# therefore beat the base rate mainly through shipping mode / scheduled days, and history features may
# add signal if lateness drifts over time within a mode.

# %%
numd = ["Days for shipment (scheduled)", "Order Item Quantity", "Order Item Product Price",
        "Order Item Discount Rate", "Sales", "target"]
corr = d[numd].corr().rename(index={"target": "Late"}, columns={"target": "Late"})
fig, ax = T.new_figure("Order economics carry no late-delivery signal",
                       "Pearson correlation between order-time numeric fields and the late flag",
                       source="DataCo Smart Supply Chain", figsize=(9, 6.4))
mask = np.triu(np.ones_like(corr, dtype=bool), 1)
charts.heatmap(ax, corr.where(~mask), cmap=T.DIVERGING, fmt="{:+.2f}", center=0, cbar=True)
T.save(fig, FIG / "02_dataco_correlation.png", close=False)

# %% [markdown]
# ## C · Supplier risk levels (SIMULATED)

# %%
order = c.groupby("supplier").high_disruption_p.mean().sort_values().index
fig, ax = T.new_figure("Suppliers differ in their typical risk level",
                       "Daily high-disruption score per supplier, Jan–Mar 2025 · box = interquartile range, dot = mean",
                       source="CaSRA supplier dataset", simulated=True, figsize=(11, 5))
data = [c.loc[c.supplier == s, "high_disruption_p"] for s in order]
bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                medianprops=dict(color=T.TEXT, lw=1.2), whiskerprops=dict(color=T.MUTED),
                capprops=dict(color=T.MUTED), boxprops=dict(facecolor=T.RAISED, edgecolor=T.ACCENT2))
rng = np.random.default_rng(0)
for i, vals in enumerate(data, start=1):
    ax.scatter(vals, i + rng.uniform(-0.18, 0.18, len(vals)), s=6, color=T.ACCENT, alpha=0.45, linewidths=0)
    ax.scatter(vals.mean(), i, s=30, color=T.TEXT, zorder=5)
ax.set_yticks(range(1, len(order) + 1), order)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
T.style_axis(ax, grid="x")
ax.set_xlabel("High-disruption score")
T.save(fig, FIG / "02_casra_supplier_levels.png", close=False)
