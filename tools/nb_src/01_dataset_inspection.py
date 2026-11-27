# %% [markdown]
# # 01 · Dataset Inspection
# **SupplyRisk 360 — Early Supply Chain Disruption Intelligence**
#
# Before any modelling, this notebook inspects the three datasets as delivered, assigns every column a
# role (feature, target, timestamp, excluded, analytics-only) and records the **evidence** for every
# leakage exclusion. Nothing is modelled here.
#
# | # | Dataset | Prediction task | Rows (raw) | Real or simulated |
# |---|---|---|---|---|
# | G | Global Supply Chain Risk & Logistics (2024–2026), Kaggle `nudratabbas` | Will a shipment be disrupted? | 5,000 | **Synthetic** (published as such) |
# | D | DataCo Smart Supply Chain, Mendeley Data `10.17632/8gx2fvg2k6` (CC BY 4.0) | Will an order ship late? | 180,519 | Real-world style company extract |
# | C | CaSRA Supplier Disruption Prediction (Rahman & Rahman, GitHub / IEEE DataPort) | Will a supplier be high-disruption tomorrow? | 600 | **Simulated** |
#
# The three tasks are kept **separate** throughout the project: different populations, targets and
# time periods. They are never merged and their metrics are never compared as if they were one task.

# %%
import json
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from supplyrisk import config, io, schema, supplier
from supplyrisk.viz import theme as T, charts

T.apply()
pd.set_option("display.max_columns", 60, "display.width", 200, "display.max_colwidth", 90)
FIG = config.FIGURES

# %% [markdown]
# ## G · Global Supply Chain Risk & Logistics

# %%
g_raw = io.load_raw("global")
print(f"shape: {g_raw.shape}")
display(g_raw.head())
display(schema.profile(g_raw))
for issue in schema.quality_issues(g_raw, "Global"):
    print("•", issue)

# %%
g = io.load_global()
print("date range:", g.Date.min().date(), "→", g.Date.max().date(), f"({g.Date.nunique()} distinct days)")
print("shipments per day: median", g.groupby("Date").size().median())
print("disruption rate:", round(g.target.mean(), 4))
print("routes:", g.route.nunique(), "| identical origin & destination:", int((g.Origin_Port == g.Destination_Port).sum()))
display(schema.column_roles(config.GLOBAL, g_raw.columns))

# %% [markdown]
# ### Leakage evidence · `Lead_Time_Days` is a realised (post-outcome) lead time
# If lead time were the *planned* lead time it would depend on distance and mode, not on whether
# the shipment was later disrupted. Normalised per 1,000 km, disrupted shipments take 1.8–2.4× longer in
# **every** transport mode — the field records what happened, so it cannot be a predictor.
# It is still useful: `Date + Lead_Time_Days` tells us **when each outcome became known**, which the
# temporal features use to avoid peeking at shipments still in transit.

# %%
g["lead_per_1000km"] = g.Lead_Time_Days / g.Distance_km * 1000
lt = g.groupby(["Transport_Mode", "target"]).lead_per_1000km.median().unstack()
lt.columns = ["Not disrupted", "Disrupted"]
lt["ratio"] = lt["Disrupted"] / lt["Not disrupted"]
display(lt.round(3))

fig, ax = T.new_figure("Lead time is measured after the outcome",
                       "Median lead time per 1,000 km by transport mode · disrupted shipments take 1.8–2.4x longer in every mode",
                       source="Global Supply Chain Risk 2024–26", simulated=True, figsize=(11, 4.6))
x = np.arange(len(lt))
b1 = ax.bar(x - 0.18, lt["Not disrupted"], 0.34, color=T.ACCENT2, label="Not disrupted")
b2 = ax.bar(x + 0.18, lt["Disrupted"], 0.34, color=T.ACCENT, label="Disrupted")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
for i, r in enumerate(lt.ratio):
    ax.text(i, lt.iloc[i, :2].max() + 0.45, f"×{r:.1f}", ha="center", color=T.TEXT, fontweight="semibold")
ax.set_xticks(x, lt.index)
ax.set_ylabel("Days per 1,000 km (median)")
ax.set_ylim(0, lt[["Not disrupted", "Disrupted"]].max().max() * 1.35)
T.style_axis(ax)
ax.legend(loc="upper left", ncols=2)
T.save(fig, FIG / "01_global_leadtime_leakage.png", close=False)

# %% [markdown]
# ### Deterministic rule in the synthetic data · Hurricane ⇒ disrupted
# The publisher does not document *when* `Weather_Condition` is observed. We treat it as the
# condition forecast at dispatch (a stated assumption) and report a sensitivity analysis without it in
# notebook 05.

# %%
display(pd.crosstab(g.Weather_Condition, g.target, margins=True).rename(columns={0: "not disrupted", 1: "disrupted"}))

# %% [markdown]
# ## D · DataCo Smart Supply Chain

# %%
d_raw = io.load_raw("dataco")
print(f"shape: {d_raw.shape}")
prof = schema.profile(d_raw)
display(prof)
for issue in schema.quality_issues(d_raw, "DataCo"):
    print("•", issue)
desc = pd.read_csv(config.DATA_RAW / "dataco" / "DescriptionDataCoSupplyChain.csv", encoding="latin-1")
display(desc.head(10))

# %% [markdown]
# ### Leakage evidence · the label is a deterministic function of post-outcome fields

# %%
od = pd.to_datetime(d_raw["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
sd = pd.to_datetime(d_raw["shipping date (DateOrders)"], format="%m/%d/%Y %H:%M")
real, sched, y = d_raw["Days for shipping (real)"], d_raw["Days for shipment (scheduled)"], d_raw["Late_delivery_risk"]
print("label == (real days > scheduled days):", f"{((real > sched).astype(int) == y).mean():.2%}")
print("shipping date − order date == real days:", f"{((sd - od).dt.days == real).mean():.2%}")
display(pd.crosstab(d_raw["Delivery Status"], y).rename(columns={0: "on time (0)", 1: "late (1)"}))
display(pd.crosstab(d_raw["Order Status"], y).rename(columns={0: "on time (0)", 1: "late (1)"}))

# %% [markdown]
# * `Delivery Status` determines the label exactly; `Days for shipping (real)` and `shipping date`
#   are the quantities the label is computed from. All three are **excluded**.
# * `CANCELED` and `SUSPECTED_FRAUD` orders are always labelled 0, so `Order Status` (the current
#   state of the order) leaks the outcome and is excluded.
# * **Cancelled shipments** (`Delivery Status = Shipping canceled`) never shipped; "late" is undefined
#   for them. They are removed from the modelling population (and shown separately in dashboards).
# * Profit fields are realised accounting outcomes, and `Sales per customer` aggregates the customer's
#   whole history (including future orders) — both excluded.

# %%
monthly = d_raw.assign(month=od.dt.to_period("M").dt.to_timestamp()).groupby("month").agg(
    orders=("Order Id", "nunique"), items=("Order Item Id", "size"), late_rate=("Late_delivery_risk", "mean"))
fig, axes = T.new_figure("DataCo volume halves from October 2017",
                         "Order lines per month and late-shipment rate · the test period is a genuine distribution shift",
                         source="DataCo Smart Supply Chain", ncols=1, nrows=2, figsize=(11, 6.2), sharex=True,
                         height_ratios=[1.3, 1])
axes[0].bar(monthly.index, monthly["items"], width=22, color=T.ACCENT)
T.style_axis(axes[0])
axes[0].set_ylabel("Order lines")
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
charts.trend(axes[1], monthly.index, {"Late-shipment rate": monthly.late_rate}, colors=[T.ACCENT2], widths=[2])
axes[1].set_ylim(0.4, 0.7)
T.save(fig, FIG / "01_dataco_volume_shift.png", close=False)
print("categories per quarter:")
print(d_raw.assign(q=od.dt.to_period("Q")).groupby("q")["Category Name"].nunique().to_string())

# %%
display(schema.column_roles(config.DATACO, d_raw.columns))

# %% [markdown]
# ## C · CaSRA Supplier Disruption (SIMULATED)

# %%
c = io.load_casra()
print(f"shape: {c.shape} · suppliers: {c.supplier.nunique()} · days: {c.date.nunique()} "
      f"({c.date.min().date()} → {c.date.max().date()})")
display(schema.profile(c.drop(columns="is_simulated")))
for issue in schema.quality_issues(c, "CaSRA"):
    print("•", issue)

# %% [markdown]
# ### Leakage evidence · `high_disruption_p` is a formula of its own row
# The README states the score is "calculated using a logistic regression equation". Regressing
# `logit(high_disruption_p)` on the same-row inputs confirms it: R² ≈ 0.999. Predicting the
# same-day score from the same-day inputs would only re-discover the publisher's formula.
#
# The project therefore frames a **forecasting** task: *using everything known at the end of day t,
# will the supplier be in a high-disruption state on day t+1?* The dataset ships no binary label, so
# "high" is defined as `high_disruption_p` ≥ the **training-period 75th percentile** (fitted on training
# days only, in notebook 03).

# %%
diag = supplier.formula_diagnostic(c)
print(f"logit R² of same-row formula: {diag['logit_r2']:.4f}")
print("coefficients:", diag["coefficients"])
print(f"mean lag-1 autocorrelation of the score: {diag['lag1_autocorr_mean']:.3f}")
print(diag["lag1_autocorr_by_supplier"])
with open(config.RESULTS / "casra_formula_diagnostic.json", "w") as f:
    json.dump(diag, f, indent=2)

# %% [markdown]
# Day-to-day autocorrelation is close to zero for every supplier, so yesterday's score says little
# about tomorrow's beyond each supplier's **typical level**. We should therefore expect modest
# forecasting performance — and report it as such.

# %%
display(schema.column_roles(config.CASRA, c.columns))

# %% [markdown]
# ## Outputs · leakage audit and data dictionary

# %%
(config.DOCS / "leakage_audit.md").write_text(schema.leakage_markdown(), encoding="utf-8")
dictionary = pd.concat([
    schema.column_roles(config.GLOBAL, g_raw.columns).assign(dataset="Global"),
    schema.column_roles(config.DATACO, d_raw.columns).assign(dataset="DataCo"),
    schema.column_roles(config.CASRA, c.columns).assign(dataset="CaSRA (simulated)"),
])
dictionary.to_csv(config.DOCS / "data_dictionary.csv", index=False)
print(dictionary.groupby(["dataset", "role"]).size().to_string())
display(Markdown(schema.leakage_markdown()))
