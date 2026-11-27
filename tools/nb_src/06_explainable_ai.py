# %% [markdown]
# # 06 · Explainable AI (SHAP)
#
# **Which model is explained?** Each task's **XGBoost** pipeline (its best configuration on validation).
# Exact TreeSHAP with interventional perturbation and *probability* output lets every contribution be
# read in **percentage points of disruption probability** — the unit an executive can use. One-hot
# columns are summed back to their original field so "Weather condition" appears once, not five times.
# Where XGBoost is not the selected model for a task, notebook 05 shows how close it is.
#
# > **SHAP explains how the model uses each input — not what causes disruptions.** A large SHAP value
# > means the model relies on that field; it does not prove that changing the field would change the
# > outcome, and in synthetic data it reflects the generator's rules.

# %%
import joblib
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from supplyrisk import config, explain, features
from supplyrisk.viz import theme as T, charts

T.apply()
FIG, RES = config.FIGURES, config.RESULTS
SRC = {"global": "Global Supply Chain Risk 2024–26", "dataco": "DataCo Smart Supply Chain",
       "casra": "CaSRA supplier dataset"}
ID_COL = {"global": "Shipment_ID", "dataco": "Order Item Id", "casra": None}
N_EXPLAIN = {"global": None, "dataco": 3000, "casra": None}   # None = whole test period
UNIT = {"global": "shipment", "dataco": "order line", "casra": "supplier-day"}

# %%
store = {}
for key in config.TASKS:
    td, sp, meta = features.load_processed(key)
    art = joblib.load(config.MODELS / f"{key}_xgboost.joblib")
    cat, num = art["categorical"], art["numeric"]
    test = td.frame.loc[sp.test]
    if N_EXPLAIN[key] and len(test) > N_EXPLAIN[key]:
        test = test.sample(N_EXPLAIN[key], random_state=config.SEED)
    X_bg = td.frame.loc[sp.train, cat + num]
    X = test[cat + num]
    sv, base, proba = explain.shap_values(art["pipeline"], X_bg, X, cat, num)
    err = np.abs(base + sv.sum(axis=1).to_numpy() - proba).max()
    if key == "casra":
        ids = test["supplier"] + " · " + test["date"].dt.strftime("%Y-%m-%d")
    else:
        ids = test[ID_COL[key]].astype(str)
    store[key] = dict(td=td, test=test, X=X, sv=sv, base=base, proba=proba, ids=ids, art=art)
    print(f"{key}: explained {len(X):,} test rows with XGBoost ({art['feature_set']}, {art['strategy']}) · "
          f"base value {base:.3f} · additivity error {err:.1e}")

# %% [markdown]
# ## Global importance

# %%
imp_all, drivers_all, long_all = [], [], []
for key, s in store.items():
    t = config.TASKS[key]
    imp = explain.global_importance(s["sv"])
    imp_all.append(imp.assign(task=key))
    temporal_share = imp.loc[imp.feature_type.str.startswith("Temporal"), "share"].sum()
    fig, axes = T.new_figure(f"{t.name}: what the model relies on",
                             f"Mean absolute SHAP value (probability points) and per-{UNIT[key]} contributions · "
                             f"history features carry {temporal_share:.0%} of total attribution",
                             source=SRC[key], simulated=t.simulated, ncols=2, figsize=(15, 6.2),
                             width_ratios=[1, 1.25], wspace=0.55)
    charts.shap_bar(axes[0], imp, top=12)
    charts.shap_beeswarm(axes[1], s["sv"], s["X"], list(imp.feature), {f: explain.pretty(f) for f in imp.feature}, top=10)
    T.save(fig, FIG / f"06_{key}_shap_global.png", close=False)
    display(imp.head(10)[["rank", "feature_label", "feature_type", "mean_abs_shap", "share"]].round(4))

    drivers = explain.local_drivers(s["sv"], s["X"])
    drivers["record_id"] = s["ids"]
    drivers["probability"] = s["proba"]
    drivers["task"] = key
    drivers_all.append(drivers)
    # long-format contributions for the 100 highest-risk records (dashboard drill-through)
    top_idx = pd.Series(s["proba"], index=s["X"].index).sort_values(ascending=False).index[:100]
    long_all.append(explain.long_format(s["sv"].loc[top_idx], s["X"].loc[top_idx], s["ids"], key))

imp_all = pd.concat(imp_all)
imp_all.to_csv(RES / "shap_global_importance.csv", index=False)
pd.concat(drivers_all).to_csv(RES / "shap_local_drivers.csv", index=False)
pd.concat(long_all).to_csv(RES / "shap_local_long.csv", index=False)

# %% [markdown]
# ## Temporal vs static attribution

# %%
share = imp_all.groupby(["task", "feature_type"]).share.sum().unstack().fillna(0)
display(share.round(3))
fig, ax = T.new_figure("How much of each model's reasoning comes from history?",
                       "Share of total mean |SHAP| attributed to leakage-safe history features vs the record's own fields",
                       source="All three tasks, explained separately", figsize=(11, 3.8))
y = np.arange(len(share))
st = share.get("Static (shipment)", 0).values
tm = share.get("Temporal (history)", 0).values
ax.barh(y, st, color=T.ACCENT, height=0.5, label="Static (record's own fields)")
ax.barh(y, tm, left=st, color=T.ACCENT2, height=0.5, label="Temporal (history)")
for i in range(len(y)):
    ax.text(st[i] / 2, i, f"{st[i]:.0%}", ha="center", va="center", color=T.BG, fontweight="semibold", fontsize=8.5)
    if tm[i] > 0.04:
        ax.text(st[i] + tm[i] / 2, i, f"{tm[i]:.0%}", ha="center", va="center", color=T.BG, fontweight="semibold", fontsize=8.5)
ax.set_yticks(y, [config.TASKS[k].name for k in share.index])
ax.set_xlim(0, 1)
T.style_axis(ax, grid="x", percent_x=True)
ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.22))
T.save(fig, FIG / "06_temporal_vs_static.png", close=False)

# %% [markdown]
# ## Individual prediction explanations
# For each task: the highest-risk record in the explained test sample, decomposed from the average
# prediction (base value) to its own probability.

# %%
for key, s in store.items():
    t = config.TASKS[key]
    i = int(np.argmax(s["proba"]))
    idx = s["X"].index[i]
    row = s["X"].loc[idx]
    values = {f: explain.describe_value(row, f) for f in s["X"].columns}
    fig, ax = T.new_figure(f"{t.name}: why {s['ids'].loc[idx]} is flagged",
                           f"Contribution of each input, in probability points, from the average {UNIT[key]} "
                           f"({s['base']:.0%}) to this one ({s['proba'][i]:.0%}) · red raises risk, green lowers it",
                           source=SRC[key], simulated=t.simulated, figsize=(12, 5.4))
    ax.set_position([0.36, 0.14, 0.6, 0.62])
    charts.waterfall(ax, s["sv"].loc[idx], s["base"], {f: explain.pretty(f) for f in s["X"].columns}, values, top=8)
    T.save(fig, FIG / f"06_{key}_waterfall.png", close=False)

# %% [markdown]
# ## Executive translation

# %%
for key, s in store.items():
    t = config.TASKS[key]
    imp = imp_all[imp_all.task == key].head(3)
    names = ", ".join(f"**{r.feature_label}** (±{r.mean_abs_shap*100:.1f} pts on average)" for r in imp.itertuples())
    hi = int((s["proba"] >= config.RISK_TIERS["High"][0]).sum())
    display(Markdown(
        f"**{t.name}** — {t.question}  \n"
        f"The model's strongest signals are {names}. In the explained test sample, {hi:,} of {len(s['proba']):,} "
        f"{UNIT[key]}s score in the High tier (≥ {config.RISK_TIERS['High'][0]:.0%}). "
        f"These are associations the model learned{' from simulated data' if t.simulated else ''}, not causes."))

# %% [markdown]
# ## Increasing historical risk indicators
# Which segments' **known-outcome** disruption rate rose in the 30 days up to the last dispatch date,
# compared with the preceding 90 days? Only outcomes already known by that date are used (z-test, |z| > 1.96).

# %%
def momentum(df, by, asof, recent=30, prior=90, min_n=20):
    k = df[df.known_time <= asof]
    r = k[k.known_time > asof - pd.Timedelta(days=recent)]
    p = k[(k.known_time <= asof - pd.Timedelta(days=recent)) & (k.known_time > asof - pd.Timedelta(days=recent + prior))]
    out = pd.DataFrame({"recent_rate": r.groupby(by).target.mean(), "recent_n": r.groupby(by).size(),
                        "prior_rate": p.groupby(by).target.mean(), "prior_n": p.groupby(by).size()}).dropna()
    out = out[(out.recent_n >= min_n) & (out.prior_n >= min_n)]
    out["change_pts"] = (out.recent_rate - out.prior_rate) * 100
    se = np.sqrt(out.recent_rate * (1 - out.recent_rate) / out.recent_n + out.prior_rate * (1 - out.prior_rate) / out.prior_n)
    out["z"] = (out.recent_rate - out.prior_rate) / se.replace(0, np.nan)
    out["signal"] = np.select([out.z > 1.96, out.z < -1.96], ["Increasing", "Decreasing"], "No significant change")
    return out.reset_index().rename(columns={by: "segment"}).assign(segment_type=by, asof=asof)

mom = []
gf = store["global"]["td"].frame
for by in ("Transport_Mode", "route", "Origin_Port", "Product_Category"):
    mom.append(momentum(gf, by, gf.event_time.max().normalize()).assign(task="global"))
dfr = store["dataco"]["td"].frame
for by in ("Shipping Mode", "Order Region", "Market", "Category Name"):
    mom.append(momentum(dfr, by, dfr.event_time.max().normalize(), min_n=50).assign(task="dataco"))
mom = pd.concat(mom, ignore_index=True)
mom.to_csv(RES / "risk_momentum.csv", index=False)
display(mom.sort_values("z", ascending=False).head(12).round(3))
print(mom.groupby(["task", "signal"]).size())
