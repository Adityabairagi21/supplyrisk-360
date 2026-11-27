# %% [markdown]
# # 05 · Model Evaluation
#
# Every number below is computed on the **untouched test period** (the latest ~15% of each dataset),
# using the threshold chosen on validation. Each task is evaluated **on its own**: the three tasks have
# different populations, targets and base rates, so their scores are not comparable with each other.
#
# Reported per task: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC and Brier score; bootstrap 95%
# confidence intervals for ROC-AUC / PR-AUC; a majority-class baseline; ROC and precision–recall curves;
# the confusion matrix; predicted-probability distributions; calibration; the imbalance-strategy
# comparison; and the baseline-vs-temporal feature comparison.

# %%
import json
import joblib
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from supplyrisk import config, evaluate, features, models
from supplyrisk.viz import theme as T, charts

T.apply()
FIG, RES = config.FIGURES, config.RESULTS
pd.set_option("display.width", 220, "display.max_columns", 40)
SRC = {"global": "Global Supply Chain Risk 2024–26", "dataco": "DataCo Smart Supply Chain",
       "casra": "CaSRA supplier dataset"}
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                 "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier ↓"}

res = {k: pd.read_csv(RES / f"{k}_experiments.csv") for k in config.TASKS}
preds = {k: joblib.load(RES / f"{k}_predictions.joblib") for k in config.TASKS}
base = {k: json.load(open(RES / f"{k}_majority_baseline.json")) for k in config.TASKS}


def best_per_model(df):
    """Each model family's best configuration by VALIDATION PR-AUC."""
    return (df.sort_values("val_pr_auc", ascending=False).groupby("model", sort=False).head(1)
              .set_index("model").reindex(list(models.MODEL_NAMES)))

# %% [markdown]
# ## Headline test results per task

# %%
long_rows, curve_roc, curve_pr, calib, conf, dist = [], [], [], [], [], []
for key in config.TASKS:
    t = config.TASKS[key]
    bp = best_per_model(res[key])
    table = bp[["feature_set", "strategy"] + [f"test_{m}" for m in evaluate.METRICS] +
               ["roc_auc_lo", "roc_auc_hi", "pr_auc_lo", "pr_auc_hi", "threshold", "selected"]].copy()
    b = base[key]
    table.loc["Majority baseline"] = ["—", "—"] + [b[m] for m in evaluate.METRICS] + [np.nan] * 4 + [np.nan, False]
    display(Markdown(f"### {t.dataset}\n*{t.question}* · test n = {int(bp.n_test.iloc[0]):,} · "
                     f"positive rate {bp.test_positive_rate.iloc[0]:.1%}"
                     + (" · **SIMULATED / SYNTHETIC DATA**" if t.simulated else "")))
    display(table.round(3))
    for name, r in bp.iterrows():
        k = (r.feature_set, name, r.strategy)
        p = preds[key][k]
        y, pt = p["y_test"], p["p_test"]
        for m in evaluate.METRICS:
            long_rows.append({"task": key, "dataset": t.dataset, "model": name, "feature_set": r.feature_set,
                              "strategy": r.strategy, "metric": METRIC_LABELS[m].replace(" ↓", ""),
                              "value": r[f"test_{m}"], "selected": bool(r.selected)})
        roc_df, pr_df = evaluate.curve_tables(y, pt, name)
        curve_roc.append(roc_df.assign(task=key))
        curve_pr.append(pr_df.assign(task=key))
        calib.append(evaluate.calibration_table(y, pt, name).assign(task=key))
        conf.append(evaluate.confusion(y, pt, p["threshold"]).assign(task=key, model=name))
        hist0, edges = np.histogram(pt[y == 0], bins=np.linspace(0, 1, 21))
        hist1, _ = np.histogram(pt[y == 1], bins=edges)
        dist.append(pd.DataFrame({"task": key, "model": name, "bin_start": edges[:-1], "bin_end": edges[1:],
                                  "actual_negative": hist0, "actual_positive": hist1}))
    for m in evaluate.METRICS:
        long_rows.append({"task": key, "dataset": t.dataset, "model": "Majority baseline", "feature_set": "—",
                          "strategy": "—", "metric": METRIC_LABELS[m].replace(" ↓", ""), "value": b[m],
                          "selected": False})

pd.DataFrame(long_rows).to_csv(RES / "eval_metrics_long.csv", index=False)
pd.concat(curve_roc).to_csv(RES / "eval_roc_curves.csv", index=False)
pd.concat(curve_pr).to_csv(RES / "eval_pr_curves.csv", index=False)
pd.concat(calib).to_csv(RES / "eval_calibration.csv", index=False)
pd.concat(conf).to_csv(RES / "eval_confusion.csv", index=False)
pd.concat(dist).to_csv(RES / "eval_probability_distribution.csv", index=False)

# %% [markdown]
# ## Visual evaluation per task

# %%
def evaluation_figures(key):
    t = config.TASKS[key]
    bp = best_per_model(res[key])
    sim = t.simulated
    # --- metric comparison
    fig, ax = T.new_figure(f"{t.name}: model comparison on the test period",
                           f"{t.question} · each model's best configuration chosen on validation · dashed = majority baseline",
                           source=SRC[key], simulated=sim, figsize=(12, 4.6))
    mets = list(evaluate.METRICS)
    x = np.arange(len(mets))
    w = 0.26
    for i, name in enumerate(models.MODEL_NAMES):
        vals = [bp.loc[name, f"test_{m}"] for m in mets]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=T.MODEL_COLORS[name], label=name)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=T.TEXT2)
    for j, m in enumerate(mets):
        ax.plot([j - 1.5 * w, j + 1.5 * w], [base[key][m]] * 2, color=T.TEXT, lw=1, ls=(0, (2, 2)))
    ax.set_xticks(x, [METRIC_LABELS[m] for m in mets])
    ax.set_ylim(0, 1.1)
    T.style_axis(ax)
    ax.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.13))
    T.save(fig, FIG / f"05_{key}_metrics.png", close=False)

    # --- ROC / PR
    fig, axes = T.new_figure(f"{t.name}: ranking quality", "ROC and precision–recall curves on the test period",
                             source=SRC[key], simulated=sim, ncols=2, figsize=(12, 5.2), wspace=0.22)
    curves = {}
    for name in models.MODEL_NAMES:
        r = bp.loc[name]
        p = preds[key][(r.feature_set, name, r.strategy)]
        fpr, tpr, _ = roc_curve(p["y_test"], p["p_test"])
        prec, rec, _ = precision_recall_curve(p["y_test"], p["p_test"])
        curves[name] = (fpr, tpr, roc_auc_score(p["y_test"], p["p_test"]), rec, prec,
                        average_precision_score(p["y_test"], p["p_test"]), T.MODEL_COLORS[name])
    charts.roc_pr(axes[0], axes[1], curves, base_rate=float(bp.test_positive_rate.iloc[0]))
    T.save(fig, FIG / f"05_{key}_roc_pr.png", close=False)

    # --- confusion + probability distribution + calibration for the selected model
    sel = bp[bp.selected]
    sel = sel if len(sel) else bp.sort_values("val_pr_auc", ascending=False).head(1)
    name = sel.index[0]
    r = sel.iloc[0]
    p = preds[key][(r.feature_set, name, r.strategy)]
    y, pt, thr = p["y_test"], p["p_test"], p["threshold"]
    fig, axes = T.new_figure(f"{t.name}: selected model — {name} ({r.feature_set}, {r.strategy})",
                             f"Threshold {thr:.2f} chosen on validation · confusion matrix, score distribution and calibration on test",
                             source=SRC[key], simulated=sim, ncols=3, figsize=(15, 5), width_ratios=[1, 1.3, 1], wspace=0.3)
    from sklearn.metrics import confusion_matrix
    charts.confusion_matrix(axes[0], confusion_matrix(y, (pt >= thr).astype(int), labels=[0, 1]))
    charts.probability_hist(axes[1], pt, y, thr)
    cal = evaluate.calibration_table(y, pt, name)
    axes[2].plot([0, 1], [0, 1], color=T.BORDER, ls=(0, (3, 3)), lw=1)
    axes[2].plot(cal.mean_predicted, cal.observed_rate, "-o", color=T.ACCENT, ms=4)
    T.style_axis(axes[2], grid="both", percent_x=True, percent_y=True)
    axes[2].set_xlabel("Mean predicted probability")
    axes[2].set_ylabel("Observed rate")
    axes[2].set_title(f"Calibration · Brier {r.test_brier:.3f}")
    T.save(fig, FIG / f"05_{key}_selected_model.png", close=False)

for key in config.TASKS:
    evaluation_figures(key)

# %% [markdown]
# ## Imbalance strategies (same hyper-parameters, only the strategy changes)

# %%
imb_rows = []
for key in config.TASKS:
    df = res[key]
    for (fs, m), part in df.groupby(["feature_set", "model"]):
        for _, r in part.iterrows():
            imb_rows.append({"task": key, "feature_set": fs, "model": m, "strategy": r.strategy,
                             "test_pr_auc": r.test_pr_auc, "test_recall": r.test_recall,
                             "test_precision": r.test_precision, "test_f1": r.test_f1, "test_brier": r.test_brier})
imb = pd.DataFrame(imb_rows)
imb.to_csv(RES / "eval_imbalance.csv", index=False)

fig, axes = T.new_figure("Imbalance handling changes little when classes are near-balanced",
                         "Test PR-AUC by strategy · temporal feature set · Global 61% and DataCo 57% positive, CaSRA ~25–37%",
                         source="All three tasks, evaluated separately", ncols=3, figsize=(15, 4.8), wspace=0.3)
strat_colors = {"none": T.MUTED, "class_weight": T.ACCENT2, "smote": T.ACCENT}
for ax, key in zip(axes, config.TASKS):
    part = imb[(imb.task == key) & (imb.feature_set == "temporal")]
    x = np.arange(len(models.MODEL_NAMES))
    for i, s in enumerate(models.STRATEGIES):
        vals = part.set_index(["model", "strategy"]).test_pr_auc.reindex([(m, s) for m in models.MODEL_NAMES]).values
        ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=strat_colors[s], label=s.replace("_", " "))
    ax.set_xticks(x, ["LogReg", "RF", "XGB"])
    lo = part.test_pr_auc.min()
    ax.set_ylim(max(0, lo - 0.1), min(1, part.test_pr_auc.max() + 0.05))
    T.style_axis(ax)
    ax.set_title(config.TASKS[key].name + (" · simulated" if config.TASKS[key].simulated else ""))
axes[0].legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.2))
T.save(fig, FIG / "05_imbalance_comparison.png", close=False)
display(imb.pivot_table(index=["task", "feature_set", "model"], columns="strategy", values="test_pr_auc").round(3))

# %% [markdown]
# ## Do history features help? Baseline vs temporal (same model, best strategy each)

# %%
rows = []
for key in config.TASKS:
    df = res[key]
    for m in models.MODEL_NAMES:
        b = df[(df.model == m) & (df.feature_set == "baseline")].sort_values("val_pr_auc").iloc[-1]
        tt = df[(df.model == m) & (df.feature_set == "temporal")].sort_values("val_pr_auc").iloc[-1]
        rows.append({"task": key, "model": m,
                     "baseline_test_roc_auc": b.test_roc_auc, "temporal_test_roc_auc": tt.test_roc_auc,
                     "delta_roc_auc": tt.test_roc_auc - b.test_roc_auc,
                     "baseline_test_pr_auc": b.test_pr_auc, "temporal_test_pr_auc": tt.test_pr_auc,
                     "delta_pr_auc": tt.test_pr_auc - b.test_pr_auc,
                     "temporal_ci_roc": f"[{tt.roc_auc_lo:.3f}, {tt.roc_auc_hi:.3f}]"})
fs_cmp = pd.DataFrame(rows)
fs_cmp.to_csv(RES / "eval_baseline_vs_temporal.csv", index=False)
display(fs_cmp.round(3))

fig, ax = T.new_figure("What the history features add (or don't)",
                       "Change in test ROC-AUC from adding leakage-safe history features · positive = temporal set better",
                       source="All three tasks, evaluated separately", figsize=(12, 4.6))
labels = [f"{config.TASKS[r.task].name}\n{r.model}" for r in fs_cmp.itertuples()]
vals = fs_cmp.delta_roc_auc.values
bars = ax.bar(range(len(vals)), vals, color=[T.ACCENT if v > 0 else T.ACCENT2 for v in vals], width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.002 if v >= 0 else -0.002), f"{v:+.3f}", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=8)
ax.axhline(0, color=T.TEXT2, lw=1)
ax.set_xticks(range(len(vals)), labels, fontsize=7.5)
T.style_axis(ax)
ax.set_ylabel("Δ ROC-AUC (temporal − baseline)")
T.save(fig, FIG / "05_baseline_vs_temporal.png", close=False)

# %% [markdown]
# ## Sensitivity: Global without `Weather_Condition`
# The weather field's timing is undocumented, and in this synthetic dataset *Hurricane ⇒ disrupted*.
# If weather were observed during transit rather than forecast at dispatch, it would be post-outcome.
# Re-training without it shows how much of the Global performance depends on that assumption.

# %%
td, sp, meta = features.load_processed("global")
cat = [c for c in td.categorical if c != "Weather_Condition"]
num = td.baseline_numeric
Xtr, ytr = td.frame.loc[sp.train, cat + num], td.frame.loc[sp.train, "target"]
Xva, yva = td.frame.loc[sp.val, cat + num], td.frame.loc[sp.val, "target"]
Xte, yte = td.frame.loc[sp.test, cat + num], td.frame.loc[sp.test, "target"]
models.quiet()
abl = []
for name, params in (("Logistic Regression", {"C": 1.0}), ("XGBoost", {"max_depth": 3, "learning_rate": 0.05})):
    pipe = models.build_pipeline(name, cat, num, params=params).fit(Xtr, ytr)
    thr = evaluate.choose_threshold(yva, pipe.predict_proba(Xva)[:, 1])
    m = evaluate.metrics(yte, pipe.predict_proba(Xte)[:, 1], thr)
    with_w = best_per_model(res["global"]).loc[name]
    abl.append({"model": name, "test_roc_auc_with_weather": with_w.test_roc_auc, "test_roc_auc_without_weather": m["roc_auc"],
                "test_pr_auc_with_weather": with_w.test_pr_auc, "test_pr_auc_without_weather": m["pr_auc"]})
abl = pd.DataFrame(abl)
abl.to_csv(RES / "eval_global_weather_ablation.csv", index=False)
display(abl.round(3))
