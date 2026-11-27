# %% [markdown]
# # 04 · Model Training
#
# For each of the three **separate** tasks we train
# **Logistic Regression**, **Random Forest** and **XGBoost** on two feature sets
# (*baseline* = information about the shipment/order/supplier-day itself; *temporal* = baseline + the
# leakage-safe history features from notebook 03) under three imbalance strategies
# (*none*, *class weighting*, *SMOTE-NC on training data only*).
#
# **Protocol**
# 1. Chronological split from notebook 03 (train → validation → test, purged at boundaries).
# 2. All preprocessing (scaling, one-hot encoding) and SMOTE-NC live **inside** an imblearn
#    `Pipeline`, so they are fitted on training rows only and never touch validation/test.
# 3. Hyper-parameters: small pre-declared grid per model, chosen by **validation PR-AUC** with strategy
#    *none*; the same parameters are then reused for *class_weight* and *smote* so the imbalance
#    comparison isolates the strategy.
# 4. Decision threshold per configuration: the threshold maximising **Youden's J** (TPR − FPR) **on validation**.
#    (Maximising F1 was rejected: with a positive-majority class it degenerates to flagging every record.)
# 5. The test period is scored once per configuration. The *selected* configuration per task is the
#    best on **validation** PR-AUC — test results never influence selection.

# %%
import time
import pandas as pd
from IPython.display import display

from supplyrisk import config, features, models, train

pd.set_option("display.width", 220, "display.max_columns", 40)
for name, grid in models.GRIDS.items():
    print(f"{name}: {grid}")

# %%
runs = {}
for key in ("global", "dataco", "casra"):
    td, sp, meta = features.load_processed(key)
    print(f"\n=== {td.task.dataset} — {td.task.question}")
    print(f"train {sp.train.sum():,} · validation {sp.val.sum():,} · test {sp.test.sum():,}")
    t0 = time.time()
    r = train.run(td, sp, verbose=False)
    train.save(r, td, sp)
    runs[key] = r
    print(f"done in {time.time() - t0:.0f}s · selected (by validation PR-AUC): {r.selected}")

# %% [markdown]
# ## Validation results (used for selection)

# %%
cols = ["feature_set", "model", "strategy", "params", "threshold", "val_roc_auc", "val_pr_auc", "val_f1"]
for key, r in runs.items():
    print(config.TASKS[key].dataset)
    display(r.results[cols].sort_values("val_pr_auc", ascending=False).round(4).head(8))

# %% [markdown]
# Saved artefacts:
# * `models/<task>_<model>.joblib` — the best pipeline per model family (with its feature set,
#   strategy, threshold and split dates),
# * `reports/results/<task>_experiments.csv` — every configuration's validation and test metrics,
# * `reports/results/<task>_predictions.joblib` — validation/test probabilities for notebook 05.

# %%
for p in sorted(config.MODELS.glob("*.joblib")):
    print(f"{p.name:45s} {p.stat().st_size/1e6:6.1f} MB")
