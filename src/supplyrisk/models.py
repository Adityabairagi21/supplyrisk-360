"""Model factory: LR / RF / XGB x imbalance strategy, as imblearn pipelines.

Pipeline layout (identical for every model, so comparisons are fair):
  scale numeric (cats passed through)  ->  [SMOTENC, train-only]  ->  one-hot cats  ->  model
Because resampling lives inside the pipeline, it only ever runs inside `fit` on
training data; `predict_proba` on validation/test never resamples.
"""
from __future__ import annotations

import warnings

import numpy as np
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config

MODEL_NAMES = ("Logistic Regression", "Random Forest", "XGBoost")
STRATEGIES = ("none", "class_weight", "smote")

# Small, pre-declared grids, selected on the chronological validation set (PR-AUC).
GRIDS = {
    "Logistic Regression": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "Random Forest": [{"max_depth": d, "min_samples_leaf": l} for d in (8, 16) for l in (5, 20)],
    "XGBoost": [{"max_depth": d, "learning_rate": lr} for d in (3, 5) for lr in (0.05, 0.1)],
}


def _estimator(name: str, params: dict, strategy: str, pos_weight: float, n_rows: int):
    cw = "balanced" if strategy == "class_weight" else None
    if name == "Logistic Regression":
        return LogisticRegression(C=params.get("C", 1.0), class_weight=cw, max_iter=2000,
                                  solver="lbfgs")
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, max_depth=params.get("max_depth"),
                                      min_samples_leaf=params.get("min_samples_leaf", 1),
                                      max_features="sqrt", class_weight=cw, n_jobs=4,
                                      random_state=config.SEED,
                                      max_samples=min(1.0, 60_000 / max(n_rows, 1)) if n_rows > 60_000 else None)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=400, max_depth=params.get("max_depth", 4),
                             learning_rate=params.get("learning_rate", 0.05), subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                             scale_pos_weight=pos_weight if strategy == "class_weight" else 1.0,
                             eval_metric="logloss", tree_method="hist", n_jobs=4,
                             random_state=config.SEED)
    raise KeyError(name)


def build_pipeline(name: str, categorical: list[str], numeric: list[str], *, strategy="none",
                   params: dict | None = None, y_train=None, n_rows: int = 0) -> Pipeline:
    params = params or {}
    pos_weight = 1.0
    if y_train is not None:
        y = np.asarray(y_train)
        pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    scale = ColumnTransformer([("num", StandardScaler(), numeric), ("cat", "passthrough", categorical)],
                              verbose_feature_names_out=False).set_output(transform="pandas")
    onehot = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
        remainder="passthrough", verbose_feature_names_out=False)
    steps = [("scale", scale)]
    if strategy == "smote":
        if categorical:
            steps.append(("smote", SMOTENC(categorical_features=list(categorical),
                                           random_state=config.SEED, k_neighbors=5)))
        else:
            steps.append(("smote", SMOTE(random_state=config.SEED)))
    steps += [("onehot", onehot), ("model", _estimator(name, params, strategy, pos_weight, n_rows))]
    return Pipeline(steps)


def transformed_feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["onehot"].get_feature_names_out())


def source_feature_map(pipe: Pipeline, categorical: list[str]) -> dict[str, str]:
    """Map each one-hot column back to its original feature (for readable SHAP)."""
    out = {}
    enc = pipe.named_steps["onehot"].named_transformers_["cat"]
    cat_names = set()
    for col, cats in zip(categorical, enc.categories_):
        for c in cats:
            out[f"{col}_{c}"] = col
            cat_names.add(f"{col}_{c}")
    for f in transformed_feature_names(pipe):
        out.setdefault(f, f)
    return out


def quiet():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
