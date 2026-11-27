"""Experiment runner: feature sets x models x imbalance strategies, per task.

Protocol (identical for all three tasks)
1. Hyper-parameters are chosen per (feature set, model) with strategy 'none' by
   validation PR-AUC over a small pre-declared grid.
2. The chosen parameters are reused for 'class_weight' and 'smote', so the imbalance
   comparison isolates the strategy.
3. Each configuration's decision threshold is chosen on validation (max Youden's J).
4. Test data is scored once per configuration; the 'selected' configuration is the
   one with the best VALIDATION PR-AUC (test results never drive selection).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config, evaluate, models
from .features import TaskData
from .split import Split


@dataclass
class RunResult:
    task_key: str
    results: pd.DataFrame
    predictions: dict = field(default_factory=dict)  # (featureset, model, strategy) -> dict
    pipelines: dict = field(default_factory=dict)
    selected: tuple | None = None


def _xy(td: TaskData, mask, fs):
    cat, num = td.feature_set(fs)
    X = td.frame.loc[mask, cat + num]
    y = td.frame.loc[mask, "target"].to_numpy()
    return X, y, cat, num


def run(td: TaskData, split: Split, *, feature_sets=("baseline", "temporal"),
        model_names=models.MODEL_NAMES, strategies=models.STRATEGIES, verbose=True) -> RunResult:
    models.quiet()
    rows, preds, pipes = [], {}, {}
    for fs in feature_sets:
        Xtr, ytr, cat, num = _xy(td, split.train, fs)
        Xva, yva, *_ = _xy(td, split.val, fs)
        Xte, yte, *_ = _xy(td, split.test, fs)
        for name in model_names:
            # 1) tune with strategy none
            best, best_score = None, -np.inf
            for params in models.GRIDS[name]:
                t0 = time.time()
                pipe = models.build_pipeline(name, cat, num, strategy="none", params=params,
                                             y_train=ytr, n_rows=len(ytr)).fit(Xtr, ytr)
                score = average_precision_score(yva, pipe.predict_proba(Xva)[:, 1])
                if verbose:
                    print(f"  [{td.task.key}|{fs}|{name}] {params} val PR-AUC={score:.4f} ({time.time()-t0:.1f}s)")
                if score > best_score:
                    best, best_score, best_pipe = params, score, pipe
            # 2) strategies with the chosen params
            for strat in strategies:
                pipe = best_pipe if strat == "none" else models.build_pipeline(
                    name, cat, num, strategy=strat, params=best, y_train=ytr, n_rows=len(ytr)).fit(Xtr, ytr)
                p_va = pipe.predict_proba(Xva)[:, 1]
                p_te = pipe.predict_proba(Xte)[:, 1]
                thr = evaluate.choose_threshold(yva, p_va)
                m_va = evaluate.metrics(yva, p_va, thr)
                m_te = evaluate.metrics(yte, p_te, thr)
                ci = evaluate.bootstrap_ci(yte, p_te)
                key = (fs, name, strat)
                rows.append({"task": td.task.key, "feature_set": fs, "model": name, "strategy": strat,
                             "params": json.dumps(best), "threshold": thr,
                             **{f"val_{k}": m_va[k] for k in evaluate.METRICS},
                             **{f"test_{k}": m_te[k] for k in evaluate.METRICS}, **ci,
                             "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte),
                             "test_positive_rate": m_te["positive_rate"]})
                preds[key] = {"p_val": p_va, "p_test": p_te, "y_val": yva, "y_test": yte, "threshold": thr}
                pipes[key] = pipe
                if verbose:
                    print(f"  -> {key}: val PR-AUC {m_va['pr_auc']:.4f} | test ROC-AUC {m_te['roc_auc']:.4f} "
                          f"PR-AUC {m_te['pr_auc']:.4f} F1 {m_te['f1']:.4f}")
    res = pd.DataFrame(rows)
    sel = res.sort_values(["val_pr_auc", "val_roc_auc"], ascending=False).iloc[0]
    selected = (sel.feature_set, sel.model, sel.strategy)
    res["selected"] = [(r.feature_set, r.model, r.strategy) == selected for r in res.itertuples()]
    base = evaluate.majority_baseline(td.frame.loc[split.train, "target"], td.frame.loc[split.test, "target"])
    res.attrs["majority_baseline"] = base
    return RunResult(td.task.key, res, preds, pipes, selected)


def save(run_result: RunResult, td: TaskData, split: Split):
    key = run_result.task_key
    run_result.results.to_csv(config.RESULTS / f"{key}_experiments.csv", index=False)
    with open(config.RESULTS / f"{key}_majority_baseline.json", "w") as f:
        json.dump(run_result.results.attrs["majority_baseline"], f, indent=2, default=float)
    joblib.dump(run_result.predictions, config.RESULTS / f"{key}_predictions.joblib")
    # persist the best pipeline per model (selected feature set & strategy of each model)
    res = run_result.results
    for name in res.model.unique():
        r = res[res.model == name].sort_values("val_pr_auc", ascending=False).iloc[0]
        k = (r.feature_set, r.model, r.strategy)
        cat, num = td.feature_set(r.feature_set)
        joblib.dump({"pipeline": run_result.pipelines[k], "feature_set": r.feature_set,
                     "strategy": r.strategy, "threshold": r.threshold, "categorical": cat,
                     "numeric": num, "task": key, "val_start": str(split.val_start),
                     "test_start": str(split.test_start)},
                    config.MODELS / f"{key}_{name.lower().replace(' ', '_')}.joblib")
    meta = {"selected": run_result.selected, "val_start": str(split.val_start),
            "test_start": str(split.test_start), "purged_train": split.purged_train,
            "purged_val": split.purged_val}
    with open(config.RESULTS / f"{key}_selection.json", "w") as f:
        json.dump(meta, f, indent=2)
