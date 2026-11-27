"""Model-ready feature tables for each task (baseline vs baseline + temporal)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, io, temporal


@dataclass
class TaskData:
    task: config.Task
    frame: pd.DataFrame                    # all rows, features + standard columns
    categorical: list[str]
    baseline_numeric: list[str]
    temporal_numeric: list[str]
    extra: dict = field(default_factory=dict)

    def feature_set(self, name: str) -> tuple[list[str], list[str]]:
        if name == "baseline":
            return self.categorical, self.baseline_numeric
        if name == "temporal":
            return self.categorical, self.baseline_numeric + self.temporal_numeric
        raise KeyError(name)

    def assert_no_leakage(self):
        banned = set(self.task.leakage) | {self.task.target, "target", "known_time", "p_next",
                                            "high_disruption_p"}
        used = set(self.categorical) | set(self.baseline_numeric) | set(self.temporal_numeric)
        bad = used & banned
        if bad:
            raise AssertionError(f"{self.task.key}: leakage columns used as features: {bad}")


GLOBAL_GROUPS = {"all": None, "mode": ["Transport_Mode"], "route": ["route"],
                 "origin": ["Origin_Port"], "dest": ["Destination_Port"],
                 "category": ["Product_Category"]}
DATACO_GROUPS = {"all": None, "shipmode": ["Shipping Mode"], "region": ["Order Region"],
                 "market": ["Market"], "category": ["Category Name"],
                 "shipmode_region": ["Shipping Mode", "Order Region"]}


def _hist_cols(hist: pd.DataFrame, keep_n_window: int) -> list[str]:
    return [c for c in hist.columns if "_rate_" in c or c.endswith(f"_n_{keep_n_window}d")]


def build_global(df: pd.DataFrame | None = None) -> TaskData:
    t = config.GLOBAL
    df = io.load_global() if df is None else df
    hist = temporal.known_outcome_features(df, GLOBAL_GROUPS, (7, 30, 90))
    cal = temporal.calendar_features(df["event_time"])
    hist = hist[_hist_cols(hist, 30)]
    frame = pd.concat([df, cal, hist], axis=1)
    td = TaskData(t, frame, list(t.categorical), list(t.numeric) + list(cal.columns), list(hist.columns))
    td.assert_no_leakage()
    return td


def build_dataco(df: pd.DataFrame | None = None) -> TaskData:
    t = config.DATACO
    df = io.load_dataco() if df is None else df
    hist = temporal.known_outcome_features(df, DATACO_GROUPS, (7, 30))
    cal = temporal.calendar_features(df["event_time"], hour=True)
    hist = hist[_hist_cols(hist, 30)]
    frame = pd.concat([df, cal, hist], axis=1)
    td = TaskData(t, frame, list(t.categorical), list(t.numeric) + list(cal.columns), list(hist.columns))
    td.assert_no_leakage()
    return td


def build_casra(df: pd.DataFrame | None = None) -> TaskData:
    t = config.CASRA
    df = io.load_casra() if df is None else df
    frame = temporal.casra_frame(df)
    frame["alerts_today"] = frame["alerts_today"].astype(float)
    base = list(t.numeric) + ["alerts_today"]
    td = TaskData(t, frame, list(t.categorical), base, list(temporal.CASRA_TEMPORAL))
    td.assert_no_leakage()
    return td


def casra_label(frame: pd.DataFrame, train_mask: np.ndarray, quantile: float = 0.75) -> float:
    """Fit the 'high-disruption' threshold on TRAINING rows only and write `target`."""
    thr = float(frame.loc[train_mask, "p_next"].quantile(quantile))
    frame["target"] = (frame["p_next"] >= thr).astype(int)
    return thr


BUILDERS = {"global": build_global, "dataco": build_dataco, "casra": build_casra}


# --------------------------------------------------------------------------- persistence
def save_processed(td: TaskData, sp, extra: dict | None = None):
    """Persist the feature frame with its split assignment so later notebooks reuse it exactly."""
    import json
    f = td.frame.copy()
    f["split"] = np.select([sp.train, sp.val, sp.test], ["train", "validation", "test"], "purged")
    f.to_parquet(config.DATA_PROCESSED / f"{td.task.key}_features.parquet", index=False)
    meta = {"categorical": td.categorical, "baseline_numeric": td.baseline_numeric,
            "temporal_numeric": td.temporal_numeric, "val_start": str(sp.val_start),
            "test_start": str(sp.test_start), "purged_train": sp.purged_train,
            "purged_val": sp.purged_val, **(extra or {})}
    with open(config.DATA_PROCESSED / f"{td.task.key}_features.json", "w") as fh:
        json.dump(meta, fh, indent=2)


def load_processed(key: str):
    """Return (TaskData, Split, meta) exactly as saved by save_processed."""
    import json
    from .split import Split
    frame = pd.read_parquet(config.DATA_PROCESSED / f"{key}_features.parquet")
    with open(config.DATA_PROCESSED / f"{key}_features.json") as fh:
        meta = json.load(fh)
    td = TaskData(config.TASKS[key], frame, meta["categorical"], meta["baseline_numeric"],
                  meta["temporal_numeric"], extra=meta)
    td.assert_no_leakage()
    s = frame["split"].to_numpy()
    sp = Split(s == "train", s == "validation", s == "test", pd.Timestamp(meta["val_start"]),
               pd.Timestamp(meta["test_start"]), meta["purged_train"], meta["purged_val"])
    return td, sp, meta
