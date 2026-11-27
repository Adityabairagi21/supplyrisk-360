"""Chronological train / validation / test splitting with purging."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass
class Split:
    train: np.ndarray       # boolean masks aligned to the frame
    val: np.ndarray
    test: np.ndarray
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    purged_train: int
    purged_val: int

    def summary(self, df: pd.DataFrame, time_col="event_time", target_col="target") -> pd.DataFrame:
        rows = []
        for name, m in (("train", self.train), ("validation", self.val), ("test", self.test)):
            part = df.loc[m]
            rows.append({"split": name, "rows": int(m.sum()),
                         "start": part[time_col].min(), "end": part[time_col].max(),
                         "positive_rate": part[target_col].mean() if target_col in part else np.nan})
        out = pd.DataFrame(rows)
        out.attrs["purged"] = {"train": self.purged_train, "validation": self.purged_val}
        return out


def chronological_split(df: pd.DataFrame, *, time_col="event_time", known_col="known_time",
                        fractions=config.SPLIT_FRACTIONS, purge=True) -> Split:
    """Split on calendar-day boundaries so no day appears in two partitions.

    purge=True drops training rows whose outcome was not yet known at the validation start
    (and validation rows not known at the test start): a team building the model on the
    validation start date could not have had those labels.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    days = df[time_col].dt.normalize()
    uniq = np.sort(days.unique())
    cum = days.value_counts().reindex(uniq).cumsum().to_numpy() / len(df)
    val_start = pd.Timestamp(uniq[np.searchsorted(cum, fractions[0], side="right")])
    test_start = pd.Timestamp(uniq[np.searchsorted(cum, fractions[0] + fractions[1], side="right")])
    train = (days < val_start).to_numpy()
    val = ((days >= val_start) & (days < test_start)).to_numpy()
    test = (days >= test_start).to_numpy()
    p_tr = p_va = 0
    if purge and known_col in df:
        late_tr = train & (df[known_col] >= val_start).to_numpy()
        late_va = val & (df[known_col] >= test_start).to_numpy()
        p_tr, p_va = int(late_tr.sum()), int(late_va.sum())
        train &= ~late_tr
        val &= ~late_va
    return Split(train, val, test, val_start, test_start, p_tr, p_va)
