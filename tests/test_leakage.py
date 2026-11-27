"""Leakage, split and pipeline guarantees. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from supplyrisk import config, export, features, models, split, temporal


# --------------------------------------------------------------------------- features
@pytest.mark.parametrize("key", ["global", "casra"])
def test_no_leakage_columns_in_features(key):
    td = features.BUILDERS[key]()
    used = set(td.categorical) | set(td.baseline_numeric) | set(td.temporal_numeric)
    assert not used & set(td.task.leakage)
    assert "target" not in used and td.task.target not in used
    if key == "casra":
        assert "high_disruption_p" not in used and "p_next" not in used


def test_dataco_feature_lists_exclude_leakage():
    t = config.DATACO
    assert not (set(t.categorical) | set(t.numeric)) & set(t.leakage)
    for col in ("Days for shipping (real)", "Delivery Status", "Order Status", "shipping date (DateOrders)"):
        assert col in t.leakage


def test_assert_no_leakage_catches_violation():
    td = features.build_casra()
    td.baseline_numeric.append("p_next")
    with pytest.raises(AssertionError):
        td.assert_no_leakage()


# --------------------------------------------------------------------------- temporal
def _toy():
    t0 = pd.Timestamp("2025-01-01")
    return pd.DataFrame({
        "event_time": [t0, t0 + pd.Timedelta(days=1), t0 + pd.Timedelta(days=2), t0 + pd.Timedelta(days=10)],
        "known_time": [t0 + pd.Timedelta(days=5), t0 + pd.Timedelta(days=1.5), t0 + pd.Timedelta(days=20),
                       t0 + pd.Timedelta(days=11)],
        "target": [1, 0, 1, 1], "grp": ["a", "a", "a", "a"],
    })


def test_outcomes_unknown_at_event_time_are_excluded():
    df = _toy()
    h = temporal.known_outcome_features(df, {"g": ["grp"]}, (30,), prior_strength=0)
    # row 2 (day 2): only row 1's outcome (known day 1.5) is known; row 0 known day 5 -> excluded
    assert h.loc[2, "hist_g_n_30d"] == 1 and h.loc[2, "hist_g_rate_30d"] == 0.0
    # row 3 (day 10): rows 0 and 1 known; row 2 still unknown (known day 20)
    assert h.loc[3, "hist_g_n_30d"] == 2 and h.loc[3, "hist_g_rate_30d"] == 0.5
    # nobody knows anything at row 0
    assert h.loc[0, "hist_g_n_30d"] == 0


def test_own_outcome_never_used():
    df = _toy()
    df["known_time"] = df["event_time"]           # outcome known at the same instant
    h = temporal.known_outcome_features(df, {"all": None}, (30,))
    assert h.loc[0, "hist_all_n_30d"] == 0         # strictly earlier only


def test_casra_features_are_past_only():
    c = features.build_casra().frame
    s = c[c.supplier == c.supplier.iloc[0]].sort_values("date").reset_index(drop=True)
    i = 10
    assert np.isclose(s.p_lag1[i], s.p_today[i - 1])
    assert np.isclose(s.p_roll3[i], s.p_today[i - 2:i + 1].mean())
    assert np.isclose(s.p_next[i], s.p_today[i + 1])


# --------------------------------------------------------------------------- split
@pytest.mark.parametrize("key", ["global", "casra"])
def test_split_is_chronological_and_purged(key):
    td = features.BUILDERS[key]()
    sp = split.chronological_split(td.frame)
    f = td.frame
    assert f.loc[sp.train, "event_time"].max() < f.loc[sp.val, "event_time"].min()
    assert f.loc[sp.val, "event_time"].max() < f.loc[sp.test, "event_time"].min()
    assert (f.loc[sp.train, "known_time"] < sp.val_start).all()
    assert (f.loc[sp.val, "known_time"] < sp.test_start).all()
    assert not (sp.train & sp.val).any() and not (sp.val & sp.test).any()


def test_casra_threshold_uses_training_only():
    td = features.build_casra()
    sp = split.chronological_split(td.frame)
    thr = features.casra_label(td.frame, sp.train)
    assert np.isclose(thr, td.frame.loc[sp.train, "p_next"].quantile(0.75))
    td.frame.loc[sp.test, "p_next"] = 0.0       # changing test data must not move the threshold
    assert np.isclose(features.casra_label(td.frame, sp.train), thr)


# --------------------------------------------------------------------------- pipeline
def test_smote_only_resamples_during_fit():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300), "c": rng.choice(["x", "y"], 300)})
    y = (rng.random(300) < 0.15).astype(int)
    pipe = models.build_pipeline("Logistic Regression", ["c"], ["a", "b"], strategy="smote", y_train=y).fit(X, y)
    assert pipe.predict_proba(X.iloc[:37]).shape == (37, 2)   # no resampling at inference
    smote = pipe.named_steps["smote"]
    Xr, yr = smote.fit_resample(pipe.named_steps["scale"].transform(X), y)
    assert yr.mean() == pytest.approx(0.5) and len(yr) > len(y)


# --------------------------------------------------------------------------- exports
@pytest.mark.parametrize("name", list(export.SPECS))
def test_exports_match_schema(name):
    path = config.EXPORTS / f"{name}.csv"
    if not path.exists():
        pytest.skip("exports not generated yet (run notebook 08)")
    df = pd.read_csv(path, low_memory=False)
    assert export.validate(name, df) == []


def test_simulated_flags_present():
    for name in ("casra_supplier_daily", "casra_supplier_summary", "global_shipments"):
        path = config.EXPORTS / f"{name}.csv"
        if not path.exists():
            pytest.skip("exports not generated yet")
        assert pd.read_csv(path, usecols=["IsSimulated"]).IsSimulated.all()
