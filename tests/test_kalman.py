"""KalmanHedge tests: synthetic pairs with a known (constant or drifting) β."""

import numpy as np
import pandas as pd
import pytest

from pairs.hedge import KalmanHedge, OLSHedge

N = 600


def make(beta_path, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=N)
    b = 60 + np.cumsum(rng.normal(0, 0.8, N))
    a = 5 + beta_path * b + rng.normal(0, noise, N)
    return pd.Series(a, index=idx), pd.Series(b, index=idx)


def test_constant_beta_is_recovered():
    a, b = make(np.full(N, 1.5))
    kf = KalmanHedge(delta=1e-5).fit(a, b)
    assert kf.beta.iloc[-100:].mean() == pytest.approx(1.5, abs=0.05)


def test_tracks_a_drifting_relationship_better_than_ols():
    """β doubles over the sample. With hindsight OLS fits one compromise line; the Kalman
    filter, using only the past, should still sit much closer to A day by day.
    (β and α are only loosely separable when B moves slowly, so we test the fit of A
    and the direction of β, not β to the decimal.)"""
    true_beta = np.linspace(1.0, 2.0, N)
    a, b = make(true_beta, seed=1)
    kf = KalmanHedge(delta=1e-4).fit(a, b)
    ols = OLSHedge().fit(a, b)
    kalman_err = kf.innovation.iloc[100:].abs().mean()     # one-step-ahead, causal
    ols_err = (a - ols.alpha - ols.beta * b).iloc[100:].abs().mean()  # in-sample, hindsight
    assert kalman_err < ols_err / 2
    assert kf.beta.iloc[-1] - kf.beta.iloc[60] > 0.4       # β rose, as it truly did


def test_larger_delta_moves_faster():
    a, b = make(np.linspace(1.0, 2.0, N), seed=2)
    slow = KalmanHedge(delta=1e-6).fit(a, b).beta
    fast = KalmanHedge(delta=1e-3).fit(a, b).beta
    assert fast.diff().abs().mean() > slow.diff().abs().mean()


def test_filter_is_causal():
    """β on day t must not change when later prices are added (no look-ahead)."""
    a, b = make(np.linspace(1.0, 2.0, N), seed=3)
    full = KalmanHedge(delta=1e-4).fit(a, b).beta
    part = KalmanHedge(delta=1e-4).fit(a.iloc[:400], b.iloc[:400]).beta
    pd.testing.assert_series_equal(part, full.iloc[:400])


def test_spread_blank_during_startup():
    a, b = make(np.full(N, 1.5))
    kf = KalmanHedge(delta=1e-4, init_days=60).fit(a, b)
    s = kf.spread(a, b)
    assert s.iloc[:60].isna().all() and s.iloc[60:].notna().all()
    assert np.allclose(s.iloc[60:], a.iloc[60:] - kf.beta.iloc[60:] * b.iloc[60:])


def test_innovations_are_standardised():
    """If the model fits, e_t / √Q_t should have roughly unit variance."""
    a, b = make(np.full(N, 1.5), seed=4)
    kf = KalmanHedge(delta=1e-6).fit(a, b)
    z = (kf.innovation / np.sqrt(kf.innovation_var)).dropna()
    assert 0.7 < z.std() < 1.3
