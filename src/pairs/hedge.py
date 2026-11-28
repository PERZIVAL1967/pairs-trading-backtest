"""Hedge ratio β — how many shares of B offset one share of A.

The spread we trade is  Spread_t = P_A,t − β · P_B,t  (task, Stage 3).
If A and B are cointegrated, this spread wanders around a stable mean instead of drifting
away, and that mean-reversion is the whole trade.

OLSHedge (M2): regress P_A on P_B over In-Sample once; β is then FROZEN for Out-of-Sample.
Freezing is deliberate — re-fitting on OOS data would use the future.

KalmanHedge (M6, bonus) will expose the same interface with a β that changes every day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


class OLSHedge:
    """P_A = α + β · P_B + ε, fitted by ordinary least squares on In-Sample prices."""

    def __init__(self):
        self.alpha: float | None = None
        self.beta: float | None = None
        self.r_squared: float | None = None

    def fit(self, a: pd.Series, b: pd.Series) -> "OLSHedge":
        a, b = a.align(b, join="inner")
        model = sm.OLS(a.to_numpy(), sm.add_constant(b.to_numpy())).fit()
        self.alpha, self.beta = float(model.params[0]), float(model.params[1])
        self.r_squared = float(model.rsquared)
        return self

    def beta_series(self, index: pd.Index) -> pd.Series:
        """β on every date — constant for OLS; the Kalman version varies."""
        self._check()
        return pd.Series(self.beta, index=index, name="beta")

    def spread(self, a: pd.Series, b: pd.Series) -> pd.Series:
        """Task formula: P_A − β·P_B. The intercept α is left out on purpose — the
        rolling z-score subtracts the spread's own mean, so α would cancel anyway."""
        self._check()
        return (a - self.beta * b).rename("spread")

    def _check(self):
        if self.beta is None:
            raise RuntimeError("fit() first")


def half_life(spread: pd.Series) -> float:
    """Mean-reversion half-life in days, from an AR(1) fit:  Δs_t = λ · s_{t−1} + c.

    λ < 0 means the spread is pulled back toward its mean; half-life = −ln 2 / λ is how
    many days it takes for half of a gap to close. Useful sanity check against the
    z-score window N: a pair with a 100-day half-life is too slow for a 20–30 day window.
    """
    s = spread.dropna()
    lagged, delta = s.shift(1).iloc[1:], s.diff().iloc[1:]
    lam = sm.OLS(delta.to_numpy(), sm.add_constant(lagged.to_numpy())).fit().params[1]
    return float(-np.log(2) / lam) if lam < 0 else float("inf")
