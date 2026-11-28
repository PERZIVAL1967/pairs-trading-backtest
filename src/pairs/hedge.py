"""Hedge ratio β — how many shares of B offset one share of A.

The spread we trade is  Spread_t = P_A,t − β · P_B,t  (task, Stage 3).
If A and B are cointegrated, this spread wanders around a stable mean instead of drifting
away, and that mean-reversion is the whole trade.

OLSHedge (M2): regress P_A on P_B over In-Sample once; β is then FROZEN for Out-of-Sample.
Freezing is deliberate — re-fitting on OOS data would use the future.

KalmanHedge (M6, bonus) exposes the same interface with a β that changes every day.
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

    def fit(self, a: pd.Series, b: pd.Series) -> OLSHedge:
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


class KalmanHedge:
    """Time-varying hedge ratio (bonus, M6). BRIEF D16.

    The idea: instead of one β for the whole period, let β (and the intercept α) drift a
    little every day and re-estimate them from each new pair of prices — like a ship's
    navigator blending "where I thought we were" with "what the new sighting says".

    Model
        state     x_t = [β_t, α_t],  x_t = x_{t−1} + w_t,   w_t ~ N(0, V_w)   (random walk)
        observe   P_A,t = β_t · P_B,t + α_t + ε_t,             ε_t ~ N(0, V_e)
    Each day: predict (uncertainty grows by V_w) → see today's prices → the forecast
    error e_t = P_A,t − (β·P_B,t + α) nudges β and α by the Kalman gain.

    Settings, all fixed from In-Sample data only:
    - Start: OLS on the first `init_days` days gives the starting β, α and their
      uncertainty; V_e = that fit's residual variance ("how far A usually sits off the line").
    - δ sets how fast β may move: V_w = δ/(1−δ) · diag(1, mean(P_B)²). The second entry
      puts α's drift in the same dollar units as β's (a change of β moves A by ~P_B dollars).
      δ → 0 is the frozen OLS β; large δ chases every wiggle.
    - The filter is causal: β_t uses prices up to t only, so running it on IS+OOS in one go
      gives exactly the same IS values as running it on IS alone (tested).
    - The first `init_days` days are the start-up fit, not filtered; callers should not
      trade them (pipeline sets the spread there to NaN).
    """

    def __init__(self, delta: float = 1e-4, init_days: int = 60):
        self.delta = delta
        self.init_days = init_days
        self.beta: pd.Series | None = None
        self.alpha: pd.Series | None = None
        self.innovation: pd.Series | None = None  # forecast error e_t
        self.innovation_var: pd.Series | None = None  # its predicted variance Q_t
        self.obs_var: float | None = None

    def fit(self, a: pd.Series, b: pd.Series) -> KalmanHedge:
        a, b = a.align(b, join="inner")
        ya, xb = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        n, k = len(ya), self.init_days
        init = sm.OLS(ya[:k], sm.add_constant(xb[:k])).fit()
        x = np.array([init.params[1], init.params[0]])  # [β, α]
        p = np.diag([init.bse[1] ** 2, init.bse[0] ** 2])
        ve = float(init.resid.var())
        s = float(np.mean(xb[:k]))
        vw = self.delta / (1 - self.delta) * np.diag([1.0, s * s])

        beta, alpha = np.full(n, x[0]), np.full(n, x[1])
        e, q = np.full(n, np.nan), np.full(n, np.nan)
        for t in range(k, n):
            r = p + vw                          # predict: uncertainty grows
            h = np.array([xb[t], 1.0])
            q[t] = h @ r @ h + ve               # how big an error we expect
            e[t] = ya[t] - h @ x                # how big it actually is
            gain = r @ h / q[t]
            x = x + gain * e[t]                 # update: nudge β, α toward the data
            p = r - np.outer(gain, h) @ r
            beta[t], alpha[t] = x

        idx = a.index
        self.beta = pd.Series(beta, index=idx, name="beta")
        self.alpha = pd.Series(alpha, index=idx, name="alpha")
        self.innovation = pd.Series(e, index=idx, name="innovation")
        self.innovation_var = pd.Series(q, index=idx, name="innovation_var")
        self.obs_var = ve
        return self

    def beta_series(self, index: pd.Index) -> pd.Series:
        self._check()
        return self.beta.reindex(index)

    def spread(self, a: pd.Series, b: pd.Series) -> pd.Series:
        """Task formula with today's β: P_A,t − β_t · P_B,t. NaN during the start-up fit."""
        self._check()
        s = (a - self.beta.reindex(a.index) * b).rename("spread")
        s.iloc[: self.init_days] = np.nan
        return s

    def _check(self):
        if self.beta is None:
            raise RuntimeError("fit() first")
