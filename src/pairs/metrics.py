"""Stage 5 — the scorecard. Every number the task asks for, computed by hand in numpy.

Conventions (BRIEF D13–D15), stated once so the report can quote them:
- Daily returns r_t = equity_t / equity_{t−1} − 1; day 1 is measured against the
  starting capital.
- Annualise with 252 trading days. Risk-free rate = 0 (idle cash earns nothing, D13).
- CAGR = (final / start) ^ (252 / number of days) − 1.
- Sharpe = mean(r) / std(r) · √252.
- Sortino = mean(r) / downside deviation · √252, where
  downside deviation = √mean(min(r, 0)²) — only bad days count as risk.
- Max drawdown = the worst fall from a previous peak, in %. Its duration is the longest
  stretch spent below a previous peak (peak → back to that peak, or to the end if never).
- VaR 95% (historical, 1-day) = the loss exceeded on only 5% of days = −5th percentile of r.
  CVaR 95% = the average loss on those worst 5% of days. Parametric (normal) VaR is shown
  alongside as a cross-check.
- Win rate = share of round trips with net P&L > 0.
  Profit factor = sum of winning trades / |sum of losing trades|.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


class RiskMetrics:
    def __init__(self, equity: pd.Series, capital: float | None = None,
                 trades: pd.DataFrame | None = None, periods: int = 252,
                 var_level: float = 0.95, risk_free_annual: float = 0.0):
        self.equity = equity.astype(float)
        self.capital = float(capital if capital is not None else equity.iloc[0])
        self.returns = (self.equity.pct_change()
                        .fillna(self.equity.iloc[0] / self.capital - 1)).rename("return")
        self.trades = trades
        self.periods = periods
        self.level = var_level
        self.rf_daily = risk_free_annual / periods

    # --------------------------------------------------------------- return / risk
    def total_return(self) -> float:
        return self.equity.iloc[-1] / self.capital - 1

    def cagr(self) -> float:
        return (self.equity.iloc[-1] / self.capital) ** (self.periods / len(self.returns)) - 1

    def volatility(self) -> float:
        return float(self.returns.std() * np.sqrt(self.periods))

    def sharpe(self) -> float:
        ex = self.returns - self.rf_daily
        sd = ex.std()
        return float(ex.mean() / sd * np.sqrt(self.periods)) if sd > 0 else np.nan

    def sortino(self) -> float:
        ex = self.returns - self.rf_daily
        dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
        return float(ex.mean() / dd * np.sqrt(self.periods)) if dd > 0 else np.nan

    # --------------------------------------------------------------- drawdowns
    def drawdown(self) -> pd.Series:
        """Underwater curve: 0 at a new high, −0.12 when 12% below the best value so far.
        The starting capital counts as the first peak."""
        peak = self.equity.cummax().clip(lower=self.capital)
        return (self.equity / peak - 1).rename("drawdown")

    def max_drawdown(self) -> float:
        return float(self.drawdown().min())

    def max_drawdown_duration(self) -> tuple[int, int]:
        """Longest underwater stretch as (trading days, calendar days)."""
        under = (self.drawdown() < 0).to_numpy()
        idx = self.equity.index
        best = (0, 0)
        start = None
        for i, u in enumerate(np.append(under, False)):
            if u and start is None:
                start = i
            elif not u and start is not None:
                end = i - 1  # last underwater day
                length = end - start + 1
                if length > best[0]:
                    # from the peak day to the recovery day (or the last day if none)
                    cal = (idx[min(end + 1, len(idx) - 1)] - idx[max(start - 1, 0)]).days
                    best = (length, cal)
                start = None
        return best

    # --------------------------------------------------------------- tail risk
    def var(self) -> float:
        return float(-np.percentile(self.returns, 100 * (1 - self.level)))

    def cvar(self) -> float:
        cut = np.percentile(self.returns, 100 * (1 - self.level))
        return float(-self.returns[self.returns <= cut].mean())

    def var_parametric(self) -> float:
        return float(-(self.returns.mean() + norm.ppf(1 - self.level) * self.returns.std()))

    # --------------------------------------------------------------- trades
    def win_rate(self) -> float:
        if self.trades is None or not len(self.trades):
            return np.nan
        return float((self.trades["net_pnl"] > 0).mean())

    def profit_factor(self) -> float:
        if self.trades is None or not len(self.trades):
            return np.nan
        pnl = self.trades["net_pnl"]
        losses = -pnl[pnl < 0].sum()
        return float(pnl[pnl > 0].sum() / losses) if losses > 0 else np.inf

    # --------------------------------------------------------------- vs market
    def beta_to(self, bench_equity: pd.Series) -> tuple[float, float]:
        """(β, correlation) of daily returns vs a benchmark — ~0 for a market-neutral book."""
        b = bench_equity.pct_change().reindex(self.returns.index).fillna(0)
        cov = np.cov(self.returns, b)
        return float(cov[0, 1] / cov[1, 1]), float(np.corrcoef(self.returns, b)[0, 1])

    # --------------------------------------------------------------- one table
    def summary(self) -> pd.Series:
        dd_days, dd_cal = self.max_drawdown_duration()
        out = {
            "Start value, $": self.capital,
            "Final value, $": self.equity.iloc[-1],
            "Total return, %": 100 * self.total_return(),
            "CAGR, %": 100 * self.cagr(),
            "Volatility (ann.), %": 100 * self.volatility(),
            "Sharpe": self.sharpe(),
            "Sortino": self.sortino(),
            "Max drawdown, %": 100 * self.max_drawdown(),
            "Max DD duration, trading days": dd_days,
            "Max DD duration, calendar days": dd_cal,
            "VaR 95% (1-day, hist.), %": 100 * self.var(),
            "CVaR 95% (1-day, hist.), %": 100 * self.cvar(),
            "VaR 95% (parametric), %": 100 * self.var_parametric(),
        }
        if self.trades is not None:
            t = self.trades
            out |= {
                "Trades": len(t),
                "Win rate, %": 100 * self.win_rate(),
                "Profit factor": self.profit_factor(),
                "Avg trade, $": t["net_pnl"].mean() if len(t) else np.nan,
                "Avg holding, trading days": t["days"].mean() if len(t) else np.nan,
                "Stop-losses": int((t["reason"] == "stop").sum()) if len(t) else 0,
            }
        return pd.Series(out, name="value")
