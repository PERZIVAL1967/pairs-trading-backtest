"""RiskMetrics on tiny equity paths where every answer can be checked by hand (BRIEF §6.6)."""

import numpy as np
import pandas as pd
import pytest

from pairs.metrics import RiskMetrics


def eq(values, start="2025-01-06"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_max_drawdown_and_duration():
    # peak 120 → trough 90 = −25%; underwater days 2, 3 (back above at 130);
    # then 100 < 130 for the last day only
    m = RiskMetrics(eq([100, 120, 90, 95, 130, 100]), capital=100)
    assert m.max_drawdown() == pytest.approx(90 / 120 - 1)
    days, cal = m.max_drawdown_duration()
    assert days == 2
    assert cal == 3  # Tue (peak 120) → Fri (recovery 130) in calendar days


def test_drawdown_counts_capital_as_first_peak():
    m = RiskMetrics(eq([95, 90, 99]), capital=100)
    assert m.max_drawdown() == pytest.approx(-0.10)
    assert m.max_drawdown_duration()[0] == 3  # never recovered


def test_returns_start_from_capital():
    m = RiskMetrics(eq([110, 121]), capital=100)
    assert m.returns.tolist() == pytest.approx([0.10, 0.10])


def test_cagr_doubling_in_one_year():
    path = 100 * 2 ** (np.arange(1, 253) / 252)
    assert RiskMetrics(eq(path), capital=100).cagr() == pytest.approx(1.0)


def test_var_cvar_match_percentile():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0002, 0.01, 1000)
    m = RiskMetrics(eq(100 * np.cumprod(1 + r)), capital=100)
    assert m.var() == pytest.approx(-np.percentile(r, 5))
    assert m.cvar() == pytest.approx(-r[r <= np.percentile(r, 5)].mean())
    assert m.cvar() >= m.var()
    assert m.var_parametric() == pytest.approx(-(r.mean() - 1.6448536 * r.std(ddof=1)), rel=1e-6)


def test_sharpe_and_sortino_by_hand():
    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    m = RiskMetrics(eq(100 * np.cumprod(1 + r)), capital=100)
    assert m.sharpe() == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    down = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert m.sortino() == pytest.approx(r.mean() / down * np.sqrt(252))


def test_trade_metrics():
    trades = pd.DataFrame({"net_pnl": [300.0, -100.0, 200.0, -200.0],
                           "days": [5, 3, 8, 4], "reason": ["exit", "exit", "exit", "stop"]})
    m = RiskMetrics(eq([100, 101]), capital=100, trades=trades)
    assert m.win_rate() == 0.5
    assert m.profit_factor() == pytest.approx(500 / 300)
    s = m.summary()
    assert s["Trades"] == 4 and s["Stop-losses"] == 1


def test_beta_to_itself_is_one():
    rng = np.random.default_rng(1)
    e = eq(100 * np.cumprod(1 + rng.normal(0, 0.01, 200)))
    beta, corr = RiskMetrics(e, capital=e.iloc[0]).beta_to(e)
    assert beta == pytest.approx(1.0) and corr == pytest.approx(1.0)
