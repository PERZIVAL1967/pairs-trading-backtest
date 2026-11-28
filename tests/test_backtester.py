"""Backtester tests (BRIEF §6, tests 3–5): a trade worked out on paper, zero-cost sanity,
and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from pairs.backtester import Backtester, CostModel, PairInput
from pairs.signals import SignalGenerator


def toy():
    """6 days. Signal 'short the spread' after day 0, 'flat' after day 3.
    → open at day-1 close, close at day-4 close."""
    idx = pd.bdate_range("2025-01-06", periods=6)
    prices = pd.DataFrame({"A": [100, 100, 98, 97, 96, 96],
                           "B": [50, 50, 50, 50, 50, 50]}, index=idx, dtype=float)
    pos = pd.Series([-1, -1, -1, 0, 0, 0], index=idx)
    pair = PairInput("A/B", "A", "B", position=pos, beta=pd.Series(1.0, index=idx))
    return prices, pair


def test_hand_computed_trade():
    """Every number below is worked out on paper (also in docs/EXPLAINER.md style).

    Capital 15,000 → shares_A = 15,000 / (100 + 1·50) = 100, shares_B = 100.
    Day 1 open:  sell 100 A at 100·(1−0.0002) = 99.98 → +9,998.00, commission 4.9990
                 buy  100 B at  50·(1+0.0002) = 50.01 → −5,001.00, commission 2.5005
    Borrow on the short A, nights after day 1, 2, 3 (closes 100, 98, 97):
                 0.015/252 · 100·(100 + 98 + 97) = 1.755952…
    Day 4 close: buy  100 A at 96·1.0002 = 96.0192 → −9,601.92, commission 4.80096
                 sell 100 B at 50·0.9998 = 49.99   → +4,999.00, commission 2.4995
    Net = 9,998 − 5,001 − 9,601.92 + 4,999 − (4.999 + 2.5005 + 4.80096 + 2.4995)
          − 1.755952 = 377.524088
    Gross (at plain closes, no costs) = 100·(100 − 96) + 100·(50 − 50) = 400
    """
    prices, pair = toy()
    res = Backtester(prices, [pair], capital=15_000, costs=CostModel()).run()
    t = res.trades.iloc[0]

    borrow = 0.015 / 252 * 100 * (100 + 98 + 97)
    commission = 4.999 + 2.5005 + 4.80096 + 2.4995
    net = 9_998 - 5_001 - 9_601.92 + 4_999 - commission - borrow

    assert len(res.trades) == 1
    assert (t["shares_a"], t["shares_b"]) == (-100, 100)
    assert t["entry_date"] == prices.index[1] and t["exit_date"] == prices.index[4]
    assert t["gross_pnl"] == pytest.approx(400)
    assert t["commission"] == pytest.approx(commission)
    assert t["slippage"] == pytest.approx(100 * (0.02 + 0.01 + 0.0192 + 0.01))
    assert t["borrow"] == pytest.approx(borrow)
    assert t["net_pnl"] == pytest.approx(net)
    assert net == pytest.approx(377.524088, abs=1e-6)
    assert res.equity["total"].iloc[-1] == pytest.approx(15_000 + net)
    assert t["days"] == 3


def test_signal_day_equity_untouched():
    """The signal fires after day 0's close; nothing can happen on day 0 itself."""
    prices, pair = toy()
    res = Backtester(prices, [pair], capital=15_000).run()
    assert res.equity["total"].iloc[0] == 15_000
    assert (res.shares["A/B"].iloc[0] == 0).all()
    assert (res.shares["A/B"].iloc[1] == [-100, 100]).all()


def test_zero_costs_net_equals_gross():
    prices, pair = toy()
    res = Backtester(prices, [pair], capital=15_000, costs=CostModel.free()).run()
    t = res.trades.iloc[0]
    assert t["net_pnl"] == pytest.approx(t["gross_pnl"])
    assert res.equity["total"].iloc[-1] == pytest.approx(15_000 + 400)


def test_trade_log_adds_up_to_equity():
    prices, pair = synthetic(seed=5)
    res = Backtester(prices, [pair], capital=50_000).run()
    assert len(res.trades) > 3
    assert res.trades["net_pnl"].sum() == pytest.approx(
        res.equity["total"].iloc[-1] - 50_000)
    c = res.costs.sum()
    assert c["commission"] == pytest.approx(res.trades["commission"].sum())
    assert c["borrow"] == pytest.approx(res.trades["borrow"].sum())


def test_force_close_at_end():
    prices, pair = toy()
    pair.position = pd.Series(-1, index=prices.index)  # never told to exit
    res = Backtester(prices, [pair], capital=15_000).run()
    assert res.trades.iloc[0]["reason"] == "end"
    assert (res.shares["A/B"].iloc[-1] == 0).all()


def test_long_spread_signs():
    prices, pair = toy()
    pair.position = -pair.position  # long the spread: long A, short B
    res = Backtester(prices, [pair], capital=15_000, costs=CostModel.free()).run()
    t = res.trades.iloc[0]
    assert (t["shares_a"], t["shares_b"]) == (100, -100)
    assert t["gross_pnl"] == pytest.approx(-400)


def synthetic(seed, n=300):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    b = 60 + np.cumsum(rng.normal(0, 0.8, n))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.85 * noise[t - 1] + rng.normal(0, 0.6)
    a = 5 + 1.2 * b + noise
    prices = pd.DataFrame({"A": a, "B": b}, index=idx)
    sig = SignalGenerator(window=20).run(prices["A"] - 1.2 * prices["B"])
    pair = PairInput("A/B", "A", "B", position=sig["position"],
                     beta=pd.Series(1.2, index=idx), event=sig["event"])
    return prices, pair


def test_no_look_ahead_full_pipeline():
    """Scramble every price after day t: signals + equity up to day t must not change."""
    prices, _ = synthetic(seed=9)
    t = 200

    def equity(px):
        sig = SignalGenerator(window=20).run(px["A"] - 1.2 * px["B"])
        pair = PairInput("A/B", "A", "B", sig["position"], pd.Series(1.2, index=px.index))
        return Backtester(px, [pair], capital=50_000, close_at_end=False).run().equity

    base = equity(prices)
    shocked = prices.copy()
    shocked.iloc[t + 1:] *= np.random.default_rng(0).uniform(0.7, 1.3, shocked.iloc[t + 1:].shape)
    pd.testing.assert_frame_equal(base.iloc[:t + 1], equity(shocked).iloc[:t + 1])
