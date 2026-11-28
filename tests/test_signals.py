"""SignalGenerator tests: hand-made z paths where the right position is obvious."""

import numpy as np
import pandas as pd
import pytest

from pairs.signals import ENTER_LONG, ENTER_SHORT, EXIT, STOP, SignalGenerator, proxy_returns


def zpath(values):
    return pd.Series(values, index=pd.bdate_range("2025-01-01", periods=len(values)),
                     dtype=float)


@pytest.fixture
def gen():
    return SignalGenerator(window=20, entry=2.0, exit=0.2, stop=4.0, reentry_after_stop=2.0)


def test_zscore_matches_hand_formula(gen):
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=60)).cumsum()
    z = gen.zscore(s)
    assert z.iloc[:19].isna().all()  # needs 20 days of history
    last = s.iloc[-20:]
    assert z.iloc[-1] == pytest.approx((s.iloc[-1] - last.mean()) / last.std(ddof=1))


def test_short_entry_and_exit(gen):
    out = gen.positions(zpath([0, 1.5, 2.1, 2.5, 1.0, 0.3, 0.1, 0.0]))
    assert out["position"].tolist() == [0, 0, -1, -1, -1, -1, 0, 0]
    assert out["event"].iloc[2] == ENTER_SHORT
    assert out["event"].iloc[6] == EXIT


def test_long_entry_exits_on_crossing_zero(gen):
    # jumps from −0.5 straight to +0.4: never inside ±0.2, but it crossed 0 → exit
    out = gen.positions(zpath([0, -2.2, -1.0, -0.5, 0.4]))
    assert out["position"].tolist() == [0, 1, 1, 1, 0]
    assert out["event"].iloc[1] == ENTER_LONG
    assert out["event"].iloc[4] == EXIT


def test_stop_loss_then_cooldown(gen):
    z = [2.1, 3.0, 4.2, 3.5, 2.5, 1.9, 2.3]
    #    in   hold stop  blocked→  free  re-enter
    out = gen.positions(zpath(z))
    assert out["position"].tolist() == [-1, -1, 0, 0, 0, 0, -1]
    assert out["event"].iloc[2] == STOP
    assert out["event"].iloc[6] == ENTER_SHORT


def test_no_entry_beyond_stop(gen):
    out = gen.positions(zpath([0, 4.5, 3.0, 1.0]))
    # 4.5 is past the stop → no entry; 3.0 the next day is a normal entry
    assert out["position"].tolist() == [0, 0, -1, -1]


def test_nan_warmup_stays_flat(gen):
    out = gen.positions(zpath([np.nan, np.nan, 2.5]))
    assert out["position"].tolist() == [0, 0, -1]


def test_no_look_ahead(gen):
    """Signals up to day t must not change when later days are added."""
    rng = np.random.default_rng(3)
    s = pd.Series(np.cumsum(rng.normal(size=300)),
                  index=pd.bdate_range("2023-01-02", periods=300))
    full = gen.run(s)
    for t in (100, 180, 250):
        part = gen.run(s.iloc[:t])
        pd.testing.assert_frame_equal(part, full.iloc[:t])


def test_warmup_equals_continuous_series(gen):
    rng = np.random.default_rng(4)
    s = pd.Series(np.cumsum(rng.normal(size=200)),
                  index=pd.bdate_range("2023-01-02", periods=200))
    is_, oos = s.iloc[:150], s.iloc[150:]
    z_oos = gen.zscore_with_warmup(is_, oos)
    assert not z_oos.isna().any()  # OOS day 1 already has a z
    pd.testing.assert_series_equal(z_oos, gen.zscore(s).loc[oos.index])


def test_proxy_returns_fill_next_day():
    """Signal on day 0 → filled at close of day 1 → first P&L on day 2."""
    idx = pd.bdate_range("2025-01-01", periods=5)
    spread = pd.Series([10.0, 10.0, 9.0, 8.0, 8.0], index=idx)
    sig = pd.DataFrame({"spread": spread, "position": [-1, -1, -1, -1, -1],
                        "event": [ENTER_SHORT, "", "", "", ""]}, index=idx)
    a = pd.Series(50.0, index=idx)
    b = pd.Series(40.0, index=idx)
    r = proxy_returns(sig, a, b, beta=1.0, cost_per_trade=0.0, borrow_annual=0.0)
    # day 1: just filled, no P&L yet; day 2: short spread gains 1 on gross 90
    assert r.iloc[1] == 0.0
    assert r.iloc[2] == pytest.approx(1 / 90)
    assert r.iloc[3] == pytest.approx(1 / 90)
