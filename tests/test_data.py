"""DataLoader tests — offline, on synthetic prices, plus checks on the frozen file."""

import numpy as np
import pandas as pd
import pytest

from pairs.config import load_config
from pairs.data import DataLoader


def synthetic(days=1004, start="2022-11-28", cols=("A", "B")):
    idx = pd.bdate_range(start, periods=days, name="date")
    rng = np.random.default_rng(0)
    data = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, len(cols))), axis=0))
    return pd.DataFrame(data, index=idx, columns=list(cols))


def test_clean_fills_short_gap():
    p = synthetic()
    p.iloc[10:12, 0] = np.nan  # two missing days
    out = DataLoader.clean(p)
    assert out.isna().sum().sum() == 0
    assert out.iloc[11, 0] == out.iloc[9, 0]  # carried forward, not invented


def test_clean_refuses_long_gap():
    p = synthetic()
    p.iloc[10:20, 0] = np.nan
    with pytest.raises(ValueError, match="Gaps longer"):
        DataLoader.clean(p)


def test_clean_refuses_non_positive():
    p = synthetic()
    p.iloc[5, 1] = 0.0
    with pytest.raises(ValueError, match="Non-positive"):
        DataLoader.clean(p)


def test_split_is_disjoint_complete_and_ordered():
    loader = DataLoader(load_config())
    p = synthetic()
    s = loader.split(p)
    assert len(s.in_sample) + len(s.out_of_sample) == len(p)
    assert s.in_sample.index.max() < s.out_of_sample.index.min()  # no overlap, no leakage
    assert s.out_of_sample.index[0] == s.split_date


def test_split_date_is_two_and_a_half_years_in():
    loader = DataLoader(load_config())
    s = loader.split(synthetic())
    assert s.split_date >= pd.Timestamp("2025-05-28")
    assert s.split_date <= pd.Timestamp("2025-06-03")  # first business day on/after


# ---------------------------------------------------------------- the frozen dataset
@pytest.fixture(scope="module")
def frozen():
    loader = DataLoader(load_config())
    if not loader.cache.exists():
        pytest.skip("data/raw/prices.csv not downloaded yet")
    return loader, loader.load()


def test_frozen_has_every_symbol(frozen):
    loader, prices = frozen
    assert list(prices.columns) == loader.tickers + loader.benchmarks


def test_frozen_covers_four_years(frozen):
    _, prices = frozen
    assert prices.index[0] <= pd.Timestamp("2022-12-01")
    assert prices.index[-1] >= pd.Timestamp("2026-11-20")
    assert 990 <= len(prices) <= 1015  # ~252 trading days a year


def test_frozen_split_sizes(frozen):
    loader, prices = frozen
    s = loader.split(prices)
    assert 615 <= len(s.in_sample) <= 635      # 2.5 years
    assert 370 <= len(s.out_of_sample) <= 390  # 1.5 years
