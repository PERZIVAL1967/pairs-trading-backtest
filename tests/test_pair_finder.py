"""PairFinder / OLSHedge tests on synthetic data where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from pairs.hedge import OLSHedge, half_life
from pairs.pair_finder import PairFinder

N = 625  # same length as our In-Sample


def random_walk(rng, n=N, start=50.0, vol=1.0):
    return start + np.cumsum(rng.normal(0, vol, n))


def ar1(rng, phi, n=N, vol=1.0):
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0, vol)
    return x


@pytest.fixture
def universe():
    """A = 1.5·B + 10 + stationary noise (cointegrated); C, D independent random walks."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2022-11-28", periods=N)
    b = random_walk(rng, start=60)
    a = 10 + 1.5 * b + ar1(rng, phi=0.8, vol=1.0)
    c = random_walk(rng, start=80)
    d = random_walk(rng, start=40)
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=idx)


def test_ols_recovers_known_beta(universe):
    h = OLSHedge().fit(universe["A"], universe["B"])
    assert h.beta == pytest.approx(1.5, abs=0.03)
    assert h.alpha == pytest.approx(10, abs=2.0)


def test_spread_is_task_formula(universe):
    h = OLSHedge().fit(universe["A"], universe["B"])
    s = h.spread(universe["A"], universe["B"])
    assert np.allclose(s, universe["A"] - h.beta * universe["B"])


def test_ols_needs_fit():
    with pytest.raises(RuntimeError):
        OLSHedge().spread(pd.Series([1.0]), pd.Series([1.0]))


def test_half_life_matches_ar1_theory():
    # AR(1) with φ: half-life = ln(0.5)/ln(φ). φ=0.9 → 6.58 days.
    rng = np.random.default_rng(1)
    s = pd.Series(ar1(rng, phi=0.9, n=5000))
    assert half_life(s) == pytest.approx(np.log(0.5) / np.log(0.9), rel=0.15)


def test_half_life_of_random_walk_is_long():
    rng = np.random.default_rng(2)
    hl = half_life(pd.Series(random_walk(rng, n=2000)))
    assert hl > 100  # no real pull back to a mean


def test_finds_the_cointegrated_pair(universe):
    pf = PairFinder(universe)
    res = pf.test_all()
    assert len(res) == 6  # 4 choose 2
    best = res.iloc[0]
    assert {best["a"], best["b"]} == {"A", "B"}
    assert best["p_value"] < 0.01
    assert bool(best["johansen_pass"])


def test_independent_walks_do_not_pass(universe):
    res = PairFinder(universe).test_all().set_index("pair")
    cd = res.loc["C/D"] if "C/D" in res.index else res.loc["D/C"]
    assert cd["p_value"] > 0.05


def test_ordering_keeps_lower_p(universe):
    pf = PairFinder(universe)
    p = pf.test_pair("B", "A")
    assert p.p_value <= p.p_value_reverse
    # whichever stock ended up as 'a', the stored β must match that ordering
    h = OLSHedge().fit(universe[p.a], universe[p.b])
    assert p.beta == pytest.approx(h.beta)


def test_top_pairs_respects_threshold(universe):
    pf = PairFinder(universe, max_p_value=0.05)
    top = pf.top_pairs(k=3)
    assert len(top) >= 1
    assert all(p.p_value < 0.05 for p in top)
    assert {top[0].a, top[0].b} == {"A", "B"}


def test_adjusted_p_values_are_never_smaller(universe):
    res = PairFinder(universe).test_all()
    assert (res["p_bonferroni"] >= res["p_value"] - 1e-12).all()
    assert (res["p_bh"] >= res["p_value"] - 1e-12).all()


def test_unique_tickers_skips_overlap():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-11-28", periods=N)
    b = random_walk(rng, start=60)
    df = pd.DataFrame({
        "B": b,
        "A1": 5 + 1.2 * b + ar1(rng, 0.7),
        "A2": 8 + 0.9 * b + ar1(rng, 0.7),
        "Z": random_walk(rng, start=30),
    }, index=idx)
    pf = PairFinder(df)
    overlapping = pf.top_pairs(k=3)
    unique = pf.top_pairs(k=3, unique_tickers=True)
    tickers = [t for p in unique for t in (p.a, p.b)]
    assert len(tickers) == len(set(tickers))
    assert len(unique) <= len(overlapping)
