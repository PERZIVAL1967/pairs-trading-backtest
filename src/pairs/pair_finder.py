"""Stage 2 — find cointegrated pairs on In-Sample data only.

Cointegration in one paragraph
------------------------------
Two prices can each wander randomly (non-stationary) yet stay tied together, like a dog on
a leash: you can't predict where either goes, but the distance between them keeps snapping
back. Formally, A and B are cointegrated if some combination A − β·B is stationary.
Correlation is not enough — two stocks can move together day to day and still drift apart
for good (BNY vs STT in 2024).

Engle–Granger test (1987), what `statsmodels.tsa.stattools.coint` does:
  1. regress A on B by OLS → residuals = the spread;
  2. run an ADF unit-root test on those residuals.
  H0: no cointegration (the spread is a random walk). A small p-value rejects H0.
The test is ASYMMETRIC — A-on-B and B-on-A give different p-values — so we run both
orderings and keep the better one, recording which stock is "A" (the dependent leg).

Johansen test (1991) is order-free and is run on the chosen pairs as a cross-check.

Multiple testing: 16 stocks → 120 pairs. At a 5% threshold, ~6 pairs would "pass" by
pure luck even if nothing were cointegrated. The task's rule is raw p < 0.05, which we
apply; Bonferroni and Benjamini–Hochberg adjusted p-values are reported alongside so the
report can say honestly how much of the evidence survives the correction.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from pairs.hedge import OLSHedge, half_life


@dataclass
class Pair:
    a: str  # dependent leg:  Spread = P_a − β · P_b
    b: str
    p_value: float  # Engle–Granger, better of the two orderings
    p_value_reverse: float  # the other ordering, for the record
    eg_stat: float
    beta: float
    alpha: float
    r_squared: float
    half_life: float
    p_bonferroni: float = float("nan")
    p_bh: float = float("nan")  # Benjamini–Hochberg (false-discovery-rate) adjusted
    johansen_trace: float = float("nan")
    johansen_crit95: float = float("nan")

    @property
    def name(self) -> str:
        return f"{self.a}/{self.b}"

    @property
    def johansen_pass(self) -> bool:
        return self.johansen_trace > self.johansen_crit95


class PairFinder:
    def __init__(self, prices_is: pd.DataFrame, max_p_value: float = 0.05):
        self.prices = prices_is
        self.max_p_value = max_p_value
        self.results: pd.DataFrame | None = None
        self._pairs: dict[str, Pair] = {}

    # ---------------------------------------------------------------- one pair
    @staticmethod
    def engle_granger(a: pd.Series, b: pd.Series) -> tuple[float, float]:
        """(test statistic, p-value) for 'a regressed on b'."""
        stat, p, _ = coint(a, b, trend="c", autolag="aic")
        return float(stat), float(p)

    @staticmethod
    def johansen(a: pd.Series, b: pd.Series) -> tuple[float, float]:
        """Trace statistic for 'rank 0' (no cointegration) and its 95% critical value.
        trace > critical → reject 'no cointegration'."""
        # statsmodels' eigen-solver can return ~1e-17 imaginary parts and warns when
        # casting them away; the values are real by construction, so the warning is noise.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
            res = coint_johansen(pd.concat([a, b], axis=1).to_numpy(), det_order=0,
                                 k_ar_diff=1)
        return float(res.lr1[0]), float(res.cvt[0, 1])

    def test_pair(self, x: str, y: str) -> Pair:
        px, py = self.prices[x], self.prices[y]
        stat_xy, p_xy = self.engle_granger(px, py)
        stat_yx, p_yx = self.engle_granger(py, px)
        if p_xy <= p_yx:
            a, b, stat, p, p_rev = x, y, stat_xy, p_xy, p_yx
        else:
            a, b, stat, p, p_rev = y, x, stat_yx, p_yx, p_xy
        hedge = OLSHedge().fit(self.prices[a], self.prices[b])
        return Pair(
            a=a, b=b, p_value=p, p_value_reverse=p_rev, eg_stat=stat,
            beta=hedge.beta, alpha=hedge.alpha, r_squared=hedge.r_squared,
            half_life=half_life(hedge.spread(self.prices[a], self.prices[b])),
        )

    # ---------------------------------------------------------------- all pairs
    def test_all(self) -> pd.DataFrame:
        """Every combination, ranked by p-value, with adjusted p-values and Johansen."""
        pairs = [self.test_pair(x, y) for x, y in combinations(self.prices.columns, 2)]
        raw = [p.p_value for p in pairs]
        bonf = multipletests(raw, method="bonferroni")[1]
        bh = multipletests(raw, method="fdr_bh")[1]
        for p, pb, ph in zip(pairs, bonf, bh):
            p.p_bonferroni, p.p_bh = float(pb), float(ph)
            p.johansen_trace, p.johansen_crit95 = self.johansen(
                self.prices[p.a], self.prices[p.b])
        self._pairs = {p.name: p for p in pairs}

        df = pd.DataFrame([asdict(p) | {"pair": p.name, "johansen_pass": p.johansen_pass}
                           for p in pairs])
        df = df.sort_values("p_value").reset_index(drop=True)
        df.index = df.index + 1
        df.index.name = "rank"
        cols = ["pair", "a", "b", "p_value", "p_value_reverse", "p_bh", "p_bonferroni",
                "beta", "alpha", "r_squared", "half_life", "johansen_trace",
                "johansen_crit95", "johansen_pass", "eg_stat"]
        self.results = df[cols]
        return self.results

    def top_pairs(self, k: int = 3, unique_tickers: bool = False) -> list[Pair]:
        """The k lowest-p pairs with p strictly below the threshold.

        unique_tickers=True skips a pair that reuses a stock already chosen — fewer
        overlapping bets, but a looser reading of 'top-3 by p-value'. Returns fewer than
        k pairs if fewer pass; the caller decides what to do (BRIEF D1: sector fallback).
        """
        if self.results is None:
            self.test_all()
        chosen: list[Pair] = []
        used: set[str] = set()
        for row in self.results.itertuples():
            if row.p_value >= self.max_p_value or len(chosen) == k:
                break
            if unique_tickers and ({row.a, row.b} & used):
                continue
            chosen.append(self._pairs[row.pair])
            used |= {row.a, row.b}
        return chosen
