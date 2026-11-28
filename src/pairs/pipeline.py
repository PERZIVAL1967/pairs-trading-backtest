"""Glue: pairs + prices → Backtester inputs → result. Used by the notebooks and run.py.

`period="is"`  — signals and trading on In-Sample (for checking choices like N).
`period="oos"` — the real test: β frozen from IS, z warmed up on the last N−1 IS days,
                 state machine starts flat on OOS day 1 (BRIEF D19).
"""

from __future__ import annotations

import pandas as pd

from pairs.backtester import Backtester, BacktestResult, CostModel, PairInput
from pairs.data import DataLoader
from pairs.hedge import KalmanHedge
from pairs.pair_finder import Pair, PairFinder
from pairs.signals import SignalGenerator


def selected_pairs(cfg: dict, prices_is: pd.DataFrame) -> list[Pair]:
    pf = PairFinder(prices_is, max_p_value=cfg["pairs"]["max_p_value"])
    return pf.top_pairs(k=cfg["pairs"]["top_k"], unique_tickers=cfg["pairs"]["unique_tickers"])


def pair_inputs(pairs: list[Pair], prices_is: pd.DataFrame, prices_oos: pd.DataFrame,
                gen: SignalGenerator, period: str, hedge: str = "ols",
                delta: float = 1e-4, init_days: int = 60) -> tuple[list[PairInput], dict]:
    inputs, signals = [], {}
    for p in pairs:
        if hedge == "kalman":
            inputs_k, sig = _kalman_pair(p, prices_is, prices_oos, gen, period, delta,
                                         init_days)
            signals[p.name] = sig
            inputs.append(inputs_k)
            continue
        s_is = prices_is[p.a] - p.beta * prices_is[p.b]
        if period == "is":
            sig = gen.run(s_is)
        else:
            s_oos = prices_oos[p.a] - p.beta * prices_oos[p.b]
            sig = gen.positions(gen.zscore_with_warmup(s_is, s_oos))
            sig.insert(0, "spread", s_oos)
        signals[p.name] = sig
        idx = sig.index
        inputs.append(PairInput(p.name, p.a, p.b, sig["position"],
                                pd.Series(p.beta, index=idx), sig["event"]))
    return inputs, signals


def _kalman_pair(p: Pair, prices_is, prices_oos, gen, period, delta, init_days):
    """Kalman β run causally over IS+OOS in one pass (values at t use data ≤ t only).
    Spread = A − β_t·B; same rolling z and rules as the OLS version, so the two differ
    only in β. On OOS the rolling z is warmed up by the IS tail, as for OLS (D7, D19)."""
    full = pd.concat([prices_is, prices_oos]) if period == "oos" else prices_is
    kf = KalmanHedge(delta=delta, init_days=init_days).fit(full[p.a], full[p.b])
    spread = kf.spread(full[p.a], full[p.b])
    z = gen.zscore(spread)
    idx = prices_is.index if period == "is" else prices_oos.index
    sig = gen.positions(z.loc[idx])
    sig.insert(0, "spread", spread.loc[idx])
    sig["beta"] = kf.beta.loc[idx]
    return PairInput(p.name, p.a, p.b, sig["position"], kf.beta.loc[idx], sig["event"]), sig


def backtest(cfg: dict, period: str, window: int | None = None,
             pairs: list[Pair] | None = None, hedge: str = "ols",
             delta: float | None = None) -> tuple[BacktestResult, dict, list[Pair]]:
    loader = DataLoader(cfg)
    split = loader.split(loader.load())
    px_is, px_oos = loader.stocks(split.in_sample), loader.stocks(split.out_of_sample)
    pairs = pairs or selected_pairs(cfg, px_is)
    gen = SignalGenerator.from_config(cfg, window=window)
    k = cfg["kalman"]
    inputs, signals = pair_inputs(pairs, px_is, px_oos, gen, period, hedge=hedge,
                                  delta=delta or k["delta"], init_days=k["init_days"])
    prices = px_is if period == "is" else px_oos
    res = Backtester(prices, inputs, capital=cfg["backtest"]["capital"],
                     costs=CostModel.from_config(cfg)).run()
    res.meta.update(period=period, window=gen.window, hedge=hedge, pairs=[p.name for p in pairs],
                    start=prices.index[0], end=prices.index[-1])
    return res, signals, pairs
