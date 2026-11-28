"""Glue: pairs + prices → Backtester inputs → result. Used by the notebooks and run.py.

`period="is"`  — signals and trading on In-Sample (for checking choices like N).
`period="oos"` — the real test: β frozen from IS, z warmed up on the last N−1 IS days,
                 state machine starts flat on OOS day 1 (BRIEF D19).
"""

from __future__ import annotations

import pandas as pd

from pairs.backtester import Backtester, BacktestResult, CostModel, PairInput
from pairs.data import DataLoader
from pairs.pair_finder import Pair, PairFinder
from pairs.signals import SignalGenerator


def selected_pairs(cfg: dict, prices_is: pd.DataFrame) -> list[Pair]:
    pf = PairFinder(prices_is, max_p_value=cfg["pairs"]["max_p_value"])
    return pf.top_pairs(k=cfg["pairs"]["top_k"], unique_tickers=cfg["pairs"]["unique_tickers"])


def pair_inputs(pairs: list[Pair], prices_is: pd.DataFrame, prices_oos: pd.DataFrame,
                gen: SignalGenerator, period: str) -> tuple[list[PairInput], dict]:
    inputs, signals = [], {}
    for p in pairs:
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


def backtest(cfg: dict, period: str, window: int | None = None,
             pairs: list[Pair] | None = None) -> tuple[BacktestResult, dict, list[Pair]]:
    loader = DataLoader(cfg)
    split = loader.split(loader.load())
    px_is, px_oos = loader.stocks(split.in_sample), loader.stocks(split.out_of_sample)
    pairs = pairs or selected_pairs(cfg, px_is)
    gen = SignalGenerator.from_config(cfg, window=window)
    inputs, signals = pair_inputs(pairs, px_is, px_oos, gen, period)
    prices = px_is if period == "is" else px_oos
    res = Backtester(prices, inputs, capital=cfg["backtest"]["capital"],
                     costs=CostModel.from_config(cfg)).run()
    res.meta.update(period=period, window=gen.window, pairs=[p.name for p in pairs],
                    start=prices.index[0], end=prices.index[-1])
    return res, signals, pairs
