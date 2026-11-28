"""Stage 4 — replay history day by day with real share counts and every cost.

What happens each trading day t, for each pair
----------------------------------------------
1. Read the position the SignalGenerator wanted after YESTERDAY's close (t−1).
2. If it differs from what we hold, trade at TODAY's close (t) — the earliest price we
   could really have got after seeing yesterday's signal (BRIEF D8).
   - Closing: buy back the short leg, sell the long leg.
   - Opening: size so both legs together are worth the pair's capital (1× gross, D11):
         shares_A = capital / (P_A + |β|·P_B),   shares_B = β · shares_A
     Long the spread = long A, short B; short the spread = the reverse.
     Shares are whole numbers and stay fixed until the trade is closed.
3. Costs (D12), all coming out of cash:
   - slippage: every fill is 0.02% worse than the close (buy higher, sell lower);
   - commission: 0.05% of each fill's value;
   - borrow: 1.5% a year / 252 on the short leg's value, for every night it is held.
4. Mark to market: equity = cash + shares × today's close.

On the last day any open trade is force-closed (D20) so every cost is realised and the
trade log adds up to the equity curve.

Short-sale proceeds simply sit in cash and earn nothing (D13); real brokers hold them as
collateral, which changes nothing in this accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    commission: float = 0.0005
    slippage: float = 0.0002
    borrow_annual: float = 0.015
    days_per_year: int = 252

    def fill_price(self, close: float, qty: float) -> float:
        """Price we actually get: a bit above the close when buying (qty > 0), below
        when selling (qty < 0)."""
        return close * (1 + self.slippage * np.sign(qty))

    def commission_on(self, notional: float) -> float:
        return self.commission * abs(notional)

    def borrow_for_one_day(self, short_value: float) -> float:
        return self.borrow_annual / self.days_per_year * abs(short_value)

    @classmethod
    def from_config(cls, cfg: dict) -> CostModel:
        c = cfg["costs"]
        return cls(c["commission"], c["slippage"], c["short_borrow_annual"],
                   c["days_per_year"])

    @classmethod
    def free(cls) -> CostModel:
        return cls(0.0, 0.0, 0.0)


@dataclass
class PairInput:
    """Everything the Backtester needs about one pair. `position` is the SignalGenerator
    output (+1/−1/0 after each close); `beta` is the hedge ratio known on each day —
    constant for OLS, moving for Kalman (M6)."""
    name: str
    a: str
    b: str
    position: pd.Series
    beta: pd.Series
    event: pd.Series | None = None  # why the signal changed (exit / stop), for the log


@dataclass
class BacktestResult:
    equity: pd.DataFrame          # one column per pair + "total"
    returns: pd.Series            # daily return of the total
    trades: pd.DataFrame          # one row per round trip
    shares: dict[str, pd.DataFrame]  # daily share counts per pair
    costs: pd.DataFrame           # daily commission / slippage / borrow, all pairs
    capital: float = 100_000.0
    meta: dict = field(default_factory=dict)


class Backtester:
    def __init__(self, prices: pd.DataFrame, pairs: list[PairInput],
                 capital: float = 100_000.0, costs: CostModel | None = None,
                 close_at_end: bool = True):
        self.prices = prices
        self.pairs = pairs
        self.capital = float(capital)
        self.costs = costs or CostModel()
        self.close_at_end = close_at_end

    def run(self) -> BacktestResult:
        cap = self.capital / len(self.pairs)  # equal split (D11)
        equity, trades, shares, costs = {}, [], {}, []
        for p in self.pairs:
            eq, tr, sh, co = self._run_pair(p, cap)
            equity[p.name], shares[p.name] = eq, sh
            trades += tr
            costs.append(co)
        eq = pd.DataFrame(equity)
        eq["total"] = eq.sum(axis=1)
        returns = eq["total"].pct_change().fillna(eq["total"].iloc[0] / self.capital - 1)
        tr = pd.DataFrame(trades)
        if len(tr):
            tr = tr.sort_values(["entry_date", "pair"]).reset_index(drop=True)
        return BacktestResult(equity=eq, returns=returns.rename("return"), trades=tr,
                              shares=shares, costs=sum(costs), capital=self.capital)

    # ------------------------------------------------------------------ one pair
    def _run_pair(self, p: PairInput, cap: float):
        dates = self.prices.index
        pa = self.prices[p.a].to_numpy(dtype=float)
        pb = self.prices[p.b].to_numpy(dtype=float)
        want = p.position.reindex(dates).fillna(0).to_numpy(dtype=int)
        beta = p.beta.reindex(dates).ffill().to_numpy(dtype=float)
        why = (p.event.reindex(dates).fillna("") if p.event is not None
               else pd.Series("", index=dates)).to_numpy()

        cash, n_a, n_b, side = cap, 0, 0, 0
        eq = np.empty(len(dates))
        sh = np.zeros((len(dates), 2), dtype=int)
        cost = np.zeros((len(dates), 3))  # commission, slippage, borrow
        trades: list[dict] = []
        open_trade: dict | None = None
        last = len(dates) - 1

        def fill(qty, close, i, t):
            """Trade qty shares at today's close with slippage + commission."""
            nonlocal cash
            if qty == 0:
                return
            px = self.costs.fill_price(close, qty)
            comm = self.costs.commission_on(qty * px)
            slip = abs(qty) * abs(px - close)
            cash -= qty * px + comm
            cost[i, 0] += comm
            cost[i, 1] += slip
            t["commission"] += comm
            t["slippage"] += slip

        for i in range(len(dates)):
            target = want[i - 1] if i > 0 else 0  # yesterday's signal, filled today
            if self.close_at_end and i == last:
                target = 0

            if target != side and side != 0:  # close the open trade
                t = open_trade
                fill(-n_a, pa[i], i, t)
                fill(-n_b, pb[i], i, t)
                t.update(
                    exit_date=dates[i], exit_price_a=pa[i], exit_price_b=pb[i],
                    reason=("end" if (self.close_at_end and i == last and want[i - 1] != 0)
                            else (why[i - 1] or "exit")),
                    days=i - t["_i"],
                )
                t["gross_pnl"] = (n_a * (pa[i] - t["entry_price_a"])
                                  + n_b * (pb[i] - t["entry_price_b"]))
                t["net_pnl"] = t["gross_pnl"] - t["commission"] - t["slippage"] - t["borrow"]
                t["return_on_capital"] = t["net_pnl"] / cap
                t.pop("_i")
                trades.append(t)
                n_a = n_b = side = 0
                open_trade = None

            if target != side and target != 0:  # open a new trade
                b_t = beta[i - 1]  # β known when the signal fired
                base = round(cap / (pa[i] + abs(b_t) * pb[i]))
                n_a = target * base
                n_b = -target * round(b_t * base)
                side = target
                open_trade = dict(
                    pair=p.name, side="long spread" if side == 1 else "short spread",
                    signal_date=dates[i - 1], entry_date=dates[i], beta=b_t,
                    shares_a=n_a, shares_b=n_b, entry_price_a=pa[i], entry_price_b=pb[i],
                    commission=0.0, slippage=0.0, borrow=0.0, _i=i,
                )
                fill(n_a, pa[i], i, open_trade)
                fill(n_b, pb[i], i, open_trade)

            if side != 0:  # holding overnight → pay borrow on the short leg
                short_value = (-min(n_a, 0)) * pa[i] + (-min(n_b, 0)) * pb[i]
                fee = self.costs.borrow_for_one_day(short_value)
                cash -= fee
                cost[i, 2] += fee
                open_trade["borrow"] += fee

            eq[i] = cash + n_a * pa[i] + n_b * pb[i]
            sh[i] = (n_a, n_b)

        return (pd.Series(eq, index=dates, name=p.name), trades,
                pd.DataFrame(sh, index=dates, columns=[p.a, p.b]),
                pd.DataFrame(cost, index=dates, columns=["commission", "slippage", "borrow"]))
