"""Stage 3 — turn a spread into trading signals.

Pipeline for one pair
---------------------
1. spread_t = P_A,t − β · P_B,t                     (hedge.py)
2. z_t = (spread_t − mean of last N spreads) / std of last N spreads
   "How many usual-sized wobbles away from its recent average is the spread today?"
3. A small state machine reads z each evening and says what position we WANT:
      +1  long the spread   = buy A, sell β·B  (spread is unusually LOW, bet it rises)
      −1  short the spread  = sell A, buy β·B  (spread is unusually HIGH, bet it falls)
       0  flat
   The Backtester (M4) fills that wish at the NEXT day's close — never the same close
   the signal was computed from, because we could not have traded at a price we only
   learned by looking at it (look-ahead bias, BRIEF D8).

Rules (task + BRIEF D9, D10)
----------------------------
- Enter short when z ≥ +2, long when z ≤ −2 (but not if |z| is already ≥ 4: that is
  stop-loss territory, entering would mean buying a trade we would close at once).
- Exit a short when z ≤ +0.2, a long when z ≥ −0.2. One threshold covers both task
  variants: "crossed 0" and "came within ±0.2 of 0" — crossing 0 always passes ±0.2 first.
- Stop-loss when |z| ≥ 4 in the direction against us: the leash looks broken, get out.
- After a stop, no new entry until |z| has fallen back below 2 (cool-down). Without it
  we would re-enter the same blown-up trade the very next day.

Everything here uses only data up to and including day t, which is what the
no-look-ahead test in tests/test_signals.py checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# event labels written on the day the signal fires (the trade happens the next day)
ENTER_LONG, ENTER_SHORT, EXIT, STOP = "enter_long", "enter_short", "exit", "stop"


@dataclass
class SignalGenerator:
    window: int = 25
    entry: float = 2.0
    exit: float = 0.2
    stop: float = 4.0
    reentry_after_stop: float = 2.0

    # ------------------------------------------------------------------ z-score
    def zscore(self, spread: pd.Series) -> pd.Series:
        """Rolling z over the last `window` days, today included. The first window−1
        days are NaN — not enough history yet."""
        mean = spread.rolling(self.window).mean()
        std = spread.rolling(self.window).std()  # sample std (ddof=1), pandas default
        return ((spread - mean) / std).rename("z")

    def zscore_with_warmup(self, spread_is: pd.Series, spread_oos: pd.Series) -> pd.Series:
        """z for Out-of-Sample days, using the last window−1 In-Sample days as history so
        OOS day 1 already has a value (BRIEF D7). Only PAST data feeds each value, so
        borrowing the end of In-Sample is legitimate — it is what a trader would have
        had on their screen the morning OOS began."""
        warm = spread_is.iloc[-(self.window - 1):]
        z = self.zscore(pd.concat([warm, spread_oos]))
        return z.loc[spread_oos.index]

    # ------------------------------------------------------------ state machine
    def positions(self, z: pd.Series) -> pd.DataFrame:
        """Desired position after the close of each day, plus what happened that day.

        Returns columns: z, position (+1/−1/0), event (enter_long / enter_short /
        exit / stop / "").
        """
        pos = np.zeros(len(z), dtype=int)
        events = [""] * len(z)
        current, blocked = 0, False

        for i, zt in enumerate(z.to_numpy()):
            if np.isnan(zt):  # warm-up: no opinion, stay as we are (flat in practice)
                pos[i] = current
                continue

            if current == 0:
                if blocked and abs(zt) < self.reentry_after_stop:
                    blocked = False  # cool-down over; still needs a fresh ±2 to enter
                if not blocked and self.entry <= abs(zt) < self.stop:
                    current = -1 if zt > 0 else 1
                    events[i] = ENTER_SHORT if current == -1 else ENTER_LONG

            elif current == -1:  # short spread: we lose if z keeps rising
                if zt >= self.stop:
                    current, blocked, events[i] = 0, True, STOP
                elif zt <= self.exit:
                    current, events[i] = 0, EXIT

            else:  # current == +1, long spread: we lose if z keeps falling
                if zt <= -self.stop:
                    current, blocked, events[i] = 0, True, STOP
                elif zt >= -self.exit:
                    current, events[i] = 0, EXIT

            pos[i] = current

        return pd.DataFrame({"z": z, "position": pos, "event": events}, index=z.index)

    def run(self, spread: pd.Series) -> pd.DataFrame:
        """zscore → positions, with the spread kept alongside for plotting."""
        out = self.positions(self.zscore(spread))
        out.insert(0, "spread", spread)
        return out

    @classmethod
    def from_config(cls, cfg: dict, window: int | None = None) -> SignalGenerator:
        s = cfg["signals"]
        return cls(window=window or s["zscore_window"], entry=s["entry"],
                   exit=s["exit"], stop=s["stop"],
                   reentry_after_stop=s["reentry_after_stop"])


# ------------------------------------------------------------ choosing N on In-Sample
def proxy_returns(sig: pd.DataFrame, a: pd.Series, b: pd.Series, beta: float,
                  cost_per_trade: float = 0.0007, borrow_annual: float = 0.015,
                  days: int = 252) -> pd.Series:
    """Quick daily return of one pair, good enough to RANK windows — not the final
    accounting (that is the Backtester, M4).

    Position decided at close t is held from close t+1 (shift 2 relative to the day
    the return is earned): signal t → fill t+1 → first P&L on day t+2.
    Return_t = held position × Δspread_t / gross notional (|P_A| + |β·P_B|) at t−1,
    minus commission+slippage (0.05% + 0.02% per leg ≈ 0.07% of gross) whenever the
    position changes, minus borrow on the short leg (~half of gross) every day held.
    """
    held = sig["position"].shift(1).fillna(0)  # position in place at close t (filled t)
    gross = (a.abs() + (beta * b).abs()).shift(1)
    pnl = held.shift(1).fillna(0) * sig["spread"].diff() / gross
    trades = held.diff().abs().fillna(held.abs())  # 1 for open/close, 2 for a flip
    costs = trades * cost_per_trade + held.abs() * 0.5 * borrow_annual / days
    return (pnl - costs).fillna(0).rename("ret")


def sharpe(r: pd.Series, days: int = 252) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(days)) if sd > 0 else 0.0


def choose_window(pairs, prices_is: pd.DataFrame, cfg: dict) -> tuple[int, pd.DataFrame]:
    """Try every N in the config grid on In-Sample only; pick the one with the best
    average Sharpe across the chosen pairs. One N for all pairs — three free choices
    per pair would fit noise. Returns (best N, table of per-pair results)."""
    rows = []
    for n in cfg["signals"]["zscore_window_grid"]:
        gen = SignalGenerator.from_config(cfg, window=n)
        for p in pairs:
            a, b = prices_is[p.a], prices_is[p.b]
            sig = gen.run(a - p.beta * b)
            r = proxy_returns(sig, a, b, p.beta,
                              cost_per_trade=cfg["costs"]["commission"]
                              + cfg["costs"]["slippage"],
                              borrow_annual=cfg["costs"]["short_borrow_annual"])
            ev = sig["event"]
            rows.append({
                "window": n, "pair": p.name, "sharpe": sharpe(r),
                "total_return": float((1 + r).prod() - 1),
                "trades": int(ev.isin([ENTER_LONG, ENTER_SHORT]).sum()),
                "stops": int((ev == STOP).sum()),
                "days_in_market": int((sig["position"] != 0).sum()),
            })
    table = pd.DataFrame(rows)
    avg = table.groupby("window")["sharpe"].mean()
    return int(avg.idxmax()), table
