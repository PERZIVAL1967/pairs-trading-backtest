"""Stage 5 — the three charts the task asks for. Each function returns the Figure and,
if `path` is given, saves it as PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STRATEGY, XLF, SPY = "tab:blue", "tab:orange", "0.55"


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def equity_vs_benchmark(equity: pd.Series, bench: pd.DataFrame, capital: float,
                        title: str = "Equity: pairs strategy vs benchmarks", path=None):
    """1. Strategy equity vs buy-and-hold benchmarks, all starting from the same capital."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(equity.index, equity, lw=2, color=STRATEGY, label="Pairs strategy")
    colours = {"XLF": XLF, "SPY": SPY}
    for col in bench.columns:
        ax.plot(bench.index, bench[col], lw=1.2, color=colours.get(col),
                label=f"{col} buy & hold")
    ax.axhline(capital, color="k", lw=0.6, ls=":")
    for s, c in [(equity, STRATEGY)] + [(bench[k], colours.get(k)) for k in bench.columns]:
        ax.annotate(f"${s.iloc[-1]:,.0f}", (s.index[-1], s.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=c)
    ax.set_ylabel("Portfolio value, $")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v / 1000:,.0f}k")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    return _save(fig, path)


def underwater(drawdowns: dict[str, pd.Series], title: str = "Underwater plot (drawdown from previous peak)",
               path=None):
    """2. How far below its best-so-far value each curve is, day by day."""
    fig, ax = plt.subplots(figsize=(12, 4))
    colours = {"Pairs strategy": STRATEGY, "XLF": XLF, "SPY": SPY}
    for name, dd in drawdowns.items():
        if name == "Pairs strategy":
            ax.fill_between(dd.index, 100 * dd, 0, color=STRATEGY, alpha=0.35, step="post")
        ax.plot(dd.index, 100 * dd, lw=1.6 if name == "Pairs strategy" else 1,
                color=colours.get(name), label=name, drawstyle="steps-post")
        worst = dd.idxmin()
        if name == "Pairs strategy":
            ax.annotate(f"max DD {100 * dd.min():.1f}%", (worst, 100 * dd.min()),
                        xytext=(8, -4), textcoords="offset points", fontsize=9,
                        color=STRATEGY)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Drawdown, %")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    return _save(fig, path)


def zscore_trades(sig: pd.DataFrame, trades: pd.DataFrame, pair: str, entry=2.0,
                  exit_=0.2, stop=4.0, path=None):
    """3. Z-score of one pair with the actual fills: entries (▲ long / ▼ short spread) and
    exits (● normal, ✕ stop-loss, ■ closed at the end of the test). Markers sit on the
    FILL day — one day after the signal."""
    fig, (ax_s, ax) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.6]})
    ax_s.plot(sig.index, sig["spread"], lw=1, color="0.3")
    ax_s.plot(sig.index, sig["spread"].rolling(30).mean(), lw=1, ls="--", color="tab:purple",
              label="30-day rolling mean")
    ax_s.set_ylabel("Spread, $")
    ax_s.set_title(f"{pair}: spread (top) and z-score with trades (bottom)")
    ax_s.legend(loc="lower left", fontsize=8)
    ax_s.grid(alpha=0.25)

    ax.plot(sig.index, sig["z"], lw=1, color="0.3")
    for lvl, ls, c in [(entry, "--", "0.45"), (-entry, "--", "0.45"), (exit_, ":", "0.6"),
                       (-exit_, ":", "0.6"), (stop, "-", "tab:red"), (-stop, "-", "tab:red")]:
        ax.axhline(lvl, ls=ls, lw=0.8, color=c)
    t = trades[trades["pair"] == pair]
    for _, r in t.iterrows():
        ax.axvspan(r["entry_date"], r["exit_date"], alpha=0.10,
                   color="tab:green" if r["net_pnl"] > 0 else "tab:red", lw=0)
    z = sig["z"]

    def mark(dates, **kw):
        d = pd.DatetimeIndex(dates)
        ax.scatter(d, z.reindex(d), zorder=3, s=55, edgecolor="k", linewidth=0.4, **kw)

    mark(t.loc[t["side"] == "long spread", "entry_date"], marker="^", color="tab:green",
         label="enter long spread")
    mark(t.loc[t["side"] == "short spread", "entry_date"], marker="v", color="tab:red",
         label="enter short spread")
    mark(t.loc[t["reason"] == "exit", "exit_date"], marker="o", color="tab:blue", label="exit")
    mark(t.loc[t["reason"] == "stop", "exit_date"], marker="X", color="k", label="stop-loss")
    mark(t.loc[t["reason"] == "end", "exit_date"], marker="s", color="0.6",
         label="closed at end of test")
    ax.set_ylabel("z-score")
    ax.set_ylim(min(-5, z.min() - 0.5), max(5, z.max() + 0.5))
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.text(0.995, 0.02, "markers on the fill day (signal + 1)  ·  shading: green = winning "
            "trade, red = losing trade",
            transform=ax.transAxes, ha="right", fontsize=8, color="0.4")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)
