"""End-to-end pipeline: data → pairs → signals → backtest (IS and OOS) → metrics → charts.

    python run.py

Every choice (pairs, β, window N, thresholds) was frozen on In-Sample before the single
Out-of-Sample run in notebooks/04_backtest.ipynb. This script reproduces that run
deterministically and checks it matches the saved trade log, so nobody (including us)
can quietly change the OOS result.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from pairs import plots
from pairs.config import PROJECT_ROOT, load_config
from pairs.data import DataLoader
from pairs.metrics import RiskMetrics
from pairs.pipeline import backtest

REPORTS = PROJECT_ROOT / "reports"
FIG = REPORTS / "figures"


def metrics_table(res, bench_eq: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    m = cfg["metrics"]
    cap = res.capital
    cols = {"Pairs strategy": RiskMetrics(res.equity["total"], cap, res.trades,
                                          var_level=m["var_level"],
                                          risk_free_annual=m["risk_free_annual"])}
    for b in bench_eq.columns:
        cols[f"{b} buy & hold"] = RiskMetrics(bench_eq[b], cap, var_level=m["var_level"],
                                              risk_free_annual=m["risk_free_annual"])
    sums = {k: v.summary() for k, v in cols.items()}
    table = pd.DataFrame(sums).reindex(sums["Pairs strategy"].index)
    strat = cols["Pairs strategy"]
    for b in bench_eq.columns:
        beta, corr = strat.beta_to(bench_eq[b])
        table.loc[f"Beta to {b}", "Pairs strategy"] = beta
        table.loc[f"Correlation with {b}", "Pairs strategy"] = corr
    return table, cols


def main() -> int:
    cfg = load_config()
    loader = DataLoader(cfg)
    split = loader.split(loader.load())
    out = {}
    pairs = None
    for period, prices in [("is", split.in_sample), ("oos", split.out_of_sample)]:
        res, signals, pairs = backtest(cfg, period, pairs=pairs)
        bench = loader.benchmark(prices)
        bench_eq = bench / bench.iloc[0] * res.capital
        table, rm = metrics_table(res, bench_eq, cfg)
        out[period] = (res, signals, bench_eq, table, rm)

    res, signals, bench_eq, table, rm = out["oos"]

    # guard: the OOS run must be identical to the one saved in notebook 04
    saved = REPORTS / "oos_trades.csv"
    if saved.exists():
        old = pd.read_csv(saved)
        if len(old) != len(res.trades) or abs(old["net_pnl"].sum()
                                               - res.trades["net_pnl"].sum()) > 1e-6:
            print("ERROR: OOS result differs from the saved run — something changed.")
            return 1

    both = pd.concat({"In-Sample": out["is"][3], "Out-of-Sample": table}, axis=1,
                     sort=False).reindex(table.index)
    both.to_csv(REPORTS / "metrics.csv")

    best = pairs[0].name  # strongest In-Sample cointegration, decided before OOS
    plots.equity_vs_benchmark(res.equity["total"], bench_eq, res.capital,
                              title="Out-of-Sample: pairs strategy vs XLF and SPY "
                                    "($100k each)",
                              path=FIG / "05_equity_vs_benchmark.png")
    dds = {"Pairs strategy": rm["Pairs strategy"].drawdown()}
    dds |= {b: rm[f"{b} buy & hold"].drawdown() for b in bench_eq.columns}
    plots.underwater(dds, title="Out-of-Sample underwater plot (drawdown from previous peak)",
                     path=FIG / "05_underwater.png")
    s = cfg["signals"]
    for p in pairs:
        plots.zscore_trades(signals[p.name], res.trades, p.name, s["entry"], s["exit"],
                            s["stop"], path=FIG / f"05_zscore_{p.a}_{p.b}.png")

    pd.set_option("display.width", 160)
    print(both.round(2).to_string())
    print(f"\nbest pair (by In-Sample p-value): {best}")
    print(f"saved: {REPORTS / 'metrics.csv'} and figures 05_*.png in {FIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
