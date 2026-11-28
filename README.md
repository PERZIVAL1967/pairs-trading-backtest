# Pairs Trading — statistical arbitrage backtest

Course project (finance, МГИМО): find cointegrated stock pairs, trade the spread's z-score,
and backtest out-of-sample with realistic costs — built from scratch on numpy / pandas / statsmodels.

- New to this? Start with [docs/EXPLAINER.md](docs/EXPLAINER.md) — every term, test and metric in plain language
- Task: [docs/TASK.md](docs/TASK.md)
- Plan, decisions, architecture: [docs/BRIEF.md](docs/BRIEF.md)
- Parameters: [config.yaml](config.yaml)

Universe: 16 US banks (JPM BAC C WFC GS MS BNY STT USB PNC TFC MTB FITB HBAN RF CFG), benchmark XLF.
Data 2022-11-28 → 2026-11-27: first 2.5 years in-sample, last 1.5 years out-of-sample.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # also installs src/pairs in editable mode
pytest
```

Status: **M5 done — all five task stages complete.** Out-of-Sample (May 2025 → Nov 2026): **−10.7%** (Sharpe −0.95, max drawdown −13.3%) vs XLF +15.5% and SPY +26.0%. The strategy stayed market-neutral (beta to XLF ≈ 0), but all three pair relationships broke after formation. Full scorecard: `reports/metrics.csv` and `notebooks/05_results.ipynb`; the post-mortem is in `04_backtest.ipynb`. Next: M6 Kalman β (bonus), M7 Russian report.

![Out-of-Sample equity vs benchmarks](reports/figures/05_equity_vs_benchmark.png)
