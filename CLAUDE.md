# CLAUDE.md — router

Solo finance project for К.А. Гореликов: cointegration pairs trading + a from-scratch backtest.
Repo is private while in progress, **made public at the end** and the link sent to the teacher —
keep everything presentable: no secrets, no scratch files, README readable by an outsider.

## Where things live
| Path | What |
|---|---|
| `docs/TASK.md` | the teacher's task, verbatim (RU) |
| `docs/EXPLAINER.md` | plain-language guide to every concept + RU↔EN glossary; update when a new concept is coded |
| `docs/BRIEF.md` | decisions D1–D17, architecture, test plan, milestones M0–M7 |
| `config.yaml` | every parameter; code reads it, nothing hard-coded |
| `src/pairs/` | the package: data, pair_finder, hedge, signals, backtester, pipeline (glue), metrics, plots |
| `reports/oos_*.csv` | the ONE Out-of-Sample run (equity, trades, signals, costs) — M5 reads these, never re-runs OOS to tune anything |
| `run.py` | end-to-end pipeline: IS + the frozen OOS run → `reports/metrics.csv`, figures `05_*`; refuses to finish if OOS differs from the saved run |
| `tests/` | pytest, synthetic data with known answers |
| `notebooks/` | exploration and the walkthrough the user reads |
| `data/raw/prices.csv` | frozen dataset, committed |
| `reports/` | metric tables, figures, final RU report |

## Hard rules
1. **No backtesting frameworks** (backtrader, vectorbt, zipline, bt, pykalman…). numpy, pandas, statsmodels, scipy, matplotlib, yfinance only.
2. **Out-of-Sample is touched once.** Pairs, β, z-window N, Kalman δ, even the sector fallback are decided on In-Sample only.
3. **Signal at close t → fill at close t+1.** Never fill on the price that produced the signal.
4. Every assumption the task doesn't dictate is written in BRIEF.md §3 before it's coded.
5. A bad OOS result is reported honestly, never tuned away.
6. Code and comments in English; final report in Russian.
7. The user is learning backtesting — explain the why in docstrings and notebooks, not just the what.

## Run
```bash
source .venv/bin/activate
pytest
python run.py
```
