# Dev brief — Pairs Trading: statistical arbitrage backtest

Assignment from К.А. Гореликов (finance). Original task text: [`TASK.md`](TASK.md).
Brief written 2026-11-28. Status: **M0–M7 done — project complete.** Deliverable: LaTeX research paper `paper/main.tex` → `reports/Парный_трейдинг_Толкушкин_А_М_3МЭО3.pdf` (MGIMO title page as in the ИАС works). Remaining: make the repo public, send the link.

---

## 1. What we are building, in one paragraph

A Python package that (1) downloads 4 years of adjusted daily closes for 15–20
stocks from one sector, (2) on the first 2.5 years finds the 3 most cointegrated
pairs and their hedge ratios β, (3) turns each pair's spread into a rolling
z-score and trades it with fixed ±2 / 0.2 / ±4 rules, (4) replays the last 1.5
years day by day with $100,000, commissions, slippage and short-borrow cost,
and (5) reports CAGR, Sharpe, Sortino, max drawdown, VaR/CVaR, win rate and
profit factor, with three charts. Bonus: a Kalman filter for a time-varying β.

No backtesting frameworks (no backtrader, vectorbt, zipline, bt) — only
numpy, pandas, statsmodels, scipy (+ matplotlib for charts, yfinance for data).

---

## 2. Backtesting, demystified

A backtest is a **simulation of a bank account over historical days**. Each day
we know only what was knowable that evening, decide what to hold tomorrow, and
book the cash consequences. That's all. Everything below exists to keep that
simulation honest.

### The daily loop (what `Backtester.run()` will do)

```
for each trading day t in Out-of-Sample:
    1. mark-to-market: value every open position at today's close
    2. charge today's short-borrow cost on the short leg's notional
    3. execute orders decided YESTERDAY at today's price (+ slippage, + commission)
    4. compute today's z-score from data up to and including today's close
    5. decide tomorrow's orders (enter / exit / stop / hold)
    6. record equity, cash, positions, z
```

Step 3 before step 5 is the single most important line in the project: a signal
seen at the close of day t is filled on day t+1. Filling at the same close you
used to compute the signal is **look-ahead bias** — the most common way student
backtests produce fantasy Sharpe ratios.

### The five ways backtests lie, and our defence for each

| Trap | What it looks like | Our defence |
|---|---|---|
| Look-ahead bias | Signal and fill on the same price | t → t+1 execution; unit test that shifts data and checks no future value is read |
| Data snooping / leakage | Choosing pairs, β or window N using OOS data | Pairs, β, N chosen on IS only; OOS is touched once, at the end |
| Multiple testing | 171 pair tests at 5% → ~8–9 "cointegrated" pairs by pure chance | Report Bonferroni/Benjamini–Hochberg-adjusted p-values beside raw ones; discuss in report |
| Survivorship bias | Universe chosen from companies that still exist today | Acknowledge in report (e.g. SVB failed in 2023 inside our IS window) |
| Frictionless fantasy | Ignoring costs | Commission, slippage, borrow charged per the task; report gross vs net |

Research context: the classic study (Gatev, Goetzmann & Rouwenhorst, RFS 2006)
found ~11% annual excess returns over 1962–2002; Krauss's 2017 survey notes that
after trading costs the baseline method becomes largely unprofitable, and recent
OOS studies show cointegration often breaks after formation. **So a flat or
negative OOS result is a legitimate finding**, not a bug — the grade is for an
honest, correct backtest, not for a pretty equity curve.

---

## 3. Key decisions (proposed — confirm or change)

| # | Decision | Proposal | Why |
|---|---|---|---|
| D1 | Sector | ✅ **Decided 2026-11-28: US banks, 16 tickers by type** — money-centre JPM BAC C WFC · investment GS MS · custody BNY (ex-BK) STT · super-regional USB PNC TFC · regional MTB FITB HBAN RF CFG. Dropped: COF (Discover merger 2025), SCHW (broker, not a bank), KEY (weakest of the regionals) | Strong shared driver (rates, credit cycle), very liquid, cheap to borrow. 2023 regional-bank crisis sits inside IS — expect cross-type pairs to fail. **Fallback: utilities** (NEE DUK SO D AEP EXC SRE XEL PEG ED WEC EIX ETR DTE PPL AEE, benchmark XLU) if fewer than 3 pairs pass in IS — decided before OOS is ever touched |
| D2 | Benchmark | **XLF** buy-and-hold scaled to $100k (plus SPY as second line) | Sector ETF matches universe |
| D3 | Data source | **yfinance**, `auto_adjust=True` (Close = adjusted close), cached to `data/raw/prices.csv` and committed | Free, reproducible; the cached file freezes the dataset so the teacher sees identical numbers |
| D4 | Dates | 2022-11-28 → 2026-11-27. IS = first 2.5 y (to ~2025-05-28), OOS = last 1.5 y | "Last 4 years" from today |
| D5 | Cointegration test | **Engle–Granger** (`statsmodels.tsa.stattools.coint`) on every pair **in both orderings**, keep the lower p; Johansen run as a cross-check on the top 3 | EG is asymmetric (A on B ≠ B on A); Johansen confirms |
| D6 | β | OLS of A on B (with intercept) on IS, **frozen** for OOS | Task's base case; Kalman is the bonus |
| D7 | Window N | ✅ **N = 30** (M3). Chosen from {20, 25, 30} by mean IS Sharpe of a cost-aware proxy, one N for all pairs, frozen in `config.yaml`; rolling stats warm up on the last N IS days so OOS day 1 has a z | Stays within task range, no OOS peeking |
| D8 | Execution price | Next day's close (t+1) | Avoids look-ahead; adjusted-close data has no clean open |
| D9 | Exit rule | Close when z crosses 0 **or** enters ±0.2 (whichever first) | Task allows either; ±0.2 band catches near-misses |
| D10 | After stop-loss | No re-entry until \|z\| falls back below 2 | Otherwise we re-enter the same blown-up trade next day |
| D11 | Capital allocation | $100k split equally, $33,333 per pair; at entry, size so gross notional of both legs = pair capital (1× gross, no leverage); shares held fixed until exit | Simple, dollar-neutral-ish, auditable |
| D12 | Costs | Commission 0.05% × leg notional on every fill; slippage 0.02% moves each fill price against us; borrow 1.5% / 252 × short notional each trading day | Direct reading of the task |
| D13 | Idle cash | Earns 0% | Conservative, stated as assumption |
| D14 | Sharpe/Sortino | Daily returns, annualised ×√252, risk-free = 0 (also show with 3-m T-bill as sensitivity) | Standard; stated explicitly |
| D15 | VaR/CVaR | Historical, 95%, 1-day, on daily portfolio returns (parametric shown alongside) | Simplest defensible method |
| D16 | Kalman (bonus) | ✅ **Revised on IS before OOS.** State [β, α] random walk; A_t = β_t B_t + α_t + ε. Start-up OLS on first 60 IS days → initial state, its covariance, and V_e = residual variance (fixed). V_w = δ/(1−δ)·diag(1, mean(B)²). Trade **design B**: spread = A − β_t·B → same 30-day rolling z and rules as OLS, so the two differ only in β. **δ = 1e-4** (best of {1e-5, 1e-4, 1e-3} by IS Sharpe: 0.90 / 1.10 / 1.05). Rejected on IS: design A (trade e_t/√Q_t, Chan) Sharpe 0.27 / −0.83 / −0.95, too few trades: e/√Q has std 0.05–0.83 ≪ 1 so ±2 is almost never hit, and its autocorrelation vanishes as δ grows; ML-estimated V_e (collapsed to grid edge, degenerate though IS Sharpe ≤ 1.25); identity V_w (IS Sharpe −0.07…0.18) | Hand-written numpy filter; causal (tested); clean OLS-vs-Kalman comparison |
| D17 | Language | Code + comments in English; final report in **Russian** | Teacher writes in Russian |
| D18 | Overlapping legs | ✅ Keep the **literal top-3** (STT in two pairs); the overlap is named in the report | Task says top-3 by p; GS/BNY alternative fails Johansen |
| D19 | Entry edge cases | Enter only when 2 ≤ \|z\| < 4 (no entry already past the stop); OOS state machine starts **flat** on OOS day 1, z warmed up on the last N−1 IS days | Avoids instant stop-outs; no position carried over from IS |
| D20 | End of test / share rounding | Any trade still open on the last OOS day is force-closed at that close (reason "end"), so every cost is realised and the trade log sums to the equity curve. Share counts are rounded to whole shares | Clean accounting; whole shares like a real account |

---

## 4. Dev stack

| Layer | Choice | Note |
|---|---|---|
| Language | **Python 3.13** (already installed) | |
| Env | `python3 -m venv .venv` + `requirements.txt` | No conda/uv needed |
| Core | numpy, pandas, scipy, **statsmodels** | statsmodels not yet installed |
| Data | **yfinance** | not yet installed |
| Charts | matplotlib | installed |
| Tests | pytest | installed |
| Lint/format | ruff | optional, keeps code tidy |
| Analysis/report | Jupyter (VS Code notebooks) | `notebooks/` for exploration; final figures exported to `reports/figures/` |
| VCS | git + GitHub (private repo, `gh` CLI already logged in) | |

### Other apps

- **VS Code** (or any editor) with the Python + Jupyter extensions — main workspace.
- **TradingView — optional, not required.** Useful only as a visual sanity
  check: a free account lets you plot a spread expression like `JPM-1.3*BAC`
  to eyeball whether our computed spread looks right. It cannot run this
  backtest (Pine Script isn't Python, and the task bans frameworks anyway).
- **GitHub web** — to view the repo / share with teammates or the teacher.
- Nothing paid. No broker account. No Bloomberg.

---

## 5. Architecture

```
Pairs_Trading/
├── config.yaml                # tickers, dates, thresholds, costs — every number lives here
├── requirements.txt
├── src/pairs/
│   ├── data.py                # DataLoader: download, cache, clean, IS/OOS split
│   ├── pair_finder.py         # PairFinder: EG test all combos, rank, adjust p, Johansen check
│   ├── hedge.py               # OLSHedge, KalmanHedge — same interface: fit(IS) → beta series
│   ├── signals.py             # SignalGenerator: spread, rolling z, state machine → target positions
│   ├── backtester.py          # Backtester: daily loop, fills, costs, borrow, trade log, equity
│   ├── pipeline.py            # glue: pairs + prices → PairInputs → BacktestResult (IS or OOS)
│   ├── metrics.py             # RiskMetrics: CAGR, Sharpe, Sortino, MDD+duration, VaR/CVaR, WR, PF
│   └── plots.py               # equity vs benchmark, underwater, z-score with entries/exits
├── run.py                     # one command: data → pairs → signals → backtest → report → figures
├── tests/                     # pytest on synthetic data with known answers
├── notebooks/                 # exploration + final walkthrough
├── data/raw/prices.csv        # frozen dataset (committed)
├── reports/                   # metrics tables, figures, final report
└── docs/                      # BRIEF.md, TASK.md, assumptions log
```

### Module map — which milestone builds what

Teal = done · grey = to build · dashed = bonus path. `run.py` drives the whole chain;
`config.yaml` feeds every module. Each module ships with its own `tests/test_*.py` in the same milestone.

```mermaid
flowchart TD
    CFG["Config<br/><small>config.yaml · M0</small>"]:::done
    RUN["Pipeline runner<br/><small>run.py · M5</small>"]:::done
    DL["DataLoader<br/><small>data.py · M1</small>"]:::done
    PF["PairFinder<br/><small>pair_finder.py · M2</small>"]:::done
    OLS["OLSHedge<br/><small>hedge.py · M2</small>"]:::done
    KAL["KalmanHedge<br/><small>hedge.py · M6 bonus</small>"]:::done
    SIG["SignalGenerator<br/><small>signals.py · M3</small>"]:::done
    BT["Backtester + CostModel<br/><small>backtester.py · M4</small>"]:::done
    RM["RiskMetrics<br/><small>metrics.py · M5</small>"]:::done
    PL["Charts<br/><small>plots.py · M5</small>"]:::done
    REP["Final report (RU)<br/><small>reports/ · M7</small>"]:::done

    CFG --> DL
    DL -- "In-Sample prices" --> PF
    PF -- "top-3 pairs" --> OLS
    PF -.-> KAL
    OLS -- "β, spread" --> SIG
    KAL -.-> SIG
    SIG -- "target positions" --> BT
    DL -- "Out-of-Sample prices" --> BT
    BT -- "equity, trades" --> RM
    BT --> PL
    DL -- "benchmark XLF" --> RM
    RM --> REP
    PL --> REP
    RUN ~~~ DL

    classDef done fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef todo fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    classDef bonus fill:#F1EFE8,stroke:#5F5E5A,color:#444441,stroke-dasharray: 5 4
```

### Class contracts (sketch)

```python
class PairFinder:
    def __init__(self, prices_is: pd.DataFrame, alpha=0.05): ...
    def test_all(self) -> pd.DataFrame          # every pair: p_value, p_adj, beta, half_life
    def top_pairs(self, k=3) -> list[Pair]      # p < alpha, lowest p, no ticker reused (optional)

class SignalGenerator:
    def __init__(self, entry=2.0, exit=0.2, stop=4.0, window=25): ...
    def zscore(self, spread) -> pd.Series
    def positions(self, z) -> pd.Series         # +1 long spread, -1 short spread, 0 flat

class Backtester:
    def __init__(self, prices, pairs, signals, capital=100_000, costs: CostModel): ...
    def run(self) -> BacktestResult             # equity, daily returns, trade log, per-pair P&L

class RiskMetrics:
    def __init__(self, returns, equity, trades, periods=252): ...
    def summary(self) -> pd.Series              # all Stage-5 metrics in one table
```

`Hedge` and `SignalGenerator` are pure functions of past data, which is what
lets us unit-test "no look-ahead": feed data up to day t, then up to day t+5,
and the value at t must not change.

---

## 6. Testing strategy (how we'll know the backtest is right)

1. **Synthetic cointegrated pair** — generate B as a random walk, A = 1.5·B + stationary noise. PairFinder must find it, β ≈ 1.5.
2. **Synthetic non-cointegrated pair** — two independent random walks; p-value should usually be > 0.05.
3. **Hand-computed trade** — a 10-day toy series where we compute one round-trip's P&L, commission, slippage and borrow on paper; Backtester must match to the cent.
4. **Zero-cost sanity** — with all costs = 0, net P&L = gross P&L.
5. **No-look-ahead test** — as described in §5.
6. **Metric checks** — MDD on a known equity path; VaR on a known return array vs `np.percentile`.

---

## 7. Task breakdown / milestones

| M | Deliverable | Tasks | Est. |
|---|---|---|---|
| M0 | Repo & env | venv, requirements, config.yaml, CI-less pytest run | 0.5 d |
| M1 | Data (Stage 1) | DataLoader, download + cache, missing-data check, IS/OOS split, price chart | 0.5 d |
| M2 | Pairs (Stage 2) | PairFinder, EG both orderings, p-adjust, Johansen cross-check, OLS β, half-life; table of all pairs | 1 d |
| M3 | Signals (Stage 3) | spread, rolling z, state machine incl. stop & cooldown; choose N on IS | 1 d |
| M4 | Backtester (Stage 4) | daily loop, fills, CostModel, borrow, trade log; tests 3–5 | 1.5 d |
| M5 | Metrics & charts (Stage 5) | RiskMetrics + 3 plots + summary table; tests 6 | 1 d |
| M6 | Bonus: Kalman | KalmanHedge, δ on IS, OLS vs Kalman comparison table | 1 d |
| M7 | Report | Russian write-up: method, assumptions (§3), results, limitations, conclusions | 1 d |

Each milestone = its own commit (or PR), tests green before moving on.

---

## 7a. M2 results (In-Sample, 2022-11-28 → 2025-05-27)

| Rank | Pair (Spread = A − β·B) | EG p | β | Half-life | Johansen 95% |
|---|---|---|---|---|---|
| 1 | TFC / CFG | 0.0067 | 0.859 | 14.1 d | pass |
| 2 | MTB / STT | 0.0076 | 2.430 | 14.1 d | pass |
| 3 | HBAN / STT | 0.0145 | 0.192 | 17.2 d | pass |
| (alt) | GS / BNY | 0.0257 | 6.620 | 18.2 d | fail |

- 120 pairs tested; 10 have raw p < 0.05 vs ~6 expected by chance; **0 survive Benjamini–Hochberg or Bonferroni**. Raw-p rule applied as the task says; the weakness is reported, not hidden.
- Half-lives 14–17 days fit the 20–30-day z-score window.
- STT appears in pairs 2 and 3 — two bets share a leg. `pairs.unique_tickers: true` would swap HBAN/STT for GS/BNY (which fails Johansen). **D18 decided: keep the literal top-3.**
- Sector fallback (D1) not triggered — ≥ 3 pairs pass.
- Full table: `reports/pairs_in_sample.csv`; notebook `notebooks/02_pairs.ipynb`.

## 7b. M3 results (In-Sample)

Window choice — Sharpe of the quick cost-aware proxy (`signals.proxy_returns`), In-Sample:

| Pair | N = 20 | N = 25 | N = 30 |
|---|---|---|---|
| TFC/CFG | 0.42 | 0.52 | **1.15** |
| MTB/STT | 1.34 | 1.45 | **1.54** |
| HBAN/STT | 0.49 | **0.84** | 0.57 |
| **Mean** | 0.75 | 0.94 | **1.09** |

- **N = 30** chosen (D7). At N = 30: 18 / 20 / 12 closed round trips, median 8 / 9 / 16 trading days, **0 stop-losses**.
- These numbers are on the formation period, so they're optimistic by construction. They rank N, nothing more.
- Exit happens on crossing 0 as well as inside ±0.2: several exits land at z far beyond 0 (e.g. TFC/CFG 2023-07-20, z +2.84 → −3.93 in a day). That's correct per D9, and the very next day it's a fresh long entry.
- Files: `notebooks/03_signals.ipynb`, `reports/window_choice_in_sample.csv`, `reports/figures/03_zscore_signals_in_sample.png`.

## 7c. M4 results — the Out-of-Sample run (2025-05-28 → 2026-11-27, 379 days)

**In-Sample check with the real Backtester** (whole shares, all costs): N = 20 / 25 / 30 → Sharpe 1.27 / 1.43 / **1.52**, return +14.5% / +15.1% / +20.0%. Confirms D7.

**Out-of-Sample — run once, nothing tuned afterwards:**

| | Final value | Return |
|---|---|---|
| Pairs strategy | $89,333 | **−10.67%** |
| XLF buy & hold | $115,541 | +15.54% |
| SPY buy & hold | $125,976 | +25.98% |

- 30 round trips (TFC/CFG 9, MTB/STT 10, HBAN/STT 11), 15 winners, **1 stop-loss**, 3 force-closed at the end. Sharpe ≈ −0.95.
- Gross P&L −$8,504; costs −$2,163 (commission $1,015, slippage $406, borrow $743). Costs are not the story.
- **Cause: cointegration broke.** B legs ran away (STT +77%, CFG +65% vs HBAN +2%, MTB +25%, TFC +32%). Frozen-β spreads in OOS: ADF p 0.39 / 0.72 / 0.74; they ended 9–19 IS-σ below the IS mean. 18 of 30 trades were long-spread "buy the dip" bets into a falling spread (−$13,805 in total; the 12 short-spread trades made +$3,138); worst HBAN/STT 2026-03-12 → 06-26, −$5,474 (hand-verified from raw prices).
- **Why the ±4 stop rarely fired:** the 30-day rolling mean follows a slow drift, so z re-centres toward 0 and trades close as "exits" at a loss. A rolling-z stop guards against jumps, not slow breaks — a key point for the report.
- Unit test 3 (hand-computed trade) matches to 1e-6; zero-cost and no-look-ahead tests pass (`tests/test_backtester.py`).
- Saved for M5 (no re-run of OOS needed): `reports/oos_equity.csv`, `oos_trades.csv`, `oos_signals.csv`, `oos_costs.csv`; figures `04_oos_equity_preview.png`, `04_oos_zscore.png`.

## 7d. M5 results — scorecard (`reports/metrics.csv`, `notebooks/05_results.ipynb`)

| Metric | IS strategy | OOS strategy | OOS XLF | OOS SPY |
|---|---|---|---|---|
| Total return | +19.97% | **−10.67%** | +15.54% | +25.98% |
| CAGR | +7.62% | −7.23% | +10.08% | +16.60% |
| Volatility (ann.) | 4.91% | 7.58% | 14.80% | 13.76% |
| Sharpe / Sortino | 1.52 / 3.57 | **−0.95 / −1.28** | 0.72 / 1.02 | 1.18 / 1.71 |
| Max drawdown | −2.27% | −13.32% | −14.79% | −11.46% |
| Max DD duration (trading / calendar days) | 64 / 94 | 178 / 256 | 122 / 181 | 52 / 77 |
| VaR 95% / CVaR 95% (1-day hist.) | 0.27% / 0.48% | 0.79% / 1.21% | 1.64% / 2.14% | 1.40% / 2.02% |
| Trades / win rate / profit factor | 51 / 78.4% / 10.36 | 30 / 50.0% / 0.37 | — | — |
| Beta (corr.) to XLF | 0.01 (0.04) | −0.07 (−0.13) | 1 | — |

- Market-neutrality held (beta ≈ 0); mean reversion did not. The loss is spread drift, not market exposure.
- "Best pair" for chart 3 = rank 1 by IS p-value (TFC/CFG), fixed before OOS. All three pairs' charts are saved anyway.
- Charts: `05_equity_vs_benchmark.png`, `05_underwater.png`, `05_zscore_{TFC_CFG,MTB_STT,HBAN_STT}.png`.
- Tests: `tests/test_metrics.py` (MDD + duration on a known path, VaR/CVaR vs `np.percentile`, Sharpe/Sortino by hand, CAGR of a doubling, profit factor). 43 tests in total.

## 7e. M6 results — Kalman β (bonus) (`notebooks/06_kalman.ipynb`, `reports/kalman_vs_ols_oos.csv`)

| OOS | OLS β (frozen) | Kalman β, δ = 1e-4 | XLF |
|---|---|---|---|
| Total return | −10.67% | **+0.58%** | +15.54% |
| Sharpe / Sortino | −0.95 / −1.28 | 0.11 / 0.16 | 0.72 / 1.02 |
| Max drawdown | −13.32% | **−4.55%** | −14.79% |
| Max DD duration (trading / cal. days) | 178 / 256 | 284 / 415 | 122 / 181 |
| VaR / CVaR 95% | 0.79% / 1.21% | 0.41% / 0.66% | 1.64% / 2.14% |
| Trades / win rate / profit factor | 30 / 50.0% / 0.37 | 34 / 52.9% / 1.08 | — |
| Beta to XLF | −0.07 | −0.02 | 1 |

- Per pair, net P&L OLS → Kalman: TFC/CFG −2,760 → −1,457; MTB/STT −2,780 → −1,521; **HBAN/STT −5,127 → +3,554**.
- Kalman β fell through OOS for all three pairs (TFC/CFG 0.86 → 0.65, MTB/STT ≈1.3 → 0.9, HBAN/STT 0.16 → 0.06), tracking the B legs' rally; the frozen OLS β stayed over-hedged in the rallying stock.
- IS Sharpe Kalman 1.10 < OLS 1.52, OOS the reverse — OLS's IS edge was hindsight.
- Conclusion: the adaptive hedge fixes the diagnosed failure (stale β) and removes the loss, but finds no profitable edge after costs; break-even underperforms XLF and cash.
- Also note: MTB/STT OLS β 2.43 vs Kalman ≈1.2 at IS end — the relationship was already drifting inside IS (a pre-OOS warning sign).
- Tests: `tests/test_kalman.py` (constant β recovered, drifting relationship tracked better than hindsight OLS, δ controls speed, causal, start-up blank, standardised innovations). 49 tests in total.

## 8. Open questions for you

1. ~~Sector?~~ **US banks** (D1).
2. ~~Solo or group?~~ **Solo** — an extra personal project offered by the teacher.
3. Deadline and submission format — not specified in the task, so the work is handed in as a LaTeX research paper (PDF) plus the repo.
4. ~~Repo visibility?~~ **Private while in progress; made public when finished, and the link is sent to the teacher.** So the README must stand on its own for an outside reader.

## Sources

- Gatev, Goetzmann, Rouwenhorst (2006), *Pairs Trading: Performance of a Relative-Value Arbitrage Rule*, RFS 19(3) — https://nber.org/papers/w7032
- Krauss (2017), *Statistical Arbitrage Pairs Trading Strategies: Review and Outlook*, J. Econ. Surveys 31(2) — https://ideas.repec.org/p/zbw/iwqwdp/092015.html
- Palomar, *Portfolio Optimization*, §15.6 Kalman pairs trading — https://bookdown.org/palomar/portfoliooptimizationbook/15.6-kalman-pairs-trading.html
- RobotWealth, Kalman filter pairs trading (Chan's innovation-based signal) — https://robotwealth.com/kalman-filter-pairs-trading-r/
- *From Cointegration to Out-of-Sample Failure: PEP-KO case study* — https://arxiv.org/pdf/2609.35359
- QuantRocket, *Is pairs trading still viable?* (OOS decay) — https://quantrocket.com/blog/pairs-trading-still-viable
