# Pairs trading, explained from zero

A plain-language guide to every idea, test and number in this project, using our real
pairs. Read it top to bottom once and the code and notebooks will make sense.
A Russian–English glossary for the report is at the end.

---

## 0. The whole project in four sentences

1. Some stocks are "tied together": Truist (TFC) and Citizens (CFG) are similar regional
   banks, so their prices wander but don't drift far apart for long.
2. When the gap between them gets unusually wide, we **bet it will shrink**: sell the one
   that ran ahead, buy the one that fell behind.
3. When the gap is back to normal, we close both and keep the difference.
4. We check whether this would actually have made money by **replaying history** honestly,
   with all the fees, and measuring profit and risk.

Everything else is detail on *how to find tied stocks*, *how to measure "unusually wide"*,
and *how to replay history without cheating*.

---

## 1. Market basics

**Stock / share.** A small piece of ownership in a company. Its **price** changes every
second the market is open. We only use one price per day: the **close** (last price of the day).

**Adjusted close.** When a company pays a dividend (cash to shareholders), its price drops
by about that amount the next morning. That's not a real loss, because shareholders got the cash.
The *adjusted* price is rewritten so those drops disappear; it shows what you'd really have
earned. Same for stock splits (one $100 share becomes two $50 shares).

**Sector.** A group of companies in the same business. Ours: US banks. They share drivers
(interest rates, the economy, regulation), which is why some of them move together.

**Liquid.** Easy to buy and sell quickly without moving the price. JPMorgan trades billions
of dollars a day, so our $30k orders are invisible.

**Long.** Buy a stock, profit if it goes **up**. Ordinary investing.

**Short.** Borrow a stock from your broker, sell it now, buy it back later and return it.
You profit if it goes **down**: sell at $42.50, buy back at $41, keep $1.50 per share.
Because you're borrowing, the broker charges a fee: the **short borrow rate** (ours: 1.5%
a year on the value you're short, charged a little every day).

**Commission.** The broker's fee for each trade. Ours: 0.05% of the trade's value
($5 per $10,000).

**Slippage.** You see a price of $40.00, but by the time your order fills you pay $40.008.
That gap between the price you see and the price you get is slippage. Ours: 0.02% per stock per trade, always against us.

**ETF / benchmark.** XLF is a fund that holds all the big US financial companies, so its
price is "the sector average". We compare our strategy to simply buying XLF and holding it.
That comparison is the **benchmark**: did we beat the lazy option?

---

## 2. The pairs-trading idea

### The dog on a leash

A man walks his dog through a park. Each wanders unpredictably, so you can't guess where
either will be in an hour. But the **distance between them** is predictable: it's never more
than the leash length, and when the dog runs off, it gets pulled back.

- The man and the dog = two stock prices (TFC and CFG).
- The distance between them = the **spread**.
- The leash = **cointegration** (the statistical property that keeps the spread from
  running away forever).

We don't care where the man goes. We only trade the distance.

### Why it's "market-neutral"

We are always long one stock and short the other. If the whole market crashes 10%, both
fall: we lose on the long, gain on the short, and they roughly cancel. We only make or lose
money from the *gap* changing. So the strategy doesn't depend on whether the market
goes up or down. That's what "market-neutral" means, and it's why it's called *statistical
arbitrage*: profiting from a relationship, not from a market direction.

---

## 3. The statistics, one idea at a time

**Random walk.** A path where each step is random and doesn't depend on the previous one,
like a drunk person walking. Stock prices behave roughly like this. Key property: it has no
"home", so after a big move there's no pull back. Today's price is the best guess for
tomorrow's.

**Stationary.** The opposite: a series that keeps returning to a fixed average, with roughly
constant wobbles around it. Room temperature with a thermostat is stationary. A stock price
is not. A good **spread** is.

**Mean reversion.** "Things return to their average." The property we're betting on.

**Correlation vs cointegration.** This is the most common confusion:
- **Correlation**: do the two stocks move in the same *direction on the same day*?
- **Cointegration**: does the *gap* between them stay bounded over months?

Two stocks can be highly correlated day to day and still drift apart forever. In our data,
BNY and STT move together daily, but BNY went from 100 to 400 while STT went to 250. They're
correlated but not cointegrated, so they're useless for pairs trading. Cointegration is what we need.

**Regression / OLS (ordinary least squares).** Draw the best straight line through a cloud
of points. We plot TFC's price (vertical) against CFG's price (horizontal) for every day, and
draw the line that fits best: **TFC ≈ α + β · CFG**.

**β (beta), the hedge ratio.** The slope of that line: how many dollars TFC moves when CFG
moves one dollar. For TFC/CFG, β = 0.859. It's also our recipe: for every 1 share of TFC we
trade, we trade 0.859 shares of CFG the opposite way. That balances the two legs.

**α (alpha), the intercept.** Where the line crosses zero. We don't need it, because the z-score
(below) removes the average anyway.

**R² (R-squared).** How well the line fits, from 0 (useless) to 1 (perfect). Our top pairs:
0.88–0.96.

**Spread.** Spread_t = Price_TFC − β · Price_CFG. Today's "distance between man and dog".

**Mean (μ).** The average of the spread.

**Standard deviation (σ, "sigma").** The typical size of the spread's wobble around its
mean. If σ = 1.2, the spread is usually within about ±1.2 of its average, and rarely beyond ±2.4.

**Z-score.** "How unusual is today?" measured in sigmas:

  **Z = (today's spread − average) / sigma**

- Z = 0 → perfectly normal.
- Z = +2 → spread is 2 sigmas above normal. Happens roughly 1 day in 40. Unusually wide.
- Z = −2 → equally unusual, the other way.
- Z = +4 → extremely rare. Either a huge opportunity or the leash has snapped.

**Rolling window (N = 20–30 days).** We don't compute the average and sigma over all
history; we use only the **last N days**, recalculated each day. That way "normal" adapts
slowly as the world changes, and on any day we only use information we had that day.

**Half-life.** If the spread is 10 above its mean today, how many days until it's 5 above?
That's the half-life. Ours: 14–17 days. That matters because a pair with a 200-day half-life
would tie up money for months, while 14 days means trades complete within a few weeks.

---

## 4. The tests: how we decide a pair is "tied"

### What a statistical test is

You start with a boring assumption, the **null hypothesis** (H0), here *"these two are NOT
tied; the spread is a random walk"*. Then you ask: *if H0 were true, how surprising
would our data be?*

**p-value.** That surprise, as a probability. p = 0.0067 means: *if TFC and CFG were not tied,
there'd be only a 0.67% chance of seeing a spread this well-behaved.* Small p → we reject
H0 → we believe they're tied. The task's threshold: **p < 0.05** (less than 5% chance it's luck).

Important: p < 0.05 doesn't mean "95% sure it works". It means "this would be unusual
if it were pure chance".

### ADF test (Augmented Dickey–Fuller)

Answers one question about one series: *"Is this a random walk, or does it get pulled back
to a mean?"* It's the engine inside the next test.

### Engle–Granger test (our main test)

Two steps:
1. Fit the regression line TFC = α + β · CFG; the leftovers are the spread.
2. Run ADF on the spread. If the spread is stationary, the pair is cointegrated.

It's **asymmetric**: "TFC on CFG" and "CFG on TFC" give slightly different p-values. We run
both and keep the better one. That's why the code records which stock is "A".

### Johansen test (our cross-check)

A different mathematical route to the same question, which treats both stocks equally (no
"which one goes first"). If both tests agree, we're more confident. All three of our top
pairs pass Johansen too.

### The multiple-testing trap (important!)

16 banks make **120 possible pairs**. If you run 120 tests at the 5% level, about **6 will
pass by pure luck** even if nothing is truly tied, like flipping 120 coins and finding a few
that landed heads five times in a row. We found 10 passing.

**Bonferroni** and **Benjamini–Hochberg (BH)** are corrections that raise the bar to
account for running many tests. Under both, **none of our pairs survive**. That doesn't make
the pairs fake (banks really do share economics), but it means the statistical evidence
alone is modest. That's exactly why we test on unseen data (section 6). This is a strong,
honest point for the report.

---

## 5. The trading rules, with a worked example

### The rules (from the task)

| Z-score | Meaning | Action |
|---|---|---|
| goes above **+2** | spread unusually wide (A expensive vs B) | **Sell the spread**: short A, buy β of B |
| goes below **−2** | spread unusually narrow (A cheap vs B) | **Buy the spread**: buy A, short β of B |
| returns to **0** (or within ±0.2) | back to normal | **Close both legs**, take profit |
| goes beyond **±4** | gap kept widening; the leash may have snapped | **Stop-loss**: close and accept the loss |

### Worked example: one ideal trade on TFC/CFG

Illustrative round numbers. Spread average = 5.70, sigma = 1.20, β = 0.859, money for
this pair = $33,333 (a third of $100k).

**Day 1, the signal.** TFC closes at $42.50, CFG at $40.00.
Spread = 42.50 − 0.859 × 40.00 = **8.14**. Z = (8.14 − 5.70) / 1.20 = **+2.03**, so sell the spread.

**Day 2, the trade** (we act the *next* day; see section 6). Size it so both legs together
use our $33,333: 434 shares of TFC and 434 × 0.859 ≈ 373 shares of CFG.

| Leg | Action | Shares | Price | Value |
|---|---|---|---|---|
| TFC | short | 434 | $42.50 | $18,445 |
| CFG | long | 373 | $40.00 | $14,920 |

**Days 3–11.** The spread drifts back. We pay borrow fees on the $18,445 short:
1.5% / 252 × 18,445 ≈ **$1.10 a day**.

**Day 12, the exit.** TFC = $41.00, CFG = $41.00. Spread = 41 − 0.859 × 41 = 5.78, so Z ≈ 0.07 → close.

| | |
|---|---|
| Short TFC: sold $42.50, bought back $41.00 → 434 × $1.50 | **+$651** |
| Long CFG: bought $40.00, sold $41.00 → 373 × $1.00 | **+$373** |
| **Gross profit** | **+$1,024** |
| Commission 0.05% on ~$66,450 traded (in + out) | −$33 |
| Slippage 0.02% on the same | −$13 |
| Borrow fee, 10 days | −$11 |
| **Net profit** | **≈ +$967** (+2.9% on this pair's money in ~2 weeks) |

Notice: TFC **fell** and CFG **rose**, and we profited from both, because we bet on the gap.

**Why market-neutral works, in numbers:** if instead the whole market had fallen 10% during
those days, TFC → $38.25 (short gains $1,845), CFG → $36.00 (long loses $1,492). Net
+$353 from the crash, much smaller than either leg alone. The two sides mostly cancel.

### The bad case: stop-loss

Suppose the gap keeps widening instead: TFC has bad news and rises vs CFG until Z = +4
(spread ≈ 10.50). The spread moved 2.36 against us × 434 shares ≈ **−$1,025** plus fees.
The stop-loss closes the trade so a broken pair can't lose unlimited money. After a stop we
don't jump straight back in; we wait until Z calms below 2 (our rule D10).

### How the code applies the rules every evening (M3)

`signals.py` is a tiny robot that wakes up after each close, looks at today's Z and at
what it's currently holding, and writes down what it *wants* to hold tomorrow:

| Holding now | Today's Z | Robot writes down |
|---|---|---|
| nothing | between +2 and +4 | "short the spread tomorrow" |
| nothing | between −2 and −4 | "long the spread tomorrow" |
| nothing | beyond ±4 | nothing: that's already stop territory, wait |
| short spread | ≤ +0.2 (came back, or shot through 0) | "close tomorrow" (profit) |
| short spread | ≥ +4 | "close tomorrow" (stop-loss) and start a **cool-down** |
| long spread | ≥ −0.2 / ≤ −4 | mirror image |
| nothing, in cool-down | anything with \|Z\| ≥ 2 | nothing, until \|Z\| drops below 2 |

Why a robot that only *writes down* wishes: the backtester (M4) carries them out at the
**next** day's close. We learned today's Z only from today's closing prices, so we can't
have traded at those same prices.

**Choosing the window N.** The task allows 20–30 days. We tried 20, 25 and 30 on the study
period only and kept the one with the best average Sharpe: **N = 30**. One N for all three
pairs, because letting each pick its own is just more room to fit luck. It's now frozen in
`config.yaml`; the exam period is not allowed to change it. A nice sanity check: our pairs'
half-lives are 14–17 days, and a window about twice the half-life sees roughly a full
"stretch and snap back" cycle.

What it found on In-Sample (study period): 12–20 round trips per pair over 2.5 years,
typically 1–3 weeks each, and no stop-losses at N = 30. That's flattering on purpose:
these are the same days the pairs were picked on. The exam period decides.

---

## 6. Backtesting: replaying history honestly

**Backtest.** Pretend it's 28 May 2025 with $100,000, and replay every trading day up to
today, following the rules exactly, as if you didn't know what happens next.

**In-Sample (IS): the first 2.5 years.** The "study" period. We're allowed to look at it
as much as we like: find pairs, compute β, choose the window N.

**Out-of-Sample (OOS): the last 1.5 years.** The "exam". We never use it to choose anything.
We run the strategy on it **once**, at the end, and report what happens. If we peeked at the
exam while studying, the grade would be meaningless.

**Overfitting.** Tuning a strategy until it looks perfect on past data, so that it has memorised
noise rather than learned a real pattern. It then fails on new data. The IS/OOS split is the defence.

**Look-ahead bias.** Accidentally using information you couldn't have had at the time. The
classic mistake: see Z = +2 at today's close and also *trade* at today's close. In reality
you only know the close once the market is closed. So we **signal at the close on day t
and trade at the close on day t+1.** It's a small detail that makes a huge difference.

**Survivorship bias.** We picked banks that exist *today*. SVB and First Republic failed
in 2023 and aren't in our list, so our universe is a bit "luckier" than reality. We'll
mention it in the report.

**Equity curve.** The value of the account each day. The main picture of a backtest.

---

## 7. The scorecard: what each metric means

| Metric | Plain meaning | Rough feel for "good" |
|---|---|---|
| **Total return** | How much the $100k grew overall | — |
| **CAGR** (compound annual growth rate) | The steady yearly growth rate that would give the same result. Lets you compare 1.5 years to "per year". | above the risk-free rate (~4%) |
| **Volatility** | How much daily results bounce around, scaled to a year | lower is calmer |
| **Sharpe ratio** | Return ÷ volatility, or "how much profit per unit of bumpiness" | 1 = good, 2 = very good, >3 = suspicious |
| **Sortino ratio** | Like Sharpe but only counts *downward* bumps (upward surprises aren't risk) | higher than Sharpe if losses are rare |
| **Max drawdown (%)** | Worst fall from a peak to a later low. "The most you'd ever have been down." | the smaller the better; −10% is tolerable here |
| **Drawdown duration (days)** | How long it took to get back to the previous peak | short is better |
| **Underwater plot** | A chart of "how far below the last peak am I" every day; 0 means at a new high | — |
| **VaR 95%** (Value at Risk) | "On 19 days out of 20, I lose less than this." | e.g. −0.8% a day |
| **CVaR 95% / Expected Shortfall** | "On the worst 1-in-20 days, the *average* loss is this." Always worse than VaR. | — |
| **Win rate** | % of closed trades that made money | pairs trading is often 60–75% |
| **Profit factor** | Total $ won ÷ total $ lost | >1 makes money; 1.5+ is solid |
| **Beta / correlation to the market** | How much the strategy moves when XLF moves. ~0 = market-neutral | ~0 for pairs trading |

### Our actual scorecard (M5)

| Metric | Study period (IS) | Exam (OOS) | XLF on the exam |
|---|---|---|---|
| Total return | +20.0% | **−10.7%** | +15.5% |
| Sharpe | 1.52 | **−0.95** | 0.72 |
| Sortino | 3.57 | −1.28 | 1.02 |
| Max drawdown | −2.3% | −13.3% | −14.8% |
| Drawdown duration | 64 days | 178 trading days | 122 |
| VaR / CVaR 95% (1 day) | 0.27% / 0.48% | 0.79% / 1.21% | 1.64% / 2.14% |
| Win rate | 78% | 50% | — |
| Profit factor | 10.4 | **0.37** | — |
| Beta to XLF | 0.01 | −0.07 | 1 |

How to read it in one breath: the strategy **was** market-neutral (beta ≈ 0) and calm (half of
XLF's daily risk), but on the exam it lost steadily, because the spreads trended instead of
snapping back. The gap between the study-period numbers (Sharpe 1.5, profit factor 10) and
the exam numbers is the overfitting lesson in one table.

---

## 8. The Kalman filter (bonus, M6), in one picture

OLS gives one β for the whole period, frozen. But relationships drift: maybe TFC was worth
0.86 CFG in 2023 and 0.80 by 2026.

A **Kalman filter** updates β a little every day, like a ship's navigator before GPS:
every hour they have a guess of the ship's position, then take a new star sighting
(noisy), and blend the two: trust the guess more if sightings are noisy, trust the
sighting more if the guess is uncertain. Each day the filter:

1. **Predicts**: "β today is probably what it was yesterday."
2. **Observes** today's prices.
3. **Corrects** β by a fraction of the surprise.

Bonus by-product: the filter's "surprise" divided by its own uncertainty is itself a ready-made
z-score. We'll compare OLS vs Kalman on the same test period. Research is mixed on whether
it helps, so either answer is a result.

### What actually happened (M6)

**Trading the "surprise" directly didn't work.** We tried it on the study period: the filter
measures its "surprise" against how noisy it thinks the data is, and that noise estimate was
too generous. The scaled surprise almost never reached ±2, so the strategy hardly traded (9, 2
and 1 trades in 2.5 years). With a faster-moving filter, the surprises also became pure noise,
because the filter soaks up each stretch before it can snap back. Rejected before the exam.

**What we used instead:** the Kalman β only *builds* the spread (A − β_t·B), and then the same
30-day Z and the same ±2 / ±0.2 / ±4 rules apply. So the only difference from the main
strategy is the β. δ (how fast β may move) was picked on the study period: **δ = 1e-4**.

**The exam result:**

| | Frozen OLS β | Kalman β | XLF |
|---|---|---|---|
| Return | −10.7% | **+0.6%** | +15.5% |
| Sharpe | −0.95 | 0.11 | 0.72 |
| Worst drawdown | −13.3% | **−4.6%** | −14.8% |

During the exam, every Kalman β slid downward: TFC/CFG from 0.86 to 0.65, HBAN/STT from 0.16
to 0.06. In plain words, the B stocks were rallying, so you needed *fewer* of them to balance
one share of A. The frozen OLS β kept us holding too many shares of the rallying stock, on the
wrong side. The Kalman navigator noticed the drift and corrected course. HBAN/STT went from
−$5,127 to +$3,554.

**But break-even isn't success.** +0.6% in 18 months is less than a savings account would
have paid, and far below just holding the bank ETF. The honest summary: the adaptive β
**fixed the specific failure** (a hedge ratio that went stale), but **didn't find a
profitable edge** after costs. A nice twist for the report: the Kalman version looked
*worse* than OLS on the study period (Sharpe 1.10 vs 1.52) and much better on the exam.
That's the opposite of overfitting: OLS's study-period advantage was hindsight.

---

## 9. "In the ideal case", and what realistic looks like

**The ideal story:**
1. In-Sample shows 3 pairs with clearly stationary spreads (✅ we have that, with caveats).
2. In Out-of-Sample the leashes hold: each spread keeps oscillating around its mean.
3. Several times a year each pair hits ±2, we enter, it returns to 0 within weeks, we profit.
4. The equity curve rises in a fairly straight line, almost unaffected by market moves.
   Sharpe 1–2, max drawdown under 10%, win rate 60–70%, profit factor above 1.5.
5. The curve looks nothing like XLF's, which is the point: different source of return.

**The realistic story** (what research says, so don't be surprised):
- Relationships found in the past often **weaken** in the future. A 2017 survey of the field
  (Krauss) found the classic method became largely unprofitable after trading costs.
- Costs eat thin edges: each round-trip costs ~0.14% plus borrow fees.
- Some trades hit the stop-loss when a bank has company-specific news (earnings, a merger).
- A flat or slightly negative result is common and is **a valid finding**, as long as the
  backtest is honest. The grade is for doing it correctly, not for a pretty curve.

### What actually happened (M4, the exam period: May 2025 → Nov 2026)

The realistic story, and then some. **$100,000 became $89,333 (−10.7%)**, while just holding the
bank ETF XLF would have made +15.5% and the S&P 500 +26%.

**Why: the leashes snapped.** In every pair the "B" stock ran far ahead of the "A" stock:

| Pair | A moved | B moved |
|---|---|---|
| TFC / CFG | +32% | +65% |
| MTB / STT | +25% | +77% |
| HBAN / STT | +2% | +77% |

Our spread is A − β·B, so all three spreads slid steadily downward and never came back. Each
time the spread looked "unusually low" (Z ≤ −2), the robot bought it expecting a bounce. It
kept falling. 18 of the 30 trades were these "buy the dip" bets, and together they lost $13,805 (the 12 bets the other way made +$3,138). The worst one, HBAN/STT from
March to June 2026, lost $5,474 on its own.

**Why the stop-loss didn't save us (the subtle part).** Z is measured against the *last 30
days'* average. When the spread slides slowly, that average slides along with it, so Z drifts
back toward 0 even while we keep losing money. The robot then sees "Z ≈ 0, back to normal!"
and closes the trade as an ordinary exit, at a loss. Z almost never reached −4, so only 1 of
30 trades was a stop-loss. Picture a dog whose leash is slowly being let out. Measured against
where the dog was a month ago it always looks close by, but it's walking away.
**A stop on a rolling Z catches sudden jumps, not slow breakups.**

**What wasn't the cause:** costs. They came to $2,163 in total (about 2% of capital). Before
costs we had already lost $8,504.

**Is this a failed project?** No. Nothing was tuned after seeing the exam, and the backtest is
checked against a trade worked out on paper to the cent. So the −10.7% is a trustworthy answer
to "would this have worked?" It also shows the textbook lesson in real data: In-Sample
Sharpe 1.52, Out-of-Sample −0.95. The Kalman bonus (M6) tests the obvious fix, a β that keeps
adapting, under the same honesty rules.

---

## 10. Where each idea lives in the code

| Idea | Module | Milestone |
|---|---|---|
| Prices, adjusted close, IS/OOS split | `data.py` (`DataLoader`) | M1 ✅ |
| Engle–Granger, Johansen, p-values, multiple testing | `pair_finder.py` (`PairFinder`) | M2 ✅ |
| β, spread, half-life | `hedge.py` (`OLSHedge`) | M2 ✅ |
| Z-score, rolling window, ±2 / 0 / ±4 rules, choosing N | `signals.py` (`SignalGenerator`) | M3 ✅ |
| Daily replay, t→t+1, commission, slippage, borrow | `backtester.py` (`Backtester`, `CostModel`), glue in `pipeline.py` | M4 ✅ |
| CAGR, Sharpe, Sortino, drawdown, VaR, CVaR, win rate, profit factor | `metrics.py` (`RiskMetrics`) | M5 ✅ |
| Equity vs XLF, underwater, z-score chart | `plots.py`; everything at once: `python run.py` | M5 ✅ |
| Time-varying β | `hedge.py` (`KalmanHedge`), notebook `06_kalman.ipynb` | M6 ✅ |

---

## 11. Glossary for the Russian report (Russian ↔ English)

| Русский | English | Коротко |
|---|---|---|
| Парный трейдинг | Pairs trading | торговля разницей цен двух связанных акций |
| Статистический арбитраж | Statistical arbitrage | прибыль от статистической связи, а не от направления рынка |
| Рыночно-нейтральная стратегия | Market-neutral strategy | лонг + шорт, рыночный риск взаимно гасится |
| Скорректированная цена закрытия | Adjusted close | цена с учётом дивидендов и сплитов |
| Длинная позиция / короткая позиция | Long / short position | покупка / продажа взятых взаймы акций |
| Стоимость заимствования (шорт) | Short borrow rate | плата брокеру за заём акций |
| Комиссия брокера | Commission | плата за сделку |
| Проскальзывание | Slippage | разница между ожидаемой и фактической ценой |
| Бенчмарк | Benchmark | ориентир для сравнения (XLF) |
| Случайное блуждание | Random walk | ряд без «дома», без возврата к среднему |
| Стационарный ряд | Stationary series | колеблется вокруг постоянного среднего |
| Возврат к среднему | Mean reversion | тенденция возвращаться к среднему |
| Корреляция | Correlation | одновременное движение в один день |
| Коинтеграция | Cointegration | разница цен остаётся ограниченной долгое время |
| МНК (метод наименьших квадратов) | OLS | подбор лучшей прямой |
| Коэффициент хеджирования β | Hedge ratio β | сколько акций B на 1 акцию A |
| Коэффициент детерминации R² | R-squared | качество подгонки прямой |
| Спред | Spread | P_A − β·P_B |
| Стандартное отклонение σ | Standard deviation | типичный размах колебаний |
| Z-оценка | Z-score | насколько необычен сегодняшний спред, в σ |
| Скользящее окно | Rolling window | расчёт по последним N дням |
| Период полураспада | Half-life | дней до сокращения отклонения вдвое |
| Нулевая гипотеза | Null hypothesis | исходное «скучное» допущение |
| p-значение | p-value | вероятность такого результата при верной H0 |
| Тест Дики — Фуллера (ADF) | ADF test | проверка ряда на стационарность |
| Тест Энгла — Грэнджера | Engle–Granger test | регрессия + ADF на остатках |
| Тест Йохансена | Johansen test | симметричная проверка коинтеграции |
| Проблема множественных сравнений | Multiple testing problem | много тестов → случайные «успехи» |
| Поправка Бонферрони / Бенджамини — Хохберга | Bonferroni / BH correction | ужесточение порога при многих тестах |
| Обучающая / тестовая выборка | In-Sample / Out-of-Sample | период калибровки / период проверки |
| Переобучение | Overfitting | подгонка под шум прошлого |
| Ошибка заглядывания в будущее | Look-ahead bias | использование ещё неизвестной информации |
| Ошибка выжившего | Survivorship bias | выборка только из «выживших» компаний |
| Кривая доходности (капитала) | Equity curve | стоимость счёта по дням |
| Среднегодовой темп роста (CAGR) | CAGR | годовой рост в пересчёте |
| Коэффициент Шарпа / Сортино | Sharpe / Sortino ratio | доходность на единицу риска |
| Максимальная просадка | Maximum drawdown | худшее падение от пика |
| Подводная кривая | Underwater plot | график текущей просадки |
| Стоимость под риском (VaR) | Value at Risk | потеря, которую не превысим в 95% дней |
| Ожидаемые потери (CVaR, ES) | Expected Shortfall | средняя потеря в худших 5% дней |
| Доля прибыльных сделок | Win rate | % прибыльных сделок |
| Профит-фактор | Profit factor | сумма прибылей / сумма убытков |
| Фильтр Калмана | Kalman filter | ежедневное обновление β |
