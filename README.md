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

Status: **Complete (M0–M7).** 📄 **Paper (Russian, LaTeX): [`reports/Парный_трейдинг_Толкушкин_А_М_3МЭО3.pdf`](reports/Парный_трейдинг_Толкушкин_А_М_3МЭО3.pdf)**. The source is in [`paper/main.tex`](paper/main.tex); rebuild it with `paper/build.sh` (needs `brew install tectonic`).

Out-of-Sample (May 2025 → Nov 2026), frozen OLS β: **−10.7%** (Sharpe −0.95, max drawdown −13.3%) vs XLF +15.5%. All three pair relationships broke after formation. **Kalman β (bonus): +0.6%** (Sharpe 0.11, max drawdown −4.6%): the adaptive hedge removed the loss but found no profitable edge. Both stayed market-neutral (beta to XLF ≈ 0). Details: `notebooks/05_results.ipynb`, `06_kalman.ipynb`, `reports/metrics.csv`, `reports/kalman_vs_ols_oos.csv`.

![Out-of-Sample equity vs benchmarks](reports/figures/05_equity_vs_benchmark.png)
