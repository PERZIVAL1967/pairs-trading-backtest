"""Stage 1 — collect and prepare prices.

DataLoader downloads adjusted daily closes once, freezes them in data/raw/prices.csv,
and splits them into In-Sample (pair search, calibration) and Out-of-Sample (the test).

Why freeze the data? Yahoo revises adjusted prices every time a dividend is paid, so
two downloads a month apart give slightly different numbers. The committed CSV makes
every result in this repo reproducible to the cent.

Why "adjusted" close? A stock that pays a $1 dividend drops ~$1 on the ex-date. The raw
price shows a loss that no shareholder actually suffered. Adjusted prices back out
dividends and splits, so price changes equal total-return changes.

Run `python -m pairs.data --refresh` to re-download (overwrites the frozen file).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pairs.config import PROJECT_ROOT, load_config


@dataclass
class PriceSplit:
    """Prices cut into the two periods. OOS must not be used for any choice."""

    in_sample: pd.DataFrame
    out_of_sample: pd.DataFrame
    split_date: pd.Timestamp


class DataLoader:
    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config()
        u, d = self.cfg["universe"], self.cfg["data"]
        self.tickers: list[str] = list(u["tickers"])
        self.benchmarks: list[str] = list(u["benchmarks"])
        self.start = pd.Timestamp(d["start"])
        self.end = pd.Timestamp(d["end"])
        self.in_sample_years: float = float(d["in_sample_years"])
        self.cache = PROJECT_ROOT / d["cache"]

    # ---------------------------------------------------------------- download / cache
    def download(self) -> pd.DataFrame:
        """Fetch adjusted closes from Yahoo Finance (yfinance) for stocks + benchmarks."""
        import yfinance as yf  # imported here so tests and offline runs never need it

        symbols = self.tickers + self.benchmarks
        kwargs = dict(
            start=self.start.strftime("%Y-%m-%d"),
            # yfinance treats `end` as exclusive — add a day so the last date is included
            end=(self.end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True,  # "Close" is then the dividend/split-adjusted close
            progress=False,
            threads=False,  # parallel threads lock yfinance's sqlite cache
        )
        prices = yf.download(symbols, **kwargs)["Close"].reindex(columns=symbols)

        # Yahoo sometimes returns an empty column for a perfectly alive ticker; retry those
        for attempt in range(3):
            empty = [s for s in symbols if prices[s].isna().all()]
            if not empty:
                break
            time.sleep(2 + 2 * attempt)
            retry = yf.download(empty, **kwargs)["Close"]
            if isinstance(retry, pd.Series):
                retry = retry.to_frame(empty[0])
            prices[empty] = retry.reindex(index=prices.index, columns=empty)

        empty = [s for s in symbols if prices[s].isna().all()]
        if empty:
            raise RuntimeError(f"No data for {empty} after retries — not saving a partial file")
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        prices.index.name = "date"
        prices.columns.name = None
        return prices

    def save(self, prices: pd.DataFrame, path: Path | None = None) -> Path:
        path = Path(path or self.cache)
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.round(6).to_csv(path)
        return path

    def load(self, refresh: bool = False) -> pd.DataFrame:
        """Frozen CSV if present (the normal path); download only if missing or asked."""
        if refresh or not self.cache.exists():
            self.save(self.download())
        prices = pd.read_csv(self.cache, index_col="date", parse_dates=["date"])
        return self.clean(prices)

    # ---------------------------------------------------------------- cleaning
    @staticmethod
    def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
        """Per-symbol first/last date, missing days and the biggest one-day move."""
        rets = prices.pct_change(fill_method=None)
        return pd.DataFrame(
            {
                "first": prices.apply(lambda s: s.first_valid_index()),
                "last": prices.apply(lambda s: s.last_valid_index()),
                "missing": prices.isna().sum(),
                "max_abs_daily_move": rets.abs().max().round(4),
            }
        )

    @staticmethod
    def clean(prices: pd.DataFrame, max_ffill: int = 3) -> pd.DataFrame:
        """Sort, drop non-trading rows, forward-fill short gaps, refuse long ones.

        A forward-fill of up to `max_ffill` days covers the odd missing quote; anything
        longer means a symbol was suspended or delisted, and silently filling it would
        invent prices — so we stop instead.
        """
        prices = prices.sort_index()
        prices = prices[~prices.index.duplicated(keep="first")]
        prices = prices.dropna(how="all")
        prices = prices.ffill(limit=max_ffill)
        still_missing = prices.isna().sum()
        bad = still_missing[still_missing > 0]
        if not bad.empty:
            raise ValueError(f"Gaps longer than {max_ffill} days remain: {bad.to_dict()}")
        if (prices <= 0).any().any():
            raise ValueError("Non-positive prices found")
        return prices

    # ---------------------------------------------------------------- split
    def split_date(self, index: pd.DatetimeIndex) -> pd.Timestamp:
        """First trading day on or after start + in_sample_years."""
        months = round(self.in_sample_years * 12)
        cutoff = self.start + pd.DateOffset(months=months)
        return index[index >= cutoff][0]

    def split(self, prices: pd.DataFrame) -> PriceSplit:
        cut = self.split_date(prices.index)
        return PriceSplit(
            in_sample=prices.loc[prices.index < cut],
            out_of_sample=prices.loc[prices.index >= cut],
            split_date=cut,
        )

    def stocks(self, prices: pd.DataFrame) -> pd.DataFrame:
        return prices[self.tickers]

    def benchmark(self, prices: pd.DataFrame) -> pd.DataFrame:
        return prices[self.benchmarks]


def main() -> None:
    ap = argparse.ArgumentParser(description="Download / inspect the frozen price file.")
    ap.add_argument("--refresh", action="store_true", help="re-download and overwrite")
    args = ap.parse_args()

    loader = DataLoader()
    prices = loader.load(refresh=args.refresh)
    s = loader.split(prices)
    print(f"{len(prices.columns)} symbols, {len(prices)} trading days, "
          f"{prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"In-Sample : {len(s.in_sample)} days, {s.in_sample.index[0].date()} → "
          f"{s.in_sample.index[-1].date()}")
    print(f"Out-Sample: {len(s.out_of_sample)} days, {s.out_of_sample.index[0].date()} → "
          f"{s.out_of_sample.index[-1].date()}")
    print()
    print(loader.quality_report(prices).to_string())


if __name__ == "__main__":
    main()
