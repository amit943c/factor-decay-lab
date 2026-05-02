"""Data fetching from Yahoo Finance with caching."""

from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from src.utils.logging import get_logger

logger = get_logger(__name__)


class DataFetcher:
    """Fetch and cache OHLCV data from Yahoo Finance."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.cache_dir = Path(config.get("data", {}).get("cache_dir", "data/processed"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.start_date = config.get("dates", {}).get("start", "2010-01-01")
        self.end_date = config.get("dates", {}).get("end", "2024-12-31")

    def fetch_prices(
        self,
        tickers: list[str],
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch adjusted close prices for a list of tickers.

        Args:
            tickers: List of ticker symbols.
            use_cache: Whether to use cached data if available.

        Returns:
            DataFrame with dates as index, tickers as columns, adjusted close prices.
        """
        cache_path = self.cache_dir / "adj_close.parquet"

        if use_cache and cache_path.exists():
            logger.info(f"Loading cached prices from {cache_path}")
            cached = pd.read_parquet(cache_path)
            missing = [t for t in tickers if t not in cached.columns]
            if not missing:
                return cached[tickers].loc[self.start_date:self.end_date]
            logger.info(f"Cache missing {len(missing)} tickers, re-fetching all")

        return self._download_and_cache(tickers, cache_path)

    def fetch_ohlcv(
        self,
        tickers: list[str],
        use_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Fetch full OHLCV data for tickers.

        Args:
            tickers: List of ticker symbols.
            use_cache: Whether to use cached data.

        Returns:
            Dictionary mapping field names to DataFrames (tickers as columns).
        """
        cache_path = self.cache_dir / "ohlcv.parquet"

        if use_cache and cache_path.exists():
            logger.info("Loading cached OHLCV data")
            stored = pd.read_parquet(cache_path)
            if all(t in stored.columns.get_level_values(1) for t in tickers):
                result = {}
                for field in ["Open", "High", "Low", "Close", "Volume"]:
                    if field in stored.columns.get_level_values(0):
                        result[field] = stored[field][tickers].loc[
                            self.start_date:self.end_date
                        ]
                return result

        return self._download_ohlcv_and_cache(tickers, cache_path)

    def _download_and_cache(
        self,
        tickers: list[str],
        cache_path: Path,
    ) -> pd.DataFrame:
        """Download adjusted close prices and save to parquet cache."""
        logger.info(
            f"Downloading prices for {len(tickers)} tickers "
            f"({self.start_date} to {self.end_date})"
        )

        all_tickers = list(set(tickers))
        data = yf.download(
            all_tickers,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=True,
            threads=True,
        )

        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            prices = data[["Close"]]
            prices.columns = all_tickers[:1]

        prices = prices.dropna(how="all")
        prices.index = pd.to_datetime(prices.index)
        prices.index.name = "date"

        logger.info(f"Downloaded {prices.shape[0]} dates x {prices.shape[1]} tickers")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_parquet(cache_path)
        logger.info(f"Cached prices to {cache_path}")

        available = [t for t in tickers if t in prices.columns]
        skipped = [t for t in tickers if t not in prices.columns]
        if skipped:
            logger.warning(f"Tickers not found: {skipped[:20]}...")

        return prices[available]

    def _download_ohlcv_and_cache(
        self,
        tickers: list[str],
        cache_path: Path,
    ) -> dict[str, pd.DataFrame]:
        """Download full OHLCV data and cache."""
        logger.info(
            f"Downloading OHLCV for {len(tickers)} tickers "
            f"({self.start_date} to {self.end_date})"
        )

        data = yf.download(
            tickers,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=True,
            threads=True,
        )

        if isinstance(data.columns, pd.MultiIndex):
            data.to_parquet(cache_path)
            result = {}
            for field in ["Open", "High", "Low", "Close", "Volume"]:
                if field in data.columns.get_level_values(0):
                    result[field] = data[field].loc[self.start_date:self.end_date]
        else:
            result = {
                "Open": data[["Open"]],
                "High": data[["High"]],
                "Low": data[["Low"]],
                "Close": data[["Close"]],
                "Volume": data[["Volume"]],
            }
            for field in result:
                result[field].columns = tickers[:1]

        logger.info(f"Downloaded OHLCV data, cached to {cache_path}")
        return result

    def fetch_benchmark(self, use_cache: bool = True) -> pd.Series:
        """Fetch benchmark price series.

        Returns:
            Series of benchmark adjusted close prices.
        """
        benchmark = self.config.get("universe", {}).get("benchmark", "SPY")
        prices = self.fetch_prices([benchmark], use_cache=use_cache)
        return prices[benchmark] if benchmark in prices.columns else prices.iloc[:, 0]
