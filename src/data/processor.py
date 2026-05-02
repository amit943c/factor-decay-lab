"""Data processing: cleaning, alignment, returns computation."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """Process raw price data into analysis-ready format."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def compute_returns(
        self,
        prices: pd.DataFrame,
        periods: int = 1,
    ) -> pd.DataFrame:
        """Compute periodic returns from price data.

        Args:
            prices: DataFrame of prices (dates x tickers).
            periods: Number of periods for return calculation.

        Returns:
            DataFrame of returns.
        """
        returns = prices.pct_change(periods=periods)
        return returns.iloc[periods:]

    def clean_prices(
        self,
        prices: pd.DataFrame,
        min_history: int = 252,
        max_missing_pct: float = 0.1,
    ) -> pd.DataFrame:
        """Clean price data by removing tickers with insufficient history.

        Args:
            prices: Raw price DataFrame.
            min_history: Minimum number of valid observations required.
            max_missing_pct: Maximum fraction of missing data allowed.

        Returns:
            Cleaned price DataFrame.
        """
        n_rows = len(prices)
        valid_counts = prices.notna().sum()

        sufficient_history = valid_counts >= min_history
        low_missing = (n_rows - valid_counts) / n_rows <= max_missing_pct

        mask = sufficient_history & low_missing
        kept = mask.sum()
        dropped = (~mask).sum()

        logger.info(
            f"Data cleaning: kept {kept} tickers, dropped {dropped} "
            f"(min_history={min_history}, max_missing={max_missing_pct:.0%})"
        )

        cleaned = prices.loc[:, mask]
        cleaned = cleaned.ffill(limit=5)

        return cleaned

    def compute_log_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute log returns from prices.

        Args:
            prices: Price DataFrame.

        Returns:
            Log return DataFrame.
        """
        return np.log(prices / prices.shift(1)).iloc[1:]

    def resample_to_frequency(
        self,
        prices: pd.DataFrame,
        frequency: str = "W-FRI",
    ) -> pd.DataFrame:
        """Resample daily prices to weekly or monthly.

        Args:
            prices: Daily price DataFrame.
            frequency: Pandas frequency string.

        Returns:
            Resampled price DataFrame (last observation per period).
        """
        return prices.resample(frequency).last().dropna(how="all")

    def compute_dollar_volume(
        self,
        close: pd.DataFrame,
        volume: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute dollar volume (close * volume).

        Args:
            close: Close prices DataFrame.
            volume: Volume DataFrame.

        Returns:
            Dollar volume DataFrame.
        """
        close_aligned, volume_aligned = close.align(volume, join="inner")
        return close_aligned * volume_aligned
