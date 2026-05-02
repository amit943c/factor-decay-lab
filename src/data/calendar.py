"""Rebalance calendar generation."""

from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class RebalanceCalendar:
    """Generate rebalance dates based on configured frequency."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.frequency = (
            config.get("portfolio", {}).get("rebalance_frequency", "monthly")
        )

    def get_rebalance_dates(self, trading_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Get rebalance dates from the trading calendar.

        Uses end-of-period dates to ensure no lookahead.
        Signal is computed at period end, trade executes next period start.

        Args:
            trading_dates: Full set of available trading dates.

        Returns:
            DatetimeIndex of rebalance dates.
        """
        dates_series = pd.Series(trading_dates, index=trading_dates)

        if self.frequency == "weekly":
            rebal = dates_series.resample("W-FRI").last().dropna()
        elif self.frequency == "monthly":
            rebal = dates_series.resample("ME").last().dropna()
        elif self.frequency == "quarterly":
            rebal = dates_series.resample("QE").last().dropna()
        else:
            logger.warning(
                f"Unknown frequency '{self.frequency}', defaulting to monthly"
            )
            rebal = dates_series.resample("ME").last().dropna()

        rebal_dates = pd.DatetimeIndex(rebal.values)
        logger.info(
            f"Generated {len(rebal_dates)} rebalance dates "
            f"(frequency={self.frequency})"
        )
        return rebal_dates

    def get_signal_and_trade_dates(
        self,
        trading_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Get pairs of signal date and trade date.

        Signal date: date when factor is computed (end of period).
        Trade date: next trading day after signal date (execution day).

        Args:
            trading_dates: Full trading calendar.

        Returns:
            DataFrame with signal_date and trade_date columns.
        """
        rebal_dates = self.get_rebalance_dates(trading_dates)
        dates_list = trading_dates.sort_values()

        pairs = []
        for signal_date in rebal_dates:
            idx = dates_list.get_loc(signal_date)
            if idx + 1 < len(dates_list):
                trade_date = dates_list[idx + 1]
                pairs.append({"signal_date": signal_date, "trade_date": trade_date})

        result = pd.DataFrame(pairs)
        logger.info(f"Generated {len(result)} signal/trade date pairs")
        return result
