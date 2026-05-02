"""Forward return calculation with no-lookahead guarantee."""

from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ForwardReturnCalculator:
    """Compute forward returns for factor evaluation.

    Critical: forward returns at date t represent the return from t+1 to t+1+horizon.
    This ensures no lookahead bias: the factor score at t cannot see the return it predicts.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.horizons = config.get("forward_returns", {}).get("horizons", [1, 5, 21, 63])

    def compute(self, prices: pd.DataFrame) -> dict[int, pd.DataFrame]:
        """Compute forward returns for all configured horizons.

        The forward return at date t is: price[t + horizon] / price[t + 1] - 1
        We use t+1 as entry price to avoid lookahead (signal is known at close of t,
        trade executes at open/close of t+1).

        Args:
            prices: Price DataFrame (dates x tickers).

        Returns:
            Dictionary mapping horizon (days) to forward return DataFrame.
        """
        forward_returns = {}

        for horizon in self.horizons:
            fwd = prices.shift(-horizon - 1) / prices.shift(-1) - 1
            fwd = fwd.iloc[:-horizon - 1]
            forward_returns[horizon] = fwd
            logger.info(
                f"Computed {horizon}D forward returns: "
                f"{fwd.shape[0]} dates x {fwd.shape[1]} tickers"
            )

        return forward_returns

    def compute_single_horizon(
        self,
        prices: pd.DataFrame,
        horizon: int,
    ) -> pd.DataFrame:
        """Compute forward returns for a single horizon.

        Args:
            prices: Price DataFrame.
            horizon: Number of forward days.

        Returns:
            Forward return DataFrame.
        """
        fwd = prices.shift(-horizon - 1) / prices.shift(-1) - 1
        return fwd.iloc[:-horizon - 1]
