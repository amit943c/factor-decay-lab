"""Momentum factor implementations."""

from typing import Any

import pandas as pd

from src.factors.base import BaseFactor


class MomentumFactor(BaseFactor):
    """Price momentum factor over various lookback periods.

    Computes trailing total return over a specified window.
    Convention: higher momentum = more bullish signal.
    """

    def __init__(self, config: dict[str, Any], lookback_days: int = 63) -> None:
        super().__init__(config)
        self.lookback_days = lookback_days
        self._name = f"momentum_{self._days_to_label(lookback_days)}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Price momentum ({self._days_to_label(self.lookback_days)} lookback)"

    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute trailing return as momentum score.

        Excludes the most recent month (21 days) to avoid short-term reversal
        contamination in longer-horizon momentum.
        """
        if self.lookback_days > 42:
            # Skip last 21 days for longer-horizon momentum (Jegadeesh & Titman)
            momentum = prices.shift(21) / prices.shift(self.lookback_days) - 1
        else:
            momentum = prices / prices.shift(self.lookback_days) - 1

        return momentum.iloc[self.lookback_days:]

    @staticmethod
    def _days_to_label(days: int) -> str:
        """Convert trading days to human-readable label."""
        month_map = {21: "1m", 63: "3m", 126: "6m", 252: "12m"}
        return month_map.get(days, f"{days}d")


def create_momentum_factors(config: dict[str, Any]) -> dict[str, MomentumFactor]:
    """Factory to create standard momentum factors."""
    return {
        "momentum_1m": MomentumFactor(config, lookback_days=21),
        "momentum_3m": MomentumFactor(config, lookback_days=63),
        "momentum_6m": MomentumFactor(config, lookback_days=126),
        "momentum_12m": MomentumFactor(config, lookback_days=252),
    }
