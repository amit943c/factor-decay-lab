"""Trend-based factor implementations."""

from typing import Any

import numpy as np
import pandas as pd

from src.factors.base import BaseFactor


class TrendFactor(BaseFactor):
    """Trend factor based on moving average distance or crossover."""

    def __init__(
        self,
        config: dict[str, Any],
        variant: str = "ma50",
        window: int = 50,
    ) -> None:
        super().__init__(config)
        self.variant = variant
        self.window = window
        self._name = f"trend_{variant}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        descriptions = {
            "ma50": "Distance from 50-day MA",
            "ma200": "Distance from 200-day MA",
            "crossover": "MA crossover score (50/200)",
        }
        return descriptions.get(self.variant, f"Trend ({self.variant})")

    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if self.variant == "crossover":
            return self._compute_crossover(prices)
        else:
            return self._compute_ma_distance(prices)

    def _compute_ma_distance(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute distance from moving average as percentage."""
        ma = prices.rolling(window=self.window, min_periods=self.window).mean()
        distance = (prices - ma) / ma
        return distance.dropna(how="all")

    def _compute_crossover(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute MA crossover score.

        Score = (MA50 - MA200) / MA200, measuring trend strength.
        Positive = uptrend, negative = downtrend.
        """
        ma_short = prices.rolling(window=50, min_periods=50).mean()
        ma_long = prices.rolling(window=200, min_periods=200).mean()
        crossover = (ma_short - ma_long) / ma_long
        return crossover.dropna(how="all")


def create_trend_factors(config: dict[str, Any]) -> dict[str, TrendFactor]:
    """Factory to create standard trend factors."""
    return {
        "trend_ma50": TrendFactor(config, variant="ma50", window=50),
        "trend_ma200": TrendFactor(config, variant="ma200", window=200),
        "trend_crossover": TrendFactor(config, variant="crossover"),
    }
