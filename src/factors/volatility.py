"""Volatility factor implementations."""

from typing import Any

import numpy as np
import pandas as pd

from src.factors.base import BaseFactor


class VolatilityFactor(BaseFactor):
    """Volatility-based factors.

    Convention: lower volatility = higher score (defensive tilt).
    """

    def __init__(
        self,
        config: dict[str, Any],
        variant: str = "realized",
        window: int = 63,
    ) -> None:
        super().__init__(config)
        self.variant = variant
        self.window = window
        self._name = f"volatility_{variant}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        descriptions = {
            "realized": f"Realized volatility ({self.window}d, low-vol preference)",
            "downside": f"Downside volatility ({self.window}d, low-vol preference)",
        }
        return descriptions.get(self.variant, f"Volatility ({self.variant})")

    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if self.variant == "downside":
            return self._compute_downside_vol(prices)
        else:
            return self._compute_realized_vol(prices)

    def _compute_realized_vol(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute realized volatility and negate (lower vol = higher score)."""
        returns = prices.pct_change()
        vol = returns.rolling(window=self.window, min_periods=self.window).std()
        ann_vol = vol * np.sqrt(252)
        return -ann_vol.dropna(how="all")

    def _compute_downside_vol(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute downside volatility (only negative returns) and negate."""
        returns = prices.pct_change()
        downside_returns = returns.clip(upper=0)
        downside_vol = downside_returns.rolling(
            window=self.window, min_periods=self.window
        ).std()
        ann_downside = downside_vol * np.sqrt(252)
        return -ann_downside.dropna(how="all")


def create_volatility_factors(config: dict[str, Any]) -> dict[str, VolatilityFactor]:
    """Factory to create standard volatility factors."""
    return {
        "volatility_realized": VolatilityFactor(config, variant="realized", window=63),
        "volatility_downside": VolatilityFactor(config, variant="downside", window=63),
    }
