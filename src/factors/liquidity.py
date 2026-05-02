"""Liquidity factor implementations."""

from typing import Any

import numpy as np
import pandas as pd

from src.factors.base import BaseFactor


class LiquidityFactor(BaseFactor):
    """Liquidity-based factors.

    Convention: higher liquidity = higher score (preference for liquid names).
    """

    def __init__(
        self,
        config: dict[str, Any],
        variant: str = "dollar_volume",
        window: int = 21,
    ) -> None:
        super().__init__(config)
        self.variant = variant
        self.window = window
        self._name = f"liquidity_{variant}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        descriptions = {
            "dollar_volume": f"Average dollar volume ({self.window}d)",
            "relative_volume": f"Relative volume vs {self.window}d average",
        }
        return descriptions.get(self.variant, f"Liquidity ({self.variant})")

    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if volumes is None:
            raise ValueError(f"Liquidity factor '{self.name}' requires volume data")

        if self.variant == "relative_volume":
            return self._compute_relative_volume(volumes)
        else:
            return self._compute_dollar_volume(prices, volumes)

    def _compute_dollar_volume(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute average dollar volume (log-scaled for normalization)."""
        prices_aligned, volumes_aligned = prices.align(volumes, join="inner")
        dollar_vol = prices_aligned * volumes_aligned
        avg_dollar_vol = dollar_vol.rolling(
            window=self.window, min_periods=self.window
        ).mean()
        return np.log1p(avg_dollar_vol).dropna(how="all")

    def _compute_relative_volume(self, volumes: pd.DataFrame) -> pd.DataFrame:
        """Compute relative volume vs trailing average."""
        avg_volume = volumes.rolling(
            window=self.window, min_periods=self.window
        ).mean()
        relative = volumes / avg_volume.replace(0, np.nan)
        return relative.dropna(how="all")


def create_liquidity_factors(config: dict[str, Any]) -> dict[str, LiquidityFactor]:
    """Factory to create standard liquidity factors."""
    return {
        "liquidity_dollar_volume": LiquidityFactor(
            config, variant="dollar_volume", window=21
        ),
        "liquidity_relative_volume": LiquidityFactor(
            config, variant="relative_volume", window=21
        ),
    }
