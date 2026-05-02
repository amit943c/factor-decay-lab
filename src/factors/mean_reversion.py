"""Mean reversion factor implementations."""

from typing import Any

import numpy as np
import pandas as pd

from src.factors.base import BaseFactor


class MeanReversionFactor(BaseFactor):
    """Mean reversion factors: short-term reversal and RSI-based."""

    def __init__(
        self,
        config: dict[str, Any],
        variant: str = "reversal_5d",
        window: int = 5,
    ) -> None:
        super().__init__(config)
        self.variant = variant
        self.window = window
        self._name = f"reversal_{variant.split('_')[-1] if '_' in variant else variant}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        descriptions = {
            "reversal_5d": "5-day short-term reversal",
            "reversal_rsi": "RSI-based mean reversion score",
        }
        return descriptions.get(self.variant, f"Mean reversion ({self.variant})")

    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if "rsi" in self.variant:
            return self._compute_rsi_score(prices)
        else:
            return self._compute_reversal(prices)

    def _compute_reversal(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute short-term reversal.

        Negative short-term return = expected mean reversion upward.
        We negate the return so higher score = more oversold = buy signal.
        """
        short_return = prices / prices.shift(self.window) - 1
        reversal = -short_return
        return reversal.iloc[self.window:]

    def _compute_rsi_score(self, prices: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute RSI-based mean reversion score.

        RSI < 30 = oversold (buy) -> high score
        RSI > 70 = overbought (sell) -> low score
        Score = (50 - RSI) / 50, so oversold gives positive score.
        """
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)

        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        # Convert RSI to reversal score: low RSI = high score
        score = (50 - rsi) / 50
        return score.dropna(how="all")


def create_mean_reversion_factors(
    config: dict[str, Any],
) -> dict[str, MeanReversionFactor]:
    """Factory to create standard mean reversion factors."""
    return {
        "reversal_5d": MeanReversionFactor(config, variant="reversal_5d", window=5),
        "reversal_rsi": MeanReversionFactor(config, variant="reversal_rsi"),
    }
