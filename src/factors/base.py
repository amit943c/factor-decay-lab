"""Base class for all factor implementations."""

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from src.utils.helpers import winsorize, zscore_normalize, percentile_rank
from src.utils.logging import get_logger

logger = get_logger(__name__)


class BaseFactor(ABC):
    """Abstract base class for factor computation.

    All factors output a cross-sectional score DataFrame:
    - Index: dates
    - Columns: tickers
    - Values: factor scores (higher = more desirable)
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._normalization = config.get("factors", {}).get("normalization", "zscore")
        self._winsorize_limits = tuple(
            config.get("factors", {}).get("winsorize_limits", [0.01, 0.99])
        )

    @property
    @abstractmethod
    def name(self) -> str:
        """Factor name identifier."""
        ...

    @property
    def description(self) -> str:
        """Human-readable factor description."""
        return self.name

    @abstractmethod
    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute raw factor scores before normalization.

        Args:
            prices: Adjusted close prices (dates x tickers).
            volumes: Volume data (dates x tickers), optional.

        Returns:
            Raw factor score DataFrame.
        """
        ...

    def compute(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute normalized factor scores.

        Pipeline: raw -> winsorize -> normalize.

        Args:
            prices: Adjusted close prices.
            volumes: Volume data, optional.

        Returns:
            Normalized factor score DataFrame.
        """
        raw = self.compute_raw(prices, volumes)

        winsorized = raw.apply(
            lambda row: winsorize(row, self._winsorize_limits), axis=1
        )

        if self._normalization == "zscore":
            normalized = zscore_normalize(winsorized)
        elif self._normalization == "percentile":
            normalized = percentile_rank(winsorized)
        else:
            normalized = winsorized

        logger.info(
            f"Factor '{self.name}': computed {normalized.shape[0]} dates x "
            f"{normalized.shape[1]} tickers"
        )
        return normalized
