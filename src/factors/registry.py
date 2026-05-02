"""Factor registry: orchestrates factor computation."""

from typing import Any

import pandas as pd

from src.factors.momentum import create_momentum_factors
from src.factors.trend import create_trend_factors
from src.factors.mean_reversion import create_mean_reversion_factors
from src.factors.volatility import create_volatility_factors
from src.factors.liquidity import create_liquidity_factors
from src.factors.composite import create_composite_factors
from src.utils.logging import get_logger

logger = get_logger(__name__)


class FactorRegistry:
    """Registry that manages factor creation and computation."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.enabled_factors = config.get("factors", {}).get("enabled", [])
        self._computed: dict[str, pd.DataFrame] = {}

    def compute_all(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Compute all enabled factors.

        Args:
            prices: Adjusted close prices (dates x tickers).
            volumes: Volume data (dates x tickers), optional.

        Returns:
            Dictionary mapping factor name to score DataFrame.
        """
        all_factors = {}
        all_factors.update(create_momentum_factors(self.config))
        all_factors.update(create_trend_factors(self.config))
        all_factors.update(create_mean_reversion_factors(self.config))
        all_factors.update(create_volatility_factors(self.config))
        all_factors.update(create_liquidity_factors(self.config))

        computed = {}
        for name in self.enabled_factors:
            if name.startswith("composite"):
                continue  # Handle composites after individual factors

            if name not in all_factors:
                logger.warning(f"Factor '{name}' not found in registry, skipping")
                continue

            try:
                factor = all_factors[name]
                score = factor.compute(prices, volumes)
                computed[name] = score
                logger.info(f"Computed factor: {name}")
            except Exception as e:
                logger.error(f"Failed to compute factor '{name}': {e}")

        # Handle composite factors
        composite_enabled = [f for f in self.enabled_factors if f.startswith("composite")]
        if composite_enabled and computed:
            composites = create_composite_factors(self.config, computed)
            for name in composite_enabled:
                if name in composites:
                    try:
                        score = composites[name].compute(prices, volumes)
                        computed[name] = score
                        logger.info(f"Computed composite: {name}")
                    except Exception as e:
                        logger.error(f"Failed to compute composite '{name}': {e}")

        self._computed = computed
        logger.info(f"Total factors computed: {len(computed)}")
        return computed

    @property
    def computed_factors(self) -> dict[str, pd.DataFrame]:
        """Access previously computed factors."""
        return self._computed

    def get_factor_names(self) -> list[str]:
        """Get list of computed factor names."""
        return list(self._computed.keys())
