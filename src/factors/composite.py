"""Composite factor: weighted combination of multiple factors."""

from typing import Any

import numpy as np
import pandas as pd

from src.factors.base import BaseFactor
from src.utils.helpers import zscore_normalize, percentile_rank
from src.utils.logging import get_logger

logger = get_logger(__name__)


class CompositeFactor(BaseFactor):
    """Composite factor combining multiple individual factors.

    Supports equal-weight and custom-weight combinations.
    Each sub-factor is z-score normalized before combination.
    """

    def __init__(
        self,
        config: dict[str, Any],
        sub_factors: dict[str, pd.DataFrame],
        weights: dict[str, float] | None = None,
        composite_name: str = "composite_equal",
    ) -> None:
        super().__init__(config)
        self.sub_factors = sub_factors
        self._composite_name = composite_name

        if weights is None:
            n = len(sub_factors)
            self.weights = {k: 1.0 / n for k in sub_factors}
        else:
            total = sum(weights.values())
            self.weights = {k: v / total for k, v in weights.items()}

    @property
    def name(self) -> str:
        return self._composite_name

    @property
    def description(self) -> str:
        n = len(self.sub_factors)
        return f"Composite factor ({n} components, {self._composite_name})"

    def compute_raw(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Combine pre-computed sub-factor scores.

        Note: sub_factors should already be computed and normalized individually.
        This method aligns them and creates a weighted sum.
        """
        return self._combine_factors()

    def compute(
        self,
        prices: pd.DataFrame,
        volumes: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Override base compute since sub-factors are already normalized."""
        combined = self._combine_factors()
        logger.info(
            f"Composite '{self.name}': {combined.shape[0]} dates x "
            f"{combined.shape[1]} tickers from {len(self.sub_factors)} components"
        )
        return combined

    def _combine_factors(self) -> pd.DataFrame:
        """Align and combine sub-factors with weights."""
        if not self.sub_factors:
            raise ValueError("No sub-factors provided for composite")

        factor_names = list(self.sub_factors.keys())
        dfs = [self.sub_factors[name] for name in factor_names]

        # Align all on common dates and tickers
        common_index = dfs[0].index
        common_columns = dfs[0].columns
        for df in dfs[1:]:
            common_index = common_index.intersection(df.index)
            common_columns = common_columns.intersection(df.columns)

        common_index = common_index.sort_values()
        common_columns = common_columns.sort_values()

        # Z-score each sub-factor cross-sectionally before combining
        aligned = []
        for name, df in zip(factor_names, dfs):
            sub = df.reindex(index=common_index, columns=common_columns)
            sub_z = zscore_normalize(sub)
            aligned.append(sub_z * self.weights.get(name, 0))

        composite = sum(aligned)
        return zscore_normalize(composite)


def create_composite_factors(
    config: dict[str, Any],
    computed_factors: dict[str, pd.DataFrame],
) -> dict[str, CompositeFactor]:
    """Factory to create standard composite factors."""
    composites = {}

    # Equal-weight all available factors
    if computed_factors:
        composites["composite_equal"] = CompositeFactor(
            config,
            sub_factors=computed_factors,
            weights=None,
            composite_name="composite_equal",
        )

    # Momentum-heavy composite
    momentum_factors = {
        k: v for k, v in computed_factors.items() if "momentum" in k
    }
    if momentum_factors:
        composites["composite_momentum"] = CompositeFactor(
            config,
            sub_factors=momentum_factors,
            weights=None,
            composite_name="composite_momentum",
        )

    # Defensive composite (vol + reversal)
    defensive_keys = [k for k in computed_factors if "volatility" in k or "reversal" in k]
    defensive_factors = {k: computed_factors[k] for k in defensive_keys}
    if defensive_factors:
        composites["composite_defensive"] = CompositeFactor(
            config,
            sub_factors=defensive_factors,
            weights=None,
            composite_name="composite_defensive",
        )

    return composites
