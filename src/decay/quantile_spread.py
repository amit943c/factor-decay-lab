"""Quantile spread analysis for factor evaluation."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class QuantileSpreadAnalyzer:
    """Analyze factor performance through quantile-based portfolios.

    Buckets stocks by factor score and measures the return spread between
    top and bottom quantiles.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.n_quantiles = config.get("decay", {}).get("quantiles", 5)
        self.rolling_window = config.get("decay", {}).get("rolling_window", 252)

    def compute_quantile_returns(
        self,
        factor_scores: pd.DataFrame,
        forward_returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute average forward return by quantile for each date.

        Args:
            factor_scores: Factor scores (dates x tickers).
            forward_returns: Forward returns (dates x tickers).

        Returns:
            DataFrame with dates as index and quantile average returns as columns.
        """
        factor_aligned, returns_aligned = factor_scores.align(
            forward_returns, join="inner"
        )

        quantile_returns = []

        for date in factor_aligned.index:
            scores = factor_aligned.loc[date].dropna()
            rets = returns_aligned.loc[date].dropna()
            common = scores.index.intersection(rets.index)

            if len(common) < self.n_quantiles * 2:
                continue

            s = scores[common]
            r = rets[common]

            try:
                quantile_labels = pd.qcut(
                    s, q=self.n_quantiles, labels=False, duplicates="drop"
                )
            except ValueError:
                continue

            q_rets = {}
            for q in range(self.n_quantiles):
                mask = quantile_labels == q
                if mask.sum() > 0:
                    q_rets[f"Q{q+1}"] = r[mask].mean()

            if len(q_rets) == self.n_quantiles:
                q_rets["date"] = date
                quantile_returns.append(q_rets)

        if not quantile_returns:
            return pd.DataFrame()

        result = pd.DataFrame(quantile_returns).set_index("date")
        result.index = pd.DatetimeIndex(result.index)
        return result

    def compute_spread(self, quantile_returns: pd.DataFrame) -> pd.Series:
        """Compute top-minus-bottom quantile spread.

        Args:
            quantile_returns: Output from compute_quantile_returns.

        Returns:
            Series of daily spreads (top quantile - bottom quantile).
        """
        if quantile_returns.empty:
            return pd.Series(dtype=float)

        top_col = f"Q{self.n_quantiles}"
        bottom_col = "Q1"

        spread = quantile_returns[top_col] - quantile_returns[bottom_col]
        spread.name = "spread"
        return spread

    def compute_rolling_spread(self, spread: pd.Series) -> pd.DataFrame:
        """Compute rolling spread statistics.

        Args:
            spread: Top-minus-bottom spread series.

        Returns:
            DataFrame with rolling mean, cumulative, and t-stat.
        """
        rolling_mean = spread.rolling(
            window=self.rolling_window, min_periods=self.rolling_window // 2
        ).mean()

        rolling_std = spread.rolling(
            window=self.rolling_window, min_periods=self.rolling_window // 2
        ).std()

        rolling_tstat = rolling_mean / (
            rolling_std / np.sqrt(self.rolling_window)
        )

        cumulative = spread.cumsum()

        return pd.DataFrame({
            "spread": spread,
            "rolling_mean_spread": rolling_mean,
            "rolling_tstat": rolling_tstat,
            "cumulative_spread": cumulative,
        })

    def compute_spread_by_horizon(
        self,
        factor_scores: pd.DataFrame,
        forward_returns_dict: dict[int, pd.DataFrame],
    ) -> pd.DataFrame:
        """Compute average spread across multiple forward horizons.

        Args:
            factor_scores: Factor scores.
            forward_returns_dict: Dict mapping horizon -> forward returns.

        Returns:
            DataFrame with horizon stats.
        """
        results = []

        for horizon, fwd_rets in sorted(forward_returns_dict.items()):
            q_rets = self.compute_quantile_returns(factor_scores, fwd_rets)
            if q_rets.empty:
                continue

            spread = self.compute_spread(q_rets)
            mean_spread = spread.mean()
            std_spread = spread.std()
            tstat = (
                mean_spread / (std_spread / np.sqrt(len(spread)))
                if std_spread > 0 else 0
            )

            results.append({
                "horizon_days": horizon,
                "mean_spread": mean_spread,
                "std_spread": std_spread,
                "spread_tstat": tstat,
                "hit_rate": (spread > 0).mean(),
                "cumulative_spread": spread.sum(),
            })

        result = pd.DataFrame(results)
        if not result.empty:
            result = result.set_index("horizon_days")
        return result
