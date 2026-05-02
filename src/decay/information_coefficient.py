"""Information Coefficient (IC) analysis for factor evaluation."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ICAnalyzer:
    """Compute and analyze Information Coefficient between factors and forward returns.

    IC = rank correlation between factor score at time t and forward return from t.
    Rolling IC reveals how signal quality evolves through time.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.rolling_window = config.get("decay", {}).get("rolling_window", 252)
        self.ic_method = config.get("decay", {}).get("ic_method", "spearman")

    def compute_ic_series(
        self,
        factor_scores: pd.DataFrame,
        forward_returns: pd.DataFrame,
    ) -> pd.Series:
        """Compute cross-sectional IC for each date.

        Args:
            factor_scores: Factor scores (dates x tickers).
            forward_returns: Forward returns (dates x tickers).

        Returns:
            Series of IC values indexed by date.
        """
        factor_aligned, returns_aligned = factor_scores.align(
            forward_returns, join="inner"
        )

        ic_values = []
        dates = []

        for date in factor_aligned.index:
            scores = factor_aligned.loc[date].dropna()
            rets = returns_aligned.loc[date].dropna()

            common = scores.index.intersection(rets.index)
            if len(common) < 10:
                continue

            s = scores[common]
            r = rets[common]

            if self.ic_method == "spearman":
                corr, _ = stats.spearmanr(s, r)
            else:
                corr, _ = stats.pearsonr(s.rank(), r.rank())

            if np.isfinite(corr):
                ic_values.append(corr)
                dates.append(date)

        ic_series = pd.Series(ic_values, index=pd.DatetimeIndex(dates), name="IC")
        logger.info(
            f"Computed IC series: {len(ic_series)} observations, "
            f"mean={ic_series.mean():.4f}"
        )
        return ic_series

    def compute_rolling_ic(self, ic_series: pd.Series) -> pd.DataFrame:
        """Compute rolling IC statistics.

        Args:
            ic_series: Raw IC series from compute_ic_series.

        Returns:
            DataFrame with rolling mean, std, t-stat, and hit rate.
        """
        rolling_mean = ic_series.rolling(
            window=self.rolling_window, min_periods=self.rolling_window // 2
        ).mean()

        rolling_std = ic_series.rolling(
            window=self.rolling_window, min_periods=self.rolling_window // 2
        ).std()

        rolling_tstat = rolling_mean / (
            rolling_std / np.sqrt(self.rolling_window)
        )

        rolling_hit = ic_series.rolling(
            window=self.rolling_window, min_periods=self.rolling_window // 2
        ).apply(lambda x: (x > 0).mean())

        result = pd.DataFrame({
            "ic_mean": rolling_mean,
            "ic_std": rolling_std,
            "ic_tstat": rolling_tstat,
            "ic_hit_rate": rolling_hit,
        })
        return result

    def compute_ic_by_horizon(
        self,
        factor_scores: pd.DataFrame,
        forward_returns_dict: dict[int, pd.DataFrame],
    ) -> pd.DataFrame:
        """Compute average IC across multiple forward horizons.

        This reveals the IC decay curve — how IC deteriorates at longer horizons.

        Args:
            factor_scores: Factor scores (dates x tickers).
            forward_returns_dict: Dict mapping horizon -> forward return DataFrame.

        Returns:
            DataFrame with horizon as index and IC statistics as columns.
        """
        results = []

        for horizon, fwd_rets in sorted(forward_returns_dict.items()):
            ic_series = self.compute_ic_series(factor_scores, fwd_rets)

            if len(ic_series) == 0:
                continue

            mean_ic = ic_series.mean()
            std_ic = ic_series.std()
            tstat = mean_ic / (std_ic / np.sqrt(len(ic_series))) if std_ic > 0 else 0
            hit_rate = (ic_series > 0).mean()

            results.append({
                "horizon_days": horizon,
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "ic_tstat": tstat,
                "hit_rate": hit_rate,
                "n_observations": len(ic_series),
            })

        result = pd.DataFrame(results)
        if not result.empty:
            result = result.set_index("horizon_days")
        return result

    def compute_ic_summary(self, ic_series: pd.Series) -> dict[str, float]:
        """Compute summary statistics for an IC series.

        Args:
            ic_series: IC time series.

        Returns:
            Dictionary of summary statistics.
        """
        if len(ic_series) == 0:
            return {}

        return {
            "mean_ic": float(ic_series.mean()),
            "median_ic": float(ic_series.median()),
            "std_ic": float(ic_series.std()),
            "ic_tstat": float(
                ic_series.mean() / (ic_series.std() / np.sqrt(len(ic_series)))
                if ic_series.std() > 0 else 0
            ),
            "hit_rate": float((ic_series > 0).mean()),
            "max_ic": float(ic_series.max()),
            "min_ic": float(ic_series.min()),
            "skew": float(ic_series.skew()),
            "n_observations": len(ic_series),
        }
