"""Factor stability and persistence analysis."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logging import get_logger

logger = get_logger(__name__)


class StabilityAnalyzer:
    """Analyze factor stability through rank persistence and overlap metrics."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.rolling_window = config.get("decay", {}).get("rolling_window", 252)

    def compute_rank_persistence(
        self,
        factor_scores: pd.DataFrame,
        lag: int = 21,
    ) -> pd.Series:
        """Compute rolling rank correlation between current and lagged factor ranks.

        High persistence = stable signal, low persistence = noisy/churning signal.

        Args:
            factor_scores: Factor scores (dates x tickers).
            lag: Number of days between comparisons.

        Returns:
            Series of rank correlation values.
        """
        ranks = factor_scores.rank(axis=1, pct=True)
        persistence_values = []
        dates = []

        for i in range(lag, len(ranks)):
            current = ranks.iloc[i].dropna()
            previous = ranks.iloc[i - lag].dropna()
            common = current.index.intersection(previous.index)

            if len(common) > 10:
                corr, _ = stats.spearmanr(current[common], previous[common])
                if np.isfinite(corr):
                    persistence_values.append(corr)
                    dates.append(ranks.index[i])

        return pd.Series(
            persistence_values,
            index=pd.DatetimeIndex(dates),
            name="rank_persistence",
        )

    def compute_top_decile_overlap(
        self,
        factor_scores: pd.DataFrame,
        lag: int = 21,
        top_pct: float | None = None,
    ) -> pd.Series:
        """Compute overlap of top holdings over time.

        Measures what fraction of top-ranked stocks remain in the top group
        after 'lag' trading days. Automatically uses top-quintile for small
        universes (< 50 stocks) so the top group has enough members for
        meaningful overlap ratios.

        Args:
            factor_scores: Factor scores.
            lag: Days between comparisons.
            top_pct: Fraction defining 'top' group. If None, auto-selects
                     based on universe size (0.25 if < 50 stocks, else 0.1).

        Returns:
            Series of overlap ratios.
        """
        n_tickers = factor_scores.shape[1]
        if top_pct is None:
            top_pct = 0.25 if n_tickers < 50 else 0.1

        overlap_values = []
        dates = []

        for i in range(lag, len(factor_scores)):
            current = factor_scores.iloc[i].dropna()
            previous = factor_scores.iloc[i - lag].dropna()
            common = current.index.intersection(previous.index)

            if len(common) < 10:
                continue

            n_top = max(int(len(common) * top_pct), 2)

            current_top = set(current[common].nlargest(n_top).index)
            previous_top = set(previous[common].nlargest(n_top).index)

            overlap = len(current_top & previous_top) / n_top
            overlap_values.append(overlap)
            dates.append(factor_scores.index[i])

        return pd.Series(
            overlap_values,
            index=pd.DatetimeIndex(dates),
            name="top_quintile_overlap" if top_pct >= 0.2 else "top_decile_overlap",
        )

    def compute_signal_churn(
        self,
        factor_scores: pd.DataFrame,
        top_pct: float = 0.2,
    ) -> pd.Series:
        """Compute daily signal churn (turnover in top-quintile).

        Args:
            factor_scores: Factor scores.
            top_pct: Fraction defining the selection universe.

        Returns:
            Series of churn ratios (0 = no change, 1 = complete turnover).
        """
        churn_values = []
        dates = []

        for i in range(1, len(factor_scores)):
            current = factor_scores.iloc[i].dropna()
            previous = factor_scores.iloc[i - 1].dropna()
            common = current.index.intersection(previous.index)

            if len(common) < 10:
                continue

            n_top = max(int(len(common) * top_pct), 1)

            current_top = set(current[common].nlargest(n_top).index)
            previous_top = set(previous[common].nlargest(n_top).index)

            churn = 1 - len(current_top & previous_top) / n_top
            churn_values.append(churn)
            dates.append(factor_scores.index[i])

        return pd.Series(
            churn_values,
            index=pd.DatetimeIndex(dates),
            name="signal_churn",
        )

    def compute_score_dispersion(
        self,
        factor_scores: pd.DataFrame,
    ) -> pd.Series:
        """Compute cross-sectional dispersion of factor scores over time.

        Low dispersion means the factor cannot differentiate stocks.

        Args:
            factor_scores: Factor scores.

        Returns:
            Series of cross-sectional standard deviations.
        """
        dispersion = factor_scores.std(axis=1)
        dispersion.name = "score_dispersion"
        return dispersion

    def compute_factor_correlation_drift(
        self,
        factor_scores_dict: dict[str, pd.DataFrame],
        window: int = 63,
    ) -> dict[str, pd.DataFrame]:
        """Compute rolling pairwise correlation between factors.

        Rising correlations indicate factors are converging (crowding risk).

        Args:
            factor_scores_dict: Dict mapping factor name to score DataFrame.
            window: Rolling window for correlation.

        Returns:
            Dict of rolling correlation DataFrames by date.
        """
        factor_names = list(factor_scores_dict.keys())
        if len(factor_names) < 2:
            return {}

        # Align all factors
        dfs = list(factor_scores_dict.values())
        common_index = dfs[0].index
        common_cols = dfs[0].columns
        for df in dfs[1:]:
            common_index = common_index.intersection(df.index)
            common_cols = common_cols.intersection(df.columns)

        # Compute mean cross-sectional rank correlation over time
        rolling_corrs = {}

        for i, name_i in enumerate(factor_names):
            for j, name_j in enumerate(factor_names):
                if j <= i:
                    continue

                pair_key = f"{name_i}_vs_{name_j}"
                corr_values = []
                dates = []

                df_i = factor_scores_dict[name_i].reindex(
                    index=common_index, columns=common_cols
                )
                df_j = factor_scores_dict[name_j].reindex(
                    index=common_index, columns=common_cols
                )

                for idx in range(0, len(common_index), 5):
                    row_i = df_i.iloc[idx].dropna()
                    row_j = df_j.iloc[idx].dropna()
                    common_tickers = row_i.index.intersection(row_j.index)

                    if len(common_tickers) > 10:
                        corr, _ = stats.spearmanr(
                            row_i[common_tickers], row_j[common_tickers]
                        )
                        if np.isfinite(corr):
                            corr_values.append(corr)
                            dates.append(common_index[idx])

                if corr_values:
                    series = pd.Series(
                        corr_values, index=pd.DatetimeIndex(dates)
                    )
                    rolling_corrs[pair_key] = series.rolling(
                        window=window // 5, min_periods=5
                    ).mean()

        return rolling_corrs

    def compute_stability_summary(
        self,
        factor_scores: pd.DataFrame,
    ) -> dict[str, float]:
        """Compute comprehensive stability summary for a factor.

        Args:
            factor_scores: Factor score DataFrame.

        Returns:
            Dictionary of stability metrics.
        """
        persistence = self.compute_rank_persistence(factor_scores, lag=21)
        overlap = self.compute_top_decile_overlap(factor_scores, lag=21)
        churn = self.compute_signal_churn(factor_scores)
        dispersion = self.compute_score_dispersion(factor_scores)

        return {
            "mean_rank_persistence": float(persistence.mean()) if len(persistence) > 0 else np.nan,
            "mean_top_decile_overlap": float(overlap.mean()) if len(overlap) > 0 else np.nan,
            "mean_churn": float(churn.mean()) if len(churn) > 0 else np.nan,
            "mean_dispersion": float(dispersion.mean()) if len(dispersion) > 0 else np.nan,
            "dispersion_trend": float(
                stats.linregress(range(len(dispersion)), dispersion.values).slope
            ) if len(dispersion) > 10 else np.nan,
        }
