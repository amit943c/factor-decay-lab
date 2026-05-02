"""Portfolio construction from factor scores."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class PortfolioConstructor:
    """Build portfolios from factor signals.

    Supports:
    - Top-N long-only
    - Long-short (top minus bottom)
    - Equal-weight within groups
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.top_n = config.get("portfolio", {}).get("top_n", 50)
        self.long_short = config.get("portfolio", {}).get("long_short", True)
        self.cost_bps = config.get("portfolio", {}).get("transaction_cost_bps", 10)
        self.slippage_bps = config.get("portfolio", {}).get("slippage_bps", 5)

    def construct_weights(
        self,
        factor_scores: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Construct portfolio weights at each rebalance date.

        Args:
            factor_scores: Factor score DataFrame (dates x tickers).
            rebalance_dates: Dates to rebalance.

        Returns:
            DataFrame of weights (rebalance_dates x tickers).
            Positive weights = long, negative = short.
        """
        weights_list = []

        for date in rebalance_dates:
            if date not in factor_scores.index:
                continue

            scores = factor_scores.loc[date].dropna()
            if len(scores) < self.top_n:
                continue

            n = min(self.top_n, len(scores) // 2)

            top_names = scores.nlargest(n).index
            long_weight = 1.0 / n

            w = pd.Series(0.0, index=scores.index)
            w[top_names] = long_weight

            if self.long_short:
                bottom_names = scores.nsmallest(n).index
                short_weight = -1.0 / n
                w[bottom_names] = short_weight

            weights_list.append(w.rename(date))

        if not weights_list:
            return pd.DataFrame()

        weights = pd.DataFrame(weights_list)
        weights.index.name = "date"
        logger.info(
            f"Constructed weights: {len(weights)} rebalance periods, "
            f"top_n={self.top_n}, long_short={self.long_short}"
        )
        return weights

    def compute_portfolio_returns(
        self,
        weights: pd.DataFrame,
        daily_returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.Series:
        """Compute daily portfolio returns with transaction costs.

        Holds positions from rebalance date until next rebalance.

        Args:
            weights: Portfolio weights at each rebalance.
            daily_returns: Daily stock returns.
            rebalance_dates: Rebalance dates.

        Returns:
            Series of daily portfolio returns.
        """
        all_dates = daily_returns.index.sort_values()
        portfolio_returns = []
        portfolio_dates = []

        sorted_rebal = sorted(rebalance_dates)

        for i, rebal_date in enumerate(sorted_rebal):
            if rebal_date not in weights.index:
                continue

            # Determine holding period
            if i + 1 < len(sorted_rebal):
                next_rebal = sorted_rebal[i + 1]
            else:
                next_rebal = all_dates[-1]

            # Get period returns (day after rebalance to next rebalance)
            mask = (all_dates > rebal_date) & (all_dates <= next_rebal)
            period_dates = all_dates[mask]

            if len(period_dates) == 0:
                continue

            w = weights.loc[rebal_date].dropna()
            w = w[w != 0]

            for date in period_dates:
                if date in daily_returns.index:
                    day_ret = daily_returns.loc[date]
                    common = w.index.intersection(day_ret.dropna().index)
                    if len(common) > 0:
                        port_ret = (w[common] * day_ret[common]).sum()
                        portfolio_returns.append(port_ret)
                        portfolio_dates.append(date)

        port_series = pd.Series(
            portfolio_returns,
            index=pd.DatetimeIndex(portfolio_dates),
            name="portfolio_return",
        )

        # Apply transaction costs at rebalances
        port_series = self._apply_transaction_costs(
            port_series, weights, rebalance_dates
        )

        return port_series

    def compute_turnover(
        self,
        weights: pd.DataFrame,
    ) -> pd.Series:
        """Compute portfolio turnover at each rebalance.

        Turnover = sum of absolute weight changes.

        Args:
            weights: Portfolio weights DataFrame.

        Returns:
            Series of turnover values at each rebalance.
        """
        turnover_values = []
        dates = []

        for i in range(1, len(weights)):
            prev_w = weights.iloc[i - 1].fillna(0)
            curr_w = weights.iloc[i].fillna(0)

            # Align
            all_tickers = prev_w.index.union(curr_w.index)
            prev_aligned = prev_w.reindex(all_tickers, fill_value=0)
            curr_aligned = curr_w.reindex(all_tickers, fill_value=0)

            turnover = (curr_aligned - prev_aligned).abs().sum() / 2
            turnover_values.append(turnover)
            dates.append(weights.index[i])

        return pd.Series(
            turnover_values,
            index=pd.DatetimeIndex(dates),
            name="turnover",
        )

    def _apply_transaction_costs(
        self,
        returns: pd.Series,
        weights: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.Series:
        """Subtract transaction costs at rebalance dates."""
        total_cost_bps = self.cost_bps + self.slippage_bps
        cost_fraction = total_cost_bps / 10000.0

        turnover = self.compute_turnover(weights)

        for date in turnover.index:
            if date in returns.index:
                # Find the next trading day after rebalance
                mask = returns.index > date
                if mask.any():
                    trade_day = returns.index[mask][0]
                    cost = turnover[date] * cost_fraction
                    returns[trade_day] -= cost

        return returns
