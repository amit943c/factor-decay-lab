"""Backtesting engine with no-lookahead guarantee."""

from typing import Any
from dataclasses import dataclass

import pandas as pd

from src.data.calendar import RebalanceCalendar
from src.portfolio.construction import PortfolioConstructor
from src.analytics.performance import PerformanceAnalytics
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest results."""

    factor_name: str
    portfolio_returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    metrics: dict[str, float]
    rolling_sharpe: pd.Series
    rolling_cagr: pd.Series
    drawdown: pd.Series
    equity_curve: pd.Series


class BacktestEngine:
    """Run disciplined backtests for factor strategies.

    Ensures no lookahead via signal/trade date separation.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.calendar = RebalanceCalendar(config)
        self.portfolio = PortfolioConstructor(config)
        self.analytics = PerformanceAnalytics(config)

    def run(
        self,
        factor_name: str,
        factor_scores: pd.DataFrame,
        prices: pd.DataFrame,
        benchmark_returns: pd.Series | None = None,
    ) -> BacktestResult:
        """Run a complete backtest for a factor.

        Pipeline:
        1. Determine rebalance dates (signal dates)
        2. Construct portfolio weights at each signal date
        3. Execute trades at next trading day (trade date)
        4. Compute daily portfolio returns with costs
        5. Compute performance metrics

        Args:
            factor_name: Factor identifier.
            factor_scores: Factor scores (dates x tickers).
            prices: Price data for return computation.
            benchmark_returns: Optional benchmark return series.

        Returns:
            BacktestResult with full diagnostics.
        """
        logger.info(f"Running backtest for factor: {factor_name}")

        # Compute daily returns
        daily_returns = prices.pct_change().iloc[1:]

        # Get rebalance dates from trading calendar
        trading_dates = factor_scores.index.intersection(daily_returns.index)
        rebalance_dates = self.calendar.get_rebalance_dates(trading_dates)

        # Filter rebalance dates to those with factor data
        valid_rebal = rebalance_dates[rebalance_dates.isin(factor_scores.index)]

        if len(valid_rebal) == 0:
            logger.warning(f"No valid rebalance dates for {factor_name}")
            return self._empty_result(factor_name)

        # Construct weights at signal dates
        weights = self.portfolio.construct_weights(factor_scores, valid_rebal)

        if weights.empty:
            logger.warning(f"Could not construct weights for {factor_name}")
            return self._empty_result(factor_name)

        # Compute portfolio returns (executed at trade date = signal + 1)
        port_returns = self.portfolio.compute_portfolio_returns(
            weights, daily_returns, valid_rebal
        )

        if len(port_returns) == 0:
            return self._empty_result(factor_name)

        # Compute turnover
        turnover = self.portfolio.compute_turnover(weights)

        # Compute metrics
        metrics = self.analytics.compute_full_metrics(
            port_returns, benchmark_returns
        )
        metrics["avg_turnover"] = float(turnover.mean()) if len(turnover) > 0 else 0
        metrics["total_rebalances"] = len(weights)

        # Rolling analytics
        rolling_sharpe = self.analytics.compute_rolling_sharpe(port_returns)
        rolling_cagr = self.analytics.compute_rolling_cagr(port_returns)
        drawdown = self.analytics.compute_rolling_drawdown(port_returns)

        # Equity curve
        equity_curve = (1 + port_returns).cumprod()
        equity_curve.name = "equity"

        logger.info(
            f"Backtest {factor_name}: CAGR={metrics.get('cagr', 0):.2%}, "
            f"Sharpe={metrics.get('sharpe_ratio', 0):.2f}, "
            f"MaxDD={metrics.get('max_drawdown', 0):.2%}"
        )

        return BacktestResult(
            factor_name=factor_name,
            portfolio_returns=port_returns,
            weights=weights,
            turnover=turnover,
            metrics=metrics,
            rolling_sharpe=rolling_sharpe,
            rolling_cagr=rolling_cagr,
            drawdown=drawdown,
            equity_curve=equity_curve,
        )

    def run_all_factors(
        self,
        factor_scores_dict: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        benchmark_returns: pd.Series | None = None,
    ) -> dict[str, BacktestResult]:
        """Run backtests for all factors.

        Args:
            factor_scores_dict: Dict of factor name -> scores.
            prices: Price data.
            benchmark_returns: Benchmark returns.

        Returns:
            Dict of factor name -> BacktestResult.
        """
        results = {}
        for name, scores in factor_scores_dict.items():
            results[name] = self.run(name, scores, prices, benchmark_returns)
        return results

    def _empty_result(self, factor_name: str) -> BacktestResult:
        """Create an empty backtest result."""
        empty_series = pd.Series(dtype=float)
        return BacktestResult(
            factor_name=factor_name,
            portfolio_returns=empty_series,
            weights=pd.DataFrame(),
            turnover=empty_series,
            metrics={},
            rolling_sharpe=empty_series,
            rolling_cagr=empty_series,
            drawdown=empty_series,
            equity_curve=empty_series,
        )
