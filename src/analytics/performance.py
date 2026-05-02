"""Performance analytics: Sharpe, Sortino, drawdown, and rolling metrics."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.helpers import compute_drawdown, annualize_returns, annualize_volatility
from src.utils.logging import get_logger

logger = get_logger(__name__)


class PerformanceAnalytics:
    """Compute performance metrics for factor portfolios."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.annualization = config.get("analytics", {}).get("annualization_factor", 252)
        self.rolling_sharpe_window = config.get("analytics", {}).get(
            "rolling_sharpe_window", 126
        )
        self.rolling_cagr_window = config.get("analytics", {}).get(
            "rolling_cagr_window", 252
        )

    def compute_full_metrics(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series | None = None,
        risk_free_rate: float = 0.0,
    ) -> dict[str, float]:
        """Compute comprehensive performance metrics.

        Args:
            returns: Strategy return series.
            benchmark_returns: Benchmark return series for relative metrics.
            risk_free_rate: Annual risk-free rate.

        Returns:
            Dictionary of performance metrics.
        """
        if len(returns) == 0:
            return {}

        rf_daily = risk_free_rate / self.annualization
        excess = returns - rf_daily

        cagr = annualize_returns(returns, self.annualization)
        vol = annualize_volatility(returns, self.annualization)
        sharpe = cagr / vol if vol > 0 else 0.0

        downside_returns = returns[returns < 0]
        downside_vol = annualize_volatility(downside_returns, self.annualization)
        sortino = cagr / downside_vol if downside_vol > 0 else 0.0

        dd = compute_drawdown(returns)
        max_dd = float(dd.min())

        hit_rate = float((returns > 0).mean())

        metrics = {
            "cagr": cagr,
            "annualized_volatility": vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "hit_rate": hit_rate,
            "total_return": float((1 + returns).prod() - 1),
            "n_periods": len(returns),
            "skewness": float(returns.skew()),
            "kurtosis": float(returns.kurtosis()),
            "worst_day": float(returns.min()),
            "best_day": float(returns.max()),
        }

        if benchmark_returns is not None:
            bm_aligned = benchmark_returns.reindex(returns.index).dropna()
            ret_aligned = returns.reindex(bm_aligned.index)

            if len(ret_aligned) > 0:
                active = ret_aligned - bm_aligned
                tracking_error = annualize_volatility(active, self.annualization)
                info_ratio = (
                    annualize_returns(active, self.annualization) / tracking_error
                    if tracking_error > 0 else 0.0
                )
                metrics["information_ratio"] = info_ratio
                metrics["tracking_error"] = tracking_error
                metrics["active_return"] = annualize_returns(
                    active, self.annualization
                )

        return metrics

    def compute_rolling_sharpe(
        self,
        returns: pd.Series,
        window: int | None = None,
    ) -> pd.Series:
        """Compute rolling annualized Sharpe ratio.

        Args:
            returns: Return series.
            window: Rolling window (defaults to config value).

        Returns:
            Rolling Sharpe ratio series.
        """
        window = window or self.rolling_sharpe_window
        rolling_mean = returns.rolling(window=window, min_periods=window).mean()
        rolling_std = returns.rolling(window=window, min_periods=window).std()
        rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(self.annualization)
        rolling_sharpe.name = "rolling_sharpe"
        return rolling_sharpe

    def compute_rolling_cagr(
        self,
        returns: pd.Series,
        window: int | None = None,
    ) -> pd.Series:
        """Compute rolling annualized return.

        Args:
            returns: Return series.
            window: Rolling window.

        Returns:
            Rolling CAGR series.
        """
        window = window or self.rolling_cagr_window
        rolling_total = (1 + returns).rolling(window=window, min_periods=window).apply(
            lambda x: x.prod(), raw=True
        )
        rolling_cagr = rolling_total ** (self.annualization / window) - 1
        rolling_cagr.name = "rolling_cagr"
        return rolling_cagr

    def compute_rolling_volatility(
        self,
        returns: pd.Series,
        window: int | None = None,
    ) -> pd.Series:
        """Compute rolling annualized volatility."""
        window = window or self.rolling_sharpe_window
        rolling_vol = returns.rolling(
            window=window, min_periods=window
        ).std() * np.sqrt(self.annualization)
        rolling_vol.name = "rolling_volatility"
        return rolling_vol

    def compute_rolling_drawdown(self, returns: pd.Series) -> pd.Series:
        """Compute rolling drawdown series."""
        dd = compute_drawdown(returns)
        dd.name = "drawdown"
        return dd

    def compute_rolling_max_drawdown(
        self,
        returns: pd.Series,
        window: int | None = None,
    ) -> pd.Series:
        """Compute rolling maximum drawdown."""
        window = window or self.rolling_cagr_window
        dd = compute_drawdown(returns)
        rolling_max_dd = dd.rolling(window=window, min_periods=window).min()
        rolling_max_dd.name = "rolling_max_drawdown"
        return rolling_max_dd
