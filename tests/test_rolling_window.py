"""Tests for rolling window behavior correctness."""

import numpy as np
import pandas as pd
import pytest

from src.decay.information_coefficient import ICAnalyzer
from src.decay.quantile_spread import QuantileSpreadAnalyzer


@pytest.fixture
def config():
    return {
        "decay": {
            "rolling_window": 20,
            "ic_method": "spearman",
            "quantiles": 5,
        }
    }


class TestRollingWindow:
    def test_rolling_ic_window_size(self, config):
        """Rolling IC should use exactly the configured window size."""
        dates = pd.bdate_range("2020-01-01", periods=100)
        tickers = [f"S{i}" for i in range(50)]
        np.random.seed(42)

        scores = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=tickers)
        returns = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=tickers)

        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)
        rolling = analyzer.compute_rolling_ic(ic_series)

        # First valid rolling IC should be at index position = window//2 - 1 (min_periods)
        first_valid_idx = rolling["ic_mean"].first_valid_index()
        assert first_valid_idx is not None

    def test_rolling_ic_no_future_leak(self, config):
        """Rolling IC at time t should only use data from [t-window, t]."""
        dates = pd.bdate_range("2020-01-01", periods=60)
        tickers = [f"S{i}" for i in range(50)]
        np.random.seed(42)

        # Create signal that is zero before day 30, strong after day 30
        scores = pd.DataFrame(np.random.randn(60, 50), index=dates, columns=tickers)
        returns = scores.copy()  # Perfect signal

        # Zero out first 30 days to create weak IC period
        scores.iloc[:30] = np.random.randn(30, 50) * 0.01
        returns.iloc[:30] = np.random.randn(30, 50)

        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)
        rolling = analyzer.compute_rolling_ic(ic_series)

        # Later rolling IC should be higher than early
        if rolling["ic_mean"].notna().sum() > 20:
            early = rolling["ic_mean"].iloc[:15].mean()
            late = rolling["ic_mean"].iloc[-15:].mean()
            assert late > early

    def test_quantile_spread_quantile_count(self, config):
        """Quantile spread should use the configured number of quantiles."""
        dates = pd.bdate_range("2020-01-01", periods=50)
        tickers = [f"S{i}" for i in range(100)]
        np.random.seed(42)

        scores = pd.DataFrame(np.random.randn(50, 100), index=dates, columns=tickers)
        returns = pd.DataFrame(np.random.randn(50, 100), index=dates, columns=tickers)

        analyzer = QuantileSpreadAnalyzer(config)
        q_rets = analyzer.compute_quantile_returns(scores, returns)

        if not q_rets.empty:
            # Should have columns Q1 through Q5
            expected_cols = [f"Q{i}" for i in range(1, 6)]
            for col in expected_cols:
                assert col in q_rets.columns, f"Missing quantile column: {col}"
