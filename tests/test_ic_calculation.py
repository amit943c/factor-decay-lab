"""Tests for Information Coefficient calculation."""

import numpy as np
import pandas as pd
import pytest

from src.decay.information_coefficient import ICAnalyzer


@pytest.fixture
def config():
    return {"decay": {"rolling_window": 20, "ic_method": "spearman"}}


@pytest.fixture
def perfect_signal():
    """Create a signal that perfectly predicts forward returns."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    tickers = [f"STOCK_{i}" for i in range(50)]
    np.random.seed(42)

    # Signal and returns are perfectly correlated
    scores = pd.DataFrame(
        np.random.randn(100, 50), index=dates, columns=tickers
    )
    # Forward returns = signal + small noise
    returns = scores + np.random.randn(100, 50) * 0.01

    return scores, returns


@pytest.fixture
def random_signal():
    """Create a signal with no predictive power."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    tickers = [f"STOCK_{i}" for i in range(50)]
    np.random.seed(42)

    scores = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=tickers)
    returns = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=tickers)

    return scores, returns


class TestICAnalyzer:
    def test_perfect_signal_high_ic(self, config, perfect_signal):
        """A perfectly predictive signal should have IC close to 1."""
        scores, returns = perfect_signal
        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)

        assert ic_series.mean() > 0.9

    def test_random_signal_near_zero_ic(self, config, random_signal):
        """A random signal should have IC near zero."""
        scores, returns = random_signal
        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)

        assert abs(ic_series.mean()) < 0.15

    def test_ic_bounded(self, config, perfect_signal):
        """IC values must be between -1 and 1."""
        scores, returns = perfect_signal
        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)

        assert ic_series.max() <= 1.0
        assert ic_series.min() >= -1.0

    def test_ic_summary_keys(self, config, perfect_signal):
        """IC summary should contain expected keys."""
        scores, returns = perfect_signal
        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)
        summary = analyzer.compute_ic_summary(ic_series)

        expected_keys = ["mean_ic", "median_ic", "std_ic", "ic_tstat", "hit_rate"]
        for key in expected_keys:
            assert key in summary

    def test_rolling_ic_shape(self, config, perfect_signal):
        """Rolling IC should have the same length as the IC series."""
        scores, returns = perfect_signal
        analyzer = ICAnalyzer(config)
        ic_series = analyzer.compute_ic_series(scores, returns)
        rolling = analyzer.compute_rolling_ic(ic_series)

        assert len(rolling) == len(ic_series)
        assert "ic_mean" in rolling.columns
        assert "ic_tstat" in rolling.columns
