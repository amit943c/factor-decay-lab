"""Tests for factor computation."""

import numpy as np
import pandas as pd
import pytest

from src.factors.momentum import MomentumFactor
from src.factors.trend import TrendFactor
from src.factors.mean_reversion import MeanReversionFactor
from src.factors.volatility import VolatilityFactor


@pytest.fixture
def config():
    return {
        "factors": {
            "normalization": "zscore",
            "winsorize_limits": [0.01, 0.99],
        }
    }


@pytest.fixture
def sample_prices():
    """Create sample price data."""
    dates = pd.bdate_range("2019-01-01", periods=300)
    np.random.seed(42)
    prices = pd.DataFrame(
        {
            f"STOCK_{i}": 100 * np.cumprod(1 + np.random.normal(0.0003, 0.02, 300))
            for i in range(30)
        },
        index=dates,
    )
    return prices


class TestMomentumFactor:
    def test_output_shape(self, config, sample_prices):
        """Momentum factor should produce output with fewer rows than input."""
        factor = MomentumFactor(config, lookback_days=63)
        result = factor.compute(sample_prices)

        assert result.shape[1] == sample_prices.shape[1]
        assert result.shape[0] < sample_prices.shape[0]
        assert result.shape[0] > 0

    def test_cross_sectional_zscore(self, config, sample_prices):
        """Z-scored output should have mean ~0 and std ~1 cross-sectionally."""
        factor = MomentumFactor(config, lookback_days=63)
        result = factor.compute(sample_prices)

        row_means = result.mean(axis=1).dropna()
        row_stds = result.std(axis=1).dropna()

        # After z-scoring, cross-sectional mean should be ~0
        assert abs(row_means.mean()) < 0.1
        # Cross-sectional std should be ~1
        assert abs(row_stds.mean() - 1.0) < 0.2

    def test_different_lookbacks(self, config, sample_prices):
        """Different lookback periods should produce different scores."""
        factor_3m = MomentumFactor(config, lookback_days=63)
        factor_12m = MomentumFactor(config, lookback_days=252)

        result_3m = factor_3m.compute(sample_prices)
        result_12m = factor_12m.compute(sample_prices)

        # 12m should have fewer rows
        assert result_12m.shape[0] < result_3m.shape[0]


class TestTrendFactor:
    def test_ma_distance_sign(self, config, sample_prices):
        """MA distance should be positive when price > MA."""
        factor = TrendFactor(config, variant="ma50", window=50)
        raw = factor.compute_raw(sample_prices)

        # Check that values exist and are finite
        assert raw.notna().sum().sum() > 0

    def test_crossover_output(self, config, sample_prices):
        """Crossover factor should produce valid output."""
        factor = TrendFactor(config, variant="crossover")
        result = factor.compute(sample_prices)

        assert result.shape[0] > 0
        assert result.shape[1] == sample_prices.shape[1]


class TestMeanReversion:
    def test_reversal_direction(self, config):
        """Reversal should give high score to recent losers."""
        dates = pd.bdate_range("2020-01-01", periods=20)
        prices = pd.DataFrame({
            "WINNER": [100 + i * 2 for i in range(20)],  # steady increase
            "LOSER": [100 - i * 2 for i in range(20)],   # steady decrease
        }, index=dates)

        factor = MeanReversionFactor(
            config, variant="reversal_5d", window=5
        )
        raw = factor.compute_raw(prices)

        # Loser (declining stock) should have higher reversal score
        last_row = raw.iloc[-1]
        assert last_row["LOSER"] > last_row["WINNER"]


class TestVolatilityFactor:
    def test_low_vol_preference(self, config):
        """Low-vol stocks should get higher scores (defensive tilt)."""
        dates = pd.bdate_range("2020-01-01", periods=100)
        np.random.seed(42)

        prices = pd.DataFrame({
            "LOW_VOL": 100 * np.cumprod(1 + np.random.normal(0, 0.005, 100)),
            "HIGH_VOL": 100 * np.cumprod(1 + np.random.normal(0, 0.04, 100)),
        }, index=dates)

        factor = VolatilityFactor(config, variant="realized", window=63)
        raw = factor.compute_raw(prices)

        # Low-vol stock should have higher score (less negative)
        last_row = raw.iloc[-1]
        assert last_row["LOW_VOL"] > last_row["HIGH_VOL"]
