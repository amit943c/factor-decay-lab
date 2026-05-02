"""Tests for forward return calculation — no-lookahead verification."""

import numpy as np
import pandas as pd
import pytest

from src.data.forward_returns import ForwardReturnCalculator


@pytest.fixture
def config():
    return {"forward_returns": {"horizons": [1, 5, 21]}}


@pytest.fixture
def sample_prices():
    """Create a simple price series for verification."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    np.random.seed(42)
    prices = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + np.random.normal(0.0005, 0.02, 100)),
            "B": 50 * np.cumprod(1 + np.random.normal(0.0003, 0.015, 100)),
        },
        index=dates,
    )
    return prices


class TestForwardReturns:
    def test_no_lookahead(self, config, sample_prices):
        """Verify that forward return at time t uses only future prices."""
        calc = ForwardReturnCalculator(config)
        fwd = calc.compute_single_horizon(sample_prices, horizon=5)

        # Forward return at date t should be: price[t+6] / price[t+1] - 1
        # (entry at t+1, exit at t+6 for a 5-day holding period)
        t = 10
        date_t = sample_prices.index[t]

        if date_t in fwd.index:
            expected = (
                sample_prices.iloc[t + 6]["A"] / sample_prices.iloc[t + 1]["A"] - 1
            )
            actual = fwd.loc[date_t, "A"]
            assert abs(actual - expected) < 1e-10, (
                f"Forward return mismatch: expected {expected}, got {actual}"
            )

    def test_no_future_data_in_index(self, config, sample_prices):
        """Forward returns should not extend to dates without full future data."""
        calc = ForwardReturnCalculator(config)
        fwd = calc.compute_single_horizon(sample_prices, horizon=5)

        # The last valid date should be at most len - horizon - 2
        max_valid_idx = len(sample_prices) - 5 - 2
        last_fwd_date = fwd.index[-1]
        last_valid_date = sample_prices.index[max_valid_idx]

        assert last_fwd_date <= last_valid_date

    def test_correct_shape(self, config, sample_prices):
        """Forward returns should have fewer rows than prices."""
        calc = ForwardReturnCalculator(config)
        results = calc.compute(sample_prices)

        for horizon, fwd in results.items():
            assert len(fwd) < len(sample_prices)
            assert len(fwd) == len(sample_prices) - horizon - 1

    def test_multiple_horizons(self, config, sample_prices):
        """All configured horizons should be computed."""
        calc = ForwardReturnCalculator(config)
        results = calc.compute(sample_prices)

        assert set(results.keys()) == {1, 5, 21}

    def test_values_are_reasonable(self, config, sample_prices):
        """Forward returns should be within reasonable bounds."""
        calc = ForwardReturnCalculator(config)
        fwd = calc.compute_single_horizon(sample_prices, horizon=1)

        # Daily returns should be within -50% to +50% for normal stocks
        assert fwd.max().max() < 0.5
        assert fwd.min().min() > -0.5
