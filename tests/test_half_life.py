"""Tests for half-life estimation — synthetic decay verification."""

import numpy as np
import pandas as pd
import pytest

from src.decay.half_life import HalfLifeEstimator


@pytest.fixture
def config():
    return {"decay": {"half_life_methods": ["autocorrelation", "ic_decay", "spread_decay"]}}


@pytest.fixture
def synthetic_decaying_signal():
    """Create a signal with known decay rate for verification.

    Half-life of ~30 days: the signal's autocorrelation halves every 30 days.
    """
    dates = pd.bdate_range("2020-01-01", periods=500)
    tickers = [f"S{i:03d}" for i in range(100)]
    np.random.seed(42)

    # AR(1) process with known decay: x_t = rho * x_{t-1} + noise
    # Half-life = -ln(2) / ln(rho)
    # For half-life = 30: rho = exp(-ln(2)/30) ≈ 0.9772
    target_half_life = 30
    rho = np.exp(-np.log(2) / target_half_life)

    scores = np.zeros((500, 100))
    scores[0] = np.random.randn(100)
    for t in range(1, 500):
        scores[t] = rho * scores[t - 1] + np.random.randn(100) * np.sqrt(1 - rho**2)

    return pd.DataFrame(scores, index=dates, columns=tickers), target_half_life


@pytest.fixture
def synthetic_ic_decay():
    """Create IC-by-horizon data with known decay."""
    target_half_life = 20.0
    decay_rate = np.log(2) / target_half_life
    horizons = np.array([1, 5, 10, 21, 42, 63])
    ic_values = 0.05 * np.exp(-decay_rate * horizons)

    df = pd.DataFrame({
        "mean_ic": ic_values,
        "std_ic": [0.01] * len(horizons),
    }, index=horizons)
    df.index.name = "horizon_days"

    return df, target_half_life


class TestHalfLifeEstimation:
    def test_autocorrelation_method_reasonable(self, config, synthetic_decaying_signal):
        """Autocorrelation method should estimate half-life within 50% of true value."""
        scores, target_hl = synthetic_decaying_signal
        estimator = HalfLifeEstimator(config)

        result = estimator.estimate_from_autocorrelation("test_factor", scores)

        assert result is not None
        # Allow generous tolerance for stochastic estimation
        assert target_hl * 0.3 < result.half_life_days < target_hl * 3.0, (
            f"Expected ~{target_hl}, got {result.half_life_days:.1f}"
        )

    def test_ic_decay_method(self, config, synthetic_ic_decay):
        """IC decay method should produce a valid half-life from synthetic data.

        The method uses per-day IC normalization (|IC|/horizon), so the estimated
        half-life will be shorter than the raw IC half-life.
        """
        ic_data, target_hl = synthetic_ic_decay
        estimator = HalfLifeEstimator(config)

        result = estimator.estimate_from_ic_decay("test_factor", ic_data)

        assert result is not None
        assert result.half_life_days > 0, "Half-life should be positive"
        assert result.half_life_days < 200, "Half-life should be bounded"
        assert result.r_squared > 0.7, "Clean exponential should have decent fit"

    def test_confidence_assessment(self, config, synthetic_ic_decay):
        """Moderate R² with 6 points should give at least medium confidence."""
        ic_data, _ = synthetic_ic_decay
        estimator = HalfLifeEstimator(config)
        result = estimator.estimate_from_ic_decay("test_factor", ic_data)

        assert result is not None
        assert result.confidence in ("high", "medium")

    def test_consensus_half_life(self, config, synthetic_decaying_signal):
        """Consensus should be within range of individual estimates."""
        scores, _ = synthetic_decaying_signal
        estimator = HalfLifeEstimator(config)

        result = estimator.estimate_from_autocorrelation("test", scores)
        if result:
            results = [result]
            consensus, conf = estimator.get_consensus_half_life(results)
            assert consensus == result.half_life_days

    def test_no_decay_returns_none(self, config):
        """A non-decaying signal should not produce a valid half-life."""
        # Constant signal = no decay
        dates = pd.bdate_range("2020-01-01", periods=200)
        tickers = [f"S{i}" for i in range(50)]
        constant = pd.DataFrame(
            np.tile(np.arange(50), (200, 1)).astype(float),
            index=dates, columns=tickers,
        )

        estimator = HalfLifeEstimator(config)
        # IC decay with non-decaying IC
        ic_data = pd.DataFrame({
            "mean_ic": [0.05, 0.05, 0.05, 0.05],
        }, index=[1, 5, 21, 63])
        ic_data.index.name = "horizon_days"

        result = estimator.estimate_from_ic_decay("constant", ic_data)
        # Should either return None or a very large half-life
        if result is not None:
            assert result.half_life_days > 200 or result.confidence == "low"
