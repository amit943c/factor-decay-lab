"""Signal half-life estimation using multiple methods."""

from typing import Any
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HalfLifeResult:
    """Result of half-life estimation."""

    factor_name: str
    method: str
    half_life_days: float
    confidence: str  # high, medium, low
    r_squared: float
    details: str


class HalfLifeEstimator:
    """Estimate factor signal half-life using multiple approaches.

    Half-life = number of trading days until signal strength decays to 50%
    of its initial value.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.methods = config.get("decay", {}).get(
            "half_life_methods", ["autocorrelation", "ic_decay", "spread_decay"]
        )

    def estimate_all(
        self,
        factor_name: str,
        factor_scores: pd.DataFrame,
        ic_by_horizon: pd.DataFrame | None = None,
        spread_by_horizon: pd.DataFrame | None = None,
    ) -> list[HalfLifeResult]:
        """Run all configured half-life estimation methods."""
        results = []

        if "autocorrelation" in self.methods:
            result = self.estimate_from_autocorrelation(factor_name, factor_scores)
            if result:
                results.append(result)

        if "ic_decay" in self.methods and ic_by_horizon is not None:
            result = self.estimate_from_ic_decay(factor_name, ic_by_horizon)
            if result:
                results.append(result)

        if "spread_decay" in self.methods and spread_by_horizon is not None:
            result = self.estimate_from_spread_decay(factor_name, spread_by_horizon)
            if result:
                results.append(result)

        return results

    def estimate_from_autocorrelation(
        self,
        factor_name: str,
        factor_scores: pd.DataFrame,
    ) -> HalfLifeResult | None:
        """Estimate half-life via Ornstein-Uhlenbeck mean-reversion on cross-sectional ranks.

        For each stock, the factor rank follows an AR(1) process:
            rank_t = rho * rank_{t-1} + noise
        Half-life = -ln(2) / ln(rho)

        This is much faster and more robust than fitting lag-by-lag autocorrelation curves.
        """
        ranks = factor_scores.rank(axis=1, pct=True)
        n_dates, n_tickers = ranks.shape
        if n_dates < 60 or n_tickers < 5:
            return None

        # Compute per-stock lag-1 autocorrelation, then average
        rho_estimates = []
        for ticker in ranks.columns:
            series = ranks[ticker].dropna()
            if len(series) < 50:
                continue
            y = series.values[1:]
            x = series.values[:-1]
            if np.std(x) < 1e-10:
                continue
            slope, _, r_value, _, _ = stats.linregress(x, y)
            if 0 < slope < 1:
                rho_estimates.append(slope)

        if len(rho_estimates) < 3:
            return None

        median_rho = np.median(rho_estimates)
        if median_rho <= 0 or median_rho >= 1:
            return None

        half_life = -np.log(2) / np.log(median_rho)

        # R² proxy: how tightly clustered are the per-stock estimates
        rho_std = np.std(rho_estimates)
        r_squared_proxy = max(0, 1 - rho_std / 0.3)  # Normalized spread

        confidence = self._assess_confidence(
            r_squared_proxy, len(rho_estimates)
        )

        return HalfLifeResult(
            factor_name=factor_name,
            method="autocorrelation",
            half_life_days=round(half_life, 1),
            confidence=confidence,
            r_squared=round(r_squared_proxy, 3),
            details=(
                f"AR(1) mean-reversion on {len(rho_estimates)} stocks. "
                f"Median ρ={median_rho:.4f}, ρ_std={rho_std:.4f}"
            ),
        )

    def estimate_from_ic_decay(
        self,
        factor_name: str,
        ic_by_horizon: pd.DataFrame,
    ) -> HalfLifeResult | None:
        """Estimate half-life from IC decay across forward return horizons.

        For factors where |IC| increases with horizon (slow signals), this method
        normalizes per-day IC to detect the peak and decline.
        """
        if ic_by_horizon.empty or "mean_ic" not in ic_by_horizon.columns:
            return None

        horizons = ic_by_horizon.index.values.astype(float)
        ic_values = ic_by_horizon["mean_ic"].values.astype(float)

        if len(horizons) < 3 or ic_values[0] == 0:
            return None

        # Per-day IC = |IC| / horizon — normalizes for holding period
        abs_ic = np.abs(ic_values)
        ic_per_day = abs_ic / horizons

        if ic_per_day[0] == 0:
            return None

        ic_normalized = ic_per_day / ic_per_day[0]

        valid = np.isfinite(ic_normalized) & (ic_normalized > 0)
        if valid.sum() < 3:
            return None

        half_life, r_squared = self._fit_exponential_decay(
            horizons[valid], ic_normalized[valid]
        )

        if half_life is None or half_life <= 0:
            return None

        confidence = self._assess_confidence(r_squared, int(valid.sum()))

        return HalfLifeResult(
            factor_name=factor_name,
            method="ic_decay",
            half_life_days=round(half_life, 1),
            confidence=confidence,
            r_squared=round(r_squared, 3),
            details=(
                f"Per-day IC decay across {int(valid.sum())} horizons "
                f"({horizons[0]:.0f}D–{horizons[-1]:.0f}D). "
                f"|IC|/day at h=1: {ic_per_day[0]:.6f}. R²={r_squared:.3f}"
            ),
        )

    def estimate_from_spread_decay(
        self,
        factor_name: str,
        spread_by_horizon: pd.DataFrame,
    ) -> HalfLifeResult | None:
        """Estimate half-life from quantile spread decay across horizons."""
        if spread_by_horizon.empty or "mean_spread" not in spread_by_horizon.columns:
            return None

        horizons = spread_by_horizon.index.values.astype(float)
        spreads = spread_by_horizon["mean_spread"].values.astype(float)

        if len(horizons) < 3 or spreads[0] == 0:
            return None

        # Per-day spread
        abs_spread = np.abs(spreads)
        spread_per_day = abs_spread / horizons

        if spread_per_day[0] == 0:
            return None

        spread_normalized = spread_per_day / spread_per_day[0]

        valid = np.isfinite(spread_normalized) & (spread_normalized > 0)
        if valid.sum() < 3:
            return None

        half_life, r_squared = self._fit_exponential_decay(
            horizons[valid], spread_normalized[valid]
        )

        if half_life is None or half_life <= 0:
            return None

        confidence = self._assess_confidence(r_squared, int(valid.sum()))

        return HalfLifeResult(
            factor_name=factor_name,
            method="spread_decay",
            half_life_days=round(half_life, 1),
            confidence=confidence,
            r_squared=round(r_squared, 3),
            details=(
                f"Per-day spread decay across {int(valid.sum())} horizons "
                f"({horizons[0]:.0f}D–{horizons[-1]:.0f}D). R²={r_squared:.3f}"
            ),
        )

    @staticmethod
    def _fit_exponential_decay(
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float | None, float]:
        """Fit exponential decay y = A * exp(-lambda * x) via log-linear regression.

        Half-life = ln(2) / lambda.
        """
        try:
            log_y = np.log(np.clip(y, 1e-10, None))
            slope, intercept, r_value, _, _ = stats.linregress(x, log_y)

            if slope >= 0:
                return None, 0.0

            decay_rate = -slope
            half_life = np.log(2) / decay_rate
            r_squared = r_value ** 2

            return float(half_life), float(r_squared)

        except Exception:
            return None, 0.0

    @staticmethod
    def _assess_confidence(r_squared: float, n_points: int) -> str:
        """Assess confidence level of half-life estimate."""
        if r_squared > 0.7 and n_points >= 10:
            return "high"
        elif r_squared > 0.4 and n_points >= 5:
            return "medium"
        else:
            return "low"

    def get_consensus_half_life(
        self, results: list[HalfLifeResult]
    ) -> tuple[float, str]:
        """Compute consensus half-life from multiple methods, weighted by confidence."""
        if not results:
            return np.nan, "none"

        weight_map = {"high": 3.0, "medium": 2.0, "low": 1.0}
        weighted_sum = 0.0
        weight_total = 0.0

        for r in results:
            w = weight_map.get(r.confidence, 1.0)
            weighted_sum += r.half_life_days * w
            weight_total += w

        consensus = weighted_sum / weight_total if weight_total > 0 else np.nan
        max_confidence = max(r.confidence for r in results)
        return round(consensus, 1), max_confidence
