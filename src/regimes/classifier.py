"""Market regime classification."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class RegimeClassifier:
    """Classify market regimes based on benchmark data.

    Regimes:
    - Bull/Bear: based on price vs. SMA
    - High-vol/Low-vol: based on realized volatility percentiles
    - Crisis: based on drawdown threshold
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        regime_config = config.get("regimes", {})
        self.sma_window = regime_config.get("bull_bear", {}).get("sma_window", 200)
        self.vol_window = regime_config.get("volatility", {}).get("window", 63)
        self.vol_high_pct = regime_config.get("volatility", {}).get(
            "high_threshold_percentile", 75
        )
        self.vol_low_pct = regime_config.get("volatility", {}).get(
            "low_threshold_percentile", 25
        )
        self.crisis_threshold = regime_config.get("crisis", {}).get(
            "drawdown_threshold", -0.20
        )

    def classify_all(self, benchmark_prices: pd.Series) -> pd.DataFrame:
        """Classify all regime types.

        Args:
            benchmark_prices: Benchmark price series (e.g., SPY).

        Returns:
            DataFrame with regime labels for each date.
        """
        bull_bear = self.classify_bull_bear(benchmark_prices)
        vol_regime = self.classify_volatility_regime(benchmark_prices)
        crisis = self.classify_crisis(benchmark_prices)

        regimes = pd.DataFrame({
            "trend_regime": bull_bear,
            "vol_regime": vol_regime,
            "crisis": crisis,
        })

        # Combined regime label
        regimes["combined"] = regimes.apply(self._combined_label, axis=1)

        logger.info(
            f"Regime classification complete: "
            f"{(bull_bear == 'bull').sum()} bull days, "
            f"{(bull_bear == 'bear').sum()} bear days, "
            f"{(crisis == True).sum()} crisis days"
        )
        return regimes

    def classify_bull_bear(self, prices: pd.Series) -> pd.Series:
        """Classify bull/bear based on price relative to SMA.

        Bull: price > SMA(window)
        Bear: price <= SMA(window)
        """
        sma = prices.rolling(window=self.sma_window, min_periods=self.sma_window).mean()
        regime = pd.Series(
            np.where(prices > sma, "bull", "bear"),
            index=prices.index,
            name="trend_regime",
        )
        return regime

    def classify_volatility_regime(self, prices: pd.Series) -> pd.Series:
        """Classify high/low/normal volatility regime.

        Based on rolling realized volatility percentile.
        """
        returns = prices.pct_change().dropna()
        rolling_vol = returns.rolling(
            window=self.vol_window, min_periods=self.vol_window
        ).std() * np.sqrt(252)

        expanding_rank = rolling_vol.expanding(min_periods=252).apply(
            lambda x: (x.iloc[-1] >= x).mean() * 100 if len(x) > 0 else 50
        )

        regime = pd.Series("normal", index=rolling_vol.index, name="vol_regime")
        regime[expanding_rank >= self.vol_high_pct] = "high_vol"
        regime[expanding_rank <= self.vol_low_pct] = "low_vol"

        return regime.reindex(prices.index).ffill()

    def classify_crisis(self, prices: pd.Series) -> pd.Series:
        """Classify crisis periods based on drawdown threshold."""
        cummax = prices.cummax()
        drawdown = prices / cummax - 1
        crisis = drawdown <= self.crisis_threshold
        crisis.name = "crisis"
        return crisis

    @staticmethod
    def _combined_label(row: pd.Series) -> str:
        """Create a combined regime label."""
        if row.get("crisis", False):
            return "crisis"
        trend = str(row.get("trend_regime", "unknown"))
        vol = str(row.get("vol_regime", "unknown"))
        if trend == "nan" or vol == "nan":
            return "unknown"
        return f"{trend}_{vol}"

    def compute_regime_performance(
        self,
        regimes: pd.DataFrame,
        ic_series: pd.Series,
        spread_series: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Compute factor performance metrics by regime.

        Args:
            regimes: Regime classification DataFrame.
            ic_series: Factor IC series.
            spread_series: Quantile spread series.

        Returns:
            DataFrame with performance by regime.
        """
        ic_aligned = ic_series.reindex(regimes.index).dropna()
        regime_aligned = regimes["combined"].reindex(ic_aligned.index)

        results = []
        for regime in regime_aligned.unique():
            mask = regime_aligned == regime
            ic_regime = ic_aligned[mask]

            row = {
                "regime": regime,
                "n_days": int(mask.sum()),
                "mean_ic": float(ic_regime.mean()),
                "ic_hit_rate": float((ic_regime > 0).mean()),
                "ic_tstat": float(
                    ic_regime.mean() / (ic_regime.std() / np.sqrt(len(ic_regime)))
                    if ic_regime.std() > 0 and len(ic_regime) > 1 else 0
                ),
            }

            if spread_series is not None:
                spread_aligned = spread_series.reindex(ic_aligned.index)
                spread_regime = spread_aligned[mask].dropna()
                if len(spread_regime) > 0:
                    row["mean_spread"] = float(spread_regime.mean())
                    row["spread_hit_rate"] = float((spread_regime > 0).mean())

            results.append(row)

        return pd.DataFrame(results).sort_values("n_days", ascending=False)
