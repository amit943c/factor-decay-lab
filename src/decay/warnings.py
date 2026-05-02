"""Decay warning system: rule-based diagnostics for signal degradation."""

from typing import Any
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class WarningSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class DecayWarning:
    """A single decay/degradation warning."""

    factor_name: str
    severity: WarningSeverity
    category: str
    message: str
    metric_value: float
    threshold: float
    timestamp: str = ""


class DecayWarningSystem:
    """Rule-based system that flags factor degradation signals.

    Monitors IC, Sharpe, turnover, spread, and stability metrics
    to detect when a factor is losing effectiveness.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.warnings: list[DecayWarning] = []

    def run_diagnostics(
        self,
        factor_name: str,
        ic_series: pd.Series | None = None,
        rolling_sharpe: pd.Series | None = None,
        spread_series: pd.Series | None = None,
        churn_series: pd.Series | None = None,
        persistence_series: pd.Series | None = None,
    ) -> list[DecayWarning]:
        """Run all diagnostic checks for a factor.

        Args:
            factor_name: Factor identifier.
            ic_series: IC time series.
            rolling_sharpe: Rolling Sharpe ratio series.
            spread_series: Quantile spread series.
            churn_series: Signal churn series.
            persistence_series: Rank persistence series.

        Returns:
            List of warnings generated.
        """
        warnings = []

        if ic_series is not None and len(ic_series) > 0:
            warnings.extend(self._check_ic_deterioration(factor_name, ic_series))

        if rolling_sharpe is not None and len(rolling_sharpe) > 0:
            warnings.extend(
                self._check_sharpe_collapse(factor_name, rolling_sharpe)
            )

        if spread_series is not None and len(spread_series) > 0:
            warnings.extend(
                self._check_spread_weakness(factor_name, spread_series)
            )

        if churn_series is not None and len(churn_series) > 0:
            warnings.extend(self._check_high_turnover(factor_name, churn_series))

        if persistence_series is not None and len(persistence_series) > 0:
            warnings.extend(
                self._check_instability(factor_name, persistence_series)
            )

        # Cross-metric checks
        if churn_series is not None and spread_series is not None:
            warnings.extend(
                self._check_turnover_vs_returns(
                    factor_name, churn_series, spread_series
                )
            )

        self.warnings.extend(warnings)
        return warnings

    def _check_ic_deterioration(
        self,
        factor_name: str,
        ic_series: pd.Series,
    ) -> list[DecayWarning]:
        """Check for IC declining below historical norms."""
        warnings = []
        recent_window = min(63, len(ic_series) // 4)

        if recent_window < 10:
            return warnings

        recent_ic = ic_series.iloc[-recent_window:].mean()
        historical_ic = ic_series.iloc[:-recent_window].mean()

        # IC has dropped significantly
        if historical_ic > 0.02 and recent_ic < historical_ic * 0.5:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.CRITICAL,
                category="ic_deterioration",
                message=(
                    f"{factor_name} shows IC deterioration over the last "
                    f"{recent_window} days. Recent IC={recent_ic:.4f} vs "
                    f"historical IC={historical_ic:.4f}."
                ),
                metric_value=recent_ic,
                threshold=historical_ic * 0.5,
            ))
        elif historical_ic > 0.01 and recent_ic < 0.01:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.WARNING,
                category="ic_weak",
                message=(
                    f"{factor_name} has near-zero IC in recent period "
                    f"({recent_ic:.4f}). Signal may be decaying."
                ),
                metric_value=recent_ic,
                threshold=0.01,
            ))

        # IC turned negative
        recent_12m = min(252, len(ic_series) // 2)
        if recent_12m > 20:
            recent_mean = ic_series.iloc[-recent_12m:].mean()
            if recent_mean < -0.01:
                explanation = ""
                if "volatility" in factor_name.lower():
                    explanation = (
                        " Note: this factor scores low-vol stocks highly; a "
                        "negative IC means high-vol stocks outperformed — "
                        "common in growth/tech-led rallies."
                    )
                warnings.append(DecayWarning(
                    factor_name=factor_name,
                    severity=WarningSeverity.CRITICAL,
                    category="ic_negative",
                    message=(
                        f"{factor_name} has negative mean IC over last "
                        f"~{recent_12m} days ({recent_mean:.4f}). "
                        f"Signal may have inverted.{explanation}"
                    ),
                    metric_value=recent_mean,
                    threshold=0.0,
                ))

        return warnings

    def _check_sharpe_collapse(
        self,
        factor_name: str,
        rolling_sharpe: pd.Series,
    ) -> list[DecayWarning]:
        """Check for Sharpe ratio turning negative."""
        warnings = []
        recent = min(63, len(rolling_sharpe) // 4)

        if recent < 10:
            return warnings

        recent_sharpe = rolling_sharpe.iloc[-recent:].mean()

        if recent_sharpe < -0.5:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.CRITICAL,
                category="sharpe_negative",
                message=(
                    f"{factor_name} rolling Sharpe is deeply negative "
                    f"({recent_sharpe:.2f}). Factor strategy is losing money."
                ),
                metric_value=recent_sharpe,
                threshold=-0.5,
            ))
        elif recent_sharpe < 0:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.WARNING,
                category="sharpe_weak",
                message=(
                    f"{factor_name} rolling Sharpe has turned negative "
                    f"({recent_sharpe:.2f})."
                ),
                metric_value=recent_sharpe,
                threshold=0.0,
            ))

        return warnings

    def _check_spread_weakness(
        self,
        factor_name: str,
        spread_series: pd.Series,
    ) -> list[DecayWarning]:
        """Check for quantile spread collapsing."""
        warnings = []
        recent = min(63, len(spread_series) // 4)

        if recent < 10:
            return warnings

        recent_spread = spread_series.iloc[-recent:].mean()
        historical_spread = spread_series.iloc[:-recent].mean()

        if historical_spread > 0 and recent_spread < 0:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.WARNING,
                category="spread_inverted",
                message=(
                    f"{factor_name} quantile spread has inverted. "
                    f"Recent={recent_spread:.4f}, Historical={historical_spread:.4f}."
                ),
                metric_value=recent_spread,
                threshold=0.0,
            ))

        return warnings

    def _check_high_turnover(
        self,
        factor_name: str,
        churn_series: pd.Series,
    ) -> list[DecayWarning]:
        """Check for abnormally high signal churn."""
        warnings = []

        mean_churn = churn_series.mean()
        recent = min(63, len(churn_series) // 4)
        if recent < 10:
            return warnings

        recent_churn = churn_series.iloc[-recent:].mean()

        if recent_churn > 0.6:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.WARNING,
                category="high_churn",
                message=(
                    f"{factor_name} has high recent signal churn "
                    f"({recent_churn:.1%}). Signal is unstable."
                ),
                metric_value=recent_churn,
                threshold=0.6,
            ))

        return warnings

    def _check_instability(
        self,
        factor_name: str,
        persistence_series: pd.Series,
    ) -> list[DecayWarning]:
        """Check for declining rank persistence."""
        warnings = []
        recent = min(63, len(persistence_series) // 4)
        if recent < 10:
            return warnings

        recent_persistence = persistence_series.iloc[-recent:].mean()

        if recent_persistence < 0.3:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.WARNING,
                category="low_persistence",
                message=(
                    f"{factor_name} has low rank persistence "
                    f"({recent_persistence:.2f}). Rankings are unstable."
                ),
                metric_value=recent_persistence,
                threshold=0.3,
            ))

        return warnings

    def _check_turnover_vs_returns(
        self,
        factor_name: str,
        churn_series: pd.Series,
        spread_series: pd.Series,
    ) -> list[DecayWarning]:
        """Check for rising turnover with declining returns."""
        warnings = []
        n = min(len(churn_series), len(spread_series))
        if n < 100:
            return warnings

        recent = n // 4
        churn_recent = churn_series.iloc[-recent:].mean()
        churn_early = churn_series.iloc[:recent].mean()
        spread_recent = spread_series.iloc[-recent:].mean()
        spread_early = spread_series.iloc[:recent].mean()

        if churn_recent > churn_early * 1.3 and spread_recent < spread_early * 0.5:
            warnings.append(DecayWarning(
                factor_name=factor_name,
                severity=WarningSeverity.CRITICAL,
                category="turnover_return_divergence",
                message=(
                    f"{factor_name} has rising turnover (+{(churn_recent/churn_early - 1)*100:.0f}%) "
                    f"while spread has collapsed ({spread_recent:.4f} vs {spread_early:.4f}). "
                    f"High turnover is hiding signal decay."
                ),
                metric_value=churn_recent,
                threshold=churn_early * 1.3,
            ))

        return warnings

    def get_summary(self) -> pd.DataFrame:
        """Get all warnings as a DataFrame."""
        if not self.warnings:
            return pd.DataFrame(
                columns=["factor", "severity", "category", "message"]
            )

        return pd.DataFrame([
            {
                "factor": w.factor_name,
                "severity": w.severity.value,
                "category": w.category,
                "message": w.message,
                "metric_value": w.metric_value,
                "threshold": w.threshold,
            }
            for w in self.warnings
        ])
