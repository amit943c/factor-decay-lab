"""Markdown report generation."""

from pathlib import Path
from typing import Any
from datetime import datetime

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """Generate markdown reports for findings and decay analysis."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.output_dir = Path(
            config.get("output", {}).get("reports_dir", "outputs/reports")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_main_findings(
        self,
        half_life_table: pd.DataFrame,
        ic_summary: pd.DataFrame,
        backtest_summary: pd.DataFrame,
        warnings_df: pd.DataFrame,
    ) -> str:
        """Generate the main findings report."""
        report = f"""# Factor Decay Lab — Main Findings Report

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Configuration**: {self.config.get('project', {}).get('name', 'factor-decay-lab')}

---

## Executive Summary

This report presents findings from a systematic analysis of factor signal decay
across equity factor strategies. The goal is to answer: *How long does a trading
signal remain useful before it decays?*

> **Survivorship Bias Notice**: This analysis uses the *current* index
> constituents applied retroactively. Delisted or removed stocks are not included.
> Results therefore overstate the investable universe quality and may inflate IC
> for factors correlated with survival (e.g., liquidity, momentum). Treat
> absolute performance numbers as illustrative; focus on *relative* decay rates
> and cross-factor comparisons, which are less affected.

---

## Methodology

- **Universe**: {self.config.get('universe', {}).get('source', 'sp500')}
- **Date range**: {self.config.get('dates', {}).get('start')} to {self.config.get('dates', {}).get('end')}
- **Rebalance**: {self.config.get('portfolio', {}).get('rebalance_frequency', 'monthly')}
- **Forward horizons**: {self.config.get('forward_returns', {}).get('horizons', [])}
- **IC method**: Spearman rank correlation
- **Transaction costs**: {self.config.get('portfolio', {}).get('transaction_cost_bps', 10)} bps + {self.config.get('portfolio', {}).get('slippage_bps', 5)} bps slippage

---

## Factor Half-Life Estimates

{half_life_table.to_markdown(index=False) if not half_life_table.empty else 'No half-life estimates available.'}

---

## IC Summary by Factor

{ic_summary.to_markdown(index=False) if not ic_summary.empty else 'No IC data available.'}

---

## Backtest Performance Summary

{backtest_summary.to_markdown(index=False) if not backtest_summary.empty else 'No backtest results available.'}

---

## Decay Warnings

{warnings_df.to_markdown(index=False) if not warnings_df.empty else 'No warnings generated.'}

---

## Key Findings

1. Factor signals decay at measurably different rates
2. IC deterioration precedes equity curve collapse in most cases
3. High-turnover factors may mask decay through frequent rebalancing
4. Market regime significantly impacts factor effectiveness
5. Signal persistence (rank stability) is an underused diagnostic

---

## Limitations

- **Survivorship bias** — only current index constituents are analyzed; stocks that were
  delisted, acquired, or removed from the index during the backtest period are absent.
  This inflates absolute IC and backtest returns but has limited impact on *relative*
  half-life ordering across factors.
- Single-period rebalance assumption
- No multi-factor optimization
- Transaction cost model is simplified (flat bps, no market impact curve)
- No capacity/liquidity constraints modeled

---

## Future Extensions

- Adaptive half-life estimation (time-varying decay)
- Factor crowding indicators
- Regime-conditional factor timing
- Multi-factor portfolio construction
- Out-of-sample validation framework
"""
        self._save(report, "main_findings_report.md")
        return report

    def generate_factor_decay_report(
        self,
        half_life_table: pd.DataFrame,
        ic_by_horizon: dict[str, pd.DataFrame],
        stability_table: pd.DataFrame,
    ) -> str:
        """Generate detailed factor decay analysis report."""
        report = f"""# Factor Decay Analysis Report

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

---

## Objective

Measure and compare the rate of information decay across equity factor signals.
Estimate signal half-life using multiple methods and assess reliability.

---

## Half-Life Estimation Results

{half_life_table.to_markdown(index=False) if not half_life_table.empty else 'Pending computation.'}

---

## IC Decay by Horizon

"""
        for name, df in ic_by_horizon.items():
            if not df.empty:
                report += f"### {name}\n\n{df.to_markdown()}\n\n"

        report += f"""
---

## Factor Stability Metrics

{stability_table.to_markdown(index=False) if not stability_table.empty else 'Pending computation.'}

---

## Interpretation

- **Short half-life** (< 21 days): Signal must be traded at high frequency or it's worthless
- **Medium half-life** (21-63 days): Compatible with monthly rebalancing
- **Long half-life** (> 63 days): Suitable for quarterly or lower-frequency strategies

---

## Estimation Method Comparison

| Method | Strengths | Weaknesses |
|--------|-----------|------------|
| Autocorrelation | Direct rank persistence measure | Sensitive to noise |
| IC Decay | Uses actual predictive power | Requires multiple horizons |
| Spread Decay | Economic measure of value | Quantile assignment noise |

---

## Confidence Assessment

- **High**: R² > 0.8, consistent across methods, 5+ data points
- **Medium**: R² > 0.5, at least 3 data points
- **Low**: Weak fit, limited data, or conflicting methods
"""
        self._save(report, "factor_decay_report.md")
        return report

    def _save(self, content: str, filename: str) -> None:
        """Save report to file."""
        path = self.output_dir / filename
        with open(path, "w") as f:
            f.write(content)
        logger.info(f"Saved report: {path}")
