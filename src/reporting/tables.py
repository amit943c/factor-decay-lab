"""Table generation for reports and exports."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class TableGenerator:
    """Generate summary tables and export to CSV."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.output_dir = Path(
            config.get("output", {}).get("tables_dir", "outputs/tables")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_half_life_table(
        self,
        half_life_results: dict[str, list],
    ) -> pd.DataFrame:
        """Generate factor half-life summary table.

        Args:
            half_life_results: Dict mapping factor name to list of HalfLifeResult.

        Returns:
            Summary DataFrame.
        """
        rows = []
        for factor_name, results in half_life_results.items():
            for r in results:
                rows.append({
                    "factor": r.factor_name,
                    "method": r.method,
                    "half_life_days": round(r.half_life_days, 1),
                    "confidence": r.confidence,
                    "r_squared": round(r.r_squared, 3),
                })

        df = pd.DataFrame(rows)
        self._save(df, "factor_half_life_summary")
        return df

    def generate_ic_summary_table(
        self,
        ic_summaries: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Generate rolling IC summary table.

        Args:
            ic_summaries: Dict mapping factor name to IC summary stats.

        Returns:
            Summary DataFrame.
        """
        rows = []
        for name, stats in ic_summaries.items():
            row = {"factor": name}
            row.update(stats)
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.round(4)
        self._save(df, "rolling_ic_summary")
        return df

    def generate_regime_table(
        self,
        regime_perf: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Generate regime performance comparison table."""
        all_rows = []
        for factor_name, df in regime_perf.items():
            if df.empty:
                continue
            for _, row in df.iterrows():
                r = row.to_dict()
                r["factor"] = factor_name
                all_rows.append(r)

        result = pd.DataFrame(all_rows)
        if not result.empty:
            result = result.round(4)
        self._save(result, "regime_performance")
        return result

    def generate_backtest_summary_table(
        self,
        backtest_metrics: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Generate backtest performance summary table."""
        rows = []
        for factor_name, metrics in backtest_metrics.items():
            row = {"factor": factor_name}
            row.update(metrics)
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            # Format key columns
            for col in ["cagr", "annualized_volatility", "max_drawdown", "hit_rate"]:
                if col in df.columns:
                    df[col] = df[col].round(4)
            for col in ["sharpe_ratio", "sortino_ratio", "information_ratio"]:
                if col in df.columns:
                    df[col] = df[col].round(2)

        self._save(df, "backtest_summary")
        return df

    def generate_stability_table(
        self,
        stability_summaries: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Generate factor stability summary table."""
        rows = []
        for name, stats in stability_summaries.items():
            row = {"factor": name}
            row.update(stats)
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.round(4)
        self._save(df, "factor_stability_summary")
        return df

    def generate_decay_warnings_table(
        self,
        warnings_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Save decay warnings table."""
        self._save(warnings_df, "decay_warnings")
        return warnings_df

    def generate_transaction_cost_table(
        self,
        backtest_metrics: dict[str, dict],
        cost_scenarios: list[int] = [0, 5, 10, 20, 50],
    ) -> pd.DataFrame:
        """Generate transaction cost impact table.

        Uses actual rebalance count and period length from the backtest
        to compute annualized cost drag accurately.
        """
        rows = []
        for factor_name, metrics in backtest_metrics.items():
            base_cagr = metrics.get("cagr", 0)
            turnover = metrics.get("avg_turnover", 0)
            total_rebalances = metrics.get("total_rebalances", 12)
            n_periods = metrics.get("n_periods", 252)
            years = max(n_periods / 252, 1.0)
            annual_rebalances = total_rebalances / years

            for cost_bps in cost_scenarios:
                annual_cost = turnover * (cost_bps / 10000) * annual_rebalances
                net_cagr = base_cagr - annual_cost
                rows.append({
                    "factor": factor_name,
                    "cost_bps": cost_bps,
                    "gross_cagr": round(base_cagr, 4),
                    "annual_cost_drag": round(annual_cost, 4),
                    "net_cagr": round(net_cagr, 4),
                })

        df = pd.DataFrame(rows)
        self._save(df, "transaction_cost_impact")
        return df

    def _save(self, df: pd.DataFrame, name: str) -> None:
        """Save DataFrame as CSV."""
        if df.empty:
            logger.warning(f"Table '{name}' is empty, skipping save")
            return
        path = self.output_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        logger.info(f"Saved table: {path}")
