"""Publication-quality chart generation."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from src.visualization.style import setup_style, get_palette
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ChartGenerator:
    """Generate all charts for the factor decay analysis."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.output_dir = Path(
            config.get("output", {}).get("charts_dir", "outputs/charts")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = config.get("visualization", {}).get("dpi", 150)
        self.figsize = tuple(config.get("visualization", {}).get("figsize", [12, 6]))
        setup_style(config)
        self.palette = get_palette(config)

    def plot_rolling_ic(
        self,
        ic_data: dict[str, pd.DataFrame],
        save: bool = True,
    ) -> plt.Figure:
        """Plot rolling IC for multiple factors.

        Args:
            ic_data: Dict mapping factor name to rolling IC DataFrame.
            save: Whether to save the chart.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, df) in enumerate(ic_data.items()):
            if "ic_mean" in df.columns:
                color = self.palette[i % len(self.palette)]
                ax.plot(df.index, df["ic_mean"], label=name, color=color, linewidth=1.5)

        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.set_title("Rolling Information Coefficient by Factor", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Rolling Mean IC")
        ax.legend(loc="upper left", framealpha=0.9, ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.tight_layout()

        if save:
            self._save(fig, "rolling_ic_by_factor")
        return fig

    def plot_ic_decay_curve(
        self,
        ic_by_horizon: dict[str, pd.DataFrame],
        save: bool = True,
    ) -> plt.Figure:
        """Plot IC decay across forward return horizons.

        Args:
            ic_by_horizon: Dict mapping factor name to IC-by-horizon DataFrame.
            save: Whether to save.

        Returns:
            Figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, df) in enumerate(ic_by_horizon.items()):
            if "mean_ic" in df.columns and not df.empty:
                color = self.palette[i % len(self.palette)]
                ax.plot(
                    df.index, df["mean_ic"],
                    marker="o", label=name, color=color, linewidth=2, markersize=6,
                )

        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("IC Decay Curve Across Forward Horizons", fontweight="bold")
        ax.set_xlabel("Forward Horizon (Trading Days)")
        ax.set_ylabel("Mean IC")
        ax.legend(framealpha=0.9)
        plt.tight_layout()

        if save:
            self._save(fig, "ic_decay_curve")
        return fig

    def plot_half_life_bar(
        self,
        half_life_data: pd.DataFrame,
        save: bool = True,
    ) -> plt.Figure:
        """Plot factor half-life as a horizontal bar chart.

        Args:
            half_life_data: DataFrame with factor names and half-life estimates.
            save: Whether to save.

        Returns:
            Figure.
        """
        fig, ax = plt.subplots(figsize=(10, max(6, len(half_life_data) * 0.5)))

        sorted_data = half_life_data.sort_values("half_life_days", ascending=True)
        colors = [self.palette[i % len(self.palette)] for i in range(len(sorted_data))]

        bars = ax.barh(
            sorted_data["factor_name"],
            sorted_data["half_life_days"],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )

        for bar, conf in zip(bars, sorted_data.get("confidence", ["medium"] * len(sorted_data))):
            alpha = {"high": 1.0, "medium": 0.75, "low": 0.5}.get(conf, 0.75)
            bar.set_alpha(alpha)

        ax.set_title("Estimated Factor Half-Life (Trading Days)", fontweight="bold")
        ax.set_xlabel("Half-Life (Days)")
        ax.axvline(x=21, color="gray", linestyle=":", alpha=0.5, label="1 month")
        ax.axvline(x=63, color="gray", linestyle="--", alpha=0.5, label="3 months")
        ax.legend(loc="lower right")
        plt.tight_layout()

        if save:
            self._save(fig, "factor_half_life_bar")
        return fig

    def plot_rolling_sharpe(
        self,
        sharpe_data: dict[str, pd.Series],
        save: bool = True,
    ) -> plt.Figure:
        """Plot rolling Sharpe ratio for multiple factors (smoothed for readability)."""
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, series) in enumerate(sharpe_data.items()):
            color = self.palette[i % len(self.palette)]
            smoothed = series.ewm(span=21, min_periods=10).mean()
            ax.plot(smoothed.index, smoothed.values, label=name, color=color, linewidth=1.4)

        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.axhline(y=1, color="green", linestyle=":", alpha=0.3, label="Sharpe=1")
        ax.set_title("Rolling Sharpe Ratio by Factor Strategy (21-day EMA)", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Rolling Sharpe (Annualized)")
        ax.legend(loc="upper left", framealpha=0.9, ncol=2)
        ax.set_ylim(-2.5, 3.5)
        plt.tight_layout()

        if save:
            self._save(fig, "rolling_sharpe_by_factor")
        return fig

    def plot_cumulative_spread(
        self,
        spread_data: dict[str, pd.Series],
        save: bool = True,
    ) -> plt.Figure:
        """Plot cumulative top-minus-bottom quantile spread."""
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, series) in enumerate(spread_data.items()):
            color = self.palette[i % len(self.palette)]
            cumulative = series.cumsum()
            ax.plot(cumulative.index, cumulative.values, label=name, color=color, linewidth=1.5)

        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Cumulative Top-Minus-Bottom Quantile Spread", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Spread")
        ax.legend(loc="upper left", framealpha=0.9)
        plt.tight_layout()

        if save:
            self._save(fig, "cumulative_quantile_spread")
        return fig

    def plot_factor_heatmap(
        self,
        performance_matrix: pd.DataFrame,
        title: str = "Factor Performance Heatmap",
        filename: str = "factor_performance_heatmap",
        save: bool = True,
    ) -> plt.Figure:
        """Plot factor performance as a heatmap over time periods."""
        fig, ax = plt.subplots(figsize=(14, max(6, len(performance_matrix) * 0.4)))

        sns.heatmap(
            performance_matrix,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            center=0,
            ax=ax,
            linewidths=0.5,
            cbar_kws={"label": "Value"},
        )

        ax.set_title(title, fontweight="bold")
        plt.tight_layout()

        if save:
            self._save(fig, filename)
        return fig

    def plot_regime_performance(
        self,
        regime_perf: dict[str, pd.DataFrame],
        save: bool = True,
    ) -> plt.Figure:
        """Plot factor IC by market regime."""
        fig, ax = plt.subplots(figsize=(12, 7))

        factor_names = list(regime_perf.keys())
        if not factor_names or all(df.empty for df in regime_perf.values()):
            ax.text(0.5, 0.5, "No regime data available", ha="center", va="center")
            return fig

        # Collect all regimes
        all_regimes = set()
        for df in regime_perf.values():
            if not df.empty and "regime" in df.columns:
                all_regimes.update(df["regime"].unique())

        regimes = sorted(all_regimes)
        x = np.arange(len(regimes))
        width = 0.8 / max(len(factor_names), 1)

        for i, name in enumerate(factor_names):
            df = regime_perf[name]
            if df.empty or "regime" not in df.columns:
                continue
            values = [
                df[df["regime"] == r]["mean_ic"].values[0]
                if r in df["regime"].values else 0
                for r in regimes
            ]
            offset = (i - len(factor_names) / 2) * width
            ax.bar(x + offset, values, width, label=name,
                   color=self.palette[i % len(self.palette)])

        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=30, ha="right")
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Factor IC by Market Regime", fontweight="bold")
        ax.set_ylabel("Mean IC")
        ax.legend(loc="upper right", framealpha=0.9, ncol=2)
        plt.tight_layout()

        if save:
            self._save(fig, "regime_factor_performance")
        return fig

    def plot_signal_churn(
        self,
        churn_data: dict[str, pd.Series],
        save: bool = True,
    ) -> plt.Figure:
        """Plot signal churn over time."""
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, series) in enumerate(churn_data.items()):
            color = self.palette[i % len(self.palette)]
            # Smooth for readability
            smoothed = series.rolling(window=21, min_periods=5).mean()
            ax.plot(smoothed.index, smoothed.values, label=name, color=color, linewidth=1.2)

        ax.set_title("Signal Churn Over Time (21-Day Smoothed)", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Churn Rate")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", framealpha=0.9, ncol=2)
        plt.tight_layout()

        if save:
            self._save(fig, "signal_churn")
        return fig

    def plot_equity_curves(
        self,
        equity_curves: dict[str, pd.Series],
        benchmark_equity: pd.Series | None = None,
        save: bool = True,
    ) -> plt.Figure:
        """Plot equity curves for all factor strategies."""
        fig, ax = plt.subplots(figsize=self.figsize)

        if benchmark_equity is not None:
            ax.plot(
                benchmark_equity.index, benchmark_equity.values,
                label="Benchmark (SPY)", color="gray", linewidth=2, linestyle="--",
            )

        for i, (name, curve) in enumerate(equity_curves.items()):
            color = self.palette[i % len(self.palette)]
            ax.plot(curve.index, curve.values, label=name, color=color, linewidth=1.3)

        ax.set_title("Factor Strategy Equity Curves", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio Value ($1 initial)")
        ax.legend(loc="upper left", framealpha=0.9, ncol=2)
        ax.set_yscale("log")
        plt.tight_layout()

        if save:
            self._save(fig, "equity_curves")
        return fig

    def plot_drawdowns(
        self,
        drawdown_data: dict[str, pd.Series],
        save: bool = True,
    ) -> plt.Figure:
        """Plot drawdown chart for multiple strategies."""
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, dd) in enumerate(drawdown_data.items()):
            color = self.palette[i % len(self.palette)]
            ax.fill_between(dd.index, dd.values, 0, alpha=0.3, color=color)
            ax.plot(dd.index, dd.values, label=name, color=color, linewidth=1)

        ax.set_title("Portfolio Drawdowns", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown")
        ax.legend(loc="lower left", framealpha=0.9, ncol=2)
        plt.tight_layout()

        if save:
            self._save(fig, "drawdowns")
        return fig

    def plot_turnover_vs_return(
        self,
        turnover_data: dict[str, float],
        return_data: dict[str, float],
        save: bool = True,
    ) -> plt.Figure:
        """Plot turnover vs net return scatter."""
        fig, ax = plt.subplots(figsize=(8, 8))

        for i, name in enumerate(turnover_data.keys()):
            if name in return_data:
                ax.scatter(
                    turnover_data[name], return_data[name],
                    color=self.palette[i % len(self.palette)],
                    s=100, zorder=5,
                )
                ax.annotate(
                    name, (turnover_data[name], return_data[name]),
                    fontsize=9, ha="left", va="bottom",
                    xytext=(5, 5), textcoords="offset points",
                )

        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Turnover vs. Net Return by Factor", fontweight="bold")
        ax.set_xlabel("Average Turnover")
        ax.set_ylabel("Annualized Return")
        plt.tight_layout()

        if save:
            self._save(fig, "turnover_vs_return")
        return fig

    def plot_decay_dashboard(
        self,
        ic_data: dict[str, pd.Series],
        half_life_data: pd.DataFrame,
        spread_data: dict[str, pd.Series],
        sharpe_data: dict[str, pd.Series],
        save: bool = True,
    ) -> plt.Figure:
        """Create a 2x2 decay dashboard summary chart (hero chart)."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        # Top-left: Rolling IC
        ax = axes[0, 0]
        for i, (name, series) in enumerate(ic_data.items()):
            smoothed = series.rolling(window=63, min_periods=20).mean()
            ax.plot(smoothed.index, smoothed.values, label=name,
                    color=self.palette[i % len(self.palette)], linewidth=1.2)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Rolling IC (63-day smoothed)", fontweight="bold")
        ax.legend(loc="upper left", fontsize=8, ncol=2)

        # Top-right: Half-life bars
        ax = axes[0, 1]
        if not half_life_data.empty:
            sorted_hl = half_life_data.sort_values("half_life_days", ascending=True)
            colors = [self.palette[i % len(self.palette)] for i in range(len(sorted_hl))]
            ax.barh(sorted_hl["factor_name"], sorted_hl["half_life_days"], color=colors)
            ax.axvline(x=21, color="gray", linestyle=":", alpha=0.5)
            ax.axvline(x=63, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Signal Half-Life (Days)", fontweight="bold")

        # Bottom-left: Cumulative spread
        ax = axes[1, 0]
        for i, (name, series) in enumerate(spread_data.items()):
            cum = series.cumsum()
            ax.plot(cum.index, cum.values, label=name,
                    color=self.palette[i % len(self.palette)], linewidth=1.2)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Cumulative Q5-Q1 Spread", fontweight="bold")
        ax.legend(loc="upper left", fontsize=8, ncol=2)

        # Bottom-right: Rolling Sharpe
        ax = axes[1, 1]
        for i, (name, series) in enumerate(sharpe_data.items()):
            ax.plot(series.index, series.values, label=name,
                    color=self.palette[i % len(self.palette)], linewidth=1.2)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Rolling Sharpe Ratio", fontweight="bold")
        ax.legend(loc="upper left", fontsize=8, ncol=2)

        fig.suptitle(
            "Factor Decay Dashboard — Signal Degradation Analysis",
            fontsize=16, fontweight="bold", y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if save:
            self._save(fig, "decay_dashboard_hero")
        return fig

    def plot_top_decile_overlap(
        self,
        overlap_data: dict[str, pd.Series],
        save: bool = True,
    ) -> plt.Figure:
        """Plot top-group overlap over time (auto-adapts title to data)."""
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, (name, series) in enumerate(overlap_data.items()):
            smoothed = series.rolling(window=21, min_periods=5).mean()
            ax.plot(smoothed.index, smoothed.values, label=name,
                    color=self.palette[i % len(self.palette)], linewidth=1.2)

        first_series = next(iter(overlap_data.values()), pd.Series(name=""))
        title_label = "Top-Quintile" if "quintile" in (first_series.name or "") else "Top-Decile"
        ax.set_title(f"{title_label} Overlap Over Time (21-Day Smoothed)", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Overlap Ratio")
        ax.set_ylim(0, 1)
        ax.legend(loc="lower left", framealpha=0.9, ncol=2)
        plt.tight_layout()

        if save:
            self._save(fig, "top_decile_overlap")
        return fig

    def plot_correlation_drift(
        self,
        corr_data: dict[str, pd.Series],
        save: bool = True,
        max_pairs: int = 5,
    ) -> plt.Figure:
        """Plot factor correlation drift over time (top N most volatile pairs)."""
        fig, ax = plt.subplots(figsize=self.figsize)

        # Select the pairs with the largest standard deviation (most interesting)
        pair_vol = {
            k: v.std() for k, v in corr_data.items() if len(v.dropna()) > 10
        }
        top_pairs = sorted(pair_vol, key=pair_vol.get, reverse=True)[:max_pairs]

        for i, pair in enumerate(top_pairs):
            series = corr_data[pair]
            label = pair.replace("_vs_", " vs ")
            ax.plot(series.index, series.values, label=label,
                    color=self.palette[i % len(self.palette)], linewidth=1.4)

        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Factor Correlation Drift (Top 5 Most Volatile Pairs)", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Rolling Rank Correlation")
        ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
        plt.tight_layout()

        if save:
            self._save(fig, "factor_correlation_drift")
        return fig

    def _save(self, fig: plt.Figure, filename: str) -> None:
        """Save figure to output directory."""
        path = self.output_dir / f"{filename}.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved chart: {path}")
