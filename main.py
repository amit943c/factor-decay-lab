"""Factor Decay Lab — Main pipeline entry point.

Usage:
    python main.py --config config/default.yaml
    python main.py --quick
    python main.py --config config/extended.yaml --skip-fetch
    python main.py --dashboard
"""

import sys
from pathlib import Path

import click
import pandas as pd

from src.utils.config import load_config
from src.utils.logging import setup_logging, get_logger


@click.command()
@click.option(
    "--config", "config_path",
    default="config/default.yaml",
    help="Path to YAML configuration file.",
)
@click.option("--quick", is_flag=True, help="Use quick config (small universe, fewer factors).")
@click.option("--skip-fetch", is_flag=True, help="Skip data fetching, use cached data only.")
@click.option("--export-only", is_flag=True, help="Skip analysis, regenerate charts/reports only.")
@click.option("--dashboard", is_flag=True, help="Launch Streamlit dashboard after pipeline.")
@click.option(
    "--theme", type=click.Choice(["light", "dark"]), default="light",
    help="Chart theme.",
)
@click.option(
    "--log-level", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    default="INFO", help="Logging level.",
)
def main(
    config_path: str,
    quick: bool,
    skip_fetch: bool,
    export_only: bool,
    dashboard: bool,
    theme: str,
    log_level: str,
) -> None:
    """Factor Decay Lab: Measure signal half-life and factor decay."""
    if quick:
        config_path = "config/quick.yaml"

    config = load_config(config_path)

    # Override theme
    if theme == "dark":
        config.setdefault("visualization", {})["dark_theme"] = True

    # Setup logging
    log_file = config.get("logging", {}).get("file", "outputs/factor_decay_lab.log")
    setup_logging(level=log_level, log_file=log_file)
    logger = get_logger(__name__)

    logger.info("=" * 70)
    logger.info("FACTOR DECAY LAB — Pipeline Start")
    logger.info(f"Config: {config_path}")
    logger.info("=" * 70)

    try:
        run_pipeline(config, skip_fetch=skip_fetch, export_only=export_only)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)

    if dashboard:
        import shutil
        import subprocess

        if shutil.which("streamlit") is None:
            logger.error(
                "Streamlit not found in PATH. Install it (`pip install streamlit`) "
                "or activate the virtual environment that contains it."
            )
            sys.exit(1)

        logger.info("Launching Streamlit dashboard...")
        subprocess.run(
            ["streamlit", "run", "app/dashboard.py", "--", "--config", config_path],
            check=True,
        )


def run_pipeline(
    config: dict,
    skip_fetch: bool = False,
    export_only: bool = False,
) -> None:
    """Execute the full analysis pipeline.

    Steps:
    1. Load config
    2. Fetch/cache data
    3. Compute factors
    4. Compute forward returns
    5. Run decay analysis
    6. Run backtests
    7. Generate charts
    8. Generate tables
    9. Generate reports
    """
    logger = get_logger(__name__)

    # --- Step 1: Data ---
    logger.info("[1/9] Loading universe and fetching data...")
    from src.data import DataFetcher, UniverseLoader, DataProcessor, ForwardReturnCalculator

    universe = UniverseLoader(config)
    fetcher = DataFetcher(config)
    processor = DataProcessor(config)

    tickers = universe.tickers
    benchmark_ticker = universe.benchmark
    all_tickers = list(set(tickers + [benchmark_ticker]))

    if not skip_fetch:
        prices = fetcher.fetch_prices(all_tickers, use_cache=True)
        ohlcv = fetcher.fetch_ohlcv(all_tickers, use_cache=True)
    else:
        prices = fetcher.fetch_prices(all_tickers, use_cache=True)
        ohlcv = fetcher.fetch_ohlcv(all_tickers, use_cache=True)

    prices = processor.clean_prices(prices)
    volumes = ohlcv.get("Volume")
    benchmark_prices = prices[benchmark_ticker] if benchmark_ticker in prices.columns else None

    # Available tickers after cleaning
    available_tickers = [t for t in tickers if t in prices.columns]
    stock_prices = prices[available_tickers]
    logger.info(f"Working universe: {len(available_tickers)} tickers")

    # --- Step 2: Compute Factors ---
    logger.info("[2/9] Computing factor scores...")
    from src.factors import FactorRegistry

    registry = FactorRegistry(config)
    stock_volumes = volumes[available_tickers] if volumes is not None else None
    factor_scores = registry.compute_all(stock_prices, stock_volumes)

    if not factor_scores:
        logger.error("No factors were computed. Check configuration.")
        return

    # --- Step 3: Forward Returns ---
    logger.info("[3/9] Computing forward returns...")
    fwd_calc = ForwardReturnCalculator(config)
    forward_returns = fwd_calc.compute(stock_prices)

    # --- Step 4: Decay Analysis ---
    logger.info("[4/9] Running decay analysis...")
    from src.decay import (
        ICAnalyzer, QuantileSpreadAnalyzer, HalfLifeEstimator, StabilityAnalyzer
    )

    ic_analyzer = ICAnalyzer(config)
    spread_analyzer = QuantileSpreadAnalyzer(config)
    half_life_estimator = HalfLifeEstimator(config)
    stability_analyzer = StabilityAnalyzer(config)

    # Storage for results
    ic_series_dict = {}
    rolling_ic_dict = {}
    ic_by_horizon_dict = {}
    ic_summaries = {}
    spread_dict = {}
    half_life_results = {}
    stability_summaries = {}
    churn_dict = {}
    overlap_dict = {}

    primary_horizon = config.get("forward_returns", {}).get("horizons", [21])[0]
    primary_fwd = forward_returns.get(primary_horizon)

    for factor_name, scores in factor_scores.items():
        logger.info(f"  Analyzing factor: {factor_name}")

        # IC analysis
        if primary_fwd is not None:
            ic_series = ic_analyzer.compute_ic_series(scores, primary_fwd)
            ic_series_dict[factor_name] = ic_series
            rolling_ic_dict[factor_name] = ic_analyzer.compute_rolling_ic(ic_series)
            ic_summaries[factor_name] = ic_analyzer.compute_ic_summary(ic_series)

        # IC by horizon
        ic_by_horizon = ic_analyzer.compute_ic_by_horizon(scores, forward_returns)
        ic_by_horizon_dict[factor_name] = ic_by_horizon

        # Quantile spread
        if primary_fwd is not None:
            q_rets = spread_analyzer.compute_quantile_returns(scores, primary_fwd)
            if not q_rets.empty:
                spread = spread_analyzer.compute_spread(q_rets)
                spread_dict[factor_name] = spread

        # Spread by horizon
        spread_by_horizon = spread_analyzer.compute_spread_by_horizon(
            scores, forward_returns
        )

        # Half-life estimation
        hl_results = half_life_estimator.estimate_all(
            factor_name, scores, ic_by_horizon, spread_by_horizon
        )
        half_life_results[factor_name] = hl_results

        # Stability
        stability_summaries[factor_name] = stability_analyzer.compute_stability_summary(scores)
        churn_dict[factor_name] = stability_analyzer.compute_signal_churn(scores)
        overlap_dict[factor_name] = stability_analyzer.compute_top_decile_overlap(scores)

    # --- Step 5: Regime Analysis ---
    logger.info("[5/9] Running regime analysis...")
    from src.regimes import RegimeClassifier

    regime_perf = {}
    if benchmark_prices is not None:
        regime_classifier = RegimeClassifier(config)
        regimes = regime_classifier.classify_all(benchmark_prices)

        for factor_name in factor_scores:
            if factor_name in ic_series_dict:
                spread_s = spread_dict.get(factor_name)
                regime_perf[factor_name] = regime_classifier.compute_regime_performance(
                    regimes, ic_series_dict[factor_name], spread_s
                )

    # --- Step 6: Backtesting ---
    logger.info("[6/9] Running backtests...")
    from src.backtest import BacktestEngine

    backtest_engine = BacktestEngine(config)
    benchmark_returns = benchmark_prices.pct_change().iloc[1:] if benchmark_prices is not None else None

    backtest_results = backtest_engine.run_all_factors(
        factor_scores, stock_prices, benchmark_returns
    )

    # --- Step 7: Decay Warnings ---
    logger.info("[7/9] Running decay diagnostics...")
    from src.decay import DecayWarningSystem

    warning_system = DecayWarningSystem(config)
    for factor_name in factor_scores:
        warning_system.run_diagnostics(
            factor_name=factor_name,
            ic_series=ic_series_dict.get(factor_name),
            rolling_sharpe=backtest_results[factor_name].rolling_sharpe if factor_name in backtest_results else None,
            spread_series=spread_dict.get(factor_name),
            churn_series=churn_dict.get(factor_name),
            persistence_series=overlap_dict.get(factor_name),
        )

    warnings_df = warning_system.get_summary()

    # --- Step 8: Generate Charts ---
    logger.info("[8/9] Generating charts...")
    from src.visualization import ChartGenerator

    charts = ChartGenerator(config)

    # Rolling IC chart
    if rolling_ic_dict:
        charts.plot_rolling_ic(rolling_ic_dict)

    # IC decay curves
    if ic_by_horizon_dict:
        charts.plot_ic_decay_curve(ic_by_horizon_dict)

    # Half-life bar chart — prefer autocorrelation method (highest R², most stable)
    hl_rows = []
    for name, results in half_life_results.items():
        if results:
            autocorr_result = next(
                (r for r in results if r.method == "autocorrelation"), None
            )
            if autocorr_result and not pd.isna(autocorr_result.half_life_days):
                hl_rows.append({
                    "factor_name": name,
                    "half_life_days": autocorr_result.half_life_days,
                    "confidence": autocorr_result.confidence,
                })
            else:
                consensus, conf = half_life_estimator.get_consensus_half_life(results)
                if not pd.isna(consensus):
                    hl_rows.append({
                        "factor_name": name,
                        "half_life_days": consensus,
                        "confidence": conf,
                    })
    hl_df = pd.DataFrame(hl_rows)
    if not hl_df.empty:
        charts.plot_half_life_bar(hl_df)

    # Rolling Sharpe
    sharpe_data = {
        name: r.rolling_sharpe
        for name, r in backtest_results.items()
        if len(r.rolling_sharpe) > 0
    }
    if sharpe_data:
        charts.plot_rolling_sharpe(sharpe_data)

    # Cumulative spread
    if spread_dict:
        charts.plot_cumulative_spread(spread_dict)

    # Equity curves
    equity_data = {
        name: r.equity_curve
        for name, r in backtest_results.items()
        if len(r.equity_curve) > 0
    }
    if equity_data:
        benchmark_equity = None
        if benchmark_returns is not None:
            benchmark_equity = (1 + benchmark_returns).cumprod()
        charts.plot_equity_curves(equity_data, benchmark_equity)

    # Drawdowns
    dd_data = {
        name: r.drawdown
        for name, r in backtest_results.items()
        if len(r.drawdown) > 0
    }
    if dd_data:
        charts.plot_drawdowns(dd_data)

    # Regime chart
    if regime_perf:
        charts.plot_regime_performance(regime_perf)

    # Signal churn
    if churn_dict:
        charts.plot_signal_churn(churn_dict)

    # Top-decile overlap
    if overlap_dict:
        charts.plot_top_decile_overlap(overlap_dict)

    # Turnover vs return
    turnover_map = {
        name: r.metrics.get("avg_turnover", 0)
        for name, r in backtest_results.items()
        if r.metrics
    }
    return_map = {
        name: r.metrics.get("cagr", 0)
        for name, r in backtest_results.items()
        if r.metrics
    }
    if turnover_map and return_map:
        charts.plot_turnover_vs_return(turnover_map, return_map)

    # Hero dashboard chart
    if ic_series_dict and spread_dict and sharpe_data:
        charts.plot_decay_dashboard(ic_series_dict, hl_df, spread_dict, sharpe_data)

    # Correlation drift
    corr_drift = stability_analyzer.compute_factor_correlation_drift(factor_scores)
    if corr_drift:
        charts.plot_correlation_drift(corr_drift)

    # --- Step 9: Generate Tables & Reports ---
    logger.info("[9/9] Generating tables and reports...")
    from src.reporting import ReportGenerator, TableGenerator

    tables = TableGenerator(config)
    reports = ReportGenerator(config)

    # Tables
    hl_table = tables.generate_half_life_table(half_life_results)
    ic_table = tables.generate_ic_summary_table(ic_summaries)
    stability_table = tables.generate_stability_table(stability_summaries)

    backtest_metrics = {
        name: r.metrics for name, r in backtest_results.items() if r.metrics
    }
    bt_table = tables.generate_backtest_summary_table(backtest_metrics)
    regime_table_df = tables.generate_regime_table(regime_perf)
    tables.generate_decay_warnings_table(warnings_df)
    tables.generate_transaction_cost_table(backtest_metrics)

    # Reports
    reports.generate_main_findings(hl_table, ic_table, bt_table, warnings_df)
    reports.generate_factor_decay_report(hl_table, ic_by_horizon_dict, stability_table)
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Charts saved to: {config.get('output', {}).get('charts_dir')}")
    logger.info(f"Tables saved to: {config.get('output', {}).get('tables_dir')}")
    logger.info(f"Reports saved to: {config.get('output', {}).get('reports_dir')}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
