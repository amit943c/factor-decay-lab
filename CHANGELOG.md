# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-05-01

### Added
- Initial release of Factor Decay Lab.
- Factor library: momentum (3M, 12M), trend (MA200), mean reversion (5D reversal),
  volatility (realized), liquidity (dollar volume).
- Decay analysis: rolling IC, quantile spread, half-life estimation (autocorrelation,
  IC decay, spread decay methods).
- Stability metrics: rank persistence, top-decile/quintile overlap, signal churn,
  cross-factor correlation drift.
- Regime classification: bull/bear (SMA-200), high/low volatility (63D realized),
  crisis detection (drawdown threshold).
- Backtesting engine with no-lookahead validation, signal/trade date separation,
  configurable transaction costs, and turnover tracking.
- Decay warning system: rule-based diagnostics for IC collapse, Sharpe weakness,
  spread inversion, and rising churn.
- 13 publication-quality charts (matplotlib) and 7 exportable CSV tables.
- Streamlit dashboard with 6 pages (Overview, Decay, Stability, Regimes,
  Backtest, Reports).
- Markdown report generation: main findings, decay analysis — all with real
  numbers from pipeline output.
- CLI entry point (`main.py`) with `--quick`, `--skip-fetch`, `--dashboard`,
  `--theme`, and `--log-level` options.
- YAML-driven configuration (quick, default, extended profiles).
- Unit test suite covering forward returns, IC, half-life, rolling windows,
  rebalance calendar, and factor computation.
- Survivorship bias disclaimer prominently displayed in README, reports, and
  dashboard.
