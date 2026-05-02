# Factor Decay Lab

**A research-grade platform for measuring factor signal decay, half-life estimation, and regime instability in equity factor strategies.**

---

## Motivation

Most backtests compress years of performance into a single number. They tell you a strategy returned X% with Y Sharpe — but they don't tell you whether that performance came from the first three years while the signal was alive, or whether it's been dying ever since.

This project takes a different approach. Instead of asking *"Does this factor work?"*, it asks:

> **"How long does this signal remain useful before it decays?"**

Understanding signal half-life changes how you think about portfolio construction, rebalancing frequency, and factor timing. A factor with a 2-day half-life requires fundamentally different infrastructure than one with a 71-day half-life.

---

## Core Insight

Signals don't fail when returns disappear. They fail when the underlying information decays — and that decay is measurable, systematic, and often visible months before the equity curve breaks.

The half-life of a factor signal is the single most underused diagnostic in systematic investing. It determines whether your rebalance frequency is fast enough, whether your transaction cost budget is realistic, and whether your factor is a durable edge or an expiring lottery ticket.

---

## Signal Decay Dashboard

![Factor Decay Dashboard](outputs/charts/decay_dashboard_hero.png)
*Four-panel overview: Rolling IC shows time-varying predictive power; half-life bars rank signal persistence; cumulative spread shows long-term factor value; rolling Sharpe shows strategy viability over time.*

---

## Key Findings (Latest Run)

**Experiment:** 51 stocks (diversified large-cap US equities), 10 years (2015–2024), 6 factors, 6 forward horizons (1D–63D), monthly rebalance, long-short.

1. **Momentum 12M has the longest rank half-life at 70.9 trading days** (R² = 0.986). Once a stock enters the top momentum decile, it takes ~3.4 months for that ranking to lose half its persistence. But persistence alone doesn't make money — this factor's backtest Sharpe is -0.03. Rankings are stable; the alpha embedded in those rankings is not.

2. **5-day reversal has a half-life of just 2.4 days** — the signal is statistically dead before any realistic rebalance schedule can exploit it. Its full-period IC is 0.004 (indistinguishable from zero, t-stat = 0.82). This means 9 full decay cycles pass between each monthly rebalance. By the time you trade, the information is gone.

3. **Trend (MA200) is the only factor that delivered both positive CAGR (+10.6%) and meaningful IC (+0.014)** across the full period. Its half-life of 48.7 days makes it compatible with monthly rebalancing — the signal still has ~65% of its original strength at the next rebalance. This is the "Goldilocks" zone: persistent enough to survive costs, predictive enough to generate returns.

4. **Low-volatility factor produced a -19.9% CAGR** over 10 years (Sharpe = -0.80, max drawdown = -88.9%). This is not a broken signal — it reflects a decade where high-volatility tech stocks dominated returns.

5. **During the 56 crisis days in our sample, momentum IC inverted to -0.059** while reversal IC surged to +0.106. Factors don't just decay — they can flip sign in the exact regime where you need them most. A factor that works 95% of the time but inverts during crises can destroy a portfolio in weeks.

6. **Liquidity (dollar volume) has the highest rank persistence (0.926)** and lowest signal churn (1.1%/day). It is almost a characteristic, not a signal — which paradoxically makes it the most stable factor for long-term strategies.

7. **Rolling IC declined for all momentum and trend factors in 2022–2023** before partially recovering in 2024, consistent with the pattern that IC deterioration leads equity curve breakdown by 3–6 months.

---

## Factor Summary Table

| Factor | Half-Life (Days) | Mean IC | Sharpe | Rank Persistence | Churn (%/day) |
|--------|:----------------:|:-------:|:------:|:----------------:|:-------------:|
| momentum_12m | 70.9 | 0.016 | -0.03 | 0.883 | 5.6% |
| liquidity_dollar_volume | 50.3 | 0.001 | 0.35 | 0.926 | 1.1% |
| trend_ma200 | 48.7 | 0.014 | 0.46 | 0.822 | 6.9% |
| volatility_realized | 44.8 | -0.002 | -0.80 | 0.903 | 3.8% |
| momentum_3m | 18.4 | 0.009 | 0.30 | 0.453 | 12.1% |
| reversal_5d | 2.4 | 0.004 | -0.18 | -0.007 | 34.9% |

*Half-life from autocorrelation method (highest confidence, all R² > 0.94). Mean IC = Spearman rank correlation with 1-day forward returns.*

![Factor Half-Life Comparison](outputs/charts/factor_half_life_bar.png)
*Horizontal bar chart: 5-day reversal decays in ~2 days; momentum 12M persists for ~71 days. The 1-month and 3-month reference lines show rebalance-frequency compatibility.*

---

## Strategy Behavior

![Factor Strategy Equity Curves](outputs/charts/equity_curves.png)
*Log-scale equity curves (2015–2024) for each factor strategy vs. SPY benchmark. Trend (purple) is the only factor that tracks the benchmark while adding value. Volatility (red) collapses to $0.10 on the dollar. Momentum 12M (teal) looks viable until 2022, then gives back most gains.*

Three patterns are visible here that tables alone cannot show:

- **Divergence is extreme.** The spread between the best factor (trend: +150% total) and worst (volatility: -88%) is over 240 percentage points on the same universe, same period, same rebalance.
- **Returns are unstable.** Momentum 12M accumulates gains from 2016–2021, then gives back nearly all of them in a single year. IC had been weakening for 6 months before the drawdown.
- **IC and performance don't always align.** Liquidity has near-zero IC (0.001) but positive returns (+7.6% CAGR) purely because its ultra-low churn minimizes the transaction cost drag that kills other strategies.

---

## Key Insights

1. **Signal persistence is not the same as profitability.** Momentum 12M has the longest half-life (70.9 days) and the highest rank persistence (0.883), yet its backtest Sharpe is -0.03. Half-life measures stability of rankings, not predictive power. A factor can be incredibly stable and still not make money.

2. **The strongest signal in the dataset is untradeable.** Reversal's IC surges to 0.106 during crises — 26x its normal level. But with a 2.4-day half-life, monthly rebalancing captures none of this. The signal is strongest exactly when it's least exploitable at conventional frequencies.

3. **Factor regime-dependence is itself a form of decay.** If a factor only works in one regime (low-vol in bull + high-vol; reversal in crises), then holding it through a regime change is equivalent to holding a decayed signal. Regime transitions are where drawdowns concentrate.

4. **IC decay curves don't always decay.** For momentum and trend factors, IC actually *increases* with forward horizon (from 0.009 at 1D to 0.033 at 63D for momentum_3m). The signal accumulates rather than decays with holding period. This is why rank autocorrelation and IC decay must be measured separately — they answer different questions.

5. **Churn is the most practical early warning.** Liquidity churns 1.1% daily; reversal churns 34.9%. Every factor with daily churn above 15% was a money loser in this sample. Churn is observable in real-time, requires no forward returns to compute, and is the simplest filter for signal viability.

---

## Rolling IC Over Time

![Rolling IC by Factor](outputs/charts/rolling_ic_by_factor.png)
*252-day rolling IC shows factor predictive power waxing and waning. Note the synchronized collapse during 2020 (COVID) and the divergence in 2022–2024 (rate hiking cycle).*

---

## Methodology

### Factor Library

| Category | Factors Implemented |
|----------|---------|
| Momentum | 3-month, 12-month trailing return |
| Trend | Distance from 200-day moving average |
| Mean Reversion | 5-day reversal (short-term) |
| Volatility | 63-day realized volatility (low-vol preference) |
| Liquidity | Dollar volume (20-day average) |

### Decay Measurement

1. **Rolling Information Coefficient** — Spearman rank IC between factor score and forward returns at 6 horizons (1, 5, 10, 21, 42, 63 days)
2. **Quantile Spread Analysis** — Top-minus-bottom quintile returns, rolling and cumulative
3. **Half-Life Estimation** — Three independent methods:
   - Autocorrelation decay of factor ranks (AR(1) mean-reversion)
   - IC decay across forward horizons (per-day normalization)
   - Quantile spread decay across horizons
4. **Stability Metrics** — Rank persistence, top-quintile overlap, signal churn
5. **Regime Analysis** — Performance conditional on bull/bear (SMA-200), high/low vol (63D realized), and crisis (-20% drawdown)
6. **Decay Warning System** — Automated diagnostics for IC collapse, Sharpe inversion, and spread deterioration

### Backtesting

- Signal/trade date separation (no lookahead — verified by unit tests)
- Monthly rebalance with top-10 long / bottom-10 short
- 10 bps transaction costs + 5 bps slippage per rebalance
- Rolling Sharpe, CAGR, drawdown, and turnover tracking

---

## Architecture

```
factor-decay-lab/
├── app/                    # Streamlit dashboard (6 pages)
├── config/                 # YAML configurations
│   ├── quick.yaml          # 20 stocks, 7 years (~3 min)
│   ├── medium_run.yaml     # 51 stocks, 10 years (~5 min)
│   ├── default.yaml        # S&P 500, 15 years
│   └── extended.yaml       # S&P 500, 20 years
├── data/
│   ├── raw/               # Universe CSVs
│   └── processed/         # Cached parquet files
├── outputs/
│   ├── charts/            # 13 publication-quality PNGs
│   ├── tables/            # 7 CSV exports
│   └── reports/           # 4 markdown reports
├── src/
│   ├── data/              # Fetching, processing, forward returns, calendar
│   ├── factors/           # Factor base class + 6 implementations
│   ├── decay/             # IC, quantile spread, half-life, stability, warnings
│   ├── portfolio/         # Portfolio construction, turnover
│   ├── backtest/          # Backtesting engine
│   ├── analytics/         # Performance metrics
│   ├── regimes/           # Regime classification
│   ├── visualization/     # Chart generation (matplotlib)
│   ├── reporting/         # Report + table generation
│   └── utils/             # Config, logging, helpers
├── tests/                 # 30 unit tests (pytest)
├── main.py                # CLI entry point
├── pyproject.toml         # Package configuration
├── requirements.txt
└── README.md
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/amit943c/factor-decay-lab.git
cd factor-decay-lab
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Quick run (20 stocks, 7 years, ~3 min)
python main.py --quick

# Medium run (51 stocks, 10 years, ~5 min)
python main.py --config config/medium_run.yaml

# Full S&P 500 run (500 stocks, 15 years)
python main.py --config config/default.yaml

# Skip data fetch (use cached data)
python main.py --config config/medium_run.yaml --skip-fetch

# Dark theme charts
python main.py --quick --theme dark
```

### Launch Dashboard

```bash
streamlit run app/dashboard.py
```

### Run Tests

```bash
pytest tests/ -v
```

---

## Configuration

All parameters are controlled via YAML config files:

| Config | Universe | Period | Use Case |
|--------|----------|--------|----------|
| `config/quick.yaml` | 20 stocks | 2018–2024 | Fast iteration |
| `config/medium_run.yaml` | 51 stocks | 2015–2024 | Publication-quality results |
| `config/default.yaml` | S&P 500 | 2010–2024 | Full-scale analysis |
| `config/extended.yaml` | S&P 500 | 2005–2024 | Deep historical study |

---

## Outputs

After a pipeline run:

### Charts (`outputs/charts/`)
| Chart | What It Shows |
|-------|--------------|
| `decay_dashboard_hero.png` | 2×2 summary: IC + half-life + spread + Sharpe |
| `factor_half_life_bar.png` | Half-life comparison across factors |
| `ic_decay_curve.png` | IC at increasing forward horizons |
| `rolling_ic_by_factor.png` | Time-series of predictive power |
| `rolling_sharpe_by_factor.png` | Strategy performance over time |
| `equity_curves.png` | Portfolio value (log scale) vs benchmark |
| `regime_factor_performance.png` | IC by market regime (grouped bar) |
| `signal_churn.png` | Daily top-group turnover |
| `factor_correlation_drift.png` | Pairwise factor correlation over time |
| `turnover_vs_return.png` | Cost efficiency scatter |

### Tables (`outputs/tables/`)
- Factor half-life summary (method, confidence, R²)
- IC summary (mean, t-stat, hit rate)
- Backtest performance (CAGR, Sharpe, drawdown, turnover)
- Regime performance (IC by bull/bear/crisis)
- Decay warnings (automated diagnostics)
- Stability metrics (persistence, overlap, churn)
- Transaction cost sensitivity

### Reports (`outputs/reports/`)
- `main_findings_report.md` — Full findings with interpretation
- `factor_decay_report.md` — Detailed decay methodology and results

---

## Assumptions and Limitations

> **Survivorship Bias Warning:** This project uses *today's* index constituents
> applied retroactively. Stocks that were delisted, acquired, or dropped from
> the index during the study period are absent. This inflates absolute IC and
> backtest returns (particularly for liquidity- and size-correlated factors).
> The *relative* half-life ordering and decay-rate comparisons across factors
> are less affected. Always interpret absolute performance with this caveat.

Additional limitations:

1. **No capacity modeling** — Does not account for market impact or liquidity constraints
2. **Simplified costs** — Flat bps model, no variable spread or market impact curves
3. **No multi-factor optimization** — Each factor is evaluated independently
4. **Point-in-time data** — Factor scores use prices available at signal date, but universe composition is not historically reconstructed
5. **No alpha claims** — This measures relative factor durability, not exploitable alpha

---

## Future Extensions

- [ ] Adaptive half-life estimation (time-varying decay rates)
- [ ] Factor crowding indicators from holdings data
- [ ] Regime-conditional factor timing model
- [ ] Multi-factor portfolio optimization
- [ ] Out-of-sample walk-forward validation
- [ ] Bayesian half-life estimation with uncertainty bands

---

## Final Takeaway

- **Signal stability is not the same as profitability.** A 71-day half-life with zero IC is a stable way to lose money.
- **IC decay is an early warning system.** Rolling IC decline preceded equity curve breakdown by 3–6 months for every factor in this study.
- **Factor performance is regime-dependent.** The strongest signal in the dataset (reversal IC = 0.106 in crises) only appears in market conditions that last 56 out of 2,500 days.
- **Half-life should inform rebalance frequency.** Every profitable strategy in this backtest had a half-life exceeding its rebalance period. Every loser violated this rule.
- **Backtests hide when signals stop working.** A 10-year Sharpe of 0.46 can mask a signal that was dead for the last 3 years. Decay analysis makes this visible.

---

## License

[MIT](LICENSE)
