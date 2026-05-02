"""General utility functions."""

from typing import Any

import numpy as np
import pandas as pd


def winsorize(
    series: pd.Series,
    limits: tuple[float, float] = (0.01, 0.99),
) -> pd.Series:
    """Winsorize a series by clipping at quantile boundaries.

    Args:
        series: Input series.
        limits: Lower and upper quantile thresholds.

    Returns:
        Winsorized series.
    """
    lower = series.quantile(limits[0])
    upper = series.quantile(limits[1])
    return series.clip(lower=lower, upper=upper)


def zscore_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score normalization (row-wise).

    Args:
        df: DataFrame with dates as index, tickers as columns.

    Returns:
        Z-score normalized DataFrame.
    """
    row_mean = df.mean(axis=1)
    row_std = df.std(axis=1)
    row_std = row_std.replace(0, np.nan)
    return df.sub(row_mean, axis=0).div(row_std, axis=0)


def percentile_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank normalization (row-wise).

    Args:
        df: DataFrame with dates as index, tickers as columns.

    Returns:
        Percentile-ranked DataFrame (values in [0, 1]).
    """
    return df.rank(axis=1, pct=True)


def align_dataframes(
    *dfs: pd.DataFrame,
    how: str = "inner",
) -> tuple[pd.DataFrame, ...]:
    """Align multiple DataFrames on common index and columns.

    Args:
        *dfs: DataFrames to align.
        how: Join method ('inner' or 'outer').

    Returns:
        Tuple of aligned DataFrames.
    """
    if len(dfs) < 2:
        return dfs

    common_index = dfs[0].index
    common_columns = dfs[0].columns

    for df in dfs[1:]:
        if how == "inner":
            common_index = common_index.intersection(df.index)
            common_columns = common_columns.intersection(df.columns)
        else:
            common_index = common_index.union(df.index)
            common_columns = common_columns.union(df.columns)

    common_index = common_index.sort_values()
    common_columns = common_columns.sort_values()

    return tuple(
        df.reindex(index=common_index, columns=common_columns) for df in dfs
    )


def compute_drawdown(returns: pd.Series) -> pd.Series:
    """Compute drawdown series from returns.

    Args:
        returns: Series of period returns.

    Returns:
        Drawdown series (negative values indicate drawdown depth).
    """
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown


def annualize_returns(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize a series of periodic returns.

    Args:
        returns: Series of period returns.
        periods_per_year: Number of periods in a year.

    Returns:
        Annualized return (CAGR).
    """
    total_return = (1 + returns).prod()
    n_periods = len(returns)
    if n_periods == 0:
        return 0.0
    years = n_periods / periods_per_year
    return float(total_return ** (1 / years) - 1)


def annualize_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize volatility from periodic returns.

    Args:
        returns: Series of period returns.
        periods_per_year: Number of periods in a year.

    Returns:
        Annualized volatility.
    """
    return float(returns.std() * np.sqrt(periods_per_year))
