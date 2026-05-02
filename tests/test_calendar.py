"""Tests for rebalance calendar."""

import pandas as pd
import pytest

from src.data.calendar import RebalanceCalendar


@pytest.fixture
def trading_dates():
    """Generate a year of business dates."""
    return pd.bdate_range("2020-01-01", "2020-12-31")


class TestRebalanceCalendar:
    def test_monthly_frequency(self, trading_dates):
        """Monthly rebalance should produce ~12 dates per year."""
        config = {"portfolio": {"rebalance_frequency": "monthly"}}
        calendar = RebalanceCalendar(config)
        dates = calendar.get_rebalance_dates(trading_dates)

        assert 11 <= len(dates) <= 13

    def test_weekly_frequency(self, trading_dates):
        """Weekly rebalance should produce ~52 dates per year."""
        config = {"portfolio": {"rebalance_frequency": "weekly"}}
        calendar = RebalanceCalendar(config)
        dates = calendar.get_rebalance_dates(trading_dates)

        assert 48 <= len(dates) <= 53

    def test_rebalance_dates_within_range(self, trading_dates):
        """All rebalance dates should be valid trading dates."""
        config = {"portfolio": {"rebalance_frequency": "monthly"}}
        calendar = RebalanceCalendar(config)
        dates = calendar.get_rebalance_dates(trading_dates)

        for date in dates:
            assert date in trading_dates

    def test_signal_trade_date_separation(self, trading_dates):
        """Trade date should always be after signal date."""
        config = {"portfolio": {"rebalance_frequency": "monthly"}}
        calendar = RebalanceCalendar(config)
        pairs = calendar.get_signal_and_trade_dates(trading_dates)

        assert len(pairs) > 0
        for _, row in pairs.iterrows():
            assert row["trade_date"] > row["signal_date"]

    def test_no_lookahead_in_calendar(self, trading_dates):
        """Trade date must be strictly after signal date (no same-day execution)."""
        config = {"portfolio": {"rebalance_frequency": "weekly"}}
        calendar = RebalanceCalendar(config)
        pairs = calendar.get_signal_and_trade_dates(trading_dates)

        for _, row in pairs.iterrows():
            diff = (row["trade_date"] - row["signal_date"]).days
            assert diff >= 1, "Trade must happen after signal day"
