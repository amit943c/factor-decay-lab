"""Universe management: load ticker lists from various sources."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

SP500_FALLBACK_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "BRK-B", "JPM",
    "JNJ", "V", "PG", "XOM", "UNH", "HD", "MA", "BAC", "PFE", "ABBV",
    "COST", "DIS", "CSCO", "MRK", "INTC", "WMT", "VZ", "ADBE", "CRM",
    "CMCSA", "NKE", "TMO", "ABT", "ACN", "AVGO", "LLY", "PEP", "KO",
    "DHR", "MCD", "WFC", "TXN", "QCOM", "NEE", "BMY", "PM", "UNP",
    "RTX", "LOW", "HON", "AMGN", "IBM", "SBUX", "CAT", "GS", "BLK",
    "AMAT", "DE", "GILD", "AXP", "MDLZ", "ADI", "ISRG", "REGN", "MMC",
    "CVS", "SCHW", "TMUS", "SYK", "ZTS", "BKNG", "MO", "ADP", "CI",
    "CB", "TJX", "LRCX", "SO", "DUK", "CL", "ICE", "CME", "EOG",
    "SHW", "FIS", "NOC", "BDX", "FISV", "ITW", "HUM", "GD", "NSC",
    "APD", "ATVI", "PNC", "TGT", "EMR", "EL", "F", "GM", "USB",
]


class UniverseLoader:
    """Load and manage the investment universe."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._tickers: list[str] | None = None

    @property
    def tickers(self) -> list[str]:
        """Get the universe ticker list."""
        if self._tickers is None:
            self._tickers = self._load_tickers()
        return self._tickers

    @property
    def benchmark(self) -> str:
        """Get the benchmark ticker."""
        return self.config.get("universe", {}).get("benchmark", "SPY")

    def _load_tickers(self) -> list[str]:
        """Load tickers based on configuration source."""
        source = self.config.get("universe", {}).get("source", "sp500")

        if source == "custom":
            tickers = self.config.get("universe", {}).get("custom_tickers", [])
            if not tickers:
                logger.warning("Custom universe is empty, falling back to SP500")
                return self._load_sp500()
            logger.info(f"Loaded custom universe with {len(tickers)} tickers")
            return tickers
        else:
            return self._load_sp500()

    def _load_sp500(self) -> list[str]:
        """Load S&P 500 tickers from CSV or fallback list."""
        csv_path = self.config.get("universe", {}).get(
            "sp500_csv", "data/raw/sp500_tickers.csv"
        )
        csv_path = Path(csv_path)

        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                col = df.columns[0]
                tickers = df[col].dropna().astype(str).tolist()
                logger.info(f"Loaded {len(tickers)} tickers from {csv_path}")
                return tickers
            except Exception as e:
                logger.warning(f"Failed to read {csv_path}: {e}. Using fallback.")

        logger.info(f"Using fallback SP500 list ({len(SP500_FALLBACK_TICKERS)} tickers)")
        return SP500_FALLBACK_TICKERS
