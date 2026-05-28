import pandas as pd
import yfinance as yf


def fetch_ohlcv(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance for a single ticker.

    Returns a clean DataFrame with single-level column names.
    Raises ValueError if the symbol is invalid or no data is returned.
    """
    raw = yf.download(
        tickers=symbol,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
    )

    if raw.empty:
        raise ValueError(f"No data returned for symbol '{symbol}'. Check the ticker and try again.")

    # yfinance ≥0.2 returns MultiIndex columns for single-ticker downloads
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    data = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    data = data.ffill()
    return data
