import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from stock.data import fetch_ohlcv
from stock.indicators import add_indicators
from stock.signals import generate_signals


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_ohlcv(n=100, close_values=None):
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    if close_values is None:
        close_values = np.linspace(100, 150, n)
    return pd.DataFrame(
        {
            "Open": close_values * 0.99,
            "High": close_values * 1.02,
            "Low": close_values * 0.97,
            "Close": close_values,
            "Volume": np.random.randint(1_000_000, 5_000_000, n),
        },
        index=dates,
    )


# ── data.py ───────────────────────────────────────────────────────────────────

def test_fetch_ohlcv_returns_dataframe():
    df = _make_ohlcv()
    mock_download = pd.DataFrame(
        {
            ("Open", "AAPL"): df["Open"],
            ("High", "AAPL"): df["High"],
            ("Low", "AAPL"): df["Low"],
            ("Close", "AAPL"): df["Close"],
            ("Volume", "AAPL"): df["Volume"],
        },
        index=df.index,
    )

    with patch("stock.data.yf.download", return_value=mock_download):
        result = fetch_ohlcv("AAPL", period="1y")

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(result) == 100


def test_fetch_ohlcv_raises_on_empty():
    with patch("stock.data.yf.download", return_value=pd.DataFrame()):
        with pytest.raises(ValueError, match="No data returned"):
            fetch_ohlcv("INVALID_XYZ")


def test_fetch_ohlcv_handles_single_level_columns():
    df = _make_ohlcv()
    with patch("stock.data.yf.download", return_value=df):
        result = fetch_ohlcv("AAPL")

    assert not isinstance(result.columns, pd.MultiIndex)
    assert "Close" in result.columns


# ── indicators.py ─────────────────────────────────────────────────────────────

def test_add_indicators_adds_expected_columns():
    df = _make_ohlcv(n=100)
    result = add_indicators(df)
    assert "RSI_14" in result.columns
    assert "SMA_20" in result.columns
    assert "EMA_50" in result.columns
    assert "MACD_12_26_9" in result.columns
    assert "MACDs_12_26_9" in result.columns


def test_add_indicators_does_not_mutate_input():
    df = _make_ohlcv(n=100)
    original_cols = list(df.columns)
    add_indicators(df)
    assert list(df.columns) == original_cols


# ── signals.py ────────────────────────────────────────────────────────────────

def test_signals_default_hold():
    df = _make_ohlcv(n=100)
    df = add_indicators(df)
    # Set RSI to neutral range so no RSI signals fire
    df["RSI_14"] = 50.0
    # Set SMA/EMA equal so no crossover fires
    df["SMA_20"] = df["Close"]
    df["EMA_50"] = df["Close"]
    # Set MACD equal to signal so no MACD signal fires
    df["MACD_12_26_9"] = 0.0
    df["MACDs_12_26_9"] = 0.0

    result = generate_signals(df)
    assert (result["Signal"] == "HOLD").all()


def test_rsi_buy_signal():
    df = _make_ohlcv(n=60)
    df = add_indicators(df)
    df["RSI_14"] = 50.0
    df["SMA_20"] = df["Close"]
    df["EMA_50"] = df["Close"]
    df["MACD_12_26_9"] = 0.0
    df["MACDs_12_26_9"] = 0.0
    # Force oversold on one row
    df.iloc[30, df.columns.get_loc("RSI_14")] = 25.0

    result = generate_signals(df)
    assert result["Signal"].iloc[30] == "BUY"


def test_rsi_sell_signal():
    df = _make_ohlcv(n=60)
    df = add_indicators(df)
    df["RSI_14"] = 50.0
    df["SMA_20"] = df["Close"]
    df["EMA_50"] = df["Close"]
    df["MACD_12_26_9"] = 0.0
    df["MACDs_12_26_9"] = 0.0
    # Force overbought on one row
    df.iloc[40, df.columns.get_loc("RSI_14")] = 80.0

    result = generate_signals(df)
    assert result["Signal"].iloc[40] == "SELL"


def test_crossover_overrides_rsi():
    """A golden cross day that also has RSI < 30 should result in BUY (crossover wins)."""
    df = _make_ohlcv(n=60)
    df = add_indicators(df)
    df["RSI_14"] = 50.0
    df["SMA_20"] = 100.0
    df["EMA_50"] = 100.0
    df["MACD_12_26_9"] = 0.0
    df["MACDs_12_26_9"] = 0.0

    # Simulate death cross at row 30: previous row SMA >= EMA, current row SMA < EMA
    df.iloc[29, df.columns.get_loc("SMA_20")] = 101.0  # SMA was above EMA
    df.iloc[30, df.columns.get_loc("SMA_20")] = 99.0   # SMA crosses below — death cross
    df.iloc[29, df.columns.get_loc("EMA_50")] = 100.0
    df.iloc[30, df.columns.get_loc("EMA_50")] = 100.0
    df.iloc[30, df.columns.get_loc("RSI_14")] = 25.0   # RSI says BUY but crossover wins

    result = generate_signals(df)
    # Death cross (layer 2) overrides RSI BUY (layer 1) → SELL
    assert result["Signal"].iloc[30] == "SELL"


def test_generate_signals_does_not_mutate_input():
    df = _make_ohlcv(n=60)
    df = add_indicators(df)
    original_cols = list(df.columns)
    generate_signals(df)
    assert list(df.columns) == original_cols
