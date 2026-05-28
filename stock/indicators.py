import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append technical indicators to the DataFrame and return a copy.

    Column names match the pandas-ta convention so downstream code is compatible:
      RSI_14, SMA_20, EMA_50,
      MACD_12_26_9, MACDs_12_26_9, MACDh_12_26_9,
      BBU_20_2.0, BBM_20_2.0, BBL_20_2.0
    """
    df = df.copy()
    close = df["Close"]

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # SMA(20)
    df["SMA_20"] = close.rolling(20).mean()

    # EMA(50)
    df["EMA_50"] = close.ewm(span=50, adjust=False).mean()

    # MACD(12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD_12_26_9"] = macd
    df["MACDs_12_26_9"] = macd_signal
    df["MACDh_12_26_9"] = macd - macd_signal

    # Bollinger Bands(20, 2σ)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BBM_20_2.0"] = sma20
    df["BBU_20_2.0"] = sma20 + 2 * std20
    df["BBL_20_2.0"] = sma20 - 2 * std20

    return df
