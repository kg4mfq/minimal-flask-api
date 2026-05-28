import pandas as pd


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'Signal' column (BUY / SELL / HOLD) using a 3-layer priority scheme.

    Priority (highest wins):
      Layer 3 (strongest): MACD line crosses signal line
      Layer 2           : SMA(20) / EMA(50) golden/death cross
      Layer 1 (weakest) : RSI extreme (< 30 oversold, > 70 overbought)
    """
    df = df.copy()
    df["Signal"] = "HOLD"

    # Layer 1 — RSI extremes
    if "RSI_14" in df.columns:
        df.loc[df["RSI_14"] < 30, "Signal"] = "BUY"
        df.loc[df["RSI_14"] > 70, "Signal"] = "SELL"

    # Layer 2 — SMA(20) / EMA(50) crossover
    if "SMA_20" in df.columns and "EMA_50" in df.columns:
        golden_cross = (df["SMA_20"] > df["EMA_50"]) & (
            df["SMA_20"].shift(1) <= df["EMA_50"].shift(1)
        )
        death_cross = (df["SMA_20"] < df["EMA_50"]) & (
            df["SMA_20"].shift(1) >= df["EMA_50"].shift(1)
        )
        df.loc[golden_cross, "Signal"] = "BUY"
        df.loc[death_cross, "Signal"] = "SELL"

    # Layer 3 — MACD line crosses signal line (not histogram)
    if "MACD_12_26_9" in df.columns and "MACDs_12_26_9" in df.columns:
        macd_buy = (df["MACD_12_26_9"] > df["MACDs_12_26_9"]) & (
            df["MACD_12_26_9"].shift(1) <= df["MACDs_12_26_9"].shift(1)
        )
        macd_sell = (df["MACD_12_26_9"] < df["MACDs_12_26_9"]) & (
            df["MACD_12_26_9"].shift(1) >= df["MACDs_12_26_9"].shift(1)
        )
        df.loc[macd_buy, "Signal"] = "BUY"
        df.loc[macd_sell, "Signal"] = "SELL"

    return df
