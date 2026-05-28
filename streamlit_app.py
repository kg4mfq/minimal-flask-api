import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stock.data import fetch_ohlcv
from stock.indicators import add_indicators
from stock.signals import generate_signals

st.set_page_config(page_title="Stock Charting & Signal Generator", layout="wide")
st.title("📈 Free Stock Charting & Signal Generator")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    symbol = st.text_input("Stock Symbol", value="AAPL").strip().upper()
    timeframe = st.selectbox(
        "Timeframe",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=3,
    )
    show_bbands = st.checkbox("Bollinger Bands", value=True)
    show_raw = st.checkbox("Show raw data", value=False)

if not symbol:
    st.info("Enter a stock symbol in the sidebar to get started.")
    st.stop()


@st.cache_data(ttl=300)
def load_data(sym: str, period: str):
    df = fetch_ohlcv(sym, period=period)
    df = add_indicators(df)
    df = generate_signals(df)
    return df


try:
    data = load_data(symbol, timeframe)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

# ── Build chart ───────────────────────────────────────────────────────────────
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    subplot_titles=(f"{symbol} Price & Signals", "MACD", "RSI"),
    row_heights=[0.6, 0.2, 0.2],
)

# Panel 1 — candlestick
fig.add_trace(
    go.Candlestick(
        x=data.index,
        open=data["Open"],
        high=data["High"],
        low=data["Low"],
        close=data["Close"],
        name="Price",
        increasing_line_color="green",
        decreasing_line_color="red",
    ),
    row=1,
    col=1,
)

# Moving averages
if "SMA_20" in data.columns:
    fig.add_trace(
        go.Scatter(x=data.index, y=data["SMA_20"], name="SMA 20", line=dict(color="orange", width=1.5)),
        row=1, col=1,
    )
if "EMA_50" in data.columns:
    fig.add_trace(
        go.Scatter(x=data.index, y=data["EMA_50"], name="EMA 50", line=dict(color="purple", width=1.5)),
        row=1, col=1,
    )

# Bollinger Bands
if show_bbands and all(c in data.columns for c in ["BBU_20_2.0", "BBM_20_2.0", "BBL_20_2.0"]):
    fig.add_trace(
        go.Scatter(x=data.index, y=data["BBU_20_2.0"], name="BB Upper",
                   line=dict(color="lightgray", width=1), showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data.index, y=data["BBL_20_2.0"], name="BB Lower",
                   line=dict(color="lightgray", width=1), fill="tonexty",
                   fillcolor="rgba(200,200,200,0.15)", showlegend=False),
        row=1, col=1,
    )

# Buy / Sell markers
buy_signals = data[data["Signal"] == "BUY"]
sell_signals = data[data["Signal"] == "SELL"]
fig.add_trace(
    go.Scatter(
        x=buy_signals.index, y=buy_signals["Close"],
        name="Buy", mode="markers",
        marker=dict(color="green", size=10, symbol="triangle-up"),
    ),
    row=1, col=1,
)
fig.add_trace(
    go.Scatter(
        x=sell_signals.index, y=sell_signals["Close"],
        name="Sell", mode="markers",
        marker=dict(color="red", size=10, symbol="triangle-down"),
    ),
    row=1, col=1,
)

# Panel 2 — MACD
if all(c in data.columns for c in ["MACD_12_26_9", "MACDs_12_26_9", "MACDh_12_26_9"]):
    fig.add_trace(
        go.Scatter(x=data.index, y=data["MACD_12_26_9"], name="MACD", line=dict(color="blue", width=1.5)),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data.index, y=data["MACDs_12_26_9"], name="Signal", line=dict(color="orange", width=1.5)),
        row=2, col=1,
    )
    colors = ["green" if v >= 0 else "red" for v in data["MACDh_12_26_9"]]
    fig.add_trace(
        go.Bar(x=data.index, y=data["MACDh_12_26_9"], name="Histogram", marker_color=colors, showlegend=False),
        row=2, col=1,
    )

# Panel 3 — RSI
if "RSI_14" in data.columns:
    fig.add_trace(
        go.Scatter(x=data.index, y=data["RSI_14"], name="RSI", line=dict(color="black", width=1.5)),
        row=3, col=1,
    )
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)

fig.update_layout(
    height=850,
    title_text=f"{symbol} — {timeframe} chart",
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(t=80, b=20),
)
fig.update_yaxes(title_text="Price", row=1, col=1)
fig.update_yaxes(title_text="MACD", row=2, col=1)
fig.update_yaxes(title_text="RSI", row=3, col=1)

st.plotly_chart(fig, use_container_width=True)

# ── Latest signal badge ───────────────────────────────────────────────────────
latest = data["Signal"].iloc[-1]
color = {"BUY": "green", "SELL": "red", "HOLD": "orange"}.get(latest, "gray")
st.markdown(
    f"**Latest Signal:** <span style='color:{color}; font-size:1.4em; font-weight:bold'>{latest}</span>",
    unsafe_allow_html=True,
)

if show_raw:
    st.subheader("Recent Data")
    display_cols = [c for c in ["Close", "SMA_20", "EMA_50", "RSI_14", "MACD_12_26_9", "Signal"]
                    if c in data.columns]
    st.dataframe(data[display_cols].tail(20).sort_index(ascending=False))
