"""
app.py
------
Streamlit web app for Stock Market Faith Prediction.

Run with:
    streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np

import config
from stock_predictor import run_prediction
from sentiment_analysis import run_sentiment_analysis
from faith_predictor import (
    compute_all_price_faiths,
    combine_faiths,
    build_faith_report,
)


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Stock Faith Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────
# SIDEBAR — INPUT
# ─────────────────────────────────────────────

with st.sidebar:
    st.title("📈 Stock Faith Predictor")
    st.markdown(
        "Predict future stock prices using **LSTM** and analyze "
        "market **sentiment** to decide if a stock is worth buying."
    )
    st.divider()

    ticker = st.text_input(
        "Stock Ticker Symbol",
        value=config.DEFAULT_TICKER,
        help="Examples: INFY, TTM, AAPL, TSLA, MSFT",
        placeholder="Enter ticker e.g. INFY",
    ).strip().upper()

    forecast_days = st.selectbox(
        "Forecast Horizon",
        options=[10, 20, 30],
        index=0,
        help="Number of future business days to predict",
    )

    run_sentiment = st.checkbox("Include News Sentiment Analysis", value=True,
                                help="Scrapes FinViz for latest 100 headlines")

    st.divider()
    run_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("Built on LSTM + VADER · yfinance · FinViz")
    st.caption("Based on research paper — Global Academy of Technology, 2021")


# ─────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────

st.title(f"Stock Market Faith Prediction")
st.markdown(
    "This app uses a **stacked LSTM neural network** to forecast stock prices "
    "and combines price-trend analysis with **NLP sentiment analysis** on financial "
    "news to produce a **Faith Score** — a composite buy/sell signal."
)

if not run_btn:
    st.info("👈 Enter a stock ticker in the sidebar and click **Run Analysis** to start.")

    # Show a quick explainer
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🧠 LSTM Model")
        st.markdown(
            "4-layer stacked LSTM trained on historical OHLC data. "
            "Predicts next 10/20/30 business days."
        )
    with col2:
        st.markdown("### 📰 Sentiment Analysis")
        st.markdown(
            "Scrapes latest 100 news headlines from FinViz. "
            "VADER NLP scores each headline as Positive / Negative / Neutral."
        )
    with col3:
        st.markdown("### ⚖️ Faith Score")
        st.markdown(
            "Combines 5 signals (Open, Close, High, Low, News). "
            "≥3 positive → **Buy**. ≥3 negative → **Sell**."
        )
    st.stop()


# ─────────────────────────────────────────────
# RUN ANALYSIS
# ─────────────────────────────────────────────

if not ticker:
    st.error("Please enter a valid stock ticker symbol.")
    st.stop()

with st.spinner(f"Training LSTM models for {ticker}... (this may take 1–3 minutes)"):
    try:
        prediction_results, df = run_prediction(ticker, forecast_days=forecast_days)
    except ValueError as e:
        st.error(f"❌ {e}")
        st.stop()
    except Exception as e:
        st.error(f"❌ Unexpected error during prediction: {e}")
        st.stop()

news_df = pd.DataFrame()
news_verdict_dict = {"verdict": "Neutral", "positive_count": 0,
                     "negative_count": 0, "neutral_count": 0, "summary": "Skipped."}
bar_fig = scatter_fig = None

if run_sentiment:
    with st.spinner("Fetching and analyzing news headlines..."):
        try:
            news_df, news_verdict_dict, bar_fig, scatter_fig = run_sentiment_analysis(ticker)
        except Exception as e:
            st.warning(f"Sentiment analysis failed: {e}. Proceeding without it.")

# Compute faith
price_faiths = compute_all_price_faiths(prediction_results)
combined_faith = combine_faiths(price_faiths, news_verdict_dict["verdict"])
faith_report = build_faith_report(ticker, price_faiths, news_verdict_dict, combined_faith)


# ─────────────────────────────────────────────
# RESULTS: FAITH BANNER
# ─────────────────────────────────────────────

st.divider()
verdict = combined_faith["final_verdict"]
emoji   = combined_faith["emoji"]

verdict_color = {
    "Very Positive": "success",
    "Positive":      "success",
    "Negative":      "error",
    "Neutral":       "warning",
}.get(verdict, "info")

if verdict_color == "success":
    st.success(f"**{emoji} {ticker} Faith: {verdict.upper()}**\n\n{combined_faith['summary']}")
elif verdict_color == "error":
    st.error(f"**{emoji} {ticker} Faith: {verdict.upper()}**\n\n{combined_faith['summary']}")
else:
    st.warning(f"**{emoji} {ticker} Faith: {verdict.upper()}**\n\n{combined_faith['summary']}")


# ─────────────────────────────────────────────
# RESULTS: ATTRIBUTE VERDICTS TABLE
# ─────────────────────────────────────────────

st.subheader("⚖️ Attribute Faith Breakdown")
attr_data = []
for attr, v in combined_faith["attribute_verdicts"].items():
    faith = price_faiths.get(attr, {})
    icon  = "📈" if v == "Positive" else ("📉" if v == "Negative" else "➡️")
    attr_data.append({
        "Attribute":  attr,
        "Verdict":    f"{icon} {v}",
        "Positive Moves": faith.get("positive", "—"),
        "Negative Moves": faith.get("negative", "—"),
        "Neutral Moves":  faith.get("neutral",  "—"),
    })
st.dataframe(pd.DataFrame(attr_data), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# RESULTS: PRICE PREDICTIONS
# ─────────────────────────────────────────────

st.divider()
st.subheader("📊 LSTM Price Predictions")
tabs = st.tabs(list(prediction_results.keys()))

for tab, (feature, res) in zip(tabs, prediction_results.items()):
    with tab:
        m = res["metrics"]
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("MSE",  m["MSE"])
        mcol2.metric("RMSE", m["RMSE"])
        mcol3.metric("MAE",  m["MAE"])

        st.pyplot(res["test_pred_fig"])
        st.markdown(f"**{feature} — Next {forecast_days} Day Forecast**")
        st.pyplot(res["forecast_fig"])

        # Show forecast table
        future_prices = res["future_prices"]
        import pandas.tseries.offsets as offsets
        future_dates = pd.date_range(
            start=df.index[-1] + offsets.BDay(1),
            periods=forecast_days,
            freq="B",
        )
        forecast_df = pd.DataFrame({
            "Date":              future_dates.strftime("%Y-%m-%d"),
            f"Predicted {feature}": [f"${p:.2f}" for p in future_prices],
        })
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# RESULTS: SENTIMENT ANALYSIS
# ─────────────────────────────────────────────

if run_sentiment:
    st.divider()
    st.subheader("📰 News Sentiment Analysis")

    ncol1, ncol2, ncol3 = st.columns(3)
    ncol1.metric("Positive Headlines", news_verdict_dict.get("positive_count", 0))
    ncol2.metric("Negative Headlines", news_verdict_dict.get("negative_count", 0))
    ncol3.metric("Neutral Headlines",  news_verdict_dict.get("neutral_count",  0))

    st.markdown(f"**Verdict:** {news_verdict_dict.get('summary', '')}")

    if bar_fig:
        bcol, scol = st.columns(2)
        with bcol:
            st.pyplot(bar_fig)
        with scol:
            if scatter_fig:
                st.pyplot(scatter_fig)

    if not news_df.empty and "Headline" in news_df.columns:
        st.markdown("**Latest Headlines with Sentiment Scores**")
        display_cols = ["Date", "Time", "Headline", "sentiment_label", "compound"]
        display_cols = [c for c in display_cols if c in news_df.columns]
        st.dataframe(
            news_df[display_cols].head(20),
            use_container_width=True,
            hide_index=True,
        )


# ─────────────────────────────────────────────
# RESULTS: TEXT REPORT
# ─────────────────────────────────────────────

st.divider()
with st.expander("📋 Full Faith Analysis Report"):
    st.code(faith_report, language="text")


# ─────────────────────────────────────────────
# DISCLAIMER
# ─────────────────────────────────────────────

st.divider()
st.caption(
    "⚠️ **Disclaimer**: This tool is for educational and research purposes only. "
    "Predictions are based on historical data and do not constitute financial advice. "
    "Always consult a qualified financial advisor before making investment decisions."
)
