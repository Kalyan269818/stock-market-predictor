# 📈 Stock Market Faith Prediction using LSTM

> Predict stock prices and analyze market sentiment using Deep Learning (LSTM) and NLP-based sentiment analysis on financial news.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🔍 Overview

This project was developed as part of a research paper submitted during B.E. in Computer Science Engineering (2021). It combines two powerful approaches:

1. **LSTM-based Time Series Prediction** — Forecasts future stock prices (Open, Close, High, Low) using historical data from Yahoo Finance.
2. **News Sentiment Analysis** — Scrapes the latest financial news from FinViz and uses VADER NLP to analyze market sentiment.
3. **Faith Score** — A composite score combining price trend direction and news sentiment to decide if a stock is a *good* or *bad* investment signal.

---

## 🧠 System Architecture

```
yfinance API ──► Data Preprocessing ──► LSTM Model ──► Price Predictions
                                                              │
FinViz Scraper ──► VADER Sentiment ──────────────────────────┤
                                                              ▼
                                                  Faith Score (Positive / Negative)
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Data Source | `yfinance`, FinViz (web scraping) |
| ML Model | Keras LSTM (TensorFlow backend) |
| NLP | NLTK VADER SentimentIntensityAnalyzer |
| Web Scraping | BeautifulSoup4 |
| UI | Streamlit |
| Visualization | Matplotlib, Plotly |

---

## 📁 Project Structure

```
stock-market-predictor/
├── src/
│   ├── stock_predictor.py      # LSTM model training & prediction
│   ├── sentiment_analysis.py   # FinViz news scraper + VADER
│   └── faith_predictor.py      # Faith score logic
├── app.py                      # Streamlit web app (entry point)
├── config.py                   # Config: ticker, forecast days, etc.
├── requirements.txt
├── outputs/                    # Saved plots & model weights
└── notebooks/
    └── exploration.ipynb       # EDA and model experiments
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/stock-market-predictor.git
cd stock-market-predictor
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
python -m nltk.downloader vader_lexicon
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 📊 Features

- **Enter any stock ticker** (e.g., `INFY`, `TTM`, `AAPL`, `TSLA`)
- **Select forecast horizon**: 10, 20, or 30 days
- **View LSTM predictions** vs actual historical prices
- **See accuracy metrics**: MSE, RMSE, MAE
- **Sentiment analysis** of latest 100 news headlines
- **Faith score**: Positive 📈 / Negative 📉 / Neutral based on 5 attributes

---

## 📈 Model Details

- **Architecture**: 4-layer LSTM with Dropout regularization
- **Optimizer**: Adam
- **Epochs**: 100
- **Training Split**: 75% train / 25% test
- **Lookback Window**: 50 days for 10-day forecast, 70 for 20-day, 90 for 30-day
- **Scaling**: MinMaxScaler (0 to 1)
- **Metrics**: MSE, RMSE, MAE

---

## 🧾 Faith Score Logic

For each of the 5 attributes (Open, Close, High, Low, News):
- Compare sequential daily values
- Count: **positive** (increase), **negative** (decrease), **neutral** (no change)
- Majority determines the attribute's faith

Final verdict:
- **≥ 3 attributes positive** → "Stock Faith is Positive ✅"
- **≥ 3 attributes negative** → "Stock Faith is Negative ❌"
- All positive → "Strong Buy Signal 🚀"

---

## 📄 Research Paper

This project is based on the research paper:

> **"Share Market Faith Prediction Using LSTM Algorithm"**  
> Chiraag P V, Kalyan K, Namratha P — Global Academy of Technology, Bengaluru (2021)

---

## 📝 License

MIT License — free to use, modify, and distribute.
