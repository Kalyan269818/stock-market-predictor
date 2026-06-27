# config.py — Central configuration for the stock predictor

# Default stock ticker to analyze
DEFAULT_TICKER = "INFY"

# Historical data range
HISTORY_START = "2020-01-01"   # Start date for yfinance download
HISTORY_END = None              # None = today

# Train/test split ratio
TRAIN_RATIO = 0.75

# LSTM model settings
LSTM_UNITS = 32          # Number of units per LSTM layer
LSTM_LAYERS = 2         # Number of stacked LSTM layers
DROPOUT_RATE = 0.2       # Dropout to prevent overfitting
EPOCHS = 20
BATCH_SIZE = 64

# Forecast configuration
# Maps forecast_days -> lookback_days (how many past days to use as input)
FORECAST_CONFIG = {
    10: 50,
    20: 70,
    30: 90,
}

# FinViz news scraping
FINVIZ_URL = "https://finviz.com/quote.ashx?t={ticker}"
NEWS_COUNT = 100   # Number of headlines to scrape

# Features used from yfinance
PRICE_FEATURES = ["Open", "Close", "High", "Low"]
ALL_FEATURES = ["Open", "High", "Low", "Close", "Volume"]

# Output directory for plots and saved models
OUTPUT_DIR = "outputs"
