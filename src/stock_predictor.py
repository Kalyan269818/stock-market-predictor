"""
stock_predictor.py
------------------
LSTM-based stock price predictor using historical data from yfinance.

Flow:
  1. Download historical OHLCV data via yfinance
  2. Preprocess & scale data with MinMaxScaler
  3. Build and train a stacked LSTM model
  4. Predict on test set and forecast future N days
  5. Return predictions, metrics, and plots
"""

import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # suppress logs
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # use CPU only, no GPU init overhead

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import config

warnings.filterwarnings("ignore")
os.makedirs(config.OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 1. DATA DOWNLOAD
# ─────────────────────────────────────────────

def download_stock_data(ticker: str, start: str = config.HISTORY_START,
                        end: str = None) -> pd.DataFrame:
    """
    Download historical OHLCV data from Yahoo Finance.

    Returns a DataFrame with columns: Open, High, Low, Close, Volume
    indexed by Date.
    """
    print(f"[Data] Downloading {ticker} from {start} ...")
    df = yf.download(ticker, start=start, end=end, progress=False)

    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. "
                         "Check the symbol and try again.")

    # Keep only OHLCV; drop Dividends / Stock Splits if present
    cols = [c for c in config.ALL_FEATURES if c in df.columns]
    df = df[cols].copy()
    df.dropna(inplace=True)

    print(f"[Data] Downloaded {len(df)} rows  "
          f"({df.index[0].date()} → {df.index[-1].date()})")
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame, feature: str, train_ratio: float = config.TRAIN_RATIO,
               lookback: int = 50):
    """
    Scale a single price column and create (X, y) sequence pairs.

    Returns:
        scaler        : fitted MinMaxScaler
        X_train, y_train
        X_test,  y_test
        train_size    : index boundary between train/test in original df
    """
    data = df[[feature]].values  # shape (N, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)  # normalise to [0, 1]

    train_size = int(len(scaled) * train_ratio)
    train_data = scaled[:train_size]
    test_data  = scaled[train_size - lookback:]  # include lookback overlap

    def make_sequences(arr, lb):
        X, y = [], []
        for i in range(lb, len(arr)):
            X.append(arr[i - lb:i, 0])
            y.append(arr[i, 0])
        return np.array(X), np.array(y)

    X_train, y_train = make_sequences(train_data, lookback)
    X_test,  y_test  = make_sequences(test_data,  lookback)

    # LSTM expects (samples, timesteps, features)
    X_train = X_train.reshape(-1, lookback, 1)
    X_test  = X_test.reshape(-1,  lookback, 1)

    return scaler, X_train, y_train, X_test, y_test, train_size


# ─────────────────────────────────────────────
# 3. MODEL
# ─────────────────────────────────────────────

def build_lstm_model(lookback: int = 50,
                     units: int = config.LSTM_UNITS,
                     layers: int = config.LSTM_LAYERS,
                     dropout: float = config.DROPOUT_RATE) -> Sequential:
    """
    Build a stacked LSTM model with Dropout regularization.

    Architecture:
        LSTM(units, return_sequences=True)  ×(layers-1)
        LSTM(units)
        Dense(25)
        Dense(1)
    """
    model = Sequential()

    for i in range(layers):
        return_seq = (i < layers - 1)
        if i == 0:
            model.add(LSTM(units, return_sequences=return_seq,
                           input_shape=(lookback, 1)))
        else:
            model.add(LSTM(units, return_sequences=return_seq))
        model.add(Dropout(dropout))

    model.add(Dense(25))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def train_model(model: Sequential, X_train, y_train,
                epochs: int = config.EPOCHS,
                batch_size: int = config.BATCH_SIZE) -> Sequential:
    """Train the LSTM model with early stopping."""
    early_stop = EarlyStopping(monitor="val_loss", patience=10,
                               restore_best_weights=True, verbose=0)
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=0,
    )
    return model


# ─────────────────────────────────────────────
# 4. METRICS
# ─────────────────────────────────────────────

def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Return MSE, RMSE, MAE for a single feature."""
    mse  = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(actual, predicted)
    return {"MSE": round(mse, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4)}


# ─────────────────────────────────────────────
# 5. FUTURE FORECAST
# ─────────────────────────────────────────────

def forecast_future(model: Sequential, last_sequence: np.ndarray,
                    scaler: MinMaxScaler, n_days: int) -> np.ndarray:
    """
    Iteratively predict the next n_days values.

    last_sequence : shape (lookback,) — last known scaled values
    Returns inverse-scaled predictions, shape (n_days,)
    """
    seq = last_sequence.copy().tolist()
    preds = []

    for _ in range(n_days):
        x = np.array(seq[-len(last_sequence):]).reshape(1, -1, 1)
        pred_scaled = model.predict(x, verbose=0)[0, 0]
        preds.append(pred_scaled)
        seq.append(pred_scaled)

    preds_arr = np.array(preds).reshape(-1, 1)
    return scaler.inverse_transform(preds_arr).flatten()


# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────

def plot_predictions(df: pd.DataFrame, feature: str, train_size: int,
                     y_test: np.ndarray, y_pred: np.ndarray,
                     scaler: MinMaxScaler, ticker: str) -> plt.Figure:
    """Plot actual vs predicted prices on the test set."""
    # Inverse transform
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    predicted = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

    test_dates = df.index[train_size: train_size + len(actual)]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index[:train_size], df[feature].values[:train_size],
            label="Training Data", color="steelblue", linewidth=1)
    ax.plot(test_dates, actual,    label="Actual Price",    color="green",  linewidth=1.5)
    ax.plot(test_dates, predicted, label="Predicted Price", color="red",    linewidth=1.5, linestyle="--")
    ax.set_title(f"{ticker} — {feature} Price: Actual vs Predicted")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_future_forecast(df: pd.DataFrame, feature: str,
                         future_prices: np.ndarray, lookback: int,
                         n_days: int, ticker: str) -> plt.Figure:
    """Plot last `lookback` actual prices + future forecast."""
    last_actual = df[feature].values[-lookback:]
    last_dates  = df.index[-lookback:]

    import pandas.tseries.offsets as offsets
    future_dates = pd.date_range(
        start=df.index[-1] + offsets.BDay(1),
        periods=n_days,
        freq="B",          # business days
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(last_dates,   last_actual,   label="Recent Actual",   color="steelblue", linewidth=2)
    ax.plot(future_dates, future_prices, label=f"Next {n_days} Days Forecast",
            color="orange", linewidth=2, linestyle="--", marker="o", markersize=4)
    ax.set_title(f"{ticker} — {feature} Forecast (next {n_days} days)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────

def run_prediction(ticker: str, forecast_days: int = 10):
    """
    Full prediction pipeline for a given ticker and forecast horizon.

    Returns:
        results : dict with keys per feature:
            {
              "Open":  { metrics, test_pred_fig, forecast_fig, future_prices },
              "Close": { ... },
              ...
            }
        df      : raw DataFrame from yfinance
    """
    lookback = config.FORECAST_CONFIG.get(forecast_days, 50)
    df = download_stock_data(ticker)

    results = {}
    for feature in config.PRICE_FEATURES:
        print(f"[Model] Training LSTM for feature: {feature} ...")

        scaler, X_train, y_train, X_test, y_test, train_size = preprocess(
            df, feature, lookback=lookback
        )

        model = build_lstm_model(lookback=lookback)
        model = train_model(model, X_train, y_train)

        y_pred = model.predict(X_test, verbose=0).flatten()
        metrics = compute_metrics(y_test, y_pred)
        print(f"  ↳ {feature}: MSE={metrics['MSE']}  RMSE={metrics['RMSE']}  MAE={metrics['MAE']}")

        # Actual test prices (inverse scaled)
        actual_test = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        pred_test   = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

        # Future forecast
        last_seq = scaler.transform(df[[feature]].values)[-lookback:, 0]
        future_prices = forecast_future(model, last_seq, scaler, forecast_days)

        test_pred_fig = plot_predictions(df, feature, train_size, y_test, y_pred, scaler, ticker)
        forecast_fig  = plot_future_forecast(df, feature, future_prices, lookback, forecast_days, ticker)

        results[feature] = {
            "metrics":       metrics,
            "actual_test":   actual_test,
            "pred_test":     pred_test,
            "future_prices": future_prices,
            "test_pred_fig": test_pred_fig,
            "forecast_fig":  forecast_fig,
        }

    return results, df


if __name__ == "__main__":
    results, df = run_prediction("INFY", forecast_days=10)
    for feature, res in results.items():
        print(f"\n{feature} Metrics:", res["metrics"])
        print(f"  Future prices: {res['future_prices']}")
