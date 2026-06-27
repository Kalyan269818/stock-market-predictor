"""
sentiment_analysis.py
---------------------
Scrapes the latest financial news headlines from FinViz and performs
sentiment analysis using NLTK's VADER (Valence Aware Dictionary and
sEntiment Reasoner).

VADER is particularly effective for short social/financial texts because
it uses a lexicon of financial slang and is rule-based (no training needed).

Flow:
    1. Scrape up to NEWS_COUNT headlines from FinViz for a given ticker
    2. Run VADER on each headline → compound / pos / neg / neu scores
    3. Aggregate scores and produce a sentiment verdict
    4. Return both the detailed table and the summary verdict
"""

import time
import warnings
import requests
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bs4 import BeautifulSoup
from nltk.sentiment.vader import SentimentIntensityAnalyzer

import config

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. SCRAPER
# ─────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def scrape_finviz_news(ticker: str, max_news: int = config.NEWS_COUNT) -> pd.DataFrame:
    """
    Scrape financial news headlines for `ticker` from FinViz.

    Returns a DataFrame with columns: Ticker, Date, Time, Headline
    Falls back to an empty DataFrame with a warning if scraping fails.
    """
    url = config.FINVIZ_URL.format(ticker=ticker.upper())
    print(f"[Sentiment] Fetching news for {ticker} from FinViz ...")

    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"  [Warning] Could not fetch FinViz data: {e}")
        return pd.DataFrame(columns=["Ticker", "Date", "Time", "Headline"])

    soup = BeautifulSoup(response.text, "html.parser")

    # FinViz stores news in a table with id="news-table"
    news_table = soup.find("table", {"id": "news-table"})
    if not news_table:
        print("  [Warning] Could not find news table on FinViz page.")
        return pd.DataFrame(columns=["Ticker", "Date", "Time", "Headline"])

    rows = []
    current_date = None

    for row in news_table.findAll("tr"):
        cells = row.findAll("td")
        if len(cells) < 2:
            continue

        date_cell = cells[0].text.strip()
        headline  = cells[1].a.text.strip() if cells[1].a else ""

        # Date cell sometimes contains "Jan-01-24 09:30AM" or just "09:30AM"
        parts = date_cell.split()
        if len(parts) == 2:
            current_date = parts[0]
            current_time = parts[1]
        else:
            current_time = parts[0] if parts else ""

        rows.append({
            "Ticker":   ticker.upper(),
            "Date":     current_date or "",
            "Time":     current_time,
            "Headline": headline,
        })

        if len(rows) >= max_news:
            break

    df = pd.DataFrame(rows)
    print(f"  ↳ Scraped {len(df)} headlines.")
    return df


# ─────────────────────────────────────────────
# 2. VADER SENTIMENT SCORING
# ─────────────────────────────────────────────

def analyze_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run VADER sentiment on each headline.

    Adds columns: compound, positive, negative, neutral, sentiment_label
    compound: [-1, 1] — overall polarity (>0.05 = positive, <-0.05 = negative)
    """
    if news_df.empty:
        return news_df

    vader = SentimentIntensityAnalyzer()

    scores = news_df["Headline"].apply(lambda h: vader.polarity_scores(h))
    scores_df = pd.DataFrame(scores.tolist())

    news_df = pd.concat([news_df.reset_index(drop=True), scores_df], axis=1)
    news_df.rename(columns={
        "compound": "compound",
        "pos": "positive",
        "neg": "negative",
        "neu": "neutral",
    }, inplace=True)

    def label(comp):
        if comp > 0.05:
            return "Positive"
        elif comp < -0.05:
            return "Negative"
        return "Neutral"

    news_df["sentiment_label"] = news_df["compound"].apply(label)
    return news_df


# ─────────────────────────────────────────────
# 3. AGGREGATE VERDICT
# ─────────────────────────────────────────────

def news_verdict(news_df: pd.DataFrame) -> dict:
    """
    Count positive / negative / neutral headlines and produce a verdict.

    Returns:
        {
            "positive_count": int,
            "negative_count": int,
            "neutral_count":  int,
            "verdict":        str,   # "Positive" | "Negative" | "Neutral"
            "summary":        str,   # human-readable sentence
        }
    """
    if news_df.empty or "sentiment_label" not in news_df.columns:
        return {
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count":  0,
            "verdict":        "Neutral",
            "summary":        "No news data available.",
        }

    counts = news_df["sentiment_label"].value_counts()
    pos = int(counts.get("Positive", 0))
    neg = int(counts.get("Negative", 0))
    neu = int(counts.get("Neutral",  0))

    if pos > neg and pos > neu:
        verdict = "Positive"
        summary = f"News sentiment is Positive ({pos} positive vs {neg} negative headlines)."
    elif neg > pos:
        verdict = "Negative"
        summary = f"News sentiment is Negative ({neg} negative vs {pos} positive headlines)."
    else:
        verdict = "Neutral"
        summary = f"News sentiment is Neutral ({neu} neutral out of {pos+neg+neu} headlines)."

    return {
        "positive_count": pos,
        "negative_count": neg,
        "neutral_count":  neu,
        "verdict":        verdict,
        "summary":        summary,
    }


# ─────────────────────────────────────────────
# 4. PLOT
# ─────────────────────────────────────────────

def plot_sentiment(news_df: pd.DataFrame, ticker: str) -> plt.Figure:
    """
    Bar chart of positive / negative / neutral headline counts.
    """
    if news_df.empty or "sentiment_label" not in news_df.columns:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No news data", ha="center", va="center")
        return fig

    counts = news_df["sentiment_label"].value_counts()
    labels = ["Positive", "Negative", "Neutral"]
    values = [counts.get(l, 0) for l in labels]
    colors = ["#2ecc71", "#e74c3c", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=colors, width=0.5)
    ax.bar_label(bars, padding=3, fontsize=12)
    ax.set_title(f"{ticker} — News Sentiment Distribution")
    ax.set_ylabel("Number of Headlines")
    ax.set_ylim(0, max(values) * 1.3 if max(values) > 0 else 10)
    fig.tight_layout()
    return fig


def plot_compound_scores(news_df: pd.DataFrame, ticker: str) -> plt.Figure:
    """
    Time-series scatter plot of compound VADER scores per headline.
    """
    if news_df.empty or "compound" not in news_df.columns:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No news data", ha="center", va="center")
        return fig

    fig, ax = plt.subplots(figsize=(12, 4))
    colors = news_df["sentiment_label"].map(
        {"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"}
    )
    ax.scatter(range(len(news_df)), news_df["compound"],
               c=colors, s=40, zorder=3)
    ax.axhline(0.05,  color="#2ecc71", linestyle="--", linewidth=0.8, label="Positive threshold")
    ax.axhline(-0.05, color="#e74c3c", linestyle="--", linewidth=0.8, label="Negative threshold")
    ax.axhline(0,     color="gray",    linestyle="-",  linewidth=0.5)
    ax.set_title(f"{ticker} — VADER Compound Scores (latest {len(news_df)} headlines)")
    ax.set_xlabel("Headline index (0 = most recent)")
    ax.set_ylabel("Compound Score")
    ax.legend()
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 5. PIPELINE
# ─────────────────────────────────────────────

def run_sentiment_analysis(ticker: str):
    """
    Full sentiment pipeline for a ticker.

    Returns:
        news_df    : DataFrame with headlines + VADER scores
        verdict    : dict with counts and verdict string
        bar_fig    : sentiment bar chart figure
        scatter_fig: compound scores scatter figure
    """
    news_df = scrape_finviz_news(ticker)
    news_df = analyze_sentiment(news_df)
    verdict = news_verdict(news_df)

    bar_fig     = plot_sentiment(news_df, ticker)
    scatter_fig = plot_compound_scores(news_df, ticker)

    print(f"  ↳ Verdict: {verdict['summary']}")
    return news_df, verdict, bar_fig, scatter_fig


if __name__ == "__main__":
    df, verdict, _, _ = run_sentiment_analysis("INFY")
    print(df[["Headline", "sentiment_label", "compound"]].head(10).to_string())
    print("\nVerdict:", verdict)
