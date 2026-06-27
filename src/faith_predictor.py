"""
faith_predictor.py
------------------
Computes the "Faith Score" of a stock by combining:

  1. Price-trend faith   — for each attribute (Open, Close, High, Low),
                           compare sequential predicted future values
                           and count positive / negative / neutral moves.
  2. News faith          — from the VADER sentiment analysis verdict.

Final verdict rule (as per the paper):
  - If ≥ 3 of 5 attributes are "Positive" → overall faith is Positive
  - If ≥ 3 of 5 attributes are "Negative" → overall faith is Negative
  - All 5 positive → "Strong Buy Signal"
  - Otherwise      → Neutral / mixed

Each attribute's faith:
  positive_count > negative_count → Positive
  negative_count > positive_count → Negative (neutral also treated as negative per paper)
  else                            → Neutral
"""

from typing import Dict
import numpy as np


# ─────────────────────────────────────────────
# 1. PRICE TREND FAITH
# ─────────────────────────────────────────────

def compute_price_faith(future_prices: np.ndarray) -> dict:
    """
    Compare consecutive predicted price values to compute faith.

    Args:
        future_prices : 1D array of predicted prices (e.g. 10 days)

    Returns:
        {
          "positive": int,
          "negative": int,
          "neutral":  int,
          "verdict":  str ("Positive" | "Negative" | "Neutral"),
        }
    """
    pos = neg = neu = 0

    for i in range(1, len(future_prices)):
        delta = future_prices[i] - future_prices[i - 1]
        if delta > 0:
            pos += 1
        elif delta < 0:
            neg += 1
        else:
            neu += 1

    # Per paper: if neutral is highest, still consider as Negative
    if pos > neg:
        verdict = "Positive"
    else:
        verdict = "Negative"

    return {"positive": pos, "negative": neg, "neutral": neu, "verdict": verdict}


def compute_all_price_faiths(prediction_results: dict) -> Dict[str, dict]:
    """
    Run compute_price_faith for all OHLC features.

    Args:
        prediction_results : output dict from stock_predictor.run_prediction()
          { "Open": {..., "future_prices": array}, "Close": {...}, ... }

    Returns:
        { "Open": faith_dict, "Close": faith_dict, ... }
    """
    faiths = {}
    for feature, res in prediction_results.items():
        future_prices = res.get("future_prices", np.array([]))
        if len(future_prices) == 0:
            faiths[feature] = {
                "positive": 0, "negative": 0, "neutral": 0, "verdict": "Neutral"
            }
        else:
            faiths[feature] = compute_price_faith(future_prices)
    return faiths


# ─────────────────────────────────────────────
# 2. COMBINED FAITH VERDICT
# ─────────────────────────────────────────────

def combine_faiths(price_faiths: Dict[str, dict], news_verdict: str) -> dict:
    """
    Combine price-trend faiths across all features + news sentiment
    to produce the final faith verdict.

    5 attributes: Open, Close, High, Low, News.
    ≥ 3 Positive → Positive overall
    ≥ 3 Negative → Negative overall
    All 5 Positive → "Strong Buy Signal"

    Returns:
        {
          "attribute_verdicts": { "Open": "Positive", ..., "News": "Positive" },
          "positive_attrs":     list of positive attribute names,
          "negative_attrs":     list of negative attribute names,
          "final_verdict":      str,
          "summary":            str (human-readable),
          "emoji":              str,
        }
    """
    attribute_verdicts = {feat: faith["verdict"] for feat, faith in price_faiths.items()}
    attribute_verdicts["News"] = news_verdict

    positive_attrs = [a for a, v in attribute_verdicts.items() if v == "Positive"]
    negative_attrs = [a for a, v in attribute_verdicts.items() if v == "Negative"]
    neutral_attrs  = [a for a, v in attribute_verdicts.items() if v == "Neutral"]

    n_pos = len(positive_attrs)
    n_neg = len(negative_attrs)

    if n_pos == 5:
        final_verdict = "Very Positive"
        summary = (
            "🚀 Strong Buy Signal! All 5 attributes show positive faith — "
            "stock looks like a good investment."
        )
        emoji = "🚀"

    elif n_pos >= 3:
        negatives_str = ", ".join(negative_attrs) if negative_attrs else "none"
        final_verdict = "Positive"
        summary = (
            f"Stock Faith is Positive. {n_pos}/5 attributes are bullish. "
            f"Weak signals in: {negatives_str}."
        )
        emoji = "✅"

    elif n_neg >= 3:
        positives_str = ", ".join(positive_attrs) if positive_attrs else "none"
        final_verdict = "Negative"
        summary = (
            f"❌ Stock Faith is Negative. {n_neg}/5 attributes are bearish. "
            f"Bright spots: {positives_str}."
        )
        emoji = "❌"

    else:
        final_verdict = "Neutral"
        summary = (
            f"⚖️ Stock Faith is Mixed/Neutral. "
            f"Positive: {', '.join(positive_attrs) or 'none'}. "
            f"Negative: {', '.join(negative_attrs) or 'none'}."
        )
        emoji = "⚖️"

    return {
        "attribute_verdicts": attribute_verdicts,
        "positive_attrs":     positive_attrs,
        "negative_attrs":     negative_attrs,
        "neutral_attrs":      neutral_attrs,
        "final_verdict":      final_verdict,
        "summary":            summary,
        "emoji":              emoji,
    }


# ─────────────────────────────────────────────
# 3. FORMATTED REPORT
# ─────────────────────────────────────────────

def build_faith_report(ticker: str, price_faiths: Dict[str, dict],
                       news_verdict_dict: dict, combined: dict) -> str:
    """
    Return a formatted text report of the faith analysis.
    """
    lines = [
        f"{'='*55}",
        f"  FAITH ANALYSIS REPORT — {ticker.upper()}",
        f"{'='*55}",
        "",
        "[ Price Trend Faith ]",
    ]

    for feature, faith in price_faiths.items():
        v = faith["verdict"]
        icon = "📈" if v == "Positive" else ("📉" if v == "Negative" else "➡️")
        lines.append(
            f"  {feature:6s}: {icon} {v:8s}  "
            f"(+{faith['positive']} / -{faith['negative']} / ~{faith['neutral']})"
        )

    news_v = news_verdict_dict.get("verdict", "N/A")
    news_icon = "📰📈" if news_v == "Positive" else ("📰📉" if news_v == "Negative" else "📰")
    lines += [
        "",
        f"[ News Sentiment Faith ]",
        f"  News:   {news_icon} {news_v}",
        f"  ({news_verdict_dict.get('positive_count', 0)} positive / "
        f"{news_verdict_dict.get('negative_count', 0)} negative / "
        f"{news_verdict_dict.get('neutral_count', 0)} neutral headlines)",
        "",
        f"{'─'*55}",
        f"  {combined['emoji']}  FINAL VERDICT: {combined['final_verdict'].upper()}",
        f"{'─'*55}",
        combined["summary"],
        "",
    ]

    return "\n".join(lines)


if __name__ == "__main__":
    # Quick test with dummy data
    dummy_results = {
        "Open":  {"future_prices": np.array([100, 102, 101, 104, 106, 105, 108, 110, 109, 112])},
        "Close": {"future_prices": np.array([99,  100, 98,  102, 101, 103, 102, 105, 107, 106])},
        "High":  {"future_prices": np.array([105, 107, 106, 109, 111, 110, 113, 115, 114, 117])},
        "Low":   {"future_prices": np.array([98,  97,  96,  99,  100, 99,  101, 103, 102, 105])},
    }
    dummy_news = {"verdict": "Positive", "positive_count": 60,
                  "negative_count": 25, "neutral_count": 15}

    price_faiths = compute_all_price_faiths(dummy_results)
    combined     = combine_faiths(price_faiths, dummy_news["verdict"])
    report       = build_faith_report("INFY", price_faiths, dummy_news, combined)
    print(report)
