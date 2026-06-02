import os
from datetime import datetime, timedelta
from typing import Dict, List

try:
    from newsapi import NewsApiClient
    NEWS_API_AVAILABLE = True
except ImportError:
    NEWS_API_AVAILABLE = False

NEUTRAL_RESULT = {"sentiment_score": 0.0, "news_count": 0, "latest_news": []}

_POSITIVE_WORDS = {
    "growth", "strong", "outperform", "gain", "profit", "surge", "rally",
    "bullish", "upgrade", "buy", "increase", "positive", "solid", "robust",
    "beat", "exceed", "top", "best", "leading", "success", "improvement",
    "momentum", "recovery", "high",
}

_NEGATIVE_WORDS = {
    "decline", "fall", "loss", "weak", "underperform", "drop", "crash",
    "bearish", "downgrade", "sell", "decrease", "negative", "low", "poor",
    "miss", "concern", "risk", "volatile", "worst", "lagging", "failure",
    "warning", "slowdown", "recession",
}


def _build_amc_query(amc_name: str) -> str:
    """
    Build a targeted query for Indian AMC news.

    Indian AMC names like "HDFC Asset Management Company Limited" won't
    surface in English news as-is. We extract the brand prefix (e.g. "HDFC",
    "SBI", "Axis") and combine with finance terms for better hit rates.
    """
    stop_words = {
        "asset", "management", "company", "limited", "mutual", "fund",
        "amc", "trustee", "schemes", "india", "ltd", "pvt",
    }
    parts = amc_name.lower().split()
    brand_tokens = [p for p in parts if p not in stop_words and len(p) > 2]
    brand = " ".join(brand_tokens[:2]) if brand_tokens else amc_name

    return f"{brand} mutual fund India"


class SentimentAnalyzer:
    """
    Sentiment analysis using News API with keyword scoring.

    Returns neutral sentiment (0.0) when News API is unavailable or returns
    no results — never raises, so it can be used in background tasks safely.

    Results are cached in-process for 30 minutes to avoid redundant API calls
    when the same AMC appears in multiple recommendations.
    """

    def __init__(self):
        self._cache: Dict[str, tuple] = {}  # key -> (result, expires_at)
        self.newsapi = None

        if not NEWS_API_AVAILABLE:
            return

        api_key = os.getenv("NEWS_API_KEY")
        if not api_key:
            return

        try:
            self.newsapi = NewsApiClient(api_key=api_key)
        except Exception:
            pass

    def _is_cached(self, key: str) -> bool:
        entry = self._cache.get(key)
        return entry is not None and datetime.now() < entry[1]

    def _get_cached(self, key: str) -> Dict:
        return self._cache[key][0]

    def _set_cache(self, key: str, result: Dict):
        self._cache[key] = (result, datetime.now() + timedelta(minutes=30))

    def _score_text(self, text: str) -> float:
        if not text:
            return 0.0
        text_lower = text.lower()
        positive = sum(1 for w in _POSITIVE_WORDS if w in text_lower)
        negative = sum(1 for w in _NEGATIVE_WORDS if w in text_lower)
        total = positive + negative
        if total == 0:
            return 0.0
        return round((positive - negative) / total, 2)

    def analyze_fund_sentiment(self, fund_name: str, amc_name: str) -> Dict:
        cache_key = amc_name.strip().lower()

        if self._is_cached(cache_key):
            return self._get_cached(cache_key)

        if not self.newsapi:
            return NEUTRAL_RESULT

        try:
            query = _build_amc_query(amc_name)
            from_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")

            response = self.newsapi.get_everything(
                q=query,
                from_param=from_date,
                language="en",
                sort_by="relevancy",
                page_size=10,
            )

            articles = response.get("articles") or []
            if not articles:
                result = NEUTRAL_RESULT
                self._set_cache(cache_key, result)
                return result

            scores = []
            headlines = []

            for article in articles[:5]:
                title = article.get("title") or ""
                description = article.get("description") or ""
                scores.append(self._score_text(f"{title} {description}"))
                if title:
                    headlines.append(title)

            avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
            result = {
                "sentiment_score": avg_score,
                "news_count": len(articles),
                "latest_news": headlines[:5],
            }
            self._set_cache(cache_key, result)
            return result

        except Exception:
            return NEUTRAL_RESULT

    def batch_analyze_sentiment(self, funds: List[Dict]) -> Dict[str, Dict]:
        results = {}
        for fund in funds:
            code = fund.get("scheme_code")
            name = fund.get("scheme_name")
            amc = fund.get("amc_name")
            if code and name and amc:
                results[code] = self.analyze_fund_sentiment(name, amc)
        return results