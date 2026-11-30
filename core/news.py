"""Crypto news from free public RSS feeds + simple keyword-based headline sentiment.

This is a coarse lexicon score (not an AI model). If feeds cannot be fetched the app says so
and signals simply run without a sentiment component - nothing is invented.
"""
import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests

FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
]

# (names matched case-insensitively, tickers matched as UPPERCASE words only)
COIN_TERMS = {
    "BTCUSDT": (["bitcoin"], ["BTC"]),
    "ETHUSDT": (["ethereum", "ether"], ["ETH"]),
    "BNBUSDT": (["bnb", "binance coin", "bnb chain"], ["BNB"]),
    "SOLUSDT": (["solana"], ["SOL"]),
    "XRPUSDT": (["ripple", "xrp"], ["XRP"]),
    "ADAUSDT": (["cardano"], ["ADA"]),
    "LTCUSDT": (["litecoin"], ["LTC"]),
}

POS = set("""surge surges surged rally rallies rallied gain gains gained bullish soar soars soared jump jumps jumped
rise rises rose record breakout adoption approval approved approves growth upgrade inflow inflows recover recovers
recovery boost boosts optimism optimistic accumulate accumulation partnership launches launch milestone climbs climb
outperform strong strength rebound rebounds""".split())
NEG = set("""crash crashes crashed plunge plunges plunged drop drops dropped fall falls fell bearish slump slumps selloff
hack hacked exploit exploited lawsuit sues sued ban bans banned fraud scam liquidation liquidations outflow outflows
decline declines declined fear warning warns collapse bankruptcy probe investigation dump dumps tumble tumbles
tumbled loses lost loss losses weak weakness plummet plummets stolen theft crackdown""".split())

_cache = {"t": 0.0, "val": None}
_lock = threading.Lock()


def parse_rss(content: bytes, source: str) -> list:
    if b"<!ENTITY" in content:       # refuse entity-expansion tricks
        raise ValueError("unsafe XML")
    root = ET.fromstring(content)
    items = []
    for it in root.iter("item"):
        title = html.unescape((it.findtext("title") or "").strip())
        link = (it.findtext("link") or "").strip()
        desc = re.sub(r"<[^>]+>", " ", html.unescape(it.findtext("description") or ""))
        dt = None
        pub = it.findtext("pubDate")
        if pub:
            try:
                dt = parsedate_to_datetime(pub)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                dt = None
        if title and dt is not None:
            items.append({"source": source, "title": title, "link": link,
                          "summary": re.sub(r"\s+", " ", desc).strip()[:300], "time": dt})
    return items


def _fetch_feed(name, url):
    r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0 CryptoLens"})
    r.raise_for_status()
    return parse_rss(r.content, name)


def score_text(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    pos = sum(w in POS for w in words)
    neg = sum(w in NEG for w in words)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def fetch_news(ttl: float = 600) -> dict:
    """{'articles': [...], 'errors': [...], 'fetched_at': datetime}. Cached; failures cached briefly."""
    with _lock:
        if _cache["val"] is not None and time.time() - _cache["t"] < _cache.get("ttl", 0):
            return _cache["val"]
    articles, errors = [], []
    with ThreadPoolExecutor(max_workers=len(FEEDS)) as ex:
        futs = {ex.submit(_fetch_feed, n, u): n for n, u in FEEDS}
        for f, n in futs.items():
            try:
                articles += f.result()
            except Exception as e:
                errors.append(f"{n}: {type(e).__name__}")
    for a in articles:
        a["score"] = score_text(a["title"] + ". " + a["summary"])
    articles.sort(key=lambda a: a["time"], reverse=True)
    val = {"articles": articles, "errors": errors, "fetched_at": datetime.now(timezone.utc)}
    with _lock:
        _cache.update(t=time.time(), val=val, ttl=ttl if articles else 120)
    return val


def mentions(article: dict, symbol: str) -> bool:
    names, tickers = COIN_TERMS[symbol]
    text = article["title"] + " " + article["summary"]
    for nme in names:
        if re.search(r"\b" + re.escape(nme) + r"\b", text, re.I):
            return True
    return any(re.search(r"(?<![A-Za-z])\$?" + t + r"(?![A-Za-z])", text) for t in tickers)


def sentiment_for(symbol: str, news: dict = None, max_age_h: int = 48):
    """Average headline sentiment for a coin (needs >=2 articles), else market-wide (needs >=3)."""
    news = news or fetch_news()
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_h)
    recent = [a for a in news["articles"] if a["time"] >= cutoff]
    coin = [a for a in recent if mentions(a, symbol)]
    if len(coin) >= 2:
        scope, pool = "coin", coin
    elif len(recent) >= 3:
        scope, pool = "market", recent
    else:
        return None
    score = sum(a["score"] for a in pool) / len(pool)
    label = "positive" if score >= 0.15 else "negative" if score <= -0.15 else "neutral"
    return {"score": float(score), "n": len(pool), "scope": scope, "label": label,
            "headlines": [{"title": a["title"], "source": a["source"], "link": a["link"],
                           "time": a["time"], "score": a["score"]} for a in pool[:5]]}
