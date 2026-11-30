"""Binance PUBLIC market-data client (no API key, read-only).

Every price/candle shown by the app comes from these calls at run time.
Nothing is hard-coded, simulated or back-filled.
"""
import json
import threading
import time

import numpy as np
import pandas as pd
import requests

from .config import BINANCE_HOSTS, PAIRS, TF_SECONDS


class BinanceError(Exception):
    """Binance could not be reached or returned something unusable."""


_session = requests.Session()
_session.headers.update({"User-Agent": "CryptoLens/1.0 (public market data)"})
_lock = threading.Lock()
_cache: dict = {}
_preferred = 0
STATUS = {"last_ok": None, "host": None, "last_error": None}

KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def _request(path: str, params=None, timeout: float = 10):
    """GET a public endpoint, trying fallback hosts. Returns parsed JSON."""
    global _preferred
    errors = []
    order = BINANCE_HOSTS[_preferred:] + BINANCE_HOSTS[:_preferred]
    for host in order:
        try:
            r = _session.get(host + path, params=params, timeout=timeout)
        except requests.RequestException as e:
            errors.append(f"{host.split('//')[1]}: {type(e).__name__}")
            continue
        if r.status_code == 200:
            try:
                data = r.json()
            except ValueError:
                errors.append(f"{host.split('//')[1]}: invalid JSON")
                continue
            _preferred = BINANCE_HOSTS.index(host)
            STATUS.update(last_ok=time.time(), host=host.split("//")[1], last_error=None)
            return data
        if r.status_code in (418, 429):
            msg = f"Binance rate limit hit (HTTP {r.status_code}). Wait a minute and try again."
            STATUS["last_error"] = msg
            raise BinanceError(msg)
        if r.status_code == 451:
            errors.append(f"{host.split('//')[1]}: HTTP 451 (blocked for this server location)")
        else:
            errors.append(f"{host.split('//')[1]}: HTTP {r.status_code}")
    msg = "Could not get data from Binance public API. " + "; ".join(errors)
    STATUS["last_error"] = msg
    raise BinanceError(msg)


def _cached(key, ttl: float, fn):
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _lock:
        _cache[key] = (time.time(), val)
        if len(_cache) > 120:  # prune old entries
            for k in [k for k, v in _cache.items() if time.time() - v[0] > 600]:
                _cache.pop(k, None)
    return val


def clear_cache() -> None:
    with _lock:
        _cache.clear()


# ------------------------------------------------------------------ time
def server_time_ms() -> int:
    """Binance server time (ms). Falls back to the local clock if /time fails."""
    def f():
        t0 = time.time()
        data = _request("/api/v3/time", timeout=5)
        t1 = time.time()
        return int(data["serverTime"]) - int(((t0 + t1) / 2) * 1000)
    try:
        offset = _cached("time_offset", 300, f)
    except BinanceError:
        offset = 0
    return int(time.time() * 1000) + offset


# --------------------------------------------------------------- candles
def clean_klines(rows, interval: str):
    """Raw kline rows -> typed, de-duplicated, validated DataFrame + cleaning report."""
    report = {"raw_rows": len(rows)}
    df = pd.DataFrame(rows, columns=KCOLS)
    num = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["open_time"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(pd.to_numeric(df["close_time"]), unit="ms", utc=True)
    n0 = len(df)
    df = df.drop_duplicates("open_time").sort_values("open_time")
    report["duplicates_removed"] = n0 - len(df)
    n1 = len(df)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    bad = (df[["open", "high", "low", "close"]] <= 0).any(axis=1) | (df["high"] < df["low"])
    df = df[~bad]
    report["invalid_removed"] = n1 - len(df)
    df = df.drop(columns=["ignore"]).reset_index(drop=True)
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype(int)
    step = pd.Timedelta(seconds=TF_SECONDS[interval])
    diffs = df["open_time"].diff().dropna()
    report["gaps"] = int((diffs > step * 1.5).sum())
    report["missing_candles"] = int(((diffs / step).round() - 1).clip(lower=0).sum())
    report["clean_rows"] = len(df)
    return df, report


def _klines_raw(symbol, interval, limit=1000, end_time=None):
    params = {"symbol": symbol, "interval": interval, "limit": int(limit)}
    if end_time is not None:
        params["endTime"] = int(end_time)
    data = _request("/api/v3/klines", params)
    if not isinstance(data, list):
        raise BinanceError(f"Unexpected klines response for {symbol} {interval}.")
    return data


def get_klines(symbol: str, interval: str, n: int = 500, ttl: float = 10):
    """Latest `n` candles (the last one may still be forming). Returns (df, report)."""
    if interval not in TF_SECONDS:
        raise BinanceError(f"Unsupported timeframe: {interval}")

    def fetch():
        rows, end, remaining = [], None, int(n)
        while remaining > 0:
            lim = min(1000, remaining)
            chunk = _klines_raw(symbol, interval, lim, end)
            if not chunk:
                break
            rows = chunk + rows
            remaining -= len(chunk)
            end = chunk[0][0] - 1
            if len(chunk) < lim:
                break
        if not rows:
            raise BinanceError(f"Binance returned no candles for {symbol} {interval}.")
        df, rep = clean_klines(rows, interval)
        return df, rep

    df, rep = _cached(("k", symbol, interval, int(n)), ttl, fetch)
    return df.copy(), dict(rep)


def closed_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the still-forming candle: only completed candles are used for signals/ML."""
    now = pd.Timestamp(server_time_ms(), unit="ms", tz="UTC")
    return df[df["close_time"] < now].reset_index(drop=True)


# --------------------------------------------------------------- tickers
def get_tickers(symbols=None, ttl: float = 4):
    """24h ticker for several symbols in one call -> {symbol: dict}."""
    symbols = list(symbols or PAIRS)

    def fetch():
        data = _request("/api/v3/ticker/24hr", {"symbols": json.dumps(symbols, separators=(",", ":"))})
        out = {}
        for d in data:
            out[d["symbol"]] = {
                "last": float(d["lastPrice"]), "change_pct": float(d["priceChangePercent"]),
                "high": float(d["highPrice"]), "low": float(d["lowPrice"]),
                "open": float(d["openPrice"]), "volume": float(d["volume"]),
                "quote_volume": float(d["quoteVolume"]), "trades": int(d.get("count", 0)),
            }
        missing = [s for s in symbols if s not in out]
        if missing:
            raise BinanceError("Binance returned no ticker for: " + ", ".join(missing))
        return out

    return dict(_cached(("t", tuple(symbols)), ttl, fetch))


def get_prices(symbols=None) -> dict:
    """Fresh (uncached) last prices, used for paper-trade execution."""
    symbols = list(symbols or PAIRS)
    data = _request("/api/v3/ticker/price", {"symbols": json.dumps(symbols, separators=(",", ":"))})
    out = {d["symbol"]: float(d["price"]) for d in data}
    if any(s not in out for s in symbols):
        raise BinanceError("Binance returned an incomplete price list.")
    return out


def get_price(symbol: str) -> float:
    return get_prices([symbol])[symbol]
