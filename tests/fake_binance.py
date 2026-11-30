"""TEST-ONLY synthetic Binance responses (random walks).

This file is used exclusively by the automated tests to exercise the code offline.
It is never imported by the application and its output is never shown as market data.
"""
import json
import time
import numpy as np

from core.config import TF_SECONDS
from core import binance

BASE = {"BTCUSDT": 60000, "ETHUSDT": 3000, "BNBUSDT": 600, "SOLUSDT": 150,
        "XRPUSDT": 0.55, "ADAUSDT": 0.45, "LTCUSDT": 80}
_series = {}


def _walk(symbol, interval, n=7000):
    key = (symbol, interval)
    if key not in _series:
        seed = abs(hash((symbol, interval))) % (2 ** 32)
        rng = np.random.default_rng(seed)
        vol = 0.002 * (TF_SECONDS[interval] / 900) ** 0.5
        rets = rng.normal(0, vol, n) * (1 + 0.5 * np.sin(np.arange(n) / 50))
        close = BASE[symbol] * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[BASE[symbol]], close[:-1]])
        spread = np.abs(rng.normal(0, vol / 2, n)) * close
        high = np.maximum(open_, close) + spread
        low = np.minimum(open_, close) - spread
        volume = rng.lognormal(3, 0.5, n)
        taker = volume * rng.uniform(0.4, 0.6, n)
        _series[key] = (open_, high, low, close, volume, taker)
    return _series[key]


def fake_request(path, params=None, timeout=10):
    params = params or {}
    now_ms = int(time.time() * 1000)
    if path == "/api/v3/time":
        return {"serverTime": now_ms}
    if path == "/api/v3/klines":
        sym, iv, lim = params["symbol"], params["interval"], int(params["limit"])
        step = TF_SECONDS[iv] * 1000
        end_ms = int(params.get("endTime", now_ms))
        last_idx = end_ms // step
        n = 7000
        o, h, l, c, v, tb = _walk(sym, iv, n)
        # map absolute candle index -> position in synthetic arrays
        now_idx = now_ms // step
        rows = []
        for idx in range(last_idx - lim + 1, last_idx + 1):
            pos = n - 1 - (now_idx - idx)
            if pos < 0 or pos >= n:
                continue
            ot = idx * step
            rows.append([ot, f"{o[pos]:.8f}", f"{h[pos]:.8f}", f"{l[pos]:.8f}", f"{c[pos]:.8f}",
                         f"{v[pos]:.4f}", ot + step - 1, f"{v[pos]*c[pos]:.4f}", 100,
                         f"{tb[pos]:.4f}", f"{tb[pos]*c[pos]:.4f}", "0"])
        return rows
    if path in ("/api/v3/ticker/24hr", "/api/v3/ticker/price"):
        syms = json.loads(params["symbols"])
        out = []
        for s in syms:
            o, h, l, c, v, tb = _walk(s, "1h")
            last = float(c[-1])
            if path.endswith("price"):
                out.append({"symbol": s, "price": f"{last:.8f}"})
            else:
                out.append({"symbol": s, "lastPrice": f"{last:.8f}", "priceChangePercent": "1.23",
                            "highPrice": f"{last*1.02:.8f}", "lowPrice": f"{last*0.98:.8f}",
                            "openPrice": f"{last*0.99:.8f}", "volume": "1000.0",
                            "quoteVolume": f"{1000*last:.2f}", "count": 5000})
        return out
    raise binance.BinanceError("fake: unknown path " + path)


def install():
    binance._request = fake_request
    binance.clear_cache()
