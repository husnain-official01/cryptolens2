"""Live signal engine: BUY / SELL / WAIT from the latest COMPLETED candle.

Inputs: trained models (LogReg + RandomForest), technical indicators, trend, optional news sentiment.
Every number shown comes from live Binance candles or from the models' real predict_proba output.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .binance import BinanceError, closed_only, get_klines
from .config import SL_ATR_MULT, TF_SECONDS, TP_ATR_MULT
from .features import FEATURE_COLS, add_features
from .ml import InsufficientDataError, age_hours, get_bundle


def _view(row) -> list:
    """Indicator readings with a bullish / bearish / neutral bias each."""
    out = []

    def add(name, value, reading, bias):
        out.append({"name": name, "value": value, "reading": reading, "bias": bias})

    rsi = row["rsi_14"]
    if rsi >= 70:
        add("RSI (14)", f"{rsi:.1f}", "overbought", "bearish")
    elif rsi <= 30:
        add("RSI (14)", f"{rsi:.1f}", "oversold", "bullish")
    elif rsi > 55:
        add("RSI (14)", f"{rsi:.1f}", "bullish momentum", "bullish")
    elif rsi < 45:
        add("RSI (14)", f"{rsi:.1f}", "bearish momentum", "bearish")
    else:
        add("RSI (14)", f"{rsi:.1f}", "neutral", "neutral")
    h = row["macd_hist"]
    add("MACD histogram", f"{h:.6g}", "MACD above signal line" if h > 0 else "MACD below signal line",
        "bullish" if h > 0 else "bearish")
    c = row["close"]
    add("Close vs SMA 50", f"{(c / row['sma_50'] - 1) * 100:+.2f}%",
        "above SMA 50" if c > row["sma_50"] else "below SMA 50", "bullish" if c > row["sma_50"] else "bearish")
    add("Close vs SMA 20", f"{(c / row['sma_20'] - 1) * 100:+.2f}%",
        "above SMA 20" if c > row["sma_20"] else "below SMA 20", "bullish" if c > row["sma_20"] else "bearish")
    up = row["ema_12"] > row["ema_26"]
    add("EMA 12 vs EMA 26", f"{(row['ema_12'] / row['ema_26'] - 1) * 100:+.2f}%",
        "short EMA above long EMA" if up else "short EMA below long EMA", "bullish" if up else "bearish")
    bp = row["bb_pos"]
    if bp > 1:
        add("Bollinger position", f"{bp:.2f}", "closed above upper band (stretched)", "bearish")
    elif bp < 0:
        add("Bollinger position", f"{bp:.2f}", "closed below lower band (stretched)", "bullish")
    else:
        add("Bollinger position", f"{bp:.2f}", "inside bands", "neutral")
    vr, body = row["vol_ratio"], row["body"]
    if vr >= 1.5:
        add("Volume vs 20-avg", f"{vr:.2f}x", "high-volume " + ("up" if body > 0 else "down") + " candle",
            "bullish" if body > 0 else "bearish")
    else:
        add("Volume vs 20-avg", f"{vr:.2f}x", "normal/low volume", "neutral")
    tb = row["taker_buy_ratio"]
    if pd.notna(tb):
        add("Taker buy ratio", f"{tb:.2f}", "buyers dominate" if tb > 0.55 else "sellers dominate" if tb < 0.45
            else "balanced", "bullish" if tb > 0.55 else "bearish" if tb < 0.45 else "neutral")
    add("ATR (14)", f"{row['atr_14']:.6g}", f"{row['atr_pct'] * 100:.2f}% of price", "neutral")
    return out


def _empty(symbol, interval, status, message):
    return {"status": status, "message": message, "signal": None, "raw_signal": None, "symbol": symbol,
            "interval": interval, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reasons": [], "warnings": [], "indicators": [], "risk": {}, "quality": {}, "sentiment": None}


def generate_signal(symbol: str, interval: str, settings: dict, sentiment=None,
                    allow_train: bool = True, force_retrain: bool = False) -> dict:
    try:
        bundle = get_bundle(symbol, interval, int(settings["history_candles"]), float(settings["retrain_hours"]),
                            force=force_retrain, allow_train=allow_train)
    except BinanceError as e:
        return _empty(symbol, interval, "ERROR", str(e))
    except InsufficientDataError as e:
        return _empty(symbol, interval, "INSUFFICIENT_DATA", str(e))
    if bundle is None:
        return _empty(symbol, interval, "NO_MODEL", "No trained model yet for this pair/timeframe.")

    try:
        df, _ = get_klines(symbol, interval, 300, ttl=10)
    except BinanceError as e:
        return _empty(symbol, interval, "ERROR", str(e))
    closed = closed_only(df)
    if len(closed) < 120:
        return _empty(symbol, interval, "INSUFFICIENT_DATA", f"Only {len(closed)} completed candles available.")
    last_close = closed["close_time"].iloc[-1]
    age = (pd.Timestamp.now(tz="UTC") - last_close).total_seconds()
    if age > 2 * TF_SECONDS[interval] + 180:
        return _empty(symbol, interval, "STALE_DATA",
                      f"Latest completed candle closed {age / 60:.0f} min ago - data looks stale, signal blocked.")

    feat = add_features(closed)
    row = feat.iloc[-1]
    if row[FEATURE_COLS].isna().any() or pd.isna(row["atr_14"]):
        return _empty(symbol, interval, "INSUFFICIENT_DATA", "Indicators are not warmed up yet (too little history).")

    X = row[FEATURE_COLS].to_frame().T.astype(float)
    p_lr = float(bundle["models"]["logreg"].predict_proba(X)[0, 1])
    p_rf = float(bundle["models"]["rf"].predict_proba(X)[0, 1])
    p = (p_lr + p_rf) / 2
    agree = (p_lr >= 0.5) == (p_rf >= 0.5)
    buy_thr, sell_thr = float(settings["buy_thr"]), float(settings["sell_thr"])

    raw = "BUY" if p >= buy_thr else "SELL" if p <= sell_thr else "WAIT"
    signal, reasons, downgrades, warnings = raw, [], [], []
    reasons.append(f"Ensemble score P(next candle closes higher) = {p:.1%} "
                   f"(Logistic Regression {p_lr:.1%}, Random Forest {p_rf:.1%}). "
                   f"BUY needs >= {buy_thr:.0%}, SELL needs <= {sell_thr:.0%}.")

    # market trend
    c = row["close"]
    ts = (1 if c > row["sma_50"] else -1) + (1 if row["ema_12"] > row["ema_26"] else -1) + \
         (1 if row["macd_hist"] > 0 else -1)
    trend = "UP" if ts >= 2 else "DOWN" if ts <= -2 else "SIDEWAYS"
    reasons.append(f"Trend (SMA50 / EMA12-26 / MACD): {trend}.")

    if raw != "WAIT" and not agree:
        signal = "WAIT"
        downgrades.append("the two models disagree on direction")
    if signal == "BUY" and trend == "DOWN":
        signal = "WAIT"
        downgrades.append("BUY would go against a clear down-trend")
    if signal == "SELL" and trend == "UP":
        signal = "WAIT"
        downgrades.append("SELL would go against a clear up-trend")
    if signal == "BUY" and row["rsi_14"] >= 75:
        signal = "WAIT"
        downgrades.append(f"RSI {row['rsi_14']:.0f} is overbought")
    if signal == "SELL" and row["rsi_14"] <= 25:
        signal = "WAIT"
        downgrades.append(f"RSI {row['rsi_14']:.0f} is oversold")

    if sentiment:
        reasons.append(f"News sentiment ({sentiment['scope']} headlines, keyword-based, n={sentiment['n']}): "
                       f"{sentiment['label']} ({sentiment['score']:+.2f}).")
        if sentiment["n"] >= 2 and signal == "BUY" and sentiment["score"] <= -0.25:
            signal = "WAIT"
            downgrades.append("recent news sentiment is clearly negative")
        if sentiment["n"] >= 2 and signal == "SELL" and sentiment["score"] >= 0.25:
            signal = "WAIT"
            downgrades.append("recent news sentiment is clearly positive")
    else:
        warnings.append("News/sentiment unavailable - signal uses models and indicators only.")

    edge = bundle["edge"]
    quality = {"ensemble_accuracy": edge["ensemble_accuracy"], "baseline_accuracy": edge["baseline_accuracy"],
               "has_edge": edge["has_edge"], "n_test": bundle["data"]["n_test"],
               "f1": bundle["metrics"]["ensemble"]["f1"], "precision": bundle["metrics"]["ensemble"]["precision"],
               "model_age_h": age_hours(bundle), "trained_at": bundle["trained_at"],
               "test_range": f"{bundle['data']['test_start'][:10]} to {bundle['data']['test_end'][:10]}"}
    if not edge["has_edge"]:
        msg = (f"Out-of-sample accuracy {edge['ensemble_accuracy']:.1%} did not beat the baseline "
               f"{edge['baseline_accuracy']:.1%} by {edge['margin_required']:.0%} - the model has no demonstrated edge here.")
        if settings.get("require_edge", True) and signal != "WAIT":
            signal = "WAIT"
            downgrades.append("the model has no demonstrated out-of-sample edge (see Analytics)")
        warnings.append(msg)
    if bundle.get("_retrain_error"):
        warnings.append("Model retraining failed, using the older model: " + bundle["_retrain_error"][:120])
    if quality["model_age_h"] > 2 * float(settings["retrain_hours"]):
        warnings.append(f"Model is {quality['model_age_h']:.0f} h old.")

    if downgrades and raw != "WAIT":
        reasons.append(f"Raw model signal was {raw}, downgraded to WAIT because: " + "; ".join(downgrades) + ".")
    elif signal == "WAIT" and raw == "WAIT":
        reasons.append("Score is between the SELL and BUY thresholds - no clear edge for the next candle.")

    view = _view(row)
    if signal in ("BUY", "SELL"):
        want = "bullish" if signal == "BUY" else "bearish"
        n_al = sum(v["bias"] == want for v in view)
        reasons.append(f"{n_al} of {sum(v['bias'] != 'neutral' for v in view)} directional indicators agree with {signal}.")

    atr_v = float(row["atr_14"])
    atr_pct_hist = feat["atr_pct"].dropna().tail(200)
    pct_rank = float((atr_pct_hist <= row["atr_pct"]).mean())
    regime = "low" if pct_rank < 0.33 else "medium" if pct_rank < 0.66 else "high"
    risk = {"atr": atr_v, "atr_pct": float(row["atr_pct"]), "vol_regime": regime,
            "sl_mult": SL_ATR_MULT, "tp_mult": TP_ATR_MULT, "stop": None, "target": None,
            "stop_dist_pct": None, "rr": TP_ATR_MULT / SL_ATR_MULT}
    if signal == "BUY":
        risk.update(stop=c - SL_ATR_MULT * atr_v, target=c + TP_ATR_MULT * atr_v)
    elif signal == "SELL":
        risk.update(stop=c + SL_ATR_MULT * atr_v, target=c - TP_ATR_MULT * atr_v)
    if risk["stop"]:
        risk["stop_dist_pct"] = SL_ATR_MULT * atr_v / c

    return {
        "status": "OK", "message": "", "signal": signal, "raw_signal": raw, "symbol": symbol, "interval": interval,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candle_open_time": closed["open_time"].iloc[-1].isoformat(),
        "candle_close_time": last_close.isoformat(), "price": float(c),
        "score": p, "p_logreg": p_lr, "p_rf": p_rf, "models_agree": agree, "trend": trend,
        "indicators": view, "reasons": reasons, "warnings": warnings, "risk": risk,
        "quality": quality, "sentiment": sentiment,
    }
