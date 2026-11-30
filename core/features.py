"""Feature engineering. Every feature at row t uses data up to and including candle t only
(rolling / EWM windows look backwards), so there is no look-ahead leakage."""
import numpy as np
import pandas as pd

# Stationary (scale-free) columns fed to the ML models
FEATURE_COLS = [
    "ret_1", "ret_3", "ret_5",            # returns
    "rsi_14",                             # RSI
    "macd_n", "macd_hist_n",              # MACD (normalised by price)
    "close_sma10", "close_sma20", "close_sma50", "close_ema12",   # SMA / EMA distance
    "bb_width", "bb_pos",                 # Bollinger Bands
    "atr_pct",                            # ATR
    "vol_ratio", "vol_chg", "taker_buy_ratio",   # volume
    "volat_10", "volat_20",               # volatility
    "body", "range_pct",                  # candle shape
]


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = ru / rd.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask((rd == 0) & (ru > 0), 100.0)
    out = out.mask((rd == 0) & (ru == 0) & ru.notna(), 50.0)
    return out


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().reset_index(drop=True)
    c, h, l, o, v = d["close"], d["high"], d["low"], d["open"], d["volume"]

    d["ret_1"] = c.pct_change()
    d["ret_3"] = c.pct_change(3)
    d["ret_5"] = c.pct_change(5)
    d["log_ret"] = np.log(c / c.shift(1))

    for n in (10, 20, 50):
        d[f"sma_{n}"] = c.rolling(n).mean()
    d["ema_12"] = c.ewm(span=12, adjust=False, min_periods=12).mean()
    d["ema_26"] = c.ewm(span=26, adjust=False, min_periods=26).mean()

    d["rsi_14"] = rsi(c, 14)

    d["macd"] = d["ema_12"] - d["ema_26"]
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    std20 = c.rolling(20).std(ddof=0)
    d["bb_mid"] = d["sma_20"]
    d["bb_upper"] = d["bb_mid"] + 2 * std20
    d["bb_lower"] = d["bb_mid"] - 2 * std20

    d["atr_14"] = atr(h, l, c, 14)
    d["vol_sma_20"] = v.rolling(20).mean()

    # ---- scale-free model features
    d["macd_n"] = d["macd"] / c
    d["macd_hist_n"] = d["macd_hist"] / c
    for n in (10, 20, 50):
        d[f"close_sma{n}"] = c / d[f"sma_{n}"] - 1
    d["close_ema12"] = c / d["ema_12"] - 1
    d["bb_width"] = (d["bb_upper"] - d["bb_lower"]) / d["bb_mid"]
    band = (d["bb_upper"] - d["bb_lower"]).replace(0, np.nan)
    d["bb_pos"] = (c - d["bb_lower"]) / band
    d["atr_pct"] = d["atr_14"] / c
    d["vol_ratio"] = v / d["vol_sma_20"].replace(0, np.nan)
    d["vol_chg"] = v.pct_change()
    d["taker_buy_ratio"] = d["taker_buy_base"] / v.replace(0, np.nan) if "taker_buy_base" in d else np.nan
    d["volat_10"] = d["ret_1"].rolling(10).std()
    d["volat_20"] = d["ret_1"].rolling(20).std()
    d["body"] = (c - o) / o
    d["range_pct"] = (h - l) / c

    d = d.replace([np.inf, -np.inf], np.nan)
    return d


def label_frame(feat: pd.DataFrame) -> pd.DataFrame:
    """Adds the prediction target.

    target = 1 if the NEXT candle's close is strictly higher than this candle's close, else 0.
    next_ret is the realised return over that next candle (used only for evaluation/backtests).
    The last candle has no label (its future is unknown) and is never used for training.
    """
    d = feat.copy()
    nxt = d["close"].shift(-1)
    d["next_ret"] = nxt / d["close"] - 1
    d["target"] = np.where(nxt.notna(), (nxt > d["close"]).astype(float), np.nan)
    return d
