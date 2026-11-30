"""Central configuration for CryptoLens."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CRYPTOLENS_DATA_DIR", BASE_DIR / "data"))
MODEL_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "cryptolens.db"

APP_NAME = "CryptoLens"

PAIRS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT"]
PAIR_LABEL = {p: p[:-4] + "/USDT" for p in PAIRS}
TIMEFRAMES = ["15m", "30m", "1h", "4h", "1d"]
TF_SECONDS = {"15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}

# Binance PUBLIC market-data hosts only (no API key is ever needed or used).
# data-api.binance.vision is Binance's public market-data mirror and is the
# best fallback when api.binance.com is blocked for your location / host.
BINANCE_HOSTS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
]

# Risk model used by the signal engine / paper trading (ATR multiples)
SL_ATR_MULT = 1.5
TP_ATR_MULT = 2.0
MIN_ORDER_USDT = 10.0

SESSION_HOURS = 12
PBKDF2_ITERATIONS = 200_000
DEMO_USERNAME = "demo"
DEMO_PASSWORD = "demo1234"

DEFAULT_SETTINGS = {
    "theme": "dark",            # dark | light
    "default_pair": "BTCUSDT",
    "default_tf": "1h",
    "refresh_secs": 15,         # dashboard auto-refresh (0 = off)
    "fee_pct": 0.10,            # paper-trading fee per side, in percent
    "buy_thr": 0.55,            # BUY if ensemble P(up) >= this
    "sell_thr": 0.45,           # SELL if ensemble P(up) <= this
    "require_edge": True,       # BUY/SELL only if model beat the baseline out-of-sample
    "risk_pct": 1.0,            # % of equity risked per trade (position sizing hint)
    "history_candles": 3000,    # candles used for training
    "retrain_hours": 12,        # retrain a model when older than this
    "initial_balance": 10000.0, # virtual USDT balance (used on account reset)
}
