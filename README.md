# CryptoLens - Crypto Data Science and Trading Intelligence (Streamlit)

Live Binance public data -> ML next-candle signals (BUY / SELL / WAIT) -> paper trading with virtual funds.
**No real money, no deposits/withdrawals, no exchange orders, no Binance API keys.**

## Quick start (Windows 11)
1. Install Python 3.9 or newer from python.org (tick "Add python.exe to PATH").
2. Unzip the project, double-click **`run_windows.bat`** (creates a virtual environment, installs requirements, starts the app).
3. Your browser opens at http://localhost:8501. Use **Try the demo account** (demo / demo1234) or register (username + password, no email).

Manual way: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, `streamlit run app.py`.
Linux/macOS: `./run.sh`.

## What is inside
| Area | Where | Notes |
|---|---|---|
| Login / register / demo, sessions | `views/auth_page.py`, `core/db.py` | PBKDF2-SHA256 hashed passwords, SQLite. Refreshing the page keeps you logged in for 12 h (token in the URL - do not share the URL). |
| Live dashboard | `views/dashboard.py`, `core/binance.py` | 7 pairs x 5 timeframes (15m, 30m, 1h, 4h, 1d) = 35 combinations. Candles, volume, 24h stats, SMA/EMA/Bollinger/RSI/MACD, auto-refresh. |
| Data science pipeline | `core/features.py`, `core/ml.py` | Cleaning, 20 features (RSI, MACD, SMA, EMA, Bollinger, ATR, volume, returns, volatility), chronological split, Logistic Regression + Random Forest, baselines. |
| Signal engine | `core/signals.py`, `core/news.py` | Completed candles only. Model probability + trend + RSI + keyword news sentiment. Shows pair, timeframe, timestamp, score, indicators, reasons, risk. Scanner for all 35 combinations. |
| Paper trading | `views/paper_page.py`, `core/paper.py` | Execute a signal (button) or manual BUY/SELL, virtual balance, fees, SL/TP, open/closed positions, history, win rate, P/L analytics. Stored in SQLite (`data/cryptolens.db`). |
| Analytics | `views/analytics.py` | Data summary, 6 EDA charts, model comparison, confusion matrices, feature importance, backtest (total return, win rate, profit factor, max drawdown) vs baselines. |
| Notebook | `notebooks/CryptoLens_Data_Science.ipynb` | Full workflow. `pip install -r requirements-notebook.txt`, then `jupyter notebook`. Fetches live data when you run it. |
| Report + slides | `tools/` | **One command builds your course report (PDF, 5-8 pages) and presentation (PPTX, 10 slides) from LIVE data** - see "Submission files" below. |
| Tests | `tests/` | `python -m pytest tests -q` (uses a clearly labelled synthetic feed, offline). |

## How the ML is done (leakage control)
* **Target**: 1 if the next candle closes strictly higher than the current close, else 0.
* **Features** use only past data; the last (still forming) candle is never used.
* **Split**: oldest 80% train / newest 20% test, no shuffling, 1-candle purge between them. Scaler is fitted on train only.
* Reported metrics (Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix) are out-of-sample. Live models are refit on all labelled history.
* **Signal rules**: BUY if ensemble P(up) >= 0.55, SELL if <= 0.45 (adjustable). Downgraded to WAIT when models disagree, against a clear trend, RSI extreme, news clearly opposite, or (default) when the model did not beat the baseline out-of-sample. Expect many WAITs - next-candle direction is hard to predict, and the app says so instead of inflating confidence.

## Honest limitations
* Accuracy for next-candle crypto prediction is typically 50-55%. Nothing here is a profit guarantee or financial advice.
* News sentiment is a simple keyword score over RSS headlines (CoinDesk, Cointelegraph, Decrypt). If feeds fail, signals run without it and say so.
* Paper fills use the live price minus fee; no slippage or order-book depth. Stop-loss/take-profit are checked only while the Paper Trading page is open (not a background service).
* Backtests are long-only, include fees, exclude slippage.

## Deployment
* **Netlify cannot run this app** (Python server + SQLite). Run locally, or use Streamlit Community Cloud / Render / Hugging Face Spaces. Binance may block some cloud server locations (HTTP 451); the app then shows a clear error and **never** fakes prices. The client falls back to `data-api.binance.vision`.
* SQLite on free cloud hosts can reset on restart.

## First-run live checklist
1. Dashboard shows 7 prices and a chart, and the sidebar says "Binance data: connected via ...".
2. Signals -> Scanner -> "Scan all 35 combinations" (first run trains models, ~1-3 min).
3. Paper Trading -> Manual BUY -> Open positions -> Close.
If step 1 shows an error, Binance is not reachable from your network (VPN/firewall/region).

## Troubleshooting
* Port busy: `streamlit run app.py --server.port 8502`.
* Slow laptop: Settings -> Training candles 1500, refresh interval 30 s.
* Reset everything: stop the app and delete the `data/` folder contents.

## Submission files (report + slides) from your own live run
All numbers, tables and charts in the report and slides come from a real run on live Binance data on YOUR computer (nothing is typed in by hand):

    pip install -r requirements-report.txt
    python tools/build_submission.py --symbol BTCUSDT --interval 1h

Output folder `submission/`: `CryptoLens_Report.pdf`, `CryptoLens_Presentation.pptx`, `figures/`, `results.json` and `data_snapshot_*.csv` (the exact data used).
Takes about 1-2 minutes (it trains 7 pairs for the comparison table; add `--no-pairs` to skip). Edit your name/roll number/date at the top of `tools/make_report.py` and `tools/make_slides.py`.
Results change with the market, so build once, keep that folder, and use the same numbers in your notebook and viva.
Also run the notebook with internet and save it WITH outputs, as the course template requires.
