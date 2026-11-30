"""Live market dashboard."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from core import binance, news
from core.binance import BinanceError
from core.charts import candle_chart
from core.config import PAIR_LABEL, PAIRS, TIMEFRAMES
from core.features import add_features
from core.signals import generate_signal
from core.config import TF_SECONDS
from core.ui import (api_error, esc, fmt_big, fmt_price, is_dark, plot, show_table, Raw)
from views.common import render_signal


def _sparkline(closes, up):
    if closes is None or len(closes) < 3:
        return ""
    lo, hi = min(closes), max(closes)
    rng = (hi - lo) or 1.0
    pts = " ".join("%.1f,%.1f" % (i * 80 / (len(closes) - 1), 24 - (c - lo) / rng * 22 - 1) for i, c in enumerate(closes))
    col = "var(--up)" if up else "var(--down)"
    return ('<svg class="spark" width="80" height="24" viewBox="0 0 80 24"><polyline fill="none" stroke="%s" '
            'stroke-width="1.6" stroke-linejoin="round" points="%s"/></svg>' % (col, pts))


def _spark_data():
    """Last 24 hourly closes per pair (real candles); silently skipped if unavailable."""
    def one(sym):
        try:
            d, _ = binance.get_klines(sym, "1h", 24, ttl=60)
            return sym, d["close"].tolist()
        except BinanceError:
            return sym, None
    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(ex.map(one, PAIRS))


def _strip(tickers, selected):
    last = st.session_state.setdefault("_last_px", {})
    spark = _spark_data()
    cells = []
    for s in PAIRS:
        t = tickers[s]
        cls = "cl-up" if t["change_pct"] >= 0 else "cl-down"
        sel = " sel" if s == selected else ""
        prev = last.get(s)
        flash = "" if prev is None or prev == t["last"] else (" flash-up" if t["last"] > prev else " flash-down")
        last[s] = t["last"]
        cells.append(f'<div class="cl-tick{sel}{flash}"><div class="sym">{PAIR_LABEL[s]}</div>'
                     f'<div class="px">{fmt_price(t["last"])}</div><div class="ch {cls}">{t["change_pct"]:+.2f}% 24h</div>'
                     f'{_sparkline(spark.get(s), t["change_pct"] >= 0)}</div>')
    st.markdown(f'<div class="cl-ticker">{"".join(cells)}</div>', unsafe_allow_html=True)


def _live(symbol, tf, n_show, overlays, panels, dark, S):
    try:
        tickers = binance.get_tickers(PAIRS, ttl=3)
        df, rep = binance.get_klines(symbol, tf, 600, ttl=4)
    except BinanceError as e:
        api_error(str(e))
        return
    _strip(tickers, symbol)
    feat = add_features(df)
    t = tickers[symbol]
    c = st.columns(6)
    c[0].metric("Last price", fmt_price(t["last"]), f"{t['change_pct']:+.2f}% (24h)")
    c[1].metric("24h high", fmt_price(t["high"]))
    c[2].metric("24h low", fmt_price(t["low"]))
    c[3].metric("24h volume", f"{fmt_big(t['volume'])} {symbol[:-4]}")
    c[4].metric("24h quote volume", f"{fmt_big(t['quote_volume'])} USDT")
    c[5].metric("24h trades", f"{t['trades']:,}")

    now = pd.Timestamp(binance.server_time_ms(), unit="ms", tz="UTC")
    secs_left = max(0, int((df["close_time"].iloc[-1] - now).total_seconds()))
    prev = st.session_state.get("_dash_prev")
    flash = "" if prev is None or prev[0] != symbol or prev[1] == t["last"] else (" flash-up" if t["last"] > prev[1] else " flash-down")
    st.session_state["_dash_prev"] = (symbol, t["last"])
    cls = "cl-up" if t["change_pct"] >= 0 else "cl-down"
    st.markdown(
        f'<div class="cl-livebar{flash}"><div class="cl-tick" style="border:none;background:none;padding:0"><span class="big px {cls}">{fmt_price(t["last"])}</span></div>'
        f'<span class="cl-live"><i></i>LIVE</span>'
        f'<span class="meta">{PAIR_LABEL[symbol]} &middot; {tf} candle closes in <b>{secs_left // 60:02d}:{secs_left % 60:02d}</b></span>'
        f'<span class="meta">Updated {datetime.now().strftime("%H:%M:%S")}</span></div>', unsafe_allow_html=True)
    fig = candle_chart(feat.tail(n_show), overlays, panels, dark, last_price=t["last"],
                       step_seconds=TF_SECONDS[tf], uirev=f"{symbol}-{tf}-{n_show}")
    plot(fig, key=f"dash_chart_{symbol}_{tf}")
    st.caption(f"Live from Binance public API ({binance.STATUS['host']}). The shaded last candle is still forming - drag to pan, scroll to zoom "
               f"(your zoom is kept on refresh). Candles loaded: {rep['clean_rows']} (gaps: {rep['gaps']}).")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### Latest signal for this pair / timeframe")
        sent = None
        try:
            sent = news.sentiment_for(symbol)
        except Exception:
            sent = None
        sig = generate_signal(symbol, tf, S, sent, allow_train=False)
        if sig["status"] == "NO_MODEL":
            st.info("No model trained for this pair/timeframe yet.")
            if st.button("Train model and generate signal", key="dash_train", type="primary"):
                with st.spinner("Downloading history and training models..."):
                    sig = generate_signal(symbol, tf, S, sent, allow_train=True)
                render_signal(sig, detailed=False)
                st.caption("Open the Signals page for full reasoning and risk details.")
        else:
            render_signal(sig, detailed=False)
    with right:
        st.markdown("##### Last completed candles")
        d = binance.closed_only(df).tail(6).iloc[::-1]
        show_table(pd.DataFrame({
            "Open time (UTC)": d["open_time"].dt.strftime("%m-%d %H:%M"),
            "Open": d["open"].map(fmt_price), "High": d["high"].map(fmt_price),
            "Low": d["low"].map(fmt_price), "Close": d["close"].map(fmt_price),
            "Volume": d["volume"].map(fmt_big)}))


def render(user, S):
    st.markdown("## Live Market Dashboard")
    c1, c2, c3 = st.columns([1.2, 2.2, 2.6])
    symbol = c1.selectbox("Pair", PAIRS, index=PAIRS.index(S["default_pair"]), format_func=PAIR_LABEL.get, key="dash_pair")
    tf = c2.radio("Timeframe", TIMEFRAMES, index=TIMEFRAMES.index(S["default_tf"]), horizontal=True, key="dash_tf")
    n_show = c3.select_slider("Candles shown", [60, 100, 150, 200, 300, 500], value=150, key="dash_n")
    o1, o2 = st.columns(2)
    overlays = o1.multiselect("Overlays", ["SMA 20", "SMA 50", "EMA 12", "EMA 26", "Bollinger Bands"],
                              default=["SMA 20", "SMA 50"], key="dash_overlays")
    panels = o2.multiselect("Indicator panels", ["RSI", "MACD"], default=["RSI"], key="dash_panels")
    secs = int(S["refresh_secs"])
    runner = st.fragment(run_every=(secs if secs > 0 else None))(_live)
    runner(symbol, tf, n_show, overlays, panels, is_dark(S["theme"]), S)
    if secs == 0:
        st.caption("Auto-refresh is off (Settings). Rerun the page to refresh.")
