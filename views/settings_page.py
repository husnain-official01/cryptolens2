"""Persistent per-user settings."""
import streamlit as st

from core import binance, db, ml, paper
from core.config import DEFAULT_SETTINGS, PAIR_LABEL, PAIRS, TIMEFRAMES


def render(user, S):
    st.markdown("## Settings")
    with st.form("settings_form"):
        st.markdown("##### Appearance and defaults")
        a, b, c = st.columns(3)
        theme = a.radio("Theme", ["dark", "light"], index=0 if S["theme"] == "dark" else 1, horizontal=True)
        pair = b.selectbox("Default pair", PAIRS, index=PAIRS.index(S["default_pair"]), format_func=PAIR_LABEL.get)
        tf = c.selectbox("Default timeframe", TIMEFRAMES, index=TIMEFRAMES.index(S["default_tf"]))
        refresh = st.select_slider("Live refresh interval (seconds, 0 = off)", [0, 5, 10, 15, 30, 60], value=int(S["refresh_secs"]) if int(S["refresh_secs"]) in (0, 5, 10, 15, 30, 60) else 15)
        st.markdown("##### Signal engine")
        d, e = st.columns(2)
        buy = d.slider("BUY threshold (ensemble P(up) at or above)", 0.50, 0.75, float(S["buy_thr"]), 0.01)
        sell = e.slider("SELL threshold (ensemble P(up) at or below)", 0.25, 0.50, float(S["sell_thr"]), 0.01)
        edge = st.checkbox("Only issue BUY/SELL when the model beat the baseline out-of-sample (recommended)", value=bool(S["require_edge"]))
        f, g, h = st.columns(3)
        hist = f.select_slider("Training candles", [1000, 1500, 2000, 3000, 4000, 5000], value=int(S["history_candles"]) if int(S["history_candles"]) in (1000, 1500, 2000, 3000, 4000, 5000) else 3000)
        rt = g.select_slider("Retrain models after (hours)", [1, 3, 6, 12, 24, 48], value=int(S["retrain_hours"]) if int(S["retrain_hours"]) in (1, 3, 6, 12, 24, 48) else 12)
        risk = h.number_input("Risk per trade (% of capital)", 0.1, 5.0, float(S["risk_pct"]), 0.1)
        st.markdown("##### Paper trading (virtual)")
        i, j = st.columns(2)
        fee = i.number_input("Fee per side (%)", 0.0, 1.0, float(S["fee_pct"]), 0.01, help="Binance spot taker fee is about 0.10%.")
        bal = j.number_input("Starting virtual balance (USDT) used on account reset", 100.0, 10_000_000.0, float(S["initial_balance"]), 100.0)
        saved = st.form_submit_button("Save settings", type="primary")
    if saved:
        if sell >= buy:
            st.error("The SELL threshold must be below the BUY threshold.")
        else:
            db.save_settings(user["id"], {"theme": theme, "default_pair": pair, "default_tf": tf, "refresh_secs": refresh,
                                          "buy_thr": buy, "sell_thr": sell, "require_edge": edge, "history_candles": hist,
                                          "retrain_hours": rt, "risk_pct": risk, "fee_pct": fee, "initial_balance": bal})
            st.success("Settings saved.")
            st.rerun()

    st.markdown("##### Account")
    if user["is_demo"]:
        st.info("You are using the shared demo account (username: demo). It has its own virtual balance; the market data is still live. "
                "Register your own account to keep a private paper portfolio.")
    else:
        with st.form("pw_form"):
            o = st.text_input("Current password", type="password")
            n1 = st.text_input("New password", type="password")
            n2 = st.text_input("Repeat new password", type="password")
            if st.form_submit_button("Change password"):
                if n1 != n2:
                    st.error("New passwords do not match.")
                else:
                    try:
                        db.change_password(user["id"], o, n1)
                        st.success("Password changed.")
                    except db.AuthError as e:
                        st.error(str(e))

    st.markdown("##### Data and models")
    c1, c2 = st.columns(2)
    if c1.button("Clear trained models"):
        st.success(f"Removed {ml.clear_models()} model files. They will be retrained on demand.")
    if c2.button("Clear live data cache"):
        binance.clear_cache()
        st.success("Cache cleared.")
    st.caption("Data: Binance public market-data API (no key). News: public RSS feeds. Models: scikit-learn. "
               "Educational tool - not financial advice. Past model performance does not predict future results.")
