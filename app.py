"""CryptoLens - crypto data science and trading intelligence (Streamlit entry point)."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="CryptoLens - Trading Intelligence", page_icon=str(Path(__file__).parent / "assets" / "favicon.png"), layout="wide", initial_sidebar_state="expanded")

from core import binance, db
from core.config import APP_NAME
from core.ui import brand_html, inject_css
from views import analytics, auth_page, dashboard, paper_page, settings_page, signals_page

PAGES = ["Dashboard", "Signals", "Paper Trading", "Analytics", "Settings"]
ICONS = {"Dashboard": "📊", "Signals": "🎯", "Paper Trading": "🧪", "Analytics": "🔬", "Settings": "⚙️"}


@st.cache_resource
def _init():
    db.init_db()
    return True


def _logout():
    db.delete_session(st.session_state.get("token") or st.query_params.get("t"))
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.query_params.clear()


def main():
    _init()
    user = st.session_state.get("user")
    if user is None:
        tok = st.query_params.get("t")
        user = db.user_from_token(tok) if tok else None
        if user:
            st.session_state["user"] = user
            st.session_state["token"] = tok
    if user is None:
        inject_css("dark")
        auth_page.render()
        return

    S = db.load_settings(user["id"])
    inject_css(S["theme"])

    with st.sidebar:
        st.markdown(brand_html(38), unsafe_allow_html=True)
        st.caption(f"Signed in as **{user['username']}**" + (" (demo)" if user["is_demo"] else ""))
        if st.session_state.get("page") not in PAGES:
            st.session_state["page"] = "Dashboard"
        page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed", format_func=lambda p: f"{ICONS[p]}  {p}")
        light = st.toggle("Light mode", value=(S["theme"] == "light"), key="theme_toggle")
        if light != (S["theme"] == "light"):
            db.save_settings(user["id"], {"theme": "light" if light else "dark"})
            st.rerun()
        st.divider()
        stt = binance.STATUS
        if stt["last_ok"]:
            st.caption(f"Binance data: connected via {stt['host']}")
        elif stt["last_error"]:
            st.caption("Binance data: unreachable")
        st.caption("Paper trading only - virtual funds. Not financial advice.")
        st.button("Log out", on_click=_logout, key="logout")

    {"Dashboard": dashboard.render, "Signals": signals_page.render, "Paper Trading": paper_page.render,
     "Analytics": analytics.render, "Settings": settings_page.render}[page](user, S)


main()
