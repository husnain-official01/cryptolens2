"""Login / register / demo."""
import streamlit as st

from core import db
from core.config import DEMO_PASSWORD, DEMO_USERNAME
from core.ui import logo_svg


def _login(user):
    st.session_state["user"] = user
    st.session_state["page"] = "Dashboard"
    st.session_state["token"] = db.create_session(user["id"])
    st.query_params["t"] = st.session_state["token"]
    st.rerun()


def render():
    st.markdown(f'<div class="cl-hero"><div class="logo">{logo_svg(76)}</div><div class="t">Crypto<span>Lens</span></div>'
                '<div class="s">See the market the way a trader does - then let the data explain it.</div></div>'
                '<div class="cl-feats"><div><b>Live markets</b>7 pairs x 5 timeframes from Binance</div>'
                '<div><b>ML signals</b>BUY / SELL / WAIT with reasons</div><div><b>News aware</b>Headline sentiment per coin</div>'
                '<div><b>Paper trading</b>Practise with virtual funds</div></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        t1, t2 = st.tabs(["Login", "Register"])
        with t1:
            with st.form("login_form"):
                u = st.text_input("Username", key="li_user")
                p = st.text_input("Password", type="password", key="li_pass")
                ok = st.form_submit_button("Log in", type="primary")
            if ok:
                user = db.authenticate(u, p)
                if user:
                    _login(user)
                else:
                    st.error("Wrong username or password.")
        with t2:
            with st.form("reg_form"):
                u = st.text_input("Choose a username (3-30 chars)", key="rg_user")
                p = st.text_input("Password (min 6 chars)", type="password", key="rg_pass")
                p2 = st.text_input("Repeat password", type="password", key="rg_pass2")
                ok = st.form_submit_button("Create account", type="primary")
            if ok:
                if p != p2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        uid = db.create_user(u, p)
                        _login({"id": uid, "username": u.strip(), "is_demo": False})
                    except db.AuthError as e:
                        st.error(str(e))
            st.caption("No email needed. Each account gets its own virtual 10,000 USDT paper portfolio and saved settings.")
        st.divider()
        if st.button("Try the demo account", key="demo_btn"):
            _login(db.authenticate(DEMO_USERNAME, DEMO_PASSWORD))
        st.caption(f"Demo login: {DEMO_USERNAME} / {DEMO_PASSWORD}. The demo account only shares the virtual portfolio - all market data is live.")
    st.markdown('<div class="cl-foot">Paper trading only. No real money, no exchange keys. Educational - not financial advice.</div>',
                unsafe_allow_html=True)
