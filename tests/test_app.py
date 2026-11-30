"""End-to-end UI smoke tests using Streamlit's headless AppTest (synthetic API responses, offline)."""
import os
import pytest
from streamlit.testing.v1 import AppTest

from core import db, paper
from core.config import DEFAULT_SETTINGS


def _app():
    return AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"), default_timeout=240)


def _assert_clean(at, where=""):
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"
    assert not at.error or all("unavailable" not in e.value for e in at.error), [e.value for e in at.error]


def _btn(at, prefix):
    for b in at.button:
        if b.label.startswith(prefix):
            return b
    raise AssertionError(f"button '{prefix}' not found; have {[b.label for b in at.button]}")


@pytest.fixture(scope="module")
def logged_in():
    at = _app().run()
    _assert_clean(at, "login page")
    assert any("Log in" in b.label for b in at.button)
    # register flow with validation
    at.text_input(key="rg_user").set_value("newuser1")
    at.text_input(key="rg_pass").set_value("abc12345")
    at.text_input(key="rg_pass2").set_value("different")
    [b for b in at.button if b.label == "Create account"][0].click().run()
    assert any("do not match" in e.value for e in at.error)
    at.text_input(key="rg_pass2").set_value("abc12345")
    [b for b in at.button if b.label == "Create account"][0].click().run()
    _assert_clean(at, "after register")
    assert at.session_state["user"]["username"] == "newuser1"
    return at


def test_wrong_login_and_demo():
    at = _app().run()
    at.text_input(key="li_user").set_value("demo")
    at.text_input(key="li_pass").set_value("nope")
    [b for b in at.button if b.label == "Log in"][0].click().run()
    assert any("Wrong username" in e.value for e in at.error)
    at.button(key="demo_btn").click().run()
    assert at.session_state["user"]["is_demo"]
    _assert_clean(at, "demo dashboard")
    assert len(at.metric) >= 6            # live stats rendered


def test_every_page_renders(logged_in):
    at = logged_in
    for page in ["Dashboard", "Signals", "Paper Trading", "Analytics", "Settings"]:
        at.radio(key="page").set_value(page).run()
        _assert_clean(at, page)


def test_dashboard_train_and_signal(logged_in):
    at = logged_in
    at.radio(key="page").set_value("Dashboard").run()
    btns = [b for b in at.button if b.key == "dash_train"]
    if btns:
        btns[0].click().run()
        _assert_clean(at, "dashboard train")


def test_scanner_all_35(logged_in):
    at = logged_in
    at.radio(key="page").set_value("Signals").run()
    at.button(key="scan_btn").click().run()
    _assert_clean(at, "scanner")
    state = at.session_state["scan"]
    assert len(state["rows"]) == 35
    assert all(r["status"] == "OK" for r in state["rows"]), {r["status"] for r in state["rows"]}


def test_analytics_tabs(logged_in):
    at = logged_in
    at.radio(key="page").set_value("Analytics").run()
    _assert_clean(at, "analytics")
    assert len(at.tabs) >= 5


def test_settings_persist(logged_in):
    at = logged_in
    uid = at.session_state["user"]["id"]
    at.radio(key="page").set_value("Settings").run()
    at.toggle(key="theme_toggle").set_value(True).run()
    assert db.load_settings(uid)["theme"] == "light"
    at.toggle(key="theme_toggle").set_value(False).run()
    assert db.load_settings(uid)["theme"] == "dark"


def test_paper_trading_manual_and_auto(logged_in):
    at = logged_in
    uid = at.session_state["user"]["id"]
    db.save_settings(uid, {"buy_thr": 0.5, "sell_thr": 0.5, "require_edge": False})
    at.radio(key="page").set_value("Paper Trading").run()
    _assert_clean(at, "paper page")
    # manual BUY via the form
    _btn(at, "Place paper order").click().run()
    _assert_clean(at, "manual order")
    assert len(paper.trades_df(uid, "OPEN")) == 1
    # auto execution if the live (synthetic) signal is BUY/SELL
    ex = [b for b in at.button if b.label.startswith("Execute")]
    if ex:
        ex[0].click().run()
        _assert_clean(at, "auto execute")
    # close everything
    at.radio(key="page").set_value("Paper Trading").run()
    for b in [b for b in at.button if b.key == "close_all"]:
        b.click().run()
    _assert_clean(at, "close")
    closed = paper.trades_df(uid, "CLOSED")
    assert len(closed) >= 1 and closed["pnl"].notna().all()
    at.radio(key="page").set_value("Paper Trading").run()
    _assert_clean(at, "paper after trades")
    db.save_settings(uid, {k: DEFAULT_SETTINGS[k] for k in ("buy_thr", "sell_thr", "require_edge")})


def test_logout(logged_in):
    at = logged_in
    at.button(key="logout").click().run()
    assert at.session_state["user"] is None if "user" in at.session_state else True
    _assert_clean(at, "after logout")
