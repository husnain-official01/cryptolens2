"""Paper trading (virtual funds only): signal execution + manual orders + analytics."""
import pandas as pd
import streamlit as st

from core import binance, paper
from core.binance import BinanceError
from core.charts import bar_fig, equity_fig
from core.config import MIN_ORDER_USDT, PAIR_LABEL, PAIRS, TIMEFRAMES
from core.signals import generate_signal
from core.ui import Raw, api_error, card, esc, fmt_price, is_dark, money_html, pct_html, plot, show_table
from views.common import render_signal, ts


def _rerun():
    try:
        st.rerun(scope="fragment")
    except st.errors.StreamlitAPIException:   # not inside a fragment rerun -> full rerun
        st.rerun()


def _fee(S):
    return float(S["fee_pct"]) / 100.0


def _preview(uid, symbol, side):
    opp = "SHORT" if side == "BUY" else "LONG"
    df = paper.trades_df(uid, "OPEN")
    if not df.empty and ((df["symbol"] == symbol) & (df["side"] == opp)).any():
        return f"You have an open {opp} on {PAIR_LABEL[symbol]}: this {side} will CLOSE it at the live price."
    return ("Opens a LONG (buy)." if side == "BUY" else
            "No open LONG to sell, so this opens a simulated SHORT (1x, fully collateralised with virtual funds).")


def _sizing(S, eq, risk):
    base = eq["cash"] + eq["locked"]
    if risk.get("stop_dist_pct"):
        want = base * float(S["risk_pct"]) / 100 / risk["stop_dist_pct"]
    else:
        want = base * 0.1
    fee = _fee(S)
    cap = eq["cash"] / (1 + fee)
    return max(MIN_ORDER_USDT, round(min(want, cap * 0.95), 2)), cap


def _auto_tab(user, S, eq):
    uid = user["id"]
    st.session_state.setdefault("auto_symbol", S["default_pair"])
    st.session_state.setdefault("auto_tf", S["default_tf"])
    c1, c2 = st.columns([1.2, 3])
    symbol = c1.selectbox("Pair", PAIRS, format_func=PAIR_LABEL.get, key="auto_symbol")
    tf = c2.radio("Timeframe", TIMEFRAMES, horizontal=True, key="auto_tf")
    sig = generate_signal(symbol, tf, S, None, allow_train=True)
    if sig["status"] != "OK":
        render_signal(sig)
        return
    render_signal(sig, detailed=False)
    side = sig["signal"]
    if side == "WAIT":
        st.info("The current signal is WAIT, so there is nothing to execute. Check back after the next candle closes.")
        return
    order_side = side  # BUY or SELL
    st.caption(_preview(uid, symbol, order_side))
    size, cap = _sizing(S, eq, sig["risk"])
    if cap < MIN_ORDER_USDT:
        st.error("Not enough virtual cash for a minimum order.")
        return
    notional = st.number_input("Order size (USDT)", min_value=MIN_ORDER_USDT, max_value=float(max(cap, MIN_ORDER_USDT)),
                               value=float(min(size, cap)), step=10.0, key=f"auto_size_{symbol}_{tf}",
                               help=f"Suggested size risks {S['risk_pct']}% of capital at the ATR stop-loss.")
    st.caption(f"Fee {S['fee_pct']}% per side. Stop-loss {fmt_price(sig['risk']['stop'])} / take-profit {fmt_price(sig['risk']['target'])} "
               "are checked while this page is open.")
    if st.button(f"Execute {side} signal (paper)", type="primary", key="auto_exec"):
        fresh = generate_signal(symbol, tf, S, None, allow_train=False)
        if fresh["status"] != "OK" or fresh["signal"] != sig["signal"] or fresh["candle_close_time"] != sig["candle_close_time"]:
            st.warning("The signal changed since you viewed it (new candle or new decision). Nothing was executed - review the updated signal.")
            return
        try:
            price = binance.get_price(symbol)
            info = {k: sig[k] for k in ("signal", "score", "p_logreg", "p_rf", "candle_close_time", "price", "trend")}
            info["risk"] = sig["risk"]
            res = paper.place_order(uid, symbol, order_side, notional, price, _fee(S), source="signal", timeframe=tf,
                                    stop=sig["risk"]["stop"], target=sig["risk"]["target"], signal=info,
                                    note=f"auto {side} score {sig['score']:.3f}")
        except (BinanceError, paper.TradeError) as e:
            st.error(str(e))
            return
        if res["action"] == "opened":
            st.success(f"Paper {res['side']} opened on {PAIR_LABEL[symbol]} at {fmt_price(price)} "
                       f"(signal candle close was {fmt_price(sig['price'])}).")
        else:
            st.success(f"Closed {res['count']} position(s) at {fmt_price(price)}. Net P/L {res['pnl']:+,.2f} USDT.")
        _rerun()


def _manual_tab(user, S, eq, prices):
    uid = user["id"]
    st.markdown("Place a manual paper order at the **live Binance price**. BUY opens a long (or closes a short); "
                "SELL closes a long (or opens a simulated short).")
    with st.form("manual_order"):
        c1, c2, c3 = st.columns([1.3, 1, 1.4])
        symbol = c1.selectbox("Pair", PAIRS, format_func=PAIR_LABEL.get)
        side = c2.radio("Side", ["BUY", "SELL"], horizontal=True)
        notional = c3.number_input("Order size (USDT)", min_value=MIN_ORDER_USDT, value=max(MIN_ORDER_USDT, 100.0), step=10.0)
        d1, d2 = st.columns(2)
        sl = d1.number_input("Stop-loss % (0 = none)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
        tp = d2.number_input("Take-profit % (0 = none)", min_value=0.0, max_value=500.0, value=0.0, step=0.5)
        go = st.form_submit_button("Place paper order", type="primary")
    if prices:
        st.caption("Live prices: " + " | ".join(f"{PAIR_LABEL[s]} {fmt_price(prices[s])}" for s in PAIRS if s in prices))
    if go:
        try:
            price = binance.get_price(symbol)
            long_ = side == "BUY"
            stop = (price * (1 - sl / 100) if long_ else price * (1 + sl / 100)) if sl else None
            target = (price * (1 + tp / 100) if long_ else price * (1 - tp / 100)) if tp else None
            res = paper.place_order(uid, symbol, side, notional, price, _fee(S), source="manual", stop=stop, target=target)
        except (BinanceError, paper.TradeError) as e:
            st.error(str(e))
            return
        if res["action"] == "opened":
            st.success(f"Paper {res['side']} opened on {PAIR_LABEL[symbol]} at {fmt_price(price)}.")
        else:
            st.success(f"Closed {res['count']} position(s) at {fmt_price(price)}. Net P/L {res['pnl']:+,.2f} USDT.")
        _rerun()
    st.caption(f"Preview for the selected form values is shown after placing. Fees: {S['fee_pct']}% per side. "
               "Orders are virtual - nothing is sent to Binance.")


def _positions_tab(user, S, prices):
    uid = user["id"]
    op = paper.open_positions(uid, prices)
    if op.empty:
        st.info("No open positions.")
        return
    if st.button("Close all open positions at market", key="close_all"):
        for _, t in op.iterrows():
            px = prices.get(t["symbol"])
            if px:
                paper.close_trade(uid, int(t["id"]), px, _fee(S), "manual close all")
        _rerun()
    for _, t in op.iterrows():
        a, b = st.columns([5, 1])
        pnl = t["unrealized"] if pd.notna(t["unrealized"]) else None
        cls = "cl-up" if (pnl or 0) >= 0 else "cl-down"
        pnl_txt = "" if pnl is None else "{:+,.2f} USDT ({:+.2f}%)".format(pnl, t["unrealized_pct"])
        now_txt = fmt_price(t["price"]) if pd.notna(t["price"]) else "n/a"
        sl_txt = fmt_price(t["stop_loss"]) if pd.notna(t["stop_loss"]) else "-"
        tp_txt = fmt_price(t["take_profit"]) if pd.notna(t["take_profit"]) else "-"
        tf_txt = (" &middot; " + esc(t["timeframe"])) if t["timeframe"] else ""
        body = ('<b>' + esc(PAIR_LABEL[t["symbol"]]) + '</b> &middot; ' + esc(t["side"]) + ' &middot; ' + esc(t["source"]) + tf_txt + '<br>'
                'Qty %.6f &middot; entry %s &middot; now %s &middot; <span class="%s">%s</span><br>'
                '<span class="cl-muted">SL %s &middot; TP %s &middot; opened %s &middot; entry fee %.2f</span>'
                % (t["qty"], fmt_price(t["entry_price"]), now_txt, cls, pnl_txt, sl_txt, tp_txt, ts(t["entry_time"]), t["entry_fee"]))
        a.markdown(f'<div class="cl-card">{body}</div>', unsafe_allow_html=True)
        px = prices.get(t["symbol"])
        if b.button("Close", key=f"close_{int(t['id'])}", disabled=px is None):
            paper.close_trade(uid, int(t["id"]), px, _fee(S), "manual close")
            _rerun()


def _history_tab(user):
    df = paper.trades_df(user["id"], "CLOSED")
    if df.empty:
        st.info("No closed trades yet.")
        return
    view = pd.DataFrame({
        "ID": df["id"], "Pair": df["symbol"].map(PAIR_LABEL), "TF": df["timeframe"].fillna("-"), "Side": df["side"],
        "Source": df["source"], "Qty": df["qty"].map(lambda x: f"{x:.6f}"),
        "Entry": df["entry_price"].map(fmt_price), "Exit": df["exit_price"].map(fmt_price),
        "Entry time": df["entry_time"].map(ts), "Exit time": df["exit_time"].map(ts),
        "Fees": (df["entry_fee"] + df["exit_fee"]).map(lambda x: f"{x:.2f}"),
        "Net P/L": df["pnl"].map(money_html), "P/L %": df["pnl_pct"].map(pct_html), "Closed by": df["close_reason"]})
    show_table(view, 300)
    st.download_button("Download trade history (CSV)", df.drop(columns=["signal_json"]).to_csv(index=False).encode(),
                       "paper_trades.csv", "text/csv", key="dl_trades")


def _performance_tab(user, S, eq):
    closed = paper.trades_df(user["id"], "CLOSED")
    perf = paper.performance(closed, eq["initial"])
    if perf["trades"] == 0:
        st.info("Performance analytics appear after your first closed trade.")
        return
    pf = perf["profit_factor"]
    m = st.columns(5)
    m[0].metric("Closed trades", perf["trades"])
    m[1].metric("Win rate", f"{perf['win_rate']:.1%}")
    m[2].metric("Profit factor", "inf" if pf == float("inf") else ("-" if pf is None else f"{pf:.2f}"))
    m[3].metric("Net P/L (USDT)", f"{perf['net_pnl']:+,.2f}")
    m[4].metric("Max drawdown", f"{perf['max_drawdown_pct']:.2f}%")
    m = st.columns(5)
    m[0].metric("Avg win", "-" if perf["avg_win"] is None else f"{perf['avg_win']:+,.2f}")
    m[1].metric("Avg loss", "-" if perf["avg_loss"] is None else f"{perf['avg_loss']:+,.2f}")
    m[2].metric("Best / worst", f"{perf['best']:+,.1f} / {perf['worst']:+,.1f}")
    m[3].metric("Expectancy / trade", f"{perf['expectancy']:+,.2f}")
    m[4].metric("Fees paid", f"{perf['fees']:,.2f}")
    dark = is_dark(S["theme"])
    c = perf["curve"]
    plot(equity_fig({"Realised equity (USDT)": (c["time"], c["equity"])}, dark, "Realised equity curve"), key="pp_eq")
    by = closed.groupby("symbol")["pnl"].sum().sort_values()
    plot(bar_fig([PAIR_LABEL[s] for s in by.index], by.values.tolist(), "Net P/L by pair (USDT)", dark, True, 320), key="pp_pair")
    src = closed.groupby("source")["pnl"].agg(["count", "sum"]).reset_index()
    show_table(pd.DataFrame({"Source": src["source"], "Trades": src["count"], "Net P/L": src["sum"].map(money_html)}))


def _body(user, S):
    uid = user["id"]
    prices = {}
    try:
        prices = binance.get_prices(PAIRS)
    except BinanceError as e:
        api_error(str(e))
        st.caption("Trading is disabled while live prices are unavailable. History and analytics still work.")
    if prices:
        for h in paper.check_stops(uid, prices, _fee(S)):
            st.warning(f"{PAIR_LABEL[h['symbol']]} position closed: {h['reason']} (net {h['pnl']:+,.2f} USDT)")
    eq = paper.equity(uid, prices)
    perf = paper.performance(paper.trades_df(uid, "CLOSED"), eq["initial"])
    m = st.columns(6)
    m[0].metric("Equity (USDT)", f"{eq['equity']:,.2f}", f"{eq['equity'] - eq['initial']:+,.2f}")
    m[1].metric("Cash available", f"{eq['cash']:,.2f}")
    m[2].metric("In open positions", f"{eq['locked']:,.2f}")
    m[3].metric("Unrealised P/L", f"{eq['unrealized']:+,.2f}")
    m[4].metric("Realised P/L", f"{perf['net_pnl']:+,.2f}")
    m[5].metric("Win rate", "-" if perf["win_rate"] is None else f"{perf['win_rate']:.0%}")

    tabs = st.tabs(["Auto: execute a signal", "Manual BUY / SELL", f"Open positions ({eq['open_count']})", "Trade history", "Performance"])
    with tabs[0]:
        if prices:
            _auto_tab(user, S, eq)
        else:
            st.info("Waiting for live prices.")
    with tabs[1]:
        _manual_tab(user, S, eq, prices) if prices else st.info("Waiting for live prices.")
    with tabs[2]:
        _positions_tab(user, S, prices)
    with tabs[3]:
        _history_tab(user)
    with tabs[4]:
        _performance_tab(user, S, eq)
    with st.expander("Reset paper account"):
        st.write(f"Deletes ALL paper trades and resets virtual cash to {S['initial_balance']:,.0f} USDT (change the amount in Settings).")
        ok = st.checkbox("I understand this cannot be undone", key="reset_ok")
        if st.button("Reset account", disabled=not ok, key="reset_btn"):
            paper.reset_account(uid, S["initial_balance"])
            _rerun()


def render(user, S):
    st.markdown("## Paper Trading")
    st.markdown('<div class="cl-card"><b>Virtual funds only.</b> No real money, deposits, withdrawals or exchange orders exist in this app. '
                'Orders fill at the live Binance public price, minus your configured fee. Everything is stored in the local SQLite database.</div>',
                unsafe_allow_html=True)
    secs = int(S["refresh_secs"])
    runner = st.fragment(run_every=(max(secs, 10) if secs > 0 else None))(_body)
    runner(user, S)
