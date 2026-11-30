"""Signal engine page: single signal, scanner over all 35 pair/timeframe combinations, news."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st

from core import binance, news
from core.binance import BinanceError
from core.config import PAIR_LABEL, PAIRS, TIMEFRAMES
from core.signals import _empty, generate_signal
from core.ui import Raw, api_error, chip, esc, show_table
from views.common import bias_chip, goto, render_signal, ts


def _safe(symbol, tf, S, sent, allow_train):
    try:
        return generate_signal(symbol, tf, S, sent, allow_train=allow_train)
    except Exception as e:          # never let one combination break the scan
        return _empty(symbol, tf, "ERROR", f"{type(e).__name__}: {e}"[:200])


def scan_all(S, allow_train, progress=None):
    nw = news.fetch_news()
    sents = {}
    for s in PAIRS:
        try:
            sents[s] = news.sentiment_for(s, nw)
        except Exception:
            sents[s] = None
    combos = [(s, tf) for s in PAIRS for tf in TIMEFRAMES]
    out = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_safe, s, tf, S, sents[s], allow_train) for s, tf in combos]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if progress:
                progress(i, len(combos))
    return out


def _scan_table(rows, kinds, pairs, tfs):
    order = {"BUY": 0, "SELL": 1, "WAIT": 2}
    rows = sorted(rows, key=lambda r: (order.get(r["signal"], 3), PAIRS.index(r["symbol"]), TIMEFRAMES.index(r["interval"])))
    data = []
    for r in rows:
        if r["symbol"] not in pairs or r["interval"] not in tfs:
            continue
        kind = r["signal"] or "N/A"
        if kind not in kinds:
            continue
        if r["status"] != "OK":
            data.append({"Pair": PAIR_LABEL[r["symbol"]], "TF": r["interval"], "Signal": Raw(chip(None)), "Score P(up)": "-",
                         "Models": "-", "Trend": "-", "RSI": "-", "Candle (UTC)": "-", "OOS acc / baseline": "-",
                         "Note": r["status"].replace("_", " ").lower() + ": " + r["message"][:70]})
            continue
        rsi = next((v["value"] for v in r["indicators"] if v["name"].startswith("RSI")), "-")
        q = r["quality"]
        note = "" if r["signal"] == r["raw_signal"] else f"raw {r['raw_signal']} downgraded"
        if not q["has_edge"]:
            note = (note + "; " if note else "") + "no OOS edge"
        data.append({"Pair": PAIR_LABEL[r["symbol"]], "TF": r["interval"], "Signal": Raw(chip(r["signal"])),
                     "Score P(up)": f"{r['score']:.1%}", "Models": "agree" if r["models_agree"] else "disagree",
                     "Trend": r["trend"], "RSI": rsi, "Candle (UTC)": ts(r["candle_close_time"]),
                     "OOS acc / baseline": f"{q['ensemble_accuracy']:.1%} / {q['baseline_accuracy']:.1%}", "Note": note})
    return pd.DataFrame(data)


def _scanner(S):
    st.markdown("Scans **7 pairs x 5 timeframes = 35 combinations**. The first scan downloads history and trains a model "
                "for each combination (about 1-3 minutes); later scans reuse the saved models and only fetch fresh candles.")
    c1, c2 = st.columns([1, 2])
    go_scan = c1.button("Scan all 35 combinations", type="primary", key="scan_btn")
    auto = c2.toggle("Auto-refresh every 60 s (uses trained models only)", key="scan_auto")
    state = st.session_state.get("scan")
    if go_scan:
        try:
            binance.get_tickers(PAIRS, ttl=0)
        except BinanceError as e:
            api_error(str(e))
            return
        bar = st.progress(0.0, text="Scanning...")
        rows = scan_all(S, True, lambda i, n: bar.progress(i / n, text=f"Scanned {i}/{n}"))
        bar.empty()
        state = st.session_state["scan"] = {"time": time.time(), "rows": rows}
    elif auto and state and time.time() - state["time"] > 45:
        try:
            state = st.session_state["scan"] = {"time": time.time(), "rows": scan_all(S, False)}
        except Exception as e:
            st.warning(f"Auto-refresh failed: {e}")
    if not state:
        st.info("No scan yet. Click the button to generate signals for all pairs and timeframes.")
        return
    rows = state["rows"]
    cnt = {k: sum(1 for r in rows if r["signal"] == k) for k in ("BUY", "SELL", "WAIT")}
    cnt["unavailable"] = sum(1 for r in rows if r["status"] != "OK")
    m = st.columns(5)
    m[0].metric("BUY", cnt["BUY"]); m[1].metric("SELL", cnt["SELL"]); m[2].metric("WAIT", cnt["WAIT"])
    m[3].metric("Unavailable", cnt["unavailable"])
    m[4].metric("Scanned at", time.strftime("%H:%M:%S", time.localtime(state["time"])))
    f1, f2, f3 = st.columns(3)
    kinds = f1.multiselect("Show signals", ["BUY", "SELL", "WAIT", "N/A"], default=["BUY", "SELL", "WAIT", "N/A"], key="scan_kinds")
    pairs = f2.multiselect("Pairs", PAIRS, default=PAIRS, format_func=PAIR_LABEL.get, key="scan_pairs")
    tfs = f3.multiselect("Timeframes", TIMEFRAMES, default=TIMEFRAMES, key="scan_tfs")
    show_table(_scan_table(rows, kinds, pairs, tfs), 60)
    st.caption("Signals use only completed candles. Score = ensemble model probability that the next candle closes higher. "
               "WAIT is the default whenever models disagree, the trend/RSI/news contradict, or the model has shown no out-of-sample edge.")
    if not S.get("require_edge", True):
        st.warning("'Require out-of-sample edge' is OFF in Settings - signals may come from models that did not beat the baseline.")


def _single(S):
    c1, c2, c3, c4 = st.columns([1.2, 2, 1.1, 1.3])
    symbol = c1.selectbox("Pair", PAIRS, index=PAIRS.index(S["default_pair"]), format_func=PAIR_LABEL.get, key="sig_pair")
    tf = c2.radio("Timeframe", TIMEFRAMES, index=TIMEFRAMES.index(S["default_tf"]), horizontal=True, key="sig_tf")
    force = c3.button("Retrain model", key="sig_retrain")
    sent = None
    try:
        sent = news.sentiment_for(symbol)
    except Exception:
        pass
    with st.spinner("Fetching live candles" + (" and training models..." if force else "...")):
        sig = generate_signal(symbol, tf, S, sent, allow_train=True, force_retrain=force)
    render_signal(sig)
    if sig["status"] == "OK":
        c4.button("Open in Paper Trading", on_click=goto, args=("Paper Trading",),
                  kwargs={"auto_symbol": symbol, "auto_tf": tf}, key="sig_to_paper")


def _news_tab():
    nw = news.fetch_news()
    if nw["errors"]:
        st.warning("Some news feeds failed: " + ", ".join(nw["errors"]))
    if not nw["articles"]:
        st.error("No news could be loaded, so no sentiment is available. Signals run without it.")
        return
    rows = []
    for s in PAIRS:
        x = news.sentiment_for(s, nw)
        rows.append({"Pair": PAIR_LABEL[s], "Sentiment": x["label"] if x else "n/a", "Score": f"{x['score']:+.2f}" if x else "-",
                     "Headlines": x["n"] if x else 0, "Scope": x["scope"] if x else "-"})
    show_table(pd.DataFrame(rows))
    st.caption("Keyword-based headline score from CoinDesk, Cointelegraph and Decrypt RSS (last 48 h). It is a rough indicator, not an AI reading.")
    art = [{"Time (UTC)": a["time"].strftime("%m-%d %H:%M"), "Source": a["source"],
            "Headline": Raw(f'<a href="{esc(a["link"])}" target="_blank" rel="noopener">{esc(a["title"])}</a>'),
            "Score": f"{a['score']:+.2f}"} for a in nw["articles"][:30]]
    show_table(pd.DataFrame(art))


def render(user, S):
    st.markdown("## Signal Engine")
    t1, t2, t3 = st.tabs(["Single signal", "Scanner (all 35)", "News and sentiment"])
    with t1:
        _single(S)
    with t2:
        runner = st.fragment(run_every=(60 if st.session_state.get("scan_auto") else None))(_scanner)
        runner(S)
    with t3:
        _news_tab()
