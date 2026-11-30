"""Pieces shared by several pages."""
import pandas as pd
import streamlit as st

from core.config import PAIR_LABEL
from core.ui import Raw, card, chip, esc, fmt_price, show_table


def goto(page: str, **state):
    """Button callback: switch page and pre-fill widget state."""
    st.session_state["page"] = page
    for k, v in state.items():
        st.session_state[k] = v


def ts(iso) -> str:
    return pd.Timestamp(iso).strftime("%Y-%m-%d %H:%M UTC")


def score_bar(p: float) -> str:
    return f'<div class="cl-bar"><div></div><i style="left:calc({p * 100:.1f}% - 1px)"></i></div>'


def bias_chip(b: str) -> Raw:
    cls = {"bullish": "cl-up", "bearish": "cl-down"}.get(b, "cl-muted")
    return Raw(f'<span class="{cls}">{esc(b)}</span>')


def render_signal(sig: dict, detailed: bool = True) -> None:
    if sig["status"] != "OK":
        st.markdown(f'{chip(None)} &nbsp; <b>{esc(PAIR_LABEL.get(sig["symbol"], sig["symbol"]))} {esc(sig["interval"])}</b>',
                    unsafe_allow_html=True)
        if sig["status"] == "NO_MODEL":
            st.info(sig["message"])
        else:
            st.warning(f'{sig["status"].replace("_", " ").title()}: {sig["message"]}')
        return

    p = sig["score"]
    risk = sig["risk"]
    glow = {'BUY': ' sig-buy', 'SELL': ' sig-sell'}.get(sig['signal'], '')
    top = (f'<div class="cl-card{glow}"><div style="display:flex;flex-wrap:wrap;gap:24px;align-items:center;">'
           f'<div><div class="cl-muted" style="font-size:.8rem">{esc(PAIR_LABEL[sig["symbol"]])} &middot; {esc(sig["interval"])}</div>'
           f'<div class="cl-big">{chip(sig["signal"])}</div></div>'
           f'<div style="min-width:240px;flex:1"><div class="cl-muted" style="font-size:.8rem">Prediction score - P(next candle closes higher)</div>'
           f'<div style="font-size:1.4rem;font-weight:700">{p:.1%}</div>{score_bar(p)}'
           f'<div class="cl-muted" style="font-size:.72rem;display:flex;justify-content:space-between"><span>0% (down)</span><span>50%</span><span>100% (up)</span></div></div>'
           f'<div><div class="cl-muted" style="font-size:.8rem">Based on completed candle</div>'
           f'<div style="font-weight:600">{ts(sig["candle_close_time"])}</div>'
           f'<div class="cl-muted" style="font-size:.8rem">close {fmt_price(sig["price"])} &middot; generated {ts(sig["generated_at"])}</div></div>'
           f'<div><div class="cl-muted" style="font-size:.8rem">Trend / volatility</div>'
           f'<div style="font-weight:600">{esc(sig["trend"])} / {esc(risk["vol_regime"])} ({risk["atr_pct"] * 100:.2f}% ATR)</div></div>'
           f'</div></div>')
    st.markdown(top, unsafe_allow_html=True)
    for w in sig["warnings"]:
        st.warning(w)
    if not detailed:
        return

    c1, c2 = st.columns([3, 2])
    with c1:
        items = "".join(f"<li>{esc(r)}</li>" for r in sig["reasons"])
        card("Why this signal", f'<ul class="cl-list">{items}</ul>')
        rows = pd.DataFrame([{"Indicator": v["name"], "Value": v["value"], "Reading": v["reading"],
                              "Bias": bias_chip(v["bias"])} for v in sig["indicators"]])
        show_table(rows)
    with c2:
        if risk["stop"]:
            body = (f'<table class="cl-table"><tr><td>Entry (candle close)</td><td>{fmt_price(sig["price"])}</td></tr>'
                    f'<tr><td>Stop-loss ({risk["sl_mult"]} x ATR)</td><td class="cl-down">{fmt_price(risk["stop"])}</td></tr>'
                    f'<tr><td>Take-profit ({risk["tp_mult"]} x ATR)</td><td class="cl-up">{fmt_price(risk["target"])}</td></tr>'
                    f'<tr><td>Reward / risk</td><td>{risk["rr"]:.2f}</td></tr>'
                    f'<tr><td>Stop distance</td><td>{risk["stop_dist_pct"] * 100:.2f}%</td></tr>'
                    f'<tr><td>Volatility regime</td><td>{esc(risk["vol_regime"])}</td></tr></table>')
        else:
            body = (f'<div class="cl-muted">No trade levels for WAIT.</div><br>ATR: {risk["atr"]:.6g} ({risk["atr_pct"] * 100:.2f}% of price)'
                    f'<br>Volatility regime: {esc(risk["vol_regime"])}')
        card("Risk information", body)
        q = sig["quality"]
        verdict = ('<span class="cl-up">beat baseline</span>' if q["has_edge"] else '<span class="cl-down">no edge over baseline</span>')
        card("Model quality (out-of-sample)",
             f'Ensemble accuracy <b>{q["ensemble_accuracy"]:.1%}</b> vs baseline <b>{q["baseline_accuracy"]:.1%}</b> - {verdict}<br>'
             f'Precision {q["precision"]:.1%} &middot; F1 {q["f1"]:.1%} &middot; {q["n_test"]} test candles<br>'
             f'<span class="cl-muted">Test period {esc(q["test_range"])}. Model trained {q["model_age_h"]:.1f} h ago.</span><br>'
             f'<span class="cl-muted">Raw agreement: LogReg {sig["p_logreg"]:.1%} / RF {sig["p_rf"]:.1%}. '
             f'A score is a model probability, not a guarantee.</span>')
        s = sig["sentiment"]
        if s:
            hl = "".join(f'<li><a href="{esc(h["link"])}" target="_blank" rel="noopener">{esc(h["title"])}</a> '
                         f'<span class="cl-muted">({esc(h["source"])})</span></li>' for h in s["headlines"][:4])
            card(f"News sentiment ({s['scope']}): {s['label']} {s['score']:+.2f}", f'<ul class="cl-list">{hl}</ul>')
        else:
            card("News sentiment", '<span class="cl-muted">Not available - no recent relevant headlines could be loaded.</span>')
