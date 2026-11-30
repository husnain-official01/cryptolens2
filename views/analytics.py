"""Analytics: data summary, EDA, model comparison, confusion matrices, backtests."""
import numpy as np
import pandas as pd
import streamlit as st

from core import binance, ml
from core.backtest import run_backtest
from core.binance import BinanceError
from core.charts import (bar_fig, confusion_fig, corr_fig, equity_fig, hist_fig, price_bb_fig,
                         rolling_acc_fig, rsi_bucket_fig, vol_fig, volume_ret_fig)
from core.config import PAIR_LABEL, PAIRS, TIMEFRAMES
from core.features import FEATURE_COLS, add_features, label_frame
from core.ml import MODEL_NAMES, InsufficientDataError
from core.ui import Raw, api_error, esc, is_dark, plot, show_table
from views.common import ts


def _pct(x):
    return "-" if x is None else f"{x:.1%}"


def _model_table(b):
    rows = []
    for k in ("logreg", "rf", "ensemble", "baseline_majority", "baseline_momentum"):
        m = b["metrics"][k]
        rows.append({"Model": MODEL_NAMES[k], "Accuracy": _pct(m["accuracy"]), "Precision": _pct(m["precision"]),
                     "Recall": _pct(m["recall"]), "F1": _pct(m["f1"]),
                     "ROC-AUC": "-" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"})
    return pd.DataFrame(rows)


def _bt_table(res_map):
    rows = []
    for name, r in res_map.items():
        pf = r["profit_factor"]
        rows.append({"Strategy": name, "Total return": f"{r['total_return']:+.2%}",
                     "Max drawdown": f"{r['max_drawdown']:.2%}", "Trades": r["n_trades"],
                     "Win rate": _pct(r["win_rate"]),
                     "Profit factor": "inf" if pf == float("inf") else ("-" if pf is None else f"{pf:.2f}"),
                     "Time in market": f"{r['exposure']:.0%}", "Fees paid": f"{r['fees_paid_pct']:.2%}"})
    return pd.DataFrame(rows)


def _backtests(b, S):
    t = b["test"]
    fee = float(S["fee_pct"]) / 100
    thr = float(S["buy_thr"])
    res = {
        "Logistic Regression": run_backtest(t["next_ret"], (t["p_logreg"] >= thr).astype(int), fee),
        "Random Forest": run_backtest(t["next_ret"], (t["p_rf"] >= thr).astype(int), fee),
        "Ensemble": run_backtest(t["next_ret"], (t["p_ensemble"] >= thr).astype(int), fee),
        "Baseline: Buy and Hold": run_backtest(t["next_ret"], np.ones(len(t), int), fee),
        "Baseline: previous-candle momentum": run_backtest(t["next_ret"], (t["ret_1"] > 0).astype(int), fee),
    }
    return res


def _overview(b):
    d = b["data"]
    cr = d["clean_report"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Usable candles", f"{d['usable_rows']:,}")
    c2.metric("Train / test", f"{d['n_train']:,} / {d['n_test']:,}")
    c3.metric("Gap purged", f"{d['gap']} candle")
    c4.metric("Model trained", f"{ml.age_hours(b):.1f} h ago")
    st.markdown(
        f'<div class="cl-card"><h4>Pipeline facts</h4><ul class="cl-list">'
        f'<li><b>Target</b>: 1 if the next candle closes strictly higher than the current close, else 0 (the last candle has no label and is never trained on).</li>'
        f'<li><b>Split</b>: chronological, no shuffling. Train {esc(ts(d["train_start"]))} to {esc(ts(d["train_end"]))}; '
        f'test {esc(ts(d["test_start"]))} to {esc(ts(d["test_end"]))}. One candle is purged between them.</li>'
        f'<li><b>Leakage control</b>: indicators only look backwards; the scaler is fitted on training rows only; only completed candles are used.</li>'
        f'<li><b>Cleaning</b>: raw rows {cr["raw_rows"]}, duplicates removed {cr["duplicates_removed"]}, invalid removed {cr["invalid_removed"]}, '
        f'time gaps {cr["gaps"]} (missing candles {cr["missing_candles"]}). Gaps are reported, never filled with invented data.</li>'
        f'<li><b>Live models</b> are refit on all labelled history; the scores below come from the train-only fit tested on unseen data.</li></ul></div>',
        unsafe_allow_html=True)
    e = b["edge"]
    if e["has_edge"]:
        st.success(f"Ensemble out-of-sample accuracy {e['ensemble_accuracy']:.1%} beat the baseline {e['baseline_accuracy']:.1%} by at least "
                   f"{e['margin_required']:.0%}. This is one test window - it does not guarantee future results.")
    else:
        st.warning(f"Ensemble out-of-sample accuracy {e['ensemble_accuracy']:.1%} did NOT beat the baseline {e['baseline_accuracy']:.1%} "
                   f"by {e['margin_required']:.0%}. Next-candle direction is very hard to predict; treat signals for this pair/timeframe with caution.")


def _eda(symbol, tf, S):
    dark = is_dark(S["theme"])
    try:
        df, _ = binance.get_klines(symbol, tf, int(S["history_candles"]), ttl=120)
    except BinanceError as e:
        api_error(str(e))
        return
    closed = binance.closed_only(df)
    feat = add_features(closed)
    lab = label_frame(feat)
    plot(price_bb_fig(feat.tail(500), dark), key="eda1")
    c1, c2 = st.columns(2)
    with c1:
        plot(hist_fig(feat["ret_1"], dark), key="eda2")
        r = feat["ret_1"].dropna()
        st.caption(f"Mean {r.mean() * 100:.4f}% | std {r.std() * 100:.3f}% | skew {r.skew():.2f} | excess kurtosis {r.kurt():.2f} "
                   "(fat tails: large moves are more common than a normal curve predicts).")
    with c2:
        plot(vol_fig(feat.tail(800), dark), key="eda4")
    c3, c4 = st.columns(2)
    with c3:
        plot(volume_ret_fig(feat.tail(1500), dark), key="eda5")
    with c4:
        plot(rsi_bucket_fig(lab, dark), key="eda6")
    corr = lab[FEATURE_COLS + ["target"]].dropna().corr()
    plot(corr_fig(corr, dark), key="eda3")
    st.caption(f"Correlation of each feature with the next-candle target ranges only from {corr['target'].drop('target').min():+.3f} "
               f"to {corr['target'].drop('target').max():+.3f} - a sign of how little signal a single candle carries.")


def _models(b, S):
    dark = is_dark(S["theme"])
    show_table(_model_table(b))
    st.caption("Accuracy = share of correct up/down calls. Precision = of the predicted UP candles, how many really went up. "
               "Recall = of all UP candles, how many were found. All numbers are out-of-sample on the chronological test window.")
    c1, c2, c3 = st.columns(3)
    for col, k in zip((c1, c2, c3), ("logreg", "rf", "ensemble")):
        with col:
            plot(confusion_fig(b["metrics"][k]["confusion"], MODEL_NAMES[k], dark), key=f"cm_{k}")
    i1, i2 = st.columns(2)
    rf = sorted(b["importance"]["rf"].items(), key=lambda kv: kv[1], reverse=True)[:12]
    lr = sorted(b["importance"]["logreg"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:12]
    with i1:
        plot(bar_fig([k for k, _ in rf], [v for _, v in rf], "Random Forest feature importance", dark), key="imp_rf")
    with i2:
        plot(bar_fig([k for k, _ in lr], [v for _, v in lr], "Logistic Regression coefficients (standardised)", dark), key="imp_lr")
    plot(rolling_acc_fig(b["test"], "p_ensemble", 50, dark), key="roll")


def _backtest(b, S):
    dark = is_dark(S["theme"])
    res = _backtests(b, S)
    show_table(_bt_table(res))
    t = b["test"]
    curves = {n: (t["time"], r["equity"]) for n, r in res.items()}
    plot(equity_fig(curves, dark), key="bt_eq")
    st.caption(f"Out-of-sample only (test window {ts(b['data']['test_start'])} to {ts(b['data']['test_end'])}). Long-only: a position is opened when the score is >= "
               f"{S['buy_thr']:.2f} and closed otherwise; each entry and exit pays the {S['fee_pct']}% fee. No slippage is modelled, so real results would be worse. "
               "Profit factor = gross profit / gross loss across trades.")


def _all_models():
    rows = ml.list_summaries()
    if not rows:
        st.info("No models trained yet. Train some from the Signals page (scanner) or above.")
        return
    data = []
    for r in sorted(rows, key=lambda r: (PAIRS.index(r["symbol"]), TIMEFRAMES.index(r["interval"]))):
        m, e = r["metrics"], r["edge"]
        data.append({"Pair": PAIR_LABEL[r["symbol"]], "TF": r["interval"],
                     "LogReg acc": _pct(m["logreg"]["accuracy"]), "RF acc": _pct(m["rf"]["accuracy"]),
                     "Ensemble acc": _pct(m["ensemble"]["accuracy"]), "Ensemble F1": _pct(m["ensemble"]["f1"]),
                     "Baseline acc": _pct(e["baseline_accuracy"]),
                     "Edge": Raw('<span class="cl-up">yes</span>' if e["has_edge"] else '<span class="cl-muted">no</span>'),
                     "Test candles": r["data"]["n_test"], "Trained": ts(r["trained_at"])})
    show_table(pd.DataFrame(data), 60)
    st.caption("With ~35 models tested, a few will look good by pure chance. Treat an 'edge' as a hint to investigate, not a promise.")


def render(user, S):
    st.markdown("## Analytics and Model Intelligence")
    c1, c2, c3 = st.columns([1.2, 2.2, 1.2])
    symbol = c1.selectbox("Pair", PAIRS, index=PAIRS.index(S["default_pair"]), format_func=PAIR_LABEL.get, key="an_pair")
    tf = c2.radio("Timeframe", TIMEFRAMES, index=TIMEFRAMES.index(S["default_tf"]), horizontal=True, key="an_tf")
    retrain = c3.button("Retrain on fresh data", key="an_retrain")
    b = None
    try:
        b = ml.get_bundle(symbol, tf, int(S["history_candles"]), float(S["retrain_hours"]), force=retrain, allow_train=False)
        if b is None or retrain:
            if retrain or st.session_state.get("an_train_now"):
                with st.spinner("Downloading history and training Logistic Regression + Random Forest..."):
                    b = ml.get_bundle(symbol, tf, int(S["history_candles"]), float(S["retrain_hours"]), force=retrain, allow_train=True)
    except BinanceError as e:
        api_error(str(e))
    except InsufficientDataError as e:
        st.warning(str(e))
    if b is None:
        st.info("No trained model yet for this pair/timeframe.")
        if st.button("Train models now", type="primary", key="an_train"):
            st.session_state["an_train_now"] = True
            st.rerun()
        t1, t2 = st.tabs(["EDA (live data)", "All trained models"])
        with t1:
            _eda(symbol, tf, S)
        with t2:
            _all_models()
        return
    st.session_state["an_train_now"] = False
    t1, t2, t3, t4, t5 = st.tabs(["Overview", "EDA (live data)", "Model comparison", "Backtest", "All trained models"])
    with t1:
        _overview(b)
    with t2:
        _eda(symbol, tf, S)
    with t3:
        _models(b, S)
    with t4:
        _backtest(b, S)
    with t5:
        _all_models()
