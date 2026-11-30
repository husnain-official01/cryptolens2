"""Runs the full data-science analysis on LIVE Binance data and saves figures + results.json.

Used by make_report.py / make_slides.py so that every number in the report and slides comes from
your own run (nothing is typed in by hand). Needs internet access to Binance.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from core import binance, ml, news
from core.backtest import run_backtest
from core.config import DEFAULT_SETTINGS, PAIR_LABEL, PAIRS
from core.features import FEATURE_COLS, add_features, label_frame
from core.signals import generate_signal

NAVY, BLUE, TEAL, GREEN, RED, GREY = "#1f3a5f", "#2563eb", "#14b8a6", "#16a34a", "#dc2626", "#64748b"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def _save(fig, path):
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec="none"))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", color="white", fontsize=6.6)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))

    box(1, 25, 17, 11, "Binance API", "live candles,\nprices, volume", NAVY)
    box(1, 5, 17, 11, "News RSS", "CoinDesk, Cointelegraph,\nDecrypt", NAVY)
    box(24, 25, 17, 11, "Cleaning", "types, duplicates,\ngaps, closed candles", BLUE)
    box(24, 5, 17, 11, "Sentiment", "headline keyword\nscore per coin", BLUE)
    box(47, 25, 20, 11, "Feature engineering", "RSI, MACD, SMA, EMA,\nBollinger, ATR, volume", BLUE)
    box(47, 5, 20, 11, "ML models", "Logistic Regression +\nRandom Forest (80/20)", TEAL)
    box(73, 25, 26, 11, "Decision engine", "trend + RSI + sentiment +\nATR risk rules", TEAL)
    box(73, 5, 26, 11, "Signal + explanation", "BUY / SELL / WAIT, reasons,\nstop-loss, target", GREEN)
    for a, b in [((18, 30.5), (24, 30.5)), ((18, 10.5), (24, 10.5)), ((41, 30.5), (47, 30.5)),
                 ((57, 25), (57, 16)), ((67, 10.5), (73, 28)), ((41, 12), (73, 27)), ((86, 25), (86, 16))]:
        arrow(*a, *b)
    ax.text(50, 1, "Streamlit website: Dashboard - Signals - Paper Trading (SQLite) - Analytics", ha="center",
            fontsize=8, color=NAVY, fontweight="bold")
    _save(fig, path)


def _cm_axes(ax, cm, title, show_y=True):
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Pred DOWN", "Pred UP"]); ax.set_yticks([0, 1], ["Actual DOWN", "Actual UP"] if show_y else [])
    ax.set_title(title); ax.grid(False)


def run_analysis(symbol="BTCUSDT", interval="1h", outdir="submission", n_candles=3000, fee=0.001, thr=0.55,
                 include_pairs=True, log=print):
    out = Path(outdir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    log(f"[1/6] Downloading live {PAIR_LABEL[symbol]} {interval} candles from Binance ...")
    raw, rep = binance.get_klines(symbol, interval, n_candles, ttl=0)
    df = binance.closed_only(raw)
    snap = out / f"data_snapshot_{symbol}_{interval}.csv"
    df.to_csv(snap, index=False)

    log("[2/6] Features, target and EDA ...")
    feat = add_features(df)
    lab = label_frame(feat)
    r = feat["ret_1"].dropna()
    corr = lab[FEATURE_COLS + ["target"]].dropna().corr()
    ct = corr["target"].drop("target")
    t = feat.tail(500)

    fig, ax = plt.subplots(figsize=(6, 2.7))
    ax.fill_between(t["open_time"], t["bb_lower"], t["bb_upper"], color="#94a3b8", alpha=0.25, label="Bollinger Bands")
    ax.plot(t["open_time"], t["close"], color=BLUE, lw=1.2, label="Close")
    ax.plot(t["open_time"], t["sma_50"], color="#a855f7", lw=1, label="SMA 50")
    ax.set_title(f"{PAIR_LABEL[symbol]} {interval}: close, SMA 50, Bollinger Bands"); ax.legend(frameon=False, fontsize=7)
    fig.autofmt_xdate(); _save(fig, fig_dir / "price.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.hist(r * 100, bins=60, color=BLUE, alpha=0.85); ax.set_title("Distribution of candle returns (%)")
    ax.set_xlabel("Return %"); ax.set_ylabel("Count"); _save(fig, fig_dir / "returns.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    v = feat.tail(800)
    ax.plot(v["open_time"], v["volat_20"] * 100, color="#f59e0b", lw=1, label="Volatility 20 (%)")
    ax.plot(v["open_time"], v["atr_pct"] * 100, color=TEAL, lw=1, label="ATR % of price")
    ax.set_title("Volatility over time"); ax.legend(frameon=False, fontsize=7); fig.autofmt_xdate(); _save(fig, fig_dir / "vol.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    d = feat.dropna(subset=["vol_ratio", "ret_1"]).tail(1500)
    ax.scatter(d["vol_ratio"], d["ret_1"].abs() * 100, s=5, alpha=0.4, color=BLUE)
    ax.set_title("Volume vs absolute return"); ax.set_xlabel("Volume / 20-candle average"); ax.set_ylabel("|Return| %")
    _save(fig, fig_dir / "volret.png")

    x = lab.dropna(subset=["rsi_14", "target"]).copy()
    x["bucket"] = pd.cut(x["rsi_14"], [0, 30, 40, 50, 60, 70, 100]).astype(str)
    g = x.groupby("bucket", observed=True)["target"].agg(["mean", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.bar(g["bucket"], g["mean"] * 100, color=TEAL); ax.axhline(50, color=GREY, ls="--", lw=1)
    ax.set_title("% next candles UP, by RSI bucket"); ax.set_ylabel("% up"); plt.setp(ax.get_xticklabels(), rotation=35, fontsize=7)
    _save(fig, fig_dir / "rsi.png")

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=6); ax.set_yticks(range(len(corr)), corr.index, fontsize=6)
    ax.grid(False); ax.set_title("Correlation of features and next-candle target"); fig.colorbar(im, shrink=0.8)
    _save(fig, fig_dir / "corr.png")

    log("[3/6] Training Logistic Regression + Random Forest (80/20 chronological split) ...")
    b = ml.get_bundle(symbol, interval, n_candles, 0, force=True)
    m, test = b["metrics"], b["test"]

    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.6))
    for i, (a, k) in enumerate(zip(axs, ("logreg", "rf", "ensemble"))):
        _cm_axes(a, m[k]["confusion"], ml.MODEL_NAMES[k], show_y=(i == 0))
    fig.subplots_adjust(wspace=0.12)
    _save(fig, fig_dir / "cm.png")

    rf = sorted(b["importance"]["rf"].items(), key=lambda kv: kv[1], reverse=True)[:10]
    lr = sorted(b["importance"]["logreg"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4))
    fig.subplots_adjust(wspace=0.55)
    axs[0].barh([k for k, _ in rf][::-1], [v for _, v in rf][::-1], color=TEAL); axs[0].set_title("Random Forest importance")
    axs[1].barh([k for k, _ in lr][::-1], [v for _, v in lr][::-1], color=[GREEN if v > 0 else RED for _, v in lr][::-1])
    axs[1].set_title("Logistic Regression coefficients (std.)"); _save(fig, fig_dir / "imp.png")

    log("[4/6] Out-of-sample backtest ...")
    bt = {
        "Logistic Regression": run_backtest(test["next_ret"], (test["p_logreg"] >= thr).astype(int), fee),
        "Random Forest": run_backtest(test["next_ret"], (test["p_rf"] >= thr).astype(int), fee),
        "Ensemble": run_backtest(test["next_ret"], (test["p_ensemble"] >= thr).astype(int), fee),
        "Buy and Hold (baseline)": run_backtest(test["next_ret"], np.ones(len(test), int), fee),
        "Previous-candle momentum (baseline)": run_backtest(test["next_ret"], (test["ret_1"] > 0).astype(int), fee),
    }
    fig, ax = plt.subplots(figsize=(6, 2.9))
    for name, res in bt.items():
        ax.plot(test["time"], res["equity"], lw=1.4 if "baseline" not in name else 1.1, ls="-" if "baseline" not in name else "--", label=name)
    ax.set_title("Out-of-sample equity curves (start = 1.00, fees included)"); ax.legend(frameon=False, fontsize=6.5)
    fig.autofmt_xdate(); _save(fig, fig_dir / "equity.png")

    ok = ((test["p_ensemble"] >= 0.5).astype(int) == test["y"]).astype(float)
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.plot(test["time"], ok.rolling(50).mean() * 100, color=BLUE); ax.axhline(50, color=GREY, ls="--", lw=1)
    ax.set_title("Rolling out-of-sample accuracy of the ensemble (50 candles, %)"); fig.autofmt_xdate(); _save(fig, fig_dir / "rolling.png")

    fig_architecture(fig_dir / "arch.png")

    log("[5/6] Live signal + news sentiment ...")
    sent = None
    try:
        sent = news.sentiment_for(symbol)
    except Exception as e:
        log(f"   news unavailable: {e}")
    sig = generate_signal(symbol, interval, dict(DEFAULT_SETTINGS), sent, allow_train=False)

    pairs = []
    if include_pairs:
        log("[6/6] Comparing all 7 pairs on the same timeframe ...")
        for p in PAIRS:
            try:
                bb = b if p == symbol else ml.get_bundle(p, interval, n_candles, 0, force=True)
                mm = bb["metrics"]
                pairs.append({"pair": PAIR_LABEL[p], "ens_acc": mm["ensemble"]["accuracy"], "lr_acc": mm["logreg"]["accuracy"],
                              "rf_acc": mm["rf"]["accuracy"], "baseline": bb["edge"]["baseline_accuracy"],
                              "f1": mm["ensemble"]["f1"], "edge": bb["edge"]["has_edge"], "n_test": bb["data"]["n_test"]})
            except Exception as e:
                pairs.append({"pair": PAIR_LABEL[p], "error": str(e)[:80]})

    clean_bt = {k: {kk: vv for kk, vv in v.items() if kk not in ("equity", "trades")} for k, v in bt.items()}
    res = {
        "meta": {"symbol": symbol, "interval": interval, "pair": PAIR_LABEL[symbol], "n_candles": n_candles, "fee": fee,
                 "buy_threshold": thr, "host": binance.STATUS["host"], "snapshot": snap.name,
                 "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                 "first_candle": str(df["open_time"].iloc[0]), "last_candle": str(df["open_time"].iloc[-1])},
        "clean": rep, "completed_candles": len(df),
        "eda": {"mean": float(r.mean()), "std": float(r.std()), "skew": float(r.skew()), "kurt": float(r.kurt()),
                "corr_min": float(ct.min()), "corr_min_name": ct.idxmin(), "corr_max": float(ct.max()), "corr_max_name": ct.idxmax(),
                "up_rate": float(lab["target"].dropna().mean())},
        "data": b["data"], "metrics": m, "edge": b["edge"],
        "importance_top": {"rf": rf[:5], "logreg": lr[:5]}, "backtest": clean_bt, "signal": sig, "pairs": pairs,
    }
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    log(f"Done. Figures and results.json saved in {out.resolve()}")
    return res


if __name__ == "__main__":
    run_analysis()
