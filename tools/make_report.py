"""Builds the project report PDF from results.json + figures (all numbers come from your live run)."""
import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

# ---- edit these if needed ------------------------------------------------------------------
STUDENT = "Muhammad Husnain"
ROLL_NO = "F26RDOCS7M08003"
INSTRUCTOR = "Ubaid ur Rehman"
SEMESTER = "Fall 2026"
SUBMISSION = "30 November 2026"
# ---------------------------------------------------------------------------------------------

NAVY = colors.HexColor("#1f3a5f"); LIGHT = colors.HexColor("#eaf0f8"); GRID = colors.HexColor("#b8c4d6")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=12.2, alignment=TA_JUSTIFY, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
cellh = ParagraphStyle("cellh", parent=cellb, textColor=colors.white)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=NAVY, spaceBefore=9, spaceAfter=4, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=NAVY, spaceBefore=5, spaceAfter=2, keepWithNext=1)
cap = ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=7.8, leading=9.6, textColor=colors.HexColor("#555555"), alignment=TA_CENTER, spaceAfter=5)
bul = ParagraphStyle("bul", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)
W = A4[0] - 32 * mm


def P(t, s=body): return Paragraph(t, s)
def pct(x): return "-" if x is None else f"{x * 100:.1f}%"


def tbl(rows, widths, header=True, zebra=True):
    data = [[P(str(c), cellh if (header and i == 0) else cell) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0: st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st)); return t


def img(path, width):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def side_by_side(paths, captions, total=W):
    n = len(paths); w = total / n - 3 * mm
    cells = [[img(p, w) for p in paths], [P(c, cap) for c in captions]]
    t = Table(cells, colWidths=[total / n] * n)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return t


def fig(path, width, caption):
    return KeepTogether([img(path, width), P(caption, cap)])


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#666666"))
    c.drawString(16 * mm, 9 * mm, "CryptoLens - Data Science Course Project | The Islamia University of Bahawalpur")
    c.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {d.page}"); c.restoreState()


def build(outdir="submission"):
    out = Path(outdir); R = json.loads((out / "results.json").read_text()); F = out / "figures"
    M, E, D, BT, meta, eda = R["metrics"], R["edge"], R["data"], R["backtest"], R["meta"], R["eda"]
    pair, tf = meta["pair"], meta["interval"]
    story = []

    # ---------------- title block
    story += [P("THE ISLAMIA UNIVERSITY OF BAHAWALPUR", ParagraphStyle("u", fontName="Helvetica-Bold", fontSize=13, alignment=TA_CENTER, textColor=NAVY, leading=16)),
              P("Department of Computer Science - Data Science Course Project Report", ParagraphStyle("u2", fontName="Helvetica", fontSize=9.5, alignment=TA_CENTER, leading=12)),
              Spacer(1, 4),
              P("CryptoLens: An Explainable Machine-Learning Decision-Support System for Cryptocurrency Trading",
                ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=15, alignment=TA_CENTER, leading=19, textColor=colors.black)),
              Spacer(1, 3),
              P(f"{STUDENT} (Roll No. {ROLL_NO}) &nbsp;|&nbsp; Instructor: {INSTRUCTOR} &nbsp;|&nbsp; {SEMESTER} &nbsp;|&nbsp; {SUBMISSION}",
                ParagraphStyle("a", fontName="Helvetica", fontSize=9, alignment=TA_CENTER, leading=12)), Spacer(1, 5)]

    # ---------------- abstract
    beats = E["has_edge"]
    best_bt = max(("Logistic Regression", "Random Forest", "Ensemble"), key=lambda k: BT[k]["total_return"])
    story.append(P("Abstract", h1))
    story.append(P(
        f"Before trading, a trader must watch prices, read technical indicators, apply a strategy and check the news. CryptoLens automates this chain on live "
        f"Binance data and explains its answer. This report documents the data science pipeline behind it, demonstrated on {pair} ({tf} candles, "
        f"{R['completed_candles']:,} completed candles, {meta['first_candle'][:10]} to {meta['last_candle'][:10]}, downloaded on {meta['generated_at']}). "
        f"Two models (Logistic Regression and Random Forest) were trained on the oldest 80% of the data and tested on the newest 20%. "
        f"The ensemble reached {pct(M['ensemble']['accuracy'])} accuracy against a baseline of {pct(E['baseline_accuracy'])}; "
        f"{'this exceeds the baseline by more than the 1 percentage point required' if beats else 'this does not exceed the baseline by the 1 percentage point required, so no predictive edge is claimed for this window'}. "
        f"The system turns model probabilities, indicators, trend, risk and news sentiment into BUY / SELL / WAIT signals with reasons, which users can practise in virtual-money paper trading."))

    # ---------------- 1 introduction
    story.append(P("1. Introduction and Problem Statement", h1))
    story.append(P(
        "A trader normally follows a manual chain: watch the market and prices, study technical indicators, apply a strategy, read news and fundamentals, "
        "then decide. This takes time, differs from day to day, is easily affected by emotion and cannot cover many coins and timeframes. "
        "The problem addressed here is: <i>can this analysis chain be automated and explained, so a user quickly sees what the market data suggests and why, "
        "and can practise the idea risk-free before making their own decision?</i> The system never places real orders and uses no private keys."))
    story.append(tbl([
        ["Manual trader step", "Automated by CryptoLens", "Data science technique"],
        ["Watch markets and prices", "Live candles for 7 pairs x 5 timeframes (35 combinations)", "API data collection, cleaning, validation"],
        ["Technical analysis", "RSI, MACD, SMA/EMA, Bollinger Bands, ATR, volume, volatility", "Feature engineering on time series"],
        ["Apply a strategy", "Probability of the next candle closing higher, combined with trend and risk rules", "Logistic Regression, Random Forest, ensemble"],
        ["Check news", "Headline sentiment per coin from public RSS feeds", "Text mining, sentiment analysis"],
        ["Decide and know why", "BUY / SELL / WAIT with reasons, stop-loss and target", "Explainability, ATR risk analytics"],
        ["Practise and verify", "Paper trading, backtest on unseen data", "Backtesting, evaluation metrics"]],
        [34 * mm, 82 * mm, W - 116 * mm]))

    # ---------------- 2 architecture
    story.append(P("2. System Architecture", h1))
    story.append(P("Data flows from the Binance public API and news feeds through cleaning and feature engineering into two models. A decision engine combines the "
                   "model probability with trend, RSI, sentiment and volatility-based risk to produce the final signal. A Streamlit website shows live charts, signals "
                   "and paper trading; users, settings and trades are stored in SQLite."))
    story.append(fig(F / "arch.png", W * 0.92, "Figure 1: CryptoLens architecture."))

    # ---------------- 3 dataset
    c = R["clean"]
    story.append(P("3. Dataset and Data Cleaning", h1))
    story.append(P(
        f"Candles come from the Binance public klines endpoint (no API key) and were downloaded through <b>{meta['host']}</b>. Each candle holds open, high, low, close, volume, "
        f"quote volume, number of trades and taker-buy volume. The raw download had {c['raw_rows']:,} rows. Cleaning converted data types, removed {c['duplicates_removed']} duplicate and "
        f"{c['invalid_removed']} invalid rows (non-positive prices or high below low), sorted by time and checked for gaps ({c['gaps']} gaps, {c['missing_candles']} missing candles; "
        f"gaps are reported, never filled with invented values). The still-forming latest candle is dropped, leaving {R['completed_candles']:,} completed candles. "
        f"A copy of the exact data used is saved as <i>{meta['snapshot']}</i> so the report can be reproduced."))
    story.append(tbl([["Item", "Value"], ["Pair / timeframe", f"{pair} / {tf}"], ["Raw rows -> completed candles", f"{c['raw_rows']:,} -> {R['completed_candles']:,}"],
                      ["Usable rows after indicator warm-up", f"{D['usable_rows']:,}"], ["Training rows (oldest 80%)", f"{D['n_train']:,}  ({D['train_start'][:10]} to {D['train_end'][:10]})"],
                      ["Test rows (newest 20%)", f"{D['n_test']:,}  ({D['test_start'][:10]} to {D['test_end'][:10]})"],
                      ["Share of UP candles (all data)", pct(eda['up_rate'])]], [62 * mm, W - 62 * mm]))

    # ---------------- 4 EDA
    story.append(P("4. Exploratory Data Analysis", h1))
    story.append(P(
        f"Candle returns have mean {eda['mean'] * 100:.4f}% and standard deviation {eda['std'] * 100:.3f}%, with skewness {eda['skew']:.2f} and excess kurtosis {eda['kurt']:.2f}. "
        f"{'Positive excess kurtosis means large moves are more frequent than a normal distribution predicts (fat tails), which is why risk limits matter. ' if eda['kurt'] > 0.5 else ''}"
        f"The single feature most positively correlated with the next-candle target is <i>{eda['corr_max_name']}</i> ({eda['corr_max']:+.3f}) and the most negative is "
        f"<i>{eda['corr_min_name']}</i> ({eda['corr_min']:+.3f}); such weak correlations show how little information one candle carries about the next."))
    story.append(fig(F / "price.png", W * 0.78, f"Figure 2: {pair} close price with SMA 50 and Bollinger Bands (last 500 candles)."))
    story.append(side_by_side([F / "returns.png", F / "vol.png"], ["Figure 3: Return distribution.", "Figure 4: Volatility over time."]))
    story.append(side_by_side([F / "volret.png", F / "rsi.png"], ["Figure 5: Volume versus absolute return.", "Figure 6: Share of next candles that closed UP, by RSI bucket (dashed line = 50%)."]))

    # ---------------- 5 features
    story.append(P("5. Feature Engineering, Target and Leakage Control", h1))
    story.append(P("Twenty scale-free features were calculated for every candle: returns (1, 3, 5 candles), RSI(14), MACD and histogram, distance from SMA 10/20/50 and EMA 12, "
                   "Bollinger Band width and position, ATR as % of price, volume ratio and change, taker-buy ratio, rolling volatility (10, 20) and candle body and range. "
                   "<b>Target:</b> 1 if the next candle's close is strictly higher than the current close, otherwise 0; the final candle has no label and is never trained on."))
    for t in ["Indicators use only past data (rolling and exponential windows look backwards), so row t never sees the future.",
              "Chronological split: oldest 80% for training, newest 20% for testing, no shuffling, with one candle purged between them.",
              "The StandardScaler is part of the model pipeline and is fitted on training rows only.",
              "Only completed candles are used, so a signal never changes while a candle is still forming."]:
        story.append(Paragraph(t, bul, bulletText="\u2022"))

    # ---------------- 6 modeling
    story.append(P("6. Modeling and Evaluation", h1))
    story.append(P("Logistic Regression (standardised features) and Random Forest (150 trees, depth 6) were compared with two baselines: always predicting the majority class of the training set, "
                   "and predicting that the next candle repeats the direction of the previous one. The ensemble is the average of both model probabilities."))
    rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for k in ("logreg", "rf", "ensemble", "baseline_majority", "baseline_momentum"):
        x = M[k]; rows.append([{"logreg": "Logistic Regression", "rf": "Random Forest", "ensemble": "Ensemble (average)",
                                "baseline_majority": "Baseline: majority class", "baseline_momentum": "Baseline: previous candle"}[k],
                               pct(x["accuracy"]), pct(x["precision"]), pct(x["recall"]), pct(x["f1"]), "-" if x["roc_auc"] is None else f"{x['roc_auc']:.3f}"])
    story.append(tbl(rows, [52 * mm] + [(W - 52 * mm) / 5] * 5))
    story.append(P("Table 1: Out-of-sample classification metrics on the test window.", cap))
    best = max(("logreg", "rf"), key=lambda k: M[k]["accuracy"])
    story.append(P(
        f"On unseen data the ensemble scored {pct(M['ensemble']['accuracy'])} accuracy versus {pct(E['baseline_accuracy'])} for the majority-class baseline "
        f"(never below 50%), a margin of {(M['ensemble']['accuracy'] - E['baseline_accuracy']) * 100:+.1f} points; the previous-candle baseline scored "
        f"{pct(M['baseline_momentum']['accuracy'])}. The better single model was "
        f"{'Logistic Regression' if best == 'logreg' else 'Random Forest'} ({pct(M[best]['accuracy'])}). "
        + ("The margin meets the 1-point rule used by the system, so the models show a small measurable edge on this window. "
           if beats else "The margin does not meet the 1-point rule used by the system, so the honest conclusion is that these models show no reliable edge on this window. ")
        + "A single test window is weak evidence, which is why the website labels every signal with this out-of-sample result."))
    story.append(fig(F / "cm.png", W, "Figure 7: Confusion matrices (rows = actual, columns = predicted) on the test window."))
    story.append(fig(F / "imp.png", W, "Figure 8: Random Forest feature importance and standardised Logistic Regression coefficients."))
    if R["pairs"]:
        story.append(P("Results across all seven pairs (same timeframe)", h2))
        rows = [["Pair", "LogReg", "RF", "Ensemble", "Baseline", "F1", "Edge?", "Test rows"]]
        for p in R["pairs"]:
            rows.append([p["pair"], "-", "-", "-", "-", "-", p.get("error", "-"), "-"] if "error" in p else
                        [p["pair"], pct(p["lr_acc"]), pct(p["rf_acc"]), pct(p["ens_acc"]), pct(p["baseline"]), pct(p["f1"]), "yes" if p["edge"] else "no", p["n_test"]])
        story.append(tbl(rows, [24 * mm] + [(W - 24 * mm) / 7] * 7))
        n_edge = sum(1 for p in R["pairs"] if p.get("edge"))
        story.append(P(f"Table 2: {n_edge} of {len(R['pairs'])} pairs beat their baseline by the required margin. When many models are tested, some look good by chance, so this is a hint to investigate, not a promise.", cap))

    # ---------------- 7 backtest
    story.append(P("7. Backtesting on Unseen Data", h1))
    story.append(P(f"Predictions on the test window were turned into a long-only strategy: hold when the model probability is at least {meta['buy_threshold']:.2f}, stay out otherwise. "
                   f"Every entry and exit pays a {meta['fee'] * 100:.2f}% fee; slippage is not modelled, so real results would be lower."))
    rows = [["Strategy", "Total return", "Max drawdown", "Trades", "Win rate", "Profit factor", "In market"]]
    for k, v in BT.items():
        pf = v["profit_factor"]
        rows.append([k, f"{v['total_return'] * 100:+.2f}%", f"{v['max_drawdown'] * 100:.2f}%", v["n_trades"], pct(v["win_rate"]),
                     "-" if pf is None else ("inf" if pf == float("inf") or pf == "Infinity" else f"{float(pf):.2f}"), f"{v['exposure'] * 100:.0f}%"])
    story.append(tbl(rows, [52 * mm] + [(W - 52 * mm) / 6] * 6))
    story.append(P("Table 3: Out-of-sample backtest results.", cap))
    bh = BT["Buy and Hold (baseline)"]["total_return"]
    story.append(P(f"The best model strategy was <b>{best_bt}</b> with a total return of {BT[best_bt]['total_return'] * 100:+.2f}% against {bh * 100:+.2f}% for Buy and Hold over the same window. "
                   + ("It outperformed the baseline after fees on this window, " if BT[best_bt]["total_return"] > bh else "It did not outperform simple Buy and Hold after fees on this window, ")
                   + "and its maximum drawdown was " + f"{BT[best_bt]['max_drawdown'] * 100:.2f}% versus {BT['Buy and Hold (baseline)']['max_drawdown'] * 100:.2f}% for Buy and Hold."))
    story.append(fig(F / "equity.png", W * 0.78, "Figure 9: Out-of-sample equity curves (start = 1.00, fees included)."))

    # ---------------- 8 signal engine
    sig = R["signal"]
    story.append(P("8. Signal Engine, News Sentiment and Paper Trading", h1))
    story.append(P("The decision engine starts from the ensemble probability (BUY at or above 55%, SELL at or below 45%) and downgrades the signal to WAIT when the two models disagree, "
                   "the signal fights a clear trend, RSI is extreme, news sentiment clearly opposes it, or the model showed no out-of-sample edge. Every signal lists its reasons, "
                   "indicator readings and a risk level with an ATR-based stop-loss and take-profit. News sentiment is a simple keyword score over CoinDesk, Cointelegraph and Decrypt headlines."))
    if sig.get("status") == "OK":
        rows = [["Item", "Value at generation time"], ["Pair / timeframe", f"{pair} / {tf}"], ["Based on candle closed", str(sig["candle_close_time"])[:16] + " UTC"],
                ["Signal (raw model signal)", f"{sig['signal']} ({sig['raw_signal']})"], ["Score P(next candle higher)", f"{sig['score'] * 100:.1f}%  (LogReg {sig['p_logreg'] * 100:.1f}%, RF {sig['p_rf'] * 100:.1f}%)"],
                ["Trend / volatility regime", f"{sig['trend']} / {sig['risk']['vol_regime']}"], ["Reasons", "; ".join(sig["reasons"][:2])[:230]]]
        story.append(tbl(rows, [50 * mm, W - 50 * mm]))
        story.append(P("Table 4: Example live signal produced by the system when this report was generated (it is a snapshot, not advice).", cap))
    else:
        story.append(P(f"<i>At generation time no signal was available: {sig.get('message', '')}</i>"))
    story.append(P("The paper-trading module lets a user execute a generated signal or place manual orders with virtual funds, with fees, stop-loss/take-profit, open and closed positions, win rate and performance analytics, all stored in SQLite."))

    # ---------------- 9 conclusion
    story.append(P("9. Conclusion, Limitations and Future Work", h1))
    story.append(P(
        f"CryptoLens shows that the full manual analysis chain can be automated with a transparent data science pipeline: live data collection and cleaning, feature engineering, two compared models, "
        f"leakage-safe evaluation, backtesting, news sentiment and explainable signals. In this run the ensemble reached {pct(M['ensemble']['accuracy'])} accuracy against a {pct(E['baseline_accuracy'])} baseline, "
        f"{'a small measurable edge' if beats else 'no reliable edge'} for {pair} {tf}. Next-candle direction is a very noisy target, so modest accuracy is expected and the system reports it honestly instead of inflating confidence."))
    for t in ["Limitations: one test window per model; no slippage in backtests; sentiment is keyword-based; no fundamental data beyond news; markets change over time (models are retrained periodically).",
              "Future work: walk-forward validation, gradient-boosted models, richer NLP for news, order-book features, and more exchanges.",
              "The system is educational: it gives no financial advice and never places real orders."]:
        story.append(Paragraph(t, bul, bulletText="\u2022"))
    story.append(P("References", h2))
    for t in ["Binance Spot API documentation, https://developers.binance.com", "scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, 2011.",
              "Wilder, J. W. (1978). New Concepts in Technical Trading Systems (RSI, ATR).", "Streamlit and Plotly documentation, https://docs.streamlit.io and https://plotly.com/python/"]:
        story.append(Paragraph(t, bul, bulletText="\u2022"))

    path = out / "CryptoLens_Report.pdf"
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=15 * mm,
                      title="CryptoLens - Data Science Project Report", author=STUDENT).build(story, onFirstPage=footer, onLaterPages=footer)
    return path


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "submission"))
