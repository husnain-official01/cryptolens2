"""Builds the presentation (.pptx, 10 slides) from results.json + figures (numbers come from your live run)."""
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

STUDENT, ROLL_NO, INSTRUCTOR, SEMESTER, SUBMISSION = "Muhammad Husnain", "F26RDOCS7M08003", "Ubaid ur Rehman", "Fall 2026", "30 November 2026"

NAVY, BLUE, TEAL, GREEN, RED = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x25, 0x63, 0xEB), RGBColor(0x14, 0xB8, 0xA6), RGBColor(0x16, 0xA3, 0x4A), RGBColor(0xDC, 0x26, 0x26)
INK, MUTED, LIGHT, WHITE = RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x64, 0x74, 0x8B), RGBColor(0xEA, 0xF0, 0xF8), RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"


def pct(x): return "-" if x is None else f"{x * 100:.1f}%"


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.n = 0

    def slide(self, title=None, dark=False):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        bg = s.background.fill; bg.solid(); bg.fore_color.rgb = NAVY if dark else WHITE
        if title:
            self.text(s, title, 0.6, 0.35, 12.1, 0.9, 30, True, NAVY)
            bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.18), Inches(0.9), Inches(0.06)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
        if not dark:
            self.text(s, f"CryptoLens  |  {STUDENT}", 0.6, 7.05, 8, 0.3, 10, False, MUTED)
            self.text(s, str(self.n), 12.2, 7.05, 0.6, 0.3, 10, False, MUTED, PP_ALIGN.RIGHT)
        return s

    def text(self, s, text, x, y, w, h, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]; p.alignment = align
        r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
        return tb

    def bullets(self, s, items, x, y, w, h, size=17, color=INK, gap=8):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            r = p.add_run(); r.text = "\u2022  " + it; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = FONT
        return tb

    def card(self, s, x, y, w, h, title, value, sub=None, color=BLUE):
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        box.adjustments[0] = 0.08; box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.fill.background()
        self.text(s, title, x + 0.2, y + 0.15, w - 0.4, 0.3, 12, True, MUTED)
        self.text(s, value, x + 0.2, y + 0.5, w - 0.4, 0.7, 30, True, color)
        if sub: self.text(s, sub, x + 0.2, y + h - 0.5, w - 0.4, 0.4, 11, False, MUTED)

    def table(self, s, rows, x, y, w, col_w, size=13, row_h=0.42):
        shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
        t = shp.table
        for j, cw in enumerate(col_w): t.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            t.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                c = t.cell(i, j); c.text = str(val); c.vertical_anchor = MSO_ANCHOR.MIDDLE
                c.margin_left = c.margin_right = Inches(0.08)
                para = c.text_frame.paragraphs[0]; para.runs[0].font.size = Pt(size); para.runs[0].font.name = FONT
                c.fill.solid()
                if i == 0:
                    c.fill.fore_color.rgb = NAVY; para.runs[0].font.color.rgb = WHITE; para.runs[0].font.bold = True
                else:
                    c.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE; para.runs[0].font.color.rgb = INK
        return t

    def pic(self, s, path, x, y, w=None, h=None):
        return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def build(outdir="submission"):
    out = Path(outdir); R = json.loads((out / "results.json").read_text()); F = out / "figures"
    M, E, D, BT, meta, eda, sig = R["metrics"], R["edge"], R["data"], R["backtest"], R["meta"], R["eda"], R["signal"]
    pair, tf = meta["pair"], meta["interval"]
    beats = E["has_edge"]
    d = Deck()

    s = d.slide(dark=True)
    d.text(s, "CryptoLens", 0.8, 1.6, 11.5, 1.2, 60, True, WHITE)
    d.text(s, "An Explainable Machine-Learning Decision-Support System for Cryptocurrency Trading", 0.8, 2.9, 11.2, 1.2, 28, False, RGBColor(0xBF, 0xDB, 0xFE))
    d.text(s, f"{STUDENT}  |  Roll No. {ROLL_NO}", 0.8, 5.0, 11, 0.4, 16, False, WHITE)
    d.text(s, f"Data Science  |  {INSTRUCTOR}  |  {SEMESTER}  |  {SUBMISSION}", 0.8, 5.45, 11, 0.4, 16, False, RGBColor(0xBF, 0xDB, 0xFE))
    d.text(s, "The Islamia University of Bahawalpur - Department of Computer Science", 0.8, 6.6, 11, 0.4, 13, False, RGBColor(0x94, 0xA3, 0xB8))

    s = d.slide("The problem: trading decisions need a long manual chain")
    steps = ["Watch markets and prices", "Technical analysis", "Apply a strategy", "Check news", "Decide"]
    for i, t in enumerate(steps):
        x = 0.6 + i * 2.5
        b = s.shapes.add_shape(MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON, Inches(x), Inches(1.7), Inches(2.45), Inches(1.0)); b.fill.solid(); b.fill.fore_color.rgb = BLUE if i < 4 else TEAL; b.line.fill.background()
        btf = b.text_frame; btf.word_wrap = True; btf.margin_left = Inches(0.35); btf.margin_right = Inches(0.2)
        p = btf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = t; r.font.size = Pt(13); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = FONT
    d.bullets(s, ["Slow: every pair and timeframe has to be checked by hand", "Inconsistent and emotional: decisions change with mood and fatigue",
                  "Does not scale: impossible to watch 7 coins x 5 timeframes at once", "Unexplained: tools give a number or a signal but not the reason"], 0.8, 3.3, 11.8, 3, 20, gap=12)

    s = d.slide("The solution: automate the chain and explain the answer")
    d.table(s, [["Trader's manual step", "What CryptoLens automates", "Data science used"],
                ["Watch markets and prices", "Live candles for 35 pair-timeframe combinations", "API collection, cleaning"],
                ["Technical analysis", "RSI, MACD, SMA/EMA, Bollinger, ATR, volume", "Feature engineering"],
                ["Apply a strategy", "Probability that the next candle closes higher + trend and risk rules", "Logistic Regression, Random Forest"],
                ["Check news", "Headline sentiment per coin (RSS)", "Text mining, sentiment"],
                ["Decide and know why", "BUY / SELL / WAIT with reasons, stop-loss, target", "Explainability, ATR risk"],
                ["Practise and verify", "Paper trading and backtest on unseen data", "Backtesting, metrics"]],
            0.6, 1.6, 12.1, [3.2, 5.6, 3.3], 14, 0.62)
    d.text(s, "No real orders and no private API keys: users practise on virtual funds and decide on their own exchange.", 0.6, 6.2, 12.1, 0.5, 15, True, TEAL)

    s = d.slide("System architecture")
    d.pic(s, F / "arch.png", 0.9, 1.5, w=11.5)

    c = R["clean"]
    s = d.slide(f"Data and exploration: {pair}, {tf} candles")
    d.card(s, 0.6, 1.5, 2.9, 1.5, "Completed candles", f"{R['completed_candles']:,}", f"{meta['first_candle'][:10]} to {meta['last_candle'][:10]}")
    d.card(s, 0.6, 3.15, 2.9, 1.5, "Cleaning", f"{c['duplicates_removed'] + c['invalid_removed']} removed", f"{c['gaps']} gaps, {c['missing_candles']} missing candles", TEAL)
    d.card(s, 0.6, 4.8, 2.9, 1.5, "Share of UP candles", pct(eda["up_rate"]), "balanced target?", BLUE)
    d.pic(s, F / "price.png", 3.8, 1.45, w=5.0)
    d.text(s, f"Mean return {eda['mean'] * 100:.4f}% per candle, std {eda['std'] * 100:.3f}%. Large moves are more common than a normal curve predicts, so risk limits matter.", 9.1, 1.6, 3.7, 2.2, 14, False, INK)
    d.pic(s, F / "returns.png", 3.8, 3.95, h=2.35)
    d.pic(s, F / "rsi.png", 6.9, 3.95, h=2.35)
    d.pic(s, F / "volret.png", 10.0, 3.95, h=2.35)
    d.text(s, f"Returns: fat tails (excess kurtosis {eda['kurt']:.2f}). Strongest feature-target correlation only {max(abs(eda['corr_max']), abs(eda['corr_min'])):.3f}.", 3.8, 6.5, 9.0, 0.4, 12, False, MUTED)

    s = d.slide("Features, target and leakage control")
    d.bullets(s, ["20 features: returns, RSI, MACD, SMA/EMA distance, Bollinger width/position, ATR %, volume ratio, taker-buy ratio, volatility",
                  "Target: 1 if the next candle closes higher than the current close, else 0",
                  "Indicators look only backwards in time - no future information",
                  "Chronological 80/20 split (no shuffling) with one candle purged between train and test",
                  "Scaler fitted on training rows only; only completed candles are used"], 0.6, 1.6, 7.0, 5, 18, gap=12)
    d.card(s, 8.2, 1.6, 4.5, 1.5, "Training rows (80%)", f"{D['n_train']:,}", f"{D['train_start'][:10]} to {D['train_end'][:10]}", BLUE)
    d.card(s, 8.2, 3.4, 4.5, 1.5, "Test rows (newest 20%)", f"{D['n_test']:,}", f"{D['test_start'][:10]} to {D['test_end'][:10]}", TEAL)

    s = d.slide("Models and results on unseen data")
    rows = [["Model", "Accuracy", "Precision", "Recall", "F1"]]
    for k, n in (("logreg", "Logistic Regression"), ("rf", "Random Forest"), ("ensemble", "Ensemble (average)"), ("baseline_majority", "Baseline: majority class"), ("baseline_momentum", "Baseline: previous candle")):
        rows.append([n, pct(M[k]["accuracy"]), pct(M[k]["precision"]), pct(M[k]["recall"]), pct(M[k]["f1"])])
    d.table(s, rows, 0.6, 1.5, 6.6, [2.7, 1.0, 1.0, 0.95, 0.95], 13, 0.5)
    d.pic(s, F / "cm.png", 0.6, 4.75, w=6.2)
    d.pic(s, F / "imp.png", 7.4, 1.4, w=5.5)
    verdict = ("The ensemble beat the baseline by the required margin on this window." if beats else "The ensemble did NOT beat the baseline by 1 point: no reliable edge on this window.")
    d.text(s, verdict, 7.5, 5.0, 5.3, 1.0, 16, True, GREEN if beats else RED)
    d.text(s, f"Ensemble {pct(E['ensemble_accuracy'])} vs baseline {pct(E['baseline_accuracy'])}. One window is weak evidence, so signals carry this label.", 7.5, 6.1, 5.3, 0.9, 12, False, MUTED)

    s = d.slide("Backtest on unseen data (fees included)")
    rows = [["Strategy", "Return", "Max drawdown", "Trades", "Win rate", "Profit factor"]]
    for k, v in BT.items():
        pf = v["profit_factor"]
        rows.append([k.replace(" (baseline)", " *"), f"{v['total_return'] * 100:+.2f}%", f"{v['max_drawdown'] * 100:.2f}%", v["n_trades"], pct(v["win_rate"]),
                     "-" if pf is None else ("inf" if pf in (float("inf"), "Infinity") else f"{float(pf):.2f}")])
    d.table(s, rows, 0.6, 1.5, 6.4, [2.6, 0.85, 1.0, 0.65, 0.7, 0.6], 11, 0.5)
    d.text(s, f"* baseline. Long-only, entry when score >= {meta['buy_threshold']:.2f}, {meta['fee'] * 100:.2f}% fee per side, no slippage.", 0.6, 4.7, 6.4, 0.6, 11, False, MUTED)
    d.pic(s, F / "equity.png", 7.2, 1.5, w=5.6)
    best_bt = max(("Logistic Regression", "Random Forest", "Ensemble"), key=lambda k: BT[k]["total_return"])
    bh = BT["Buy and Hold (baseline)"]["total_return"]
    d.text(s, f"Best model: {best_bt} {BT[best_bt]['total_return'] * 100:+.2f}% vs Buy and Hold {bh * 100:+.2f}%.", 0.6, 5.5, 12, 0.5, 16, True, NAVY)

    s = d.slide("Live signal engine and paper trading")
    if sig.get("status") == "OK":
        col = {"BUY": GREEN, "SELL": RED}.get(sig["signal"], RGBColor(0xD9, 0x77, 0x06))
        d.card(s, 0.6, 1.5, 3.6, 1.6, f"Signal ({pair} {tf})", sig["signal"], f"score P(up) {sig['score'] * 100:.1f}%  |  trend {sig['trend']}", col)
        d.text(s, "Why: " + " ".join(sig["reasons"][:2])[:330], 0.6, 3.35, 3.6, 3, 11.5, False, INK)
    else:
        d.text(s, "No live signal was available when these slides were generated.", 0.6, 1.6, 3.6, 1.5, 14, False, MUTED)
    d.bullets(s, ["BUY / SELL / WAIT from completed candles only, with reasons and indicator readings",
                  "Downgraded to WAIT when models disagree, trend or RSI contradict, news opposes, or no out-of-sample edge",
                  "Scanner checks all 35 pair-timeframe combinations at once", "Risk: ATR stop-loss and take-profit, suggested position size",
                  "Paper trading: execute a signal or trade manually with virtual funds, fees, P/L, win rate, history in SQLite"], 4.6, 1.5, 8.2, 5, 16, gap=10)

    s = d.slide("Conclusion, limitations and demo")
    d.bullets(s, [f"The manual analysis chain is automated end to end with a transparent, leakage-safe data science pipeline",
                  f"Ensemble accuracy {pct(M['ensemble']['accuracy'])} vs baseline {pct(E['baseline_accuracy'])}: {'small measurable edge' if beats else 'no reliable edge'} on {pair} {tf}",
                  "Limits: one test window, no slippage, keyword sentiment, news only (no deeper fundamentals)",
                  "Next: walk-forward validation, gradient boosting, richer NLP, order-book features",
                  "Educational tool - not financial advice, never places real orders"], 0.6, 1.5, 12.1, 3.6, 18, gap=11)
    d.text(s, "Live demo: Dashboard  >  Signals (scanner)  >  Paper Trading  >  Analytics", 0.6, 5.7, 12.1, 0.5, 20, True, TEAL)
    d.text(s, "Thank you - questions?", 0.6, 6.3, 12.1, 0.5, 18, False, MUTED)

    path = out / "CryptoLens_Presentation.pptx"
    d.prs.save(path)
    return path


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "submission"))
