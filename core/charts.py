"""Plotly chart builders (theme-aware)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .ui import PALETTE


def _p(dark):
    return PALETTE["dark" if dark else "light"]


def _style(fig, dark, height):
    fig.update_layout(template="plotly_dark" if dark else "plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=8, r=8, t=34, b=8),
                      legend=dict(orientation="h", y=1.06, x=0), font=dict(size=12))
    return fig


def candle_chart(df, overlays=(), panels=(), dark=True, height=640, last_price=None, step_seconds=None, uirev=None):
    p = _p(dark)
    rows = 2 + len(panels)
    heights = [0.52, 0.14] + [0.17] * len(panels)
    tot = sum(heights)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[h / tot for h in heights])
    t = df["open_time"]
    fig.add_trace(go.Candlestick(x=t, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                 increasing_line_color=p["up"], decreasing_line_color=p["down"],
                                 increasing_fillcolor=p["up"], decreasing_fillcolor=p["down"], name="Price"), 1, 1)
    lines = {"SMA 20": ("sma_20", "#f5a524"), "SMA 50": ("sma_50", "#a78bfa"),
             "EMA 12": ("ema_12", "#38bdf8"), "EMA 26": ("ema_26", "#f472b6")}
    for name in overlays:
        if name in lines:
            col, color = lines[name]
            fig.add_trace(go.Scatter(x=t, y=df[col], name=name, line=dict(width=1.3, color=color)), 1, 1)
        if name == "Bollinger Bands":
            fig.add_trace(go.Scatter(x=t, y=df["bb_upper"], name="BB upper", line=dict(width=1, color="#94a3b8", dash="dot")), 1, 1)
            fig.add_trace(go.Scatter(x=t, y=df["bb_lower"], name="BB lower", line=dict(width=1, color="#94a3b8", dash="dot"),
                                     fill="tonexty", fillcolor="rgba(148,163,184,0.08)"), 1, 1)
    vcol = np.where(df["close"] >= df["open"], p["up"], p["down"])
    fig.add_trace(go.Bar(x=t, y=df["volume"], marker_color=vcol, name="Volume", opacity=0.7), 2, 1)
    r = 3
    for name in panels:
        if name == "RSI":
            fig.add_trace(go.Scatter(x=t, y=df["rsi_14"], name="RSI 14", line=dict(color="#38bdf8", width=1.4)), r, 1)
            fig.add_hline(y=70, line_dash="dot", line_color=p["down"], row=r, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color=p["up"], row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)
        if name == "MACD":
            hc = np.where(df["macd_hist"] >= 0, p["up"], p["down"])
            fig.add_trace(go.Bar(x=t, y=df["macd_hist"], marker_color=hc, name="MACD hist"), r, 1)
            fig.add_trace(go.Scatter(x=t, y=df["macd"], name="MACD", line=dict(color="#38bdf8", width=1.2)), r, 1)
            fig.add_trace(go.Scatter(x=t, y=df["macd_signal"], name="Signal", line=dict(color="#f5a524", width=1.2)), r, 1)
        r += 1
    if last_price is not None:
        up = last_price >= float(df["open"].iloc[-1])
        col = p["up"] if up else p["down"]
        fig.add_hline(y=last_price, line_dash="dot", line_color=col, line_width=1, row=1, col=1,
                      annotation_text=f" {last_price:,.6g}", annotation_position="right",
                      annotation_font_color="#ffffff", annotation_bgcolor=col)
    if step_seconds:
        x0 = df["open_time"].iloc[-1]
        fig.add_vrect(x0=x0, x1=x0 + pd.Timedelta(seconds=step_seconds), fillcolor=p["accent"], opacity=0.10,
                      line_width=0, row="all", col=1, annotation_text="LIVE", annotation_position="top left",
                      annotation_font_size=10, annotation_font_color=p["accent"])
    grid = "rgba(139,151,173,0.12)"
    fig.update_xaxes(rangeslider_visible=False, showgrid=False, showspikes=True, spikemode="across", spikethickness=1,
                     spikedash="dot", spikecolor="rgba(139,151,173,0.6)")
    fig.update_yaxes(gridcolor=grid, side="right")
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", uirevision=uirev or "chart",
                      dragmode="pan", hoverlabel=dict(font_size=11))
    return _style(fig, dark, height)


def confusion_fig(cm, title, dark=True):
    cm = np.array(cm)
    text = [[f"{v}" for v in row] for row in cm]
    fig = go.Figure(go.Heatmap(z=cm, x=["Pred DOWN", "Pred UP"], y=["Actual DOWN", "Actual UP"], text=text,
                               texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title)
    return _style(fig, dark, 300)


def equity_fig(curves: dict, dark=True, title="Equity curve (start = 1.00)"):
    fig = go.Figure()
    for name, (x, y) in curves.items():
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines"))
    fig.update_layout(title=title, yaxis_title="Equity multiple")
    return _style(fig, dark, 380)


def bar_fig(labels, values, title, dark=True, horizontal=True, height=380):
    p = _p(dark)
    colors = [p["up"] if v >= 0 else p["down"] for v in values]
    fig = go.Figure(go.Bar(x=values if horizontal else labels, y=labels if horizontal else values,
                           orientation="h" if horizontal else "v", marker_color=colors))
    fig.update_layout(title=title)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return _style(fig, dark, height)


def price_bb_fig(feat, dark=True):
    t = feat["open_time"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=feat["bb_upper"], name="BB upper", line=dict(width=1, color="#94a3b8")))
    fig.add_trace(go.Scatter(x=t, y=feat["bb_lower"], name="BB lower", line=dict(width=1, color="#94a3b8"),
                             fill="tonexty", fillcolor="rgba(148,163,184,0.10)"))
    fig.add_trace(go.Scatter(x=t, y=feat["close"], name="Close", line=dict(width=1.5, color="#3b82f6")))
    fig.add_trace(go.Scatter(x=t, y=feat["sma_50"], name="SMA 50", line=dict(width=1.2, color="#a78bfa")))
    fig.update_layout(title="1. Close price with SMA 50 and Bollinger Bands")
    return _style(fig, dark, 360)


def hist_fig(returns, dark=True):
    r = returns.dropna() * 100
    fig = go.Figure(go.Histogram(x=r, nbinsx=60, marker_color="#3b82f6"))
    fig.update_layout(title="2. Distribution of candle returns (%)", xaxis_title="Return %", yaxis_title="Count")
    return _style(fig, dark, 340)


def corr_fig(corr, dark=True):
    fig = go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                               colorscale="RdBu", reversescale=True))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="3. Correlation of features with each other and the next-candle target")
    return _style(fig, dark, 560)


def vol_fig(feat, dark=True):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=feat["open_time"], y=feat["volat_20"] * 100, name="Rolling volatility 20 (%)",
                             line=dict(color="#f5a524")), secondary_y=False)
    fig.add_trace(go.Scatter(x=feat["open_time"], y=feat["atr_pct"] * 100, name="ATR % of price",
                             line=dict(color="#38bdf8")), secondary_y=True)
    fig.update_layout(title="4. Volatility regime over time")
    return _style(fig, dark, 340)


def volume_ret_fig(feat, dark=True):
    d = feat.dropna(subset=["vol_ratio", "ret_1"])
    fig = go.Figure(go.Scatter(x=d["vol_ratio"], y=d["ret_1"].abs() * 100, mode="markers",
                               marker=dict(size=4, opacity=0.5, color="#3b82f6")))
    fig.update_layout(title="5. Volume vs absolute return", xaxis_title="Volume / 20-candle average",
                      yaxis_title="|Return| %")
    return _style(fig, dark, 340)


def rsi_bucket_fig(lab, dark=True):
    d = lab.dropna(subset=["rsi_14", "target"]).copy()
    d["bucket"] = pd.cut(d["rsi_14"], [0, 30, 40, 50, 60, 70, 100]).astype(str)
    g = d.groupby("bucket", observed=True)["target"].agg(["mean", "count"]).reset_index()
    fig = go.Figure(go.Bar(x=g["bucket"], y=g["mean"] * 100, text=g["count"].astype(str) + " candles",
                           marker_color="#3b82f6"))
    fig.add_hline(y=50, line_dash="dot")
    fig.update_layout(title="6. % of next candles that closed UP, by RSI bucket", yaxis_title="% up")
    return _style(fig, dark, 340)


def rolling_acc_fig(test, col, window=50, dark=True):
    ok = ((test[col] >= 0.5).astype(int) == test["y"]).astype(float)
    fig = go.Figure(go.Scatter(x=test["time"], y=ok.rolling(window).mean() * 100, name=f"Rolling accuracy ({window})"))
    fig.add_hline(y=50, line_dash="dot")
    fig.update_layout(title=f"Rolling out-of-sample accuracy (window {window} candles)", yaxis_title="%")
    return _style(fig, dark, 320)
