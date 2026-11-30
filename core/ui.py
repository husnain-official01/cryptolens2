"""Shared Streamlit UI helpers: theme CSS, HTML tables, chips, formatting."""
import html
import inspect
from pathlib import Path

import streamlit as st

_LOGO = (Path(__file__).resolve().parent.parent / "assets" / "logo.svg")


def logo_svg(size: int = 40) -> str:
    try:
        svg = _LOGO.read_text()
    except OSError:
        return ""
    return svg.replace("<svg ", f'<svg width="{size}" height="{size}" ', 1).replace("\n", "")


def brand_html(size: int = 40) -> str:
    return (f'<div class="cl-brand">{logo_svg(size)}<div><div class="nm">Crypto<span>Lens</span></div>'
            '<div class="tg">Trading Intelligence</div></div></div>')


PALETTE = {
    "dark": dict(bg="#0b0f17", panel="#121826", panel2="#182033", border="#243049", text="#e6ebf5",
                 muted="#8b97ad", accent="#3b82f6", up="#16c784", down="#ea3943", warn="#f5a524"),
    "light": dict(bg="#f4f6fa", panel="#ffffff", panel2="#eef1f7", border="#d9deea", text="#141a29",
                  muted="#5b6679", accent="#2563eb", up="#0e9f6e", down="#d92d3a", warn="#c77d05"),
}


class Raw(str):
    """Marks a table cell as trusted HTML (everything else is escaped)."""


def _css(theme: str) -> str:
    p = PALETTE["light" if theme == "light" else "dark"]
    return f"""
<style>
:root {{ --bg:{p['bg']}; --panel:{p['panel']}; --panel2:{p['panel2']}; --border:{p['border']};
  --text:{p['text']}; --muted:{p['muted']}; --accent:{p['accent']}; --up:{p['up']}; --down:{p['down']}; --warn:{p['warn']}; }}
.stApp {{ background: var(--bg); color: var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: var(--panel); border-right: 1px solid var(--border); }}
[data-testid="stSidebar"] * {{ color: var(--text); }}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp p,.stApp li,.stApp label,.stApp span,
.stApp .stMarkdown, .stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stCaptionContainer"] {{ color: var(--text); }}
.stApp [data-testid="stCaptionContainer"], .cl-muted {{ color: var(--muted) !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1500px; }}
div[data-testid="stMetric"] {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px; }}
div[data-testid="stMetricLabel"] p {{ color: var(--muted) !important; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; }}
div[data-testid="stMetricValue"] {{ color: var(--text); }}
.stTextInput input, .stNumberInput input, .stTextArea textarea {{ background: var(--panel2) !important; color: var(--text) !important; border-color: var(--border) !important; }}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{ background: var(--panel2) !important; color: var(--text) !important; border-color: var(--border) !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] div {{ color: var(--text) !important; }}
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, div[data-baseweb="menu"] {{ background: var(--panel2) !important; color: var(--text) !important; }}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{ background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; }}
.stButton > button:hover, .stFormSubmitButton > button:hover {{ border-color: var(--accent); color: var(--accent); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{ background: var(--accent) !important; color: #fff !important; border: none !important; }}
button[data-baseweb="tab"] {{ color: var(--muted); }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: var(--accent); }}
.stTabs [data-baseweb="tab-border"] {{ background: var(--border); }}
div[data-testid="stExpander"] {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; }}
div[data-testid="stAlert"] {{ border-radius: 10px; }}
hr {{ border-color: var(--border); }}
.cl-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }}
.cl-card h4 {{ margin: 0 0 6px 0; font-size: .85rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }}
.cl-ticker {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }}
.cl-tick {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; }}
.cl-tick.sel {{ border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }}
.cl-tick .sym {{ font-size: .78rem; color: var(--muted); font-weight: 600; }}
.cl-tick .px {{ font-size: 1.15rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.cl-tick .ch {{ font-size: .82rem; font-weight: 600; }}
.cl-up {{ color: var(--up) !important; }} .cl-down {{ color: var(--down) !important; }} .cl-warn {{ color: var(--warn) !important; }}
.cl-chip {{ display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: .8rem; letter-spacing: .04em; }}
.cl-chip.buy {{ background: color-mix(in srgb, var(--up) 18%, transparent); color: var(--up); border: 1px solid var(--up); }}
.cl-chip.sell {{ background: color-mix(in srgb, var(--down) 18%, transparent); color: var(--down); border: 1px solid var(--down); }}
.cl-chip.wait {{ background: color-mix(in srgb, var(--warn) 15%, transparent); color: var(--warn); border: 1px solid var(--warn); }}
.cl-chip.err {{ background: var(--panel2); color: var(--muted); border: 1px solid var(--border); }}
.cl-big {{ font-size: 2rem; font-weight: 800; line-height: 1.1; }}
.cl-bar {{ height: 8px; border-radius: 6px; background: var(--panel2); position: relative; overflow: hidden; border: 1px solid var(--border); }}
.cl-bar > div {{ position: absolute; top: 0; bottom: 0; left: 0; background: linear-gradient(90deg, var(--down), var(--warn), var(--up)); width: 100%; opacity: .85; }}
.cl-bar > i {{ position: absolute; top: -3px; bottom: -3px; width: 3px; background: var(--text); border-radius: 2px; }}
.cl-table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; background: var(--panel); }}
table.cl-table {{ width: 100%; border-collapse: collapse; font-size: .86rem; font-variant-numeric: tabular-nums; }}
table.cl-table th {{ text-align: left; color: var(--muted); font-weight: 600; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; background: var(--panel2); }}
table.cl-table td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; color: var(--text); }}
table.cl-table tr:last-child td {{ border-bottom: none; }}
ul.cl-list {{ margin: 4px 0 0 0; padding-left: 18px; }} ul.cl-list li {{ margin-bottom: 4px; }}
.cl-hero {{ text-align: center; }}
.cl-hero .s {{ color: var(--muted); }}
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, [data-testid="stSidebar"] {{ font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif; }}
.stApp {{ background: radial-gradient(1100px 480px at 8% -8%, color-mix(in srgb, var(--accent) 14%, transparent), transparent), radial-gradient(900px 420px at 100% 0%, color-mix(in srgb, var(--up) 9%, transparent), transparent), var(--bg); }}
.cl-brand {{ display:flex; align-items:center; gap:10px; margin: 2px 0 6px 0; }}
.cl-brand .nm {{ font-weight:800; font-size:1.25rem; letter-spacing:-.01em; line-height:1.05; }}
.cl-brand .nm span {{ background: linear-gradient(90deg, var(--accent), var(--up)); -webkit-background-clip:text; background-clip:text; color:transparent; }}
.cl-brand .tg {{ font-size:.68rem; color: var(--muted); text-transform:uppercase; letter-spacing:.12em; }}
.cl-live {{ display:inline-flex; align-items:center; gap:6px; font-size:.72rem; font-weight:700; letter-spacing:.08em; color: var(--up); }}
.cl-live i {{ width:8px; height:8px; border-radius:50%; background: var(--up); box-shadow: 0 0 0 0 var(--up); animation: clpulse 1.6s infinite; display:inline-block; }}
@keyframes clpulse {{ 0% {{ box-shadow: 0 0 0 0 color-mix(in srgb, var(--up) 70%, transparent); }} 70% {{ box-shadow: 0 0 0 9px transparent; }} 100% {{ box-shadow: 0 0 0 0 transparent; }} }}
@keyframes flashup {{ 0% {{ background: color-mix(in srgb, var(--up) 35%, transparent); }} 100% {{ background: transparent; }} }}
@keyframes flashdown {{ 0% {{ background: color-mix(in srgb, var(--down) 35%, transparent); }} 100% {{ background: transparent; }} }}
.flash-up .px {{ animation: flashup 1.1s ease-out; border-radius:6px; }}
.flash-down .px {{ animation: flashdown 1.1s ease-out; border-radius:6px; }}
.cl-tick {{ transition: transform .15s ease, box-shadow .15s ease; position:relative; overflow:hidden; }}
.cl-tick:hover {{ transform: translateY(-2px); box-shadow: 0 8px 24px rgba(0,0,0,.18); }}
.cl-tick svg.spark {{ position:absolute; right:6px; bottom:6px; opacity:.9; }}
.cl-card {{ transition: box-shadow .15s ease, border-color .15s ease; }}
.cl-card:hover {{ box-shadow: 0 6px 22px rgba(0,0,0,.14); }}
.cl-card.sig-buy {{ border-color: var(--up); box-shadow: 0 0 0 1px var(--up) inset, 0 8px 30px color-mix(in srgb, var(--up) 18%, transparent); }}
.cl-card.sig-sell {{ border-color: var(--down); box-shadow: 0 0 0 1px var(--down) inset, 0 8px 30px color-mix(in srgb, var(--down) 18%, transparent); }}
.cl-livebar {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:18px; margin: 4px 0 8px 0; }}
.cl-livebar .big {{ font-size:2.1rem; font-weight:800; font-variant-numeric: tabular-nums; padding: 0 8px; border-radius:8px; }}
.cl-livebar .meta {{ color: var(--muted); font-size:.85rem; }}
.cl-hero {{ padding: 30px 0 10px 0; }}
.cl-hero .logo {{ display:flex; justify-content:center; margin-bottom:8px; }}
.cl-hero .t {{ font-size: 2.8rem; font-weight: 800; letter-spacing:-.02em; }}
.cl-hero .t span {{ background: linear-gradient(90deg, var(--accent), var(--up)); -webkit-background-clip:text; background-clip:text; color:transparent; }}
.cl-feats {{ display:grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin: 14px 0 4px 0; }}
.cl-feats div {{ background: var(--panel); border:1px solid var(--border); border-radius:12px; padding:10px 12px; font-size:.82rem; color: var(--muted); }}
.cl-feats b {{ display:block; color: var(--text); font-size:.9rem; margin-bottom:2px; }}
.stButton > button, .stFormSubmitButton > button {{ transition: all .15s ease; font-weight:600; }}
.stButton > button:hover {{ transform: translateY(-1px); }}
.cl-foot {{ color: var(--muted); font-size: .78rem; margin-top: 28px; text-align: center; }}
</style>"""


def inject_css(theme: str) -> None:
    st.markdown(_css(theme), unsafe_allow_html=True)


def is_dark(theme: str) -> bool:
    return theme != "light"


def esc(x) -> str:
    return html.escape(str(x))


def _supports(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def plot(fig, key=None):
    """Plotly chart that stretches to the container on old and new Streamlit versions."""
    kw = {"width": "stretch"} if _supports(st.plotly_chart, "width") else {"use_container_width": True}
    st.plotly_chart(fig, key=key, config={"displaylogo": False, "scrollZoom": True}, **kw)


def chip(signal) -> str:
    cls = {"BUY": "buy", "SELL": "sell", "WAIT": "wait"}.get(signal, "err")
    return f'<span class="cl-chip {cls}">{esc(signal or "N/A")}</span>'


def fmt_price(p) -> str:
    if p is None:
        return "-"
    p = float(p)
    if p >= 1000:
        return f"{p:,.2f}"
    if p >= 10:
        return f"{p:,.3f}"
    if p >= 1:
        return f"{p:,.4f}"
    return f"{p:.5f}"


def fmt_big(x) -> str:
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"{x / div:,.2f}{unit}"
    return f"{x:,.2f}"


def pct_html(x, digits=2) -> Raw:
    cls = "cl-up" if x >= 0 else "cl-down"
    return Raw(f'<span class="{cls}">{x:+.{digits}f}%</span>')


def money_html(x, digits=2) -> Raw:
    cls = "cl-up" if x >= 0 else "cl-down"
    return Raw(f'<span class="{cls}">{x:+,.{digits}f}</span>')


def html_table(df, max_rows: int = 300) -> str:
    if df is None or len(df) == 0:
        return '<div class="cl-card cl-muted">Nothing to show yet.</div>'
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.head(max_rows).iterrows():
        cells = "".join(f"<td>{v if isinstance(v, Raw) else esc(v)}</td>" for v in r.tolist())
        rows.append(f"<tr>{cells}</tr>")
    return f'<div class="cl-table-wrap"><table class="cl-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def show_table(df, max_rows: int = 300) -> None:
    st.markdown(html_table(df, max_rows), unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="cl-card"><h4>{esc(title)}</h4>{body}</div>', unsafe_allow_html=True)


def api_error(msg: str) -> None:
    st.error("Live market data is unavailable right now.")
    st.markdown(f'<div class="cl-card cl-muted">{esc(msg)}<br><br>No prices are shown because nothing was received from Binance. '
                'Check your internet connection, VPN/firewall, or whether Binance is accessible from this location '
                '(some cloud hosts are blocked - running locally avoids this).</div>', unsafe_allow_html=True)
