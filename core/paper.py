"""Paper trading with VIRTUAL funds only. No real orders, deposits or withdrawals exist anywhere.

Positions are netted per pair: BUY closes an open SHORT on that pair, otherwise opens a LONG;
SELL closes an open LONG on that pair, otherwise opens a (simulated, 1x, fully-collateralised) SHORT.
"""
import json

import numpy as np
import pandas as pd

from .config import MIN_ORDER_USDT
from .db import conn, now_iso


class TradeError(Exception):
    """User-facing problem with a paper order."""


def get_account(uid: int) -> dict:
    with conn() as c:
        r = c.execute("SELECT * FROM accounts WHERE user_id=?", (uid,)).fetchone()
    return {"cash": r["cash"], "initial_balance": r["initial_balance"]}


def reset_account(uid: int, initial_balance: float) -> None:
    with conn() as c:
        c.execute("DELETE FROM trades WHERE user_id=?", (uid,))
        c.execute("UPDATE accounts SET cash=?, initial_balance=? WHERE user_id=?",
                  (float(initial_balance), float(initial_balance), uid))


def _open(c, uid, symbol, side, notional, price, fee_rate, source, timeframe, stop, target, signal, note):
    if notional < MIN_ORDER_USDT:
        raise TradeError(f"Minimum order size is {MIN_ORDER_USDT:.0f} USDT.")
    if price <= 0:
        raise TradeError("Invalid price.")
    fee = notional * fee_rate
    cash = c.execute("SELECT cash FROM accounts WHERE user_id=?", (uid,)).fetchone()["cash"]
    if cash < notional + fee:
        raise TradeError(f"Insufficient virtual balance: need {notional + fee:,.2f} USDT "
                         f"(order + fee), available {cash:,.2f} USDT.")
    c.execute("UPDATE accounts SET cash=cash-? WHERE user_id=?", (notional + fee, uid))
    cur = c.execute(
        "INSERT INTO trades(user_id,symbol,timeframe,side,source,qty,entry_price,entry_time,entry_notional,"
        "entry_fee,stop_loss,take_profit,status,signal_json,note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,'OPEN',?,?)",
        (uid, symbol, timeframe, side, source, notional / price, price, now_iso(), notional, fee,
         stop, target, json.dumps(signal, default=str) if signal else None, note))
    return cur.lastrowid


def _close(c, uid, t, price, fee_rate, reason):
    direction = 1 if t["side"] == "LONG" else -1
    gross = (price - t["entry_price"]) * t["qty"] * direction
    gross = max(gross, -t["entry_notional"])           # loss capped at collateral (liquidation)
    exit_fee = price * t["qty"] * fee_rate
    net = gross - t["entry_fee"] - exit_fee
    c.execute("UPDATE accounts SET cash=cash+? WHERE user_id=?", (t["entry_notional"] + gross - exit_fee, uid))
    c.execute("UPDATE trades SET status='CLOSED',exit_price=?,exit_time=?,exit_fee=?,pnl=?,pnl_pct=?,close_reason=? "
              "WHERE id=?", (price, now_iso(), exit_fee, net, net / t["entry_notional"] * 100, reason, t["id"]))
    return net


def place_order(uid, symbol, side, notional, price, fee_rate, source="manual", timeframe=None,
                stop=None, target=None, signal=None, note=None) -> dict:
    """side is BUY or SELL. Returns {'action': 'opened'|'closed', ...}."""
    if side not in ("BUY", "SELL"):
        raise TradeError("Side must be BUY or SELL.")
    opposite = "SHORT" if side == "BUY" else "LONG"
    with conn() as c:
        rows = c.execute("SELECT * FROM trades WHERE user_id=? AND symbol=? AND status='OPEN' AND side=?",
                         (uid, symbol, opposite)).fetchall()
        if rows:
            total = sum(_close(c, uid, r, price, fee_rate, f"{source} {side}") for r in rows)
            return {"action": "closed", "count": len(rows), "pnl": total, "price": price}
        tid = _open(c, uid, symbol, "LONG" if side == "BUY" else "SHORT", notional, price, fee_rate,
                    source, timeframe, stop, target, signal, note)
    return {"action": "opened", "trade_id": tid, "side": "LONG" if side == "BUY" else "SHORT", "price": price}


def close_trade(uid, trade_id, price, fee_rate, reason="manual close") -> float:
    with conn() as c:
        t = c.execute("SELECT * FROM trades WHERE id=? AND user_id=? AND status='OPEN'", (trade_id, uid)).fetchone()
        if t is None:
            raise TradeError("Position not found or already closed.")
        return _close(c, uid, t, price, fee_rate, reason)


def check_stops(uid, prices: dict, fee_rate) -> list:
    """Close open positions whose stop-loss / take-profit has been reached by the live price."""
    closed = []
    with conn() as c:
        for t in c.execute("SELECT * FROM trades WHERE user_id=? AND status='OPEN'", (uid,)).fetchall():
            px = prices.get(t["symbol"])
            if px is None:
                continue
            long_ = t["side"] == "LONG"
            hit = None
            if t["stop_loss"] and ((long_ and px <= t["stop_loss"]) or (not long_ and px >= t["stop_loss"])):
                hit = "stop-loss hit"
            elif t["take_profit"] and ((long_ and px >= t["take_profit"]) or (not long_ and px <= t["take_profit"])):
                hit = "take-profit hit"
            if hit:
                closed.append({"symbol": t["symbol"], "reason": hit, "pnl": _close(c, uid, t, px, fee_rate, hit)})
    return closed


def trades_df(uid, status=None) -> pd.DataFrame:
    q, args = "SELECT * FROM trades WHERE user_id=?", [uid]
    if status:
        q += " AND status=?"
        args.append(status)
    with conn() as c:
        rows = c.execute(q + " ORDER BY id DESC", args).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def open_positions(uid, prices: dict) -> pd.DataFrame:
    df = trades_df(uid, "OPEN")
    if df.empty:
        return df
    df["price"] = df["symbol"].map(prices)
    d = np.where(df["side"] == "LONG", 1, -1)
    df["unrealized"] = (df["price"] - df["entry_price"]) * df["qty"] * d
    df["unrealized_pct"] = df["unrealized"] / df["entry_notional"] * 100
    return df


def performance(closed: pd.DataFrame, initial: float) -> dict:
    out = {"trades": 0, "wins": 0, "losses": 0, "win_rate": None, "net_pnl": 0.0, "fees": 0.0,
           "profit_factor": None, "avg_win": None, "avg_loss": None, "best": None, "worst": None,
           "expectancy": None, "max_drawdown_pct": 0.0, "curve": pd.DataFrame(columns=["time", "equity"])}
    if closed is None or closed.empty:
        return out
    d = closed.sort_values("exit_time").reset_index(drop=True)
    pnl = d["pnl"].astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    out.update(trades=len(d), wins=int((pnl > 0).sum()), losses=int((pnl <= 0).sum()),
               win_rate=float((pnl > 0).mean()), net_pnl=float(pnl.sum()),
               fees=float((d["entry_fee"] + d["exit_fee"]).sum()),
               profit_factor=(float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0
                              else (float("inf") if len(wins) else None)),
               avg_win=float(wins.mean()) if len(wins) else None,
               avg_loss=float(losses.mean()) if len(losses) else None,
               best=float(pnl.max()), worst=float(pnl.min()), expectancy=float(pnl.mean()))
    eq = initial + pnl.cumsum()
    curve = pd.DataFrame({"time": pd.to_datetime(d["exit_time"]), "equity": eq})
    start = pd.DataFrame({"time": [pd.to_datetime(d["entry_time"]).min()], "equity": [initial]})
    out["curve"] = pd.concat([start, curve], ignore_index=True)
    allv = np.concatenate([[initial], eq.values])
    out["max_drawdown_pct"] = float(((allv / np.maximum.accumulate(allv)) - 1).min() * 100)
    return out


def equity(uid, prices: dict) -> dict:
    acct = get_account(uid)
    op = open_positions(uid, prices)
    locked = float(op["entry_notional"].sum()) if not op.empty else 0.0
    unreal = float(op["unrealized"].sum()) if not op.empty else 0.0
    return {"cash": acct["cash"], "locked": locked, "unrealized": unreal,
            "equity": acct["cash"] + locked + unreal, "initial": acct["initial_balance"],
            "open_count": 0 if op.empty else len(op)}
