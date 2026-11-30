"""Long-only candle-by-candle backtest with trading fees (used on OUT-OF-SAMPLE data only)."""
import numpy as np


def run_backtest(next_ret, position, fee_rate: float = 0.001) -> dict:
    """next_ret[t]: return from close[t] to close[t+1]. position[t] in {0,1}: decision made at close[t].

    A fee of `fee_rate` is charged on every entry and every exit (position change).
    An open position on the final candle is closed (and charged) at the end.
    """
    r = np.asarray(next_ret, dtype=float)
    pos = np.asarray(position, dtype=int)
    n = len(r)
    if n == 0:
        return {"equity": np.array([]), "trades": [], "total_return": 0.0, "max_drawdown": 0.0,
                "n_trades": 0, "win_rate": None, "profit_factor": None, "exposure": 0.0,
                "avg_trade": None, "fees_paid_pct": 0.0}
    prev = np.concatenate([[0], pos[:-1]])
    turnover = np.abs(pos - prev)
    factor = (1 + pos * r) * (1 - turnover * fee_rate)
    if pos[-1] == 1:
        factor[-1] *= (1 - fee_rate)
    equity = np.cumprod(factor)

    trades, i = [], 0
    while i < n:
        if pos[i] == 1:
            j = i
            while j + 1 < n and pos[j + 1] == 1:
                j += 1
            end = min(j + 1, n - 1)
            trades.append({"entry_idx": i, "exit_idx": end, "candles": j - i + 1,
                           "ret": float(np.prod(factor[i:end + 1]) - 1)})
            i = j + 1
        else:
            i += 1

    curve = np.concatenate([[1.0], equity])
    peak = np.maximum.accumulate(curve)
    max_dd = float((curve / peak - 1).min())
    tr = np.array([t["ret"] for t in trades]) if trades else np.array([])
    gross_profit = float(tr[tr > 0].sum()) if len(tr) else 0.0
    gross_loss = float(-tr[tr < 0].sum()) if len(tr) else 0.0
    if gross_loss > 0:
        pf = gross_profit / gross_loss
    else:
        pf = float("inf") if gross_profit > 0 else None
    n_fee_events = int(turnover.sum()) + (1 if pos[-1] == 1 else 0)
    return {
        "equity": equity, "trades": trades,
        "total_return": float(equity[-1] - 1), "max_drawdown": max_dd,
        "n_trades": len(trades),
        "win_rate": float((tr > 0).mean()) if len(tr) else None,
        "profit_factor": pf, "exposure": float(pos.mean()),
        "avg_trade": float(tr.mean()) if len(tr) else None,
        "fees_paid_pct": float(n_fee_events * fee_rate),
    }
