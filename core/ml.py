"""ML pipeline: chronological split, leakage-safe training, evaluation, baselines, model store."""
import json
import threading
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .binance import closed_only, get_klines
from .config import MODEL_DIR
from .features import FEATURE_COLS, add_features, label_frame

MIN_ROWS = 250
EDGE_MARGIN = 0.01
BUNDLE_VERSION = 2
MODEL_NAMES = {"logreg": "Logistic Regression", "rf": "Random Forest", "ensemble": "Ensemble (avg of both)",
               "baseline_majority": "Baseline: majority class", "baseline_momentum": "Baseline: previous-candle direction"}


class InsufficientDataError(Exception):
    """Not enough clean history to train a trustworthy model."""


def make_models(seed: int = 42) -> dict:
    return {
        # scaler lives inside the pipeline => fitted on the TRAIN rows only (no leakage)
        "logreg": Pipeline([("scale", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=1000, C=0.5))]),
        "rf": Pipeline([("clf", RandomForestClassifier(
            n_estimators=150, max_depth=6, min_samples_leaf=10, max_features="sqrt",
            n_jobs=1, random_state=seed))]),
    }


def compute_metrics(y, pred, proba=None) -> dict:
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    auc = None
    if proba is not None and len(set(y.tolist())) == 2:
        auc = float(roc_auc_score(y, proba))
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": auc, "confusion": cm.tolist(), "n": int(len(y)),
        "up_rate": float(y.mean()),
    }


def train_bundle(symbol: str, interval: str, closed_df: pd.DataFrame, report: dict,
                 test_frac: float = 0.20, seed: int = 42) -> dict:
    feat = add_features(closed_df)
    lab = label_frame(feat)
    usable = lab.dropna(subset=FEATURE_COLS + ["target", "next_ret"]).reset_index(drop=True)
    n = len(usable)
    if n < MIN_ROWS:
        raise InsufficientDataError(
            f"Only {n} usable candles for {symbol} {interval} after cleaning/indicator warm-up "
            f"(need at least {MIN_ROWS}).")
    n_test = max(int(n * test_frac), 60)
    gap = 1  # purge one row: the last train label looks one candle into the test period
    n_train = n - n_test - gap
    if n_train < 150:
        raise InsufficientDataError(f"Not enough history to train and test ({n} usable candles).")
    tr, te = usable.iloc[:n_train], usable.iloc[n_train + gap:]
    ytr, yte = tr["target"].astype(int).values, te["target"].astype(int).values
    if len(set(ytr.tolist())) < 2:
        raise InsufficientDataError("Training period contains only one price direction.")
    Xtr, Xte = tr[FEATURE_COLS], te[FEATURE_COLS]

    test_out = pd.DataFrame({"time": te["open_time"].values, "close": te["close"].values,
                             "next_ret": te["next_ret"].values, "ret_1": te["ret_1"].values, "y": yte})
    metrics = {}
    for name, mdl in make_models(seed).items():
        mdl.fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
        test_out[f"p_{name}"] = p
        metrics[name] = compute_metrics(yte, (p >= 0.5).astype(int), p)
    p_ens = (test_out["p_logreg"] + test_out["p_rf"]) / 2
    test_out["p_ensemble"] = p_ens.values
    metrics["ensemble"] = compute_metrics(yte, (p_ens.values >= 0.5).astype(int), p_ens.values)

    maj = int(ytr.mean() >= 0.5)
    metrics["baseline_majority"] = compute_metrics(yte, np.full(len(yte), maj))
    metrics["baseline_momentum"] = compute_metrics(yte, (te["ret_1"].values > 0).astype(int))

    base_acc = max(metrics["baseline_majority"]["accuracy"], 0.5)
    ens_acc = metrics["ensemble"]["accuracy"]
    edge = {"ensemble_accuracy": ens_acc, "baseline_accuracy": base_acc, "margin_required": EDGE_MARGIN,
            "has_edge": bool(ens_acc >= base_acc + EDGE_MARGIN)}

    # Final models for live use: refit on ALL labelled history (metrics above come from the train-only fit)
    final = make_models(seed)
    Xall, yall = usable[FEATURE_COLS], usable["target"].astype(int).values
    for mdl in final.values():
        mdl.fit(Xall, yall)
    imp = {"rf": dict(zip(FEATURE_COLS, map(float, final["rf"].named_steps["clf"].feature_importances_))),
           "logreg": dict(zip(FEATURE_COLS, map(float, final["logreg"].named_steps["clf"].coef_[0])))}

    iso = lambda x: pd.Timestamp(x).isoformat()
    return {
        "version": BUNDLE_VERSION, "symbol": symbol, "interval": interval,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"clean_report": report, "usable_rows": int(n), "n_train": int(n_train), "n_test": int(len(te)),
                 "gap": gap, "first_candle": iso(usable["open_time"].iloc[0]),
                 "last_candle": iso(usable["open_time"].iloc[-1]),
                 "train_start": iso(tr["open_time"].iloc[0]), "train_end": iso(tr["open_time"].iloc[-1]),
                 "test_start": iso(te["open_time"].iloc[0]), "test_end": iso(te["open_time"].iloc[-1])},
        "metrics": metrics, "edge": edge, "test": test_out, "importance": imp,
        "models": final, "feature_cols": list(FEATURE_COLS), "seed": seed,
    }


# --------------------------------------------------------------- storage
_BUNDLES: dict = {}
_LOCKS: dict = {}
_GUARD = threading.Lock()


def _lock_for(key):
    with _GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _path(symbol, interval):
    return MODEL_DIR / f"{symbol}_{interval}.joblib"


def save_bundle(b: dict) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, _path(b["symbol"], b["interval"]), compress=3)
    summary = {k: b[k] for k in ("symbol", "interval", "trained_at", "metrics", "edge")}
    summary["data"] = {k: v for k, v in b["data"].items() if k != "clean_report"}
    (MODEL_DIR / f"{b['symbol']}_{b['interval']}.json").write_text(json.dumps(summary))


def load_bundle(symbol, interval):
    p = _path(symbol, interval)
    if not p.exists():
        return None
    try:
        b = joblib.load(p)
        if b.get("version") != BUNDLE_VERSION or b.get("feature_cols") != FEATURE_COLS:
            return None
        return b
    except Exception:
        return None


def age_hours(b: dict) -> float:
    t = datetime.fromisoformat(b["trained_at"])
    return (datetime.now(timezone.utc) - t).total_seconds() / 3600


def get_bundle(symbol, interval, n_candles=3000, retrain_hours=12, force=False, allow_train=True):
    """Return a trained bundle (memory -> disk -> train). May raise BinanceError / InsufficientDataError."""
    key = (symbol, interval)
    with _lock_for(key):
        b = _BUNDLES.get(key) or load_bundle(symbol, interval)
        if b is not None:
            _BUNDLES[key] = b
        fresh = b is not None and not force and age_hours(b) < retrain_hours
        if fresh or not allow_train:
            return b
        try:
            df, rep = get_klines(symbol, interval, n_candles, ttl=30)
            nb = train_bundle(symbol, interval, closed_only(df), rep)
        except Exception as e:
            if b is not None and not force:   # keep serving the older model, but say so
                b["_retrain_error"] = str(e)
                return b
            raise
        save_bundle(nb)
        _BUNDLES[key] = nb
        return nb


def list_summaries() -> list:
    out = []
    if MODEL_DIR.exists():
        for p in sorted(MODEL_DIR.glob("*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except ValueError:
                pass
    return out


def clear_models() -> int:
    _BUNDLES.clear()
    n = 0
    if MODEL_DIR.exists():
        for p in MODEL_DIR.glob("*"):
            p.unlink()
            n += 1
    return n
