"""SQLite storage: users, sessions, settings, virtual accounts and paper trades."""
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from .config import (DATA_DIR, DB_PATH, DEFAULT_SETTINGS, DEMO_PASSWORD,
                     DEMO_USERNAME, PBKDF2_ITERATIONS, SESSION_HOURS)


class AuthError(Exception):
    """Raised for registration / login / password problems (message is user-safe)."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=15)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE COLLATE NOCASE,
  pw_hash TEXT NOT NULL, salt TEXT NOT NULL, iterations INTEGER NOT NULL,
  is_demo INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings(
  user_id INTEGER NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY(user_id, key),
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires_at TEXT NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS accounts(
  user_id INTEGER PRIMARY KEY, cash REAL NOT NULL, initial_balance REAL NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS trades(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
  symbol TEXT NOT NULL, timeframe TEXT,
  side TEXT NOT NULL CHECK(side IN ('LONG','SHORT')),
  source TEXT NOT NULL,
  qty REAL NOT NULL, entry_price REAL NOT NULL, entry_time TEXT NOT NULL,
  entry_notional REAL NOT NULL, entry_fee REAL NOT NULL,
  stop_loss REAL, take_profit REAL,
  status TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','CLOSED')),
  exit_price REAL, exit_time TEXT, exit_fee REAL, pnl REAL, pnl_pct REAL,
  close_reason TEXT, signal_json TEXT, note TEXT,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS idx_trades_user ON trades(user_id, status);
"""


def init_db() -> None:
    with conn() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        row = c.execute("SELECT id FROM users WHERE username=? COLLATE NOCASE",
                        (DEMO_USERNAME,)).fetchone()
    if row is None:
        create_user(DEMO_USERNAME, DEMO_PASSWORD, is_demo=True)


# ---------------------------------------------------------------- auth
_USER_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")


def _hash(password: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


def create_user(username: str, password: str, is_demo: bool = False) -> int:
    username = (username or "").strip()
    if not _USER_RE.match(username):
        raise AuthError("Username must be 3-30 characters: letters, numbers, _ . -")
    if not password or len(password) < 6:
        raise AuthError("Password must be at least 6 characters.")
    if len(password) > 128:
        raise AuthError("Password is too long (max 128 characters).")
    salt = secrets.token_bytes(16)
    try:
        with conn() as c:
            cur = c.execute(
                "INSERT INTO users(username,pw_hash,salt,iterations,is_demo,created_at) VALUES(?,?,?,?,?,?)",
                (username, _hash(password, salt, PBKDF2_ITERATIONS), salt.hex(),
                 PBKDF2_ITERATIONS, 1 if is_demo else 0, now_iso()))
            uid = cur.lastrowid
            c.execute("INSERT INTO accounts(user_id,cash,initial_balance,created_at) VALUES(?,?,?,?)",
                      (uid, DEFAULT_SETTINGS["initial_balance"], DEFAULT_SETTINGS["initial_balance"], now_iso()))
    except sqlite3.IntegrityError:
        raise AuthError("That username is already taken.")
    return uid


def authenticate(username: str, password: str):
    with conn() as c:
        row = c.execute("SELECT * FROM users WHERE username=? COLLATE NOCASE",
                        ((username or "").strip(),)).fetchone()
    if row is None:
        _hash(password or "", b"\x00" * 16, PBKDF2_ITERATIONS)  # keep timing similar
        return None
    calc = _hash(password or "", bytes.fromhex(row["salt"]), row["iterations"])
    if hmac.compare_digest(calc, row["pw_hash"]):
        return {"id": row["id"], "username": row["username"], "is_demo": bool(row["is_demo"])}
    return None


def change_password(uid: int, old: str, new: str) -> None:
    with conn() as c:
        row = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if row is None:
        raise AuthError("User not found.")
    if row["is_demo"]:
        raise AuthError("The demo account password cannot be changed.")
    if not hmac.compare_digest(_hash(old or "", bytes.fromhex(row["salt"]), row["iterations"]), row["pw_hash"]):
        raise AuthError("Current password is incorrect.")
    if not new or len(new) < 6:
        raise AuthError("New password must be at least 6 characters.")
    salt = secrets.token_bytes(16)
    with conn() as c:
        c.execute("UPDATE users SET pw_hash=?, salt=?, iterations=? WHERE id=?",
                  (_hash(new, salt, PBKDF2_ITERATIONS), salt.hex(), PBKDF2_ITERATIONS, uid))


# ------------------------------------------------------------ sessions
def _th(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(uid: int) -> str:
    token = secrets.token_urlsafe(24)
    exp = (datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)).isoformat(timespec="seconds")
    with conn() as c:
        c.execute("DELETE FROM sessions WHERE expires_at < ?", (now_iso(),))
        c.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)", (_th(token), uid, exp))
    return token


def user_from_token(token):
    if not token:
        return None
    with conn() as c:
        row = c.execute(
            "SELECT u.id,u.username,u.is_demo,s.expires_at FROM sessions s JOIN users u ON u.id=s.user_id "
            "WHERE s.token_hash=?", (_th(str(token)),)).fetchone()
    if row is None or row["expires_at"] < now_iso():
        return None
    return {"id": row["id"], "username": row["username"], "is_demo": bool(row["is_demo"])}


def delete_session(token) -> None:
    if token:
        with conn() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=?", (_th(str(token)),))


# ------------------------------------------------------------ settings
def load_settings(uid: int) -> dict:
    out = dict(DEFAULT_SETTINGS)
    with conn() as c:
        rows = c.execute("SELECT key,value FROM settings WHERE user_id=?", (uid,)).fetchall()
    for r in rows:
        if r["key"] not in DEFAULT_SETTINGS:
            continue
        try:
            val = json.loads(r["value"])
        except ValueError:
            continue
        default = DEFAULT_SETTINGS[r["key"]]
        try:
            if isinstance(default, bool):
                val = bool(val)
            elif isinstance(default, int):
                val = int(val)
            elif isinstance(default, float):
                val = float(val)
            else:
                val = str(val)
        except (TypeError, ValueError):
            continue
        out[r["key"]] = val
    return out


def save_settings(uid: int, values: dict) -> None:
    with conn() as c:
        for k, v in values.items():
            if k in DEFAULT_SETTINGS:
                c.execute("INSERT INTO settings(user_id,key,value) VALUES(?,?,?) "
                          "ON CONFLICT(user_id,key) DO UPDATE SET value=excluded.value",
                          (uid, k, json.dumps(v)))
