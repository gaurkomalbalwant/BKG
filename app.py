"""
Trading AI v2 (PAPER ONLY) - multi-stock dashboard. Real paisa / broker login nahi chahiye.

HYBRID: paper trades sirf fix rules se; AI sirf prediction/forecast dikhata hai (trade nahi karta).
Sab kuch ./data me save hota hai (watchlist, candles, models, predictions, forecasts, trades).

Run:  pip install -r requirements.txt   (optional: pip install TA-Lib)
      python -m streamlit run app.py
"""
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit

try:
    import talib
    HAS_TALIB = True
except ImportError:
    HAS_TALIB = False

# ------------------------- SETTINGS -------------------------
BASE = Path(__file__).resolve().parent / "data"
MODELS = BASE / "models"
MODELS.mkdir(parents=True, exist_ok=True)
DB = BASE / "trading_ai.db"

MODEL_VERSION = 2
HORIZON = 3                      # direction call: agle 3 candles
FORECAST_H = [1, 2, 3, 5, 7, 10]  # forecast line ke points (candles aage)
MIN_ROWS = 300
RETRAIN_EVERY = 50
HALF_LIFE = 600                  # naye candles ko zyada weight (sikhna recent market par zyada)
FETCH_GAP_SEC = 50
TREND_EMA = 50
ATR_MULT = 1.5
RR = 1.5
COST_PCT = 0.03
SLIP_PCT = 0.02
MAX_LEVERAGE = 1.0
DAILY_LOSS_PCT = 2.0
MAX_POS = 3                      # ek stock me max itne paper positions ek saath
DISPLAY_TZ = "Asia/Kolkata"

PERIOD = {"1m": "7d", "5m": "60d", "15m": "60d", "30m": "60d", "1h": "730d", "1d": "5y"}
MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "1d": 1440}
ALIASES = {"BANKNIFTY": "^NSEBANK", "NIFTYBANK": "^NSEBANK", "NIFTY": "^NSEI", "NIFTY50": "^NSEI",
           "SENSEX": "^BSESN", "NASDAQ": "^NDX", "SP500": "^GSPC", "DOW": "^DJI"}
BULLISH = ["Bullish Engulfing", "Hammer", "Morning Star"]
BEARISH = ["Bearish Engulfing", "Shooting Star", "Evening Star"]
TALIB_RELIABLE = ["CDLENGULFING", "CDLHAMMER", "CDLMORNINGSTAR", "CDLEVENINGSTAR", "CDLSHOOTINGSTAR",
                  "CDLPIERCING", "CDLDARKCLOUDCOVER", "CDLHARAMI", "CDLMORNINGDOJISTAR", "CDLEVENINGDOJISTAR",
                  "CDL3WHITESOLDIERS", "CDL3BLACKCROWS", "CDLINVERTEDHAMMER", "CDLHANGINGMAN",
                  "CDLDRAGONFLYDOJI", "CDLGRAVESTONEDOJI", "CDL3INSIDE", "CDL3OUTSIDE", "CDLABANDONEDBABY",
                  "CDLBELTHOLD"]


# ------------------------- DATABASE -------------------------
def run(sql, params=(), many=False):
    with closing(sqlite3.connect(DB, timeout=30)) as con:
        cur = con.executemany(sql, params) if many else con.execute(sql, params)
        con.commit()
        return cur.fetchall() if sql.lstrip().upper().startswith("SELECT") else None


def table(sql, params=()):
    with closing(sqlite3.connect(DB, timeout=30)) as con:
        return pd.read_sql_query(sql, con, params=params)


def init_db():
    with closing(sqlite3.connect(DB)) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS watchlist(symbol TEXT PRIMARY KEY, added_at REAL);
        CREATE TABLE IF NOT EXISTS candles(symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL,
            low REAL, close REAL, volume REAL, PRIMARY KEY(symbol, interval, ts));
        CREATE TABLE IF NOT EXISTS model_meta(symbol TEXT, interval TEXT, trained_at TEXT, n_rows INTEGER,
            cv_acc REAL, baseline REAL, last_ts TEXT, PRIMARY KEY(symbol, interval));
        CREATE TABLE IF NOT EXISTS predictions(symbol TEXT, interval TEXT, ts TEXT, prob_up REAL,
            horizon INTEGER, price REAL, outcome INTEGER, PRIMARY KEY(symbol, interval, ts));
        CREATE TABLE IF NOT EXISTS forecasts(symbol TEXT, interval TEXT, ts TEXT, h INTEGER, base_price REAL,
            pred_price REAL, actual_price REAL, PRIMARY KEY(symbol, interval, ts, h));
        CREATE TABLE IF NOT EXISTS positions(id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, interval TEXT,
            side INTEGER, qty INTEGER, entry_price REAL, sl REAL, tp REAL, entry_ts TEXT);
        CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, interval TEXT,
            side INTEGER, qty INTEGER, entry_price REAL, exit_price REAL, entry_ts TEXT, exit_ts TEXT,
            reason TEXT, pnl REAL);
        """)
        con.commit()


def get_setting(key, default=None):
    rows = run("SELECT v FROM settings WHERE k=?", (key,))
    return rows[0][0] if rows else default


def set_setting(key, value):
    run("INSERT OR REPLACE INTO settings(k, v) VALUES(?, ?)", (key, str(value)))


def storage_mb():
    return sum(f.stat().st_size for f in BASE.rglob("*") if f.is_file()) / 1e6


def fmt_ts(ts):
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert(DISPLAY_TZ).strftime("%d %b %H:%M")


# ------------------------- DATA -------------------------
def _download(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, progress=False,
                     auto_adjust=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx
    return df


def resolve_symbol(text):
    s = text.strip().upper().replace(" ", "")
    if s in ALIASES:
        return ALIASES[s]
    cands = [s] if (s.startswith("^") or "." in s or "=" in s or "-" in s) else [s + ".NS", s + ".BO", s]
    for c in cands:
        if not _download(c, "5d", "1d").empty:
            return c
    return None


def symbol_name(sym):
    cached = get_setting(f"name:{sym}")
    if cached is not None:
        return cached
    try:
        info = yf.Ticker(sym).info
        name = info.get("longName") or info.get("shortName") or ""
    except Exception:
        name = ""
    set_setting(f"name:{sym}", name)
    return name


def fetch_candles(symbol, interval):
    df = _download(symbol, PERIOD[interval], interval)
    if df.empty:
        return df
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return df[df.index + pd.Timedelta(minutes=MINUTES[interval]) <= now]  # adhoori candle hatao


def store_candles(symbol, interval, df):
    rows = [(symbol, interval, str(ts), float(r.Open), float(r.High), float(r.Low), float(r.Close),
             float(0 if pd.isna(r.Volume) else r.Volume)) for ts, r in df.iterrows()]
    run("INSERT OR REPLACE INTO candles VALUES(?,?,?,?,?,?,?,?)", rows, many=True)


def load_candles(symbol, interval):
    d = table("SELECT ts, open AS Open, high AS High, low AS Low, close AS Close, volume AS Volume "
              "FROM candles WHERE symbol=? AND interval=? ORDER BY ts", (symbol, interval))
    if d.empty:
        return d
    d.index = pd.to_datetime(d.pop("ts"))
    return d


# ------------------------- PATTERNS & FEATURES -------------------------
def pattern_flags(df):
    o, h, l, c = df.Open, df.High, df.Low, df.Close
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    po, pc = o.shift(1), c.shift(1)
    o2, c2 = o.shift(2), c.shift(2)
    small_mid = body.shift(1) <= 0.3 * rng.shift(1)
    out = pd.DataFrame(index=df.index)
    out["Bullish Engulfing"] = (pc < po) & (c > o) & (o <= pc) & (c >= po)
    out["Bearish Engulfing"] = (pc > po) & (c < o) & (o >= pc) & (c <= po)
    out["Hammer"] = (body > 0) & (lower >= 2 * body) & (upper <= 0.5 * body)
    out["Shooting Star"] = (body > 0) & (upper >= 2 * body) & (lower <= 0.5 * body)
    out["Doji"] = body <= 0.1 * rng
    out["Morning Star"] = (c2 < o2) & small_mid & (c > o) & (c > (o2 + c2) / 2)
    out["Evening Star"] = (c2 > o2) & small_mid & (c < o) & (c < (o2 + c2) / 2)
    return out.astype(bool)


def pattern_signals(df):
    """(bullish_df, bearish_df): built-in + (TA-Lib installed ho to) TA-Lib ke 20 mashhoor patterns."""
    flags = pattern_flags(df)
    bull, bear = flags[BULLISH].copy(), flags[BEARISH].copy()
    if HAS_TALIB and len(df) > 10:
        o, h, l, c = (df[x].values.astype(float) for x in ("Open", "High", "Low", "Close"))
        for fn in TALIB_RELIABLE:
            try:
                v = getattr(talib, fn)(o, h, l, c)
            except Exception:
                continue
            bull["TA " + fn[3:]] = v > 0
            bear["TA " + fn[3:]] = v < 0
    return bull, bear


def talib_patterns_now(df):
    if not HAS_TALIB or len(df) < 20:
        return []
    o, h, l, c = (df[x].values.astype(float) for x in ("Open", "High", "Low", "Close"))
    found = []
    for fn in talib.get_function_groups().get("Pattern Recognition", []):
        try:
            v = getattr(talib, fn)(o, h, l, c)[-1]
        except Exception:
            continue
        if v != 0:
            found.append(f"{fn[3:]} ({'bullish' if v > 0 else 'bearish'})")
    return found


def true_range(df):
    pc = df.Close.shift(1)
    return pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)


def talib_features(f, df):
    try:
        o, h, l, c, v = (df[x].values.astype(float) for x in ("Open", "High", "Low", "Close", "Volume"))
        f["macd_hist"] = talib.MACD(c)[2] / c
        f["adx"] = talib.ADX(h, l, c, 14)
        f["cci"] = talib.CCI(h, l, c, 14)
        f["willr"] = talib.WILLR(h, l, c, 14)
        f["stoch_k"] = talib.STOCH(h, l, c)[0]
        up, _, lo = talib.BBANDS(c, 20)
        f["bb_pos"] = (c - lo) / (up - lo)
        if v.sum() > 0:
            f["mfi"] = talib.MFI(h, l, c, v, 14)
        net = np.zeros(len(df))
        for fn in talib.get_function_groups().get("Pattern Recognition", []):
            try:
                net += np.sign(getattr(talib, fn)(o, h, l, c))
            except Exception:
                pass
        f["tal_all_net"] = net
    except Exception:
        pass


def make_features(df):
    c, o = df.Close, df.Open
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 5, 10, 20):
        f[f"ret{n}"] = c.pct_change(n)
    for n in (10, 20, 50):
        f[f"ema{n}_dist"] = c / c.ewm(span=n, adjust=False).mean() - 1
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["atr_pct"] = true_range(df).ewm(alpha=1 / 14, adjust=False).mean() / c
    vol = df.Volume.replace(0, np.nan)
    f["vol_ratio"] = vol / vol.rolling(20).mean()
    f["body"] = (c - o) / c
    f["upper_wick"] = (df.High - np.maximum(o, c)) / c
    f["lower_wick"] = (np.minimum(o, c) - df.Low) / c
    f["range"] = (df.High - df.Low) / c
    f["time_of_day"] = df.index.hour + df.index.minute / 60
    f["weekday"] = df.index.dayofweek
    f = f.join(pattern_flags(df).astype(int))
    bull, bear = pattern_signals(df)
    f["pat_bull_n"] = bull.sum(axis=1)
    f["pat_bear_n"] = bear.sum(axis=1)
    if HAS_TALIB:
        talib_features(f, df)
    return f.replace([np.inf, -np.inf], np.nan)


# ------------------------- ML (persistent) -------------------------
def model_path(symbol, interval):
    safe = symbol.replace("^", "_").replace(".", "_").replace("=", "_")
    return MODELS / f"{safe}_{interval}.joblib"


def new_model():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          l2_regularization=1.0, min_samples_leaf=30, random_state=0)


def new_reg():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=120,
                                         l2_regularization=1.0, min_samples_leaf=30, random_state=0)


def load_bundle(symbol, interval):
    p = model_path(symbol, interval)
    try:
        return joblib.load(p) if p.exists() else None
    except Exception:
        return None


def train_model(symbol, interval, df):
    X_all = make_features(df)
    fut = df.Close.shift(-HORIZON)
    mask = fut.notna()
    X, y = X_all[mask], (fut[mask] > df.Close[mask]).astype(int)
    X = X.loc[:, X.nunique() > 1]
    n = len(X)
    if n < MIN_ROWS:
        return False
    w = 0.5 ** ((n - 1 - np.arange(n)) / HALF_LIFE)       # recent data ka weight zyada
    accs, bases = [], []
    for tr, te in TimeSeriesSplit(n_splits=4, gap=HORIZON).split(X):
        m = new_model().fit(X.iloc[tr], y.iloc[tr], sample_weight=w[tr])
        accs.append(accuracy_score(y.iloc[te], m.predict(X.iloc[te])))
        bases.append(max(y.iloc[te].mean(), 1 - y.iloc[te].mean()))
    final = new_model().fit(X, y, sample_weight=w)

    reg, resid = {}, {}
    for h in FORECAST_H:                                   # forecast line ke models
        yh = np.log(df.Close.shift(-h) / df.Close).reindex(X.index)
        ok = yh.notna().values
        Xh, yv, wh = X[ok], yh[ok].values, w[ok]
        cut = int(len(Xh) * 0.8)
        if cut - h < 100 or len(Xh) - cut < 30:
            continue
        m = new_reg().fit(Xh.iloc[:cut - h], yv[:cut - h], sample_weight=wh[:cut - h])
        resid[h] = float(np.std(yv[cut:] - m.predict(Xh.iloc[cut:])))
        reg[h] = new_reg().fit(Xh, yv, sample_weight=wh)

    meta = dict(version=MODEL_VERSION, trained_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_rows=n,
                cv_acc=float(np.mean(accs)), baseline=float(np.mean(bases)), last_ts=str(df.index[-1]),
                talib=HAS_TALIB)
    joblib.dump({"model": final, "cols": list(X.columns), "reg": reg, "resid": resid, "meta": meta},
                model_path(symbol, interval))
    run("INSERT OR REPLACE INTO model_meta VALUES(?,?,?,?,?,?,?)",
        (symbol, interval, meta["trained_at"], n, meta["cv_acc"], meta["baseline"], meta["last_ts"]))
    return True


def predict_all(bundle, df):
    X = make_features(df).iloc[[-1]].reindex(columns=bundle["cols"])
    model = bundle["model"]
    classes = list(model.classes_)
    p = float(model.predict_proba(X)[0][classes.index(1)]) if 1 in classes else 0.0
    last = float(df.Close.iloc[-1])
    fc = {}
    for h, m in bundle.get("reg", {}).items():
        fc[h] = (last * float(np.exp(m.predict(X)[0])), last * bundle["resid"][h])   # (price, +-1 std)
    return p, fc


def forecast_path(fc, last):
    hs = sorted(fc)
    steps = np.arange(0, hs[-1] + 1)
    y = np.interp(steps, [0] + hs, [last] + [fc[h][0] for h in hs])
    b = np.interp(steps, [0] + hs, [0.0] + [fc[h][1] for h in hs])
    return steps, y, b


def resolve_predictions(symbol, interval, df):
    for (ts,) in run("SELECT ts FROM predictions WHERE symbol=? AND interval=? AND outcome IS NULL",
                     (symbol, interval)):
        t = pd.Timestamp(ts)
        if t in df.index:
            pos = df.index.get_loc(t)
            if pos + HORIZON < len(df):
                out = int(df.Close.iloc[pos + HORIZON] > df.Close.iloc[pos])
                run("UPDATE predictions SET outcome=? WHERE symbol=? AND interval=? AND ts=?",
                    (out, symbol, interval, ts))
    for ts, h in run("SELECT ts, h FROM forecasts WHERE symbol=? AND interval=? AND actual_price IS NULL",
                     (symbol, interval)):
        t = pd.Timestamp(ts)
        if t in df.index:
            pos = df.index.get_loc(t)
            if pos + h < len(df):
                run("UPDATE forecasts SET actual_price=? WHERE symbol=? AND interval=? AND ts=? AND h=?",
                    (float(df.Close.iloc[pos + h]), symbol, interval, ts, h))


# ------------------------- PAPER TRADING (fix rules) -------------------------
def manage_position(pos, symbol, interval, ts, r):
    pid, side, qty, entry, sl, tp, entry_ts = pos
    price = reason = None
    if side == 1:
        if r.Low <= sl:
            price, reason = min(r.Open, sl), "STOPLOSS"
        elif r.High >= tp:
            price, reason = tp, "TARGET"
    else:
        if r.High >= sl:
            price, reason = max(r.Open, sl), "STOPLOSS"
        elif r.Low <= tp:
            price, reason = tp, "TARGET"
    if reason is None and interval != "1d" and ts.date() != pd.Timestamp(entry_ts).date():
        price, reason = r.Open, "NEXT_DAY_EXIT"
    if reason is None:
        return False
    px = price * (1 - SLIP_PCT / 100 * side)
    pnl = (px - entry) * side * qty - COST_PCT / 100 * (entry + px) * qty
    run("INSERT INTO trades(symbol,interval,side,qty,entry_price,exit_price,entry_ts,exit_ts,reason,pnl) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)", (symbol, interval, side, qty, entry, px, entry_ts, str(ts), reason, pnl))
    run("DELETE FROM positions WHERE id=?", (pid,))
    return True


def open_positions(symbol, interval):
    return run("SELECT id,side,qty,entry_price,sl,tp,entry_ts FROM positions WHERE symbol=? AND interval=?",
               (symbol, interval))


def run_paper(symbol, interval, df, capital, risk_pct):
    key = f"last:{symbol}:{interval}"
    last = get_setting(key)
    if last is None:                      # naya stock: purani candles par trade nahi, ab se shuru
        if len(df):
            set_setting(key, str(df.index[-1]))
        return
    if len(df) < 60:
        return
    new_idx = df.index[df.index > pd.Timestamp(last)]
    if len(new_idx) == 0:
        return
    ema = df.Close.ewm(span=TREND_EMA, adjust=False).mean()
    atr = true_range(df).ewm(alpha=1 / 14, adjust=False).mean()
    bull_df, bear_df = pattern_signals(df)
    for ts in new_idx:
        r = df.loc[ts]
        for p in open_positions(symbol, interval):
            manage_position(p, symbol, interval, ts, r)
        remaining = open_positions(symbol, interval)
        bull = bool(bull_df.loc[ts].any()) and r.Close > ema[ts]
        bear = bool(bear_df.loc[ts].any()) and r.Close < ema[ts]
        side = 1 if bull else -1 if bear else 0
        if not side or pd.isna(atr[ts]) or atr[ts] <= 0:
            continue
        if remaining and (remaining[0][1] != side or len(remaining) >= MAX_POS):
            continue
        today_pnl = run("SELECT COALESCE(SUM(pnl),0) FROM trades WHERE substr(exit_ts,1,10)=?",
                        (str(ts.date()),))[0][0]
        if today_pnl <= -capital * DAILY_LOSS_PCT / 100:
            continue
        entry = r.Close * (1 + SLIP_PCT / 100 * side)
        if any(abs(p[3] - entry) < 0.5 * atr[ts] for p in remaining):
            continue                      # pehle wale trade ke bahut paas naya trade nahi
        dist = ATR_MULT * atr[ts]
        qty = min(math.floor(capital * risk_pct / 100 / dist), math.floor(capital * MAX_LEVERAGE / entry))
        if qty >= 1:
            run("INSERT INTO positions(symbol,interval,side,qty,entry_price,sl,tp,entry_ts) VALUES(?,?,?,?,?,?,?,?)",
                (symbol, interval, side, qty, entry, entry - side * dist, entry + side * dist * RR, str(ts)))
    set_setting(key, str(df.index[-1]))


# ------------------------- UPDATE PIPELINE -------------------------
def update_symbol(symbol, interval, capital, risk_pct, force=False):
    fk = f"fetch:{symbol}:{interval}"
    if not force and time.time() - float(get_setting(fk, 0)) < FETCH_GAP_SEC:
        return None
    try:
        fresh = fetch_candles(symbol, interval)
    except Exception as e:
        return f"{symbol}: data error ({e})"
    if fresh.empty:
        return f"{symbol}: data nahi mila (market band ya symbol galat)"
    store_candles(symbol, interval, fresh)
    set_setting(fk, time.time())
    df = load_candles(symbol, interval)
    run_paper(symbol, interval, df, capital, risk_pct)
    bundle = load_bundle(symbol, interval)
    stale = (bundle is None or bundle["meta"].get("version") != MODEL_VERSION or
             (df.index > pd.Timestamp(bundle["meta"]["last_ts"])).sum() >= RETRAIN_EVERY)
    if (stale or force) and train_model(symbol, interval, df):
        bundle = load_bundle(symbol, interval)
    if bundle and bundle["meta"].get("version") == MODEL_VERSION:
        p, fc = predict_all(bundle, df)
        ts = str(df.index[-1])
        run("INSERT OR IGNORE INTO predictions VALUES(?,?,?,?,?,?,NULL)",
            (symbol, interval, ts, p, HORIZON, float(df.Close.iloc[-1])))
        run("INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,?,?,NULL)",
            [(symbol, interval, ts, h, float(df.Close.iloc[-1]), v[0]) for h, v in fc.items()], many=True)
    resolve_predictions(symbol, interval, df)
    return None


# ------------------------- UI HELPERS -------------------------
def ai_view(p):
    if p is None:
        return "—"
    return "⬆ UPAR" if p >= 0.55 else "⬇ NEECHE" if p <= 0.45 else "↔ UNCLEAR"


def reliability(meta):
    if meta is None:
        return "Model abhi train nahi hua"
    edge = meta["cv_acc"] - meta["baseline"]
    return "Halka edge dikh raha (pakka nahi)" if edge >= 0.03 else "Koi proven edge nahi"


def day_change(df):
    last = float(df.Close.iloc[-1])
    days = pd.Series(df.index.date, index=df.index)
    prev = df.Close[days < days.iloc[-1]]
    return last, ((last / float(prev.iloc[-1]) - 1) * 100 if len(prev) else None)


def context_notes(df):
    feats = make_features(df)
    f = feats.iloc[-1]
    notes = []
    if f.ema20_dist > 0 and f.ema50_dist > 0:
        notes.append("Trend: uptrend (price EMA20 aur EMA50 ke upar)")
    elif f.ema20_dist < 0 and f.ema50_dist < 0:
        notes.append("Trend: downtrend (price EMA20 aur EMA50 ke neeche)")
    else:
        notes.append("Trend: mixed / sideways")
    if pd.notna(f.rsi):
        zone = "overbought (70+)" if f.rsi >= 70 else "oversold (30-)" if f.rsi <= 30 else "neutral zone"
        notes.append(f"RSI {f.rsi:.0f}: {zone}")
    if "adx" in f and pd.notna(f.adx):
        notes.append(f"ADX {f.adx:.0f}: " + ("strong trend" if f.adx >= 25 else "weak trend / range"))
    atr_s = feats.atr_pct.dropna().tail(100)
    if len(atr_s) > 20:
        rank = (atr_s <= atr_s.iloc[-1]).mean()
        notes.append("Volatility: " + ("high" if rank > 0.8 else "low" if rank < 0.2 else "normal")
                     + f" ({rank * 100:.0f} percentile)")
    if pd.notna(f.vol_ratio) and f.vol_ratio > 2:
        notes.append(f"Volume spike: average se {f.vol_ratio:.1f}x")
    return notes


def render_price_boxes(watch, interval):
    for start in range(0, len(watch), 5):
        cols = st.columns(5)
        for col, s in zip(cols, watch[start:start + 5]):
            df = load_candles(s, interval)
            if df.empty:
                col.metric(s, "—")
                continue
            last, chg = day_change(df)
            col.metric(s, f"{last:,.2f}", None if chg is None else f"{chg:+.2f}%")
            col.caption(f"{symbol_name(s)[:28]} | candle {fmt_ts(df.index[-1])} IST")


def render_overview(watch, interval):
    rows = []
    for s in watch:
        df = load_candles(s, interval)
        if df.empty:
            rows.append({"Stock": s, "Status": "data nahi aaya"})
            continue
        pr = table("SELECT prob_up FROM predictions WHERE symbol=? AND interval=? ORDER BY ts DESC LIMIT 1",
                   (s, interval))
        p = float(pr.prob_up.iloc[0]) if len(pr) else None
        mt = table("SELECT cv_acc, baseline FROM model_meta WHERE symbol=? AND interval=?", (s, interval))
        meta = mt.iloc[0].to_dict() if len(mt) else None
        bull, bear = pattern_signals(df.tail(80))
        now = [c for c, v in bull.iloc[-1].items() if v] + [c for c, v in bear.iloc[-1].items() if v]
        pos = open_positions(s, interval)
        rows.append({"Stock": s, "Price": round(float(df.Close.iloc[-1]), 2),
                     "AI salah": ai_view(p), "P(upar)": None if p is None else f"{p * 100:.0f}%",
                     "AI reliability": reliability(meta), "Pattern abhi": ", ".join(now) or "-",
                     "Paper positions": (f"{len(pos)} ({'BUY' if pos[0][1] == 1 else 'SELL'})" if pos else "-"),
                     "Last candle (IST)": fmt_ts(df.index[-1])})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _labels(index, interval):
    disp = index.tz_localize("UTC").tz_convert(DISPLAY_TZ)
    return np.array(disp.strftime("%d %b %y" if interval == "1d" else "%d %b %H:%M"))


def render_live_chart(df, symbol, interval, n, show_pat):
    d = df.tail(n)
    labels = _labels(d.index, interval)
    fig = go.Figure(go.Candlestick(
        x=labels, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price",
        increasing_line_color="#26a69a", increasing_fillcolor="#26a69a",
        decreasing_line_color="#ef5350", decreasing_fillcolor="#ef5350"))
    for span, color in ((20, "#f5a623"), (50, "#4a90e2")):
        ema = df.Close.ewm(span=span, adjust=False).mean().tail(n)
        fig.add_trace(go.Scatter(x=labels, y=ema, mode="lines", name=f"EMA{span}", line=dict(width=1.5, color=color)))
    if show_pat:
        bull, bear = pattern_signals(df)
        for tb, ys, shape, color, name, mult in (
                (bull.tail(n), d.Low.values, "triangle-up", "#00e676", "Bullish pattern", 0.9997),
                (bear.tail(n), d.High.values, "triangle-down", "#ff1744", "Bearish pattern", 1.0003)):
            m = tb.any(axis=1).values
            hover = tb.apply(lambda r: ", ".join(r.index[r.values]), axis=1).values
            fig.add_trace(go.Scatter(x=labels[m], y=ys[m] * mult, mode="markers", name=name, text=hover[m],
                                     hoverinfo="text+x", marker=dict(symbol=shape, size=9, color=color)))
    fig.add_hline(y=float(d.Close.iloc[-1]), line_dash="dot", line_width=1)
    fig.update_layout(height=460, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=30, b=0),
                      legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig)


def render_forecast_chart(df, fc, interval, n=40):
    if not fc:
        st.info("Forecast ke liye AI model chahiye (kam se kam 300 candles). App chalta rahe to ban jayega.")
        return
    d = df.tail(n)
    labels = list(_labels(d.index, interval))
    last = float(d.Close.iloc[-1])
    steps, y, b = forecast_path(fc, last)
    xf = [labels[-1]] + [f"+{int(s)}" for s in steps[1:]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=d.Close, mode="lines", name="Asli price (close)", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=xf, y=y + b, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xf, y=y - b, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(255,165,0,0.18)", name="Andaza range (±1 std)"))
    fig.add_trace(go.Scatter(x=xf, y=y, mode="lines+markers", name="AI forecast",
                             line=dict(width=3, dash="dash", color="orange")))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=1.1))
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig)
    hmax = max(fc)
    pr, band = fc[hmax]
    st.caption(f"+{hmax} candle baad AI ka andaza: {pr:,.2f} (range {pr - band:,.2f} se {pr + band:,.2f}). "
               "Line aksar lagbhag seedhi aati hai, kyunki short-term market ka predictable hissa chhota hota hai. "
               "Orange band jitna chauda, AI utna kam sure.")


def render_ai_panel(symbol, interval, df, p, fc):
    st.subheader("🧠 AI side panel")
    st.caption("Sirf salah/prediction. Paper trades isse nahi hote.")
    mt = table("SELECT * FROM model_meta WHERE symbol=? AND interval=?", (symbol, interval))
    meta = mt.iloc[0].to_dict() if len(mt) else None
    st.metric(f"Agle {HORIZON} candles ka mat", ai_view(p), None if p is None else f"{p * 100:.0f}% upar ka chance")
    st.write("**Reliability:**", reliability(meta))
    if meta:
        st.caption(f"Walk-forward accuracy {meta['cv_acc'] * 100:.1f}% vs seedha andaza {meta['baseline'] * 100:.1f}% "
                   f"| {int(meta['n_rows'])} candles | {meta['trained_at']}"
                   + (" | TA-Lib ON" if HAS_TALIB else " | TA-Lib OFF"))
    else:
        st.caption(f"Abhi {len(df)} candles hain, kam se kam {MIN_ROWS} chahiye.")
    st.write("**Market context**")
    for n in context_notes(df):
        st.write("•", n)
    extra = talib_patterns_now(df)
    if extra:
        st.write("**TA-Lib patterns abhi:** " + ", ".join(extra))
    bull, bear = pattern_signals(df.tail(80))
    ema = df.Close.ewm(span=TREND_EMA, adjust=False).mean().iloc[-1]
    px = df.Close.iloc[-1]
    sig = "BUY" if bull.iloc[-1].any() and px > ema else "SELL" if bear.iloc[-1].any() and px < ema else "koi signal nahi"
    st.write(f"**Rule-bot signal (last candle):** {sig}")


def strike_step(symbol, price):
    if symbol == "^NSEBANK":
        return 100
    if symbol == "^NSEI":
        return 50
    return 5 if price < 500 else 10 if price < 2000 else 50 if price < 10000 else 100


def render_strikes(symbol, df, fc):
    price = float(df.Close.iloc[-1])
    step = st.number_input("Strike gap", 1, 1000, strike_step(symbol, price), key=f"step_{symbol}")
    atm = round(price / step) * step
    target = lo = hi = None
    if fc:
        target, band = fc[max(fc)]
        lo, hi = target - band, target + band
    rows = []
    for k in range(-5, 6):
        s = atm + k * step
        rows.append({"Strike": s, "Spot se doori": round(s - price, 2),
                     "AI forecast se doori": None if target is None else round(s - target, 2),
                     "Forecast range ke andar": "Haan" if lo is not None and lo <= s <= hi else "Nahi"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Ye sirf price levels hain. Option ka asli premium broker/NSE option chain se aata hai, "
               "free yfinance me NSE options ka data nahi milta.")


def render_report(symbol, interval):
    st.write("**AI kitna kaam kar raha hai? (is stock aur timeframe ka record)**")
    pr = table("SELECT ts, prob_up, outcome FROM predictions WHERE symbol=? AND interval=? "
               "AND outcome IS NOT NULL ORDER BY ts", (symbol, interval))
    if pr.empty:
        st.info(f"Abhi koi call resolve nahi hui. Har call ka result {HORIZON} candles baad aata hai.")
    else:
        hit = ((pr.prob_up >= 0.5).astype(int) == pr.outcome)
        base = max(pr.outcome.mean(), 1 - pr.outcome.mean())
        c1, c2, c3 = st.columns(3)
        c1.metric("Resolved calls", len(pr))
        c2.metric("AI ki sahi calls", f"{hit.mean() * 100:.1f}%")
        c3.metric("Seedha andaza (baseline)", f"{base * 100:.1f}%")
        st.caption("AI tabhi kaam ka hai jab uski sahi calls baseline se lagataar upar ho.")
        st.line_chart(pd.Series(hit.expanding().mean().values * 100, name="Cumulative sahi calls %"))
    fc = table("SELECT h, base_price, pred_price, actual_price FROM forecasts WHERE symbol=? AND interval=? "
               "AND actual_price IS NOT NULL", (symbol, interval))
    if not fc.empty:
        fc["AI error"] = (fc.pred_price - fc.actual_price).abs()
        fc["Naive error (price wahi rahe)"] = (fc.base_price - fc.actual_price).abs()
        g = fc.groupby("h").agg(calls=("h", "size"), ai=("AI error", "mean"), naive=("Naive error (price wahi rahe)", "mean"))
        g["AI naive se behtar?"] = np.where(g.ai < g.naive, "Haan", "Nahi")
        st.write("**Forecast line ka error (kam = behtar)**")
        st.dataframe(g.rename(columns={"ai": "AI error", "naive": "Naive error"}).round(2))
    f3 = table("SELECT ts, base_price, actual_price FROM forecasts WHERE symbol=? AND interval=? AND h=? "
               "AND actual_price IS NOT NULL", (symbol, interval, HORIZON))
    m = pr.merge(f3, on="ts") if not pr.empty else pd.DataFrame()
    m = m[(m.prob_up >= 0.55) | (m.prob_up <= 0.45)] if len(m) else m
    if len(m):
        side = np.where(m.prob_up >= 0.5, 1, -1)
        net = (m.actual_price / m.base_price - 1) * side * 100 - 2 * (COST_PCT + SLIP_PCT)
        st.write("**Agar AI ki clear calls follow ki jaati (sirf hisaab, koi trade nahi)**")
        a, b = st.columns(2)
        a.metric("Average per call (costs ke baad)", f"{net.mean():.3f}%")
        b.metric("Jeetne wali calls", f"{(net > 0).mean() * 100:.0f}% ({len(m)} calls)")
        st.caption("Calls ek dusre se overlap hoti hain, isliye ye number rough hai.")


def render_paper(capital):
    tr = table("SELECT * FROM trades ORDER BY exit_ts")
    pos = table("SELECT symbol, interval, side, qty, entry_price, sl, tp, entry_ts FROM positions")
    st.write("**Open positions**")
    if len(pos):
        st.dataframe(pos, hide_index=True)
    else:
        st.caption("Koi open position nahi")
    if tr.empty:
        st.info("Abhi koi closed paper trade nahi.")
    else:
        cum = tr.pnl.cumsum()
        eq = pd.concat([pd.Series([0.0]), cum], ignore_index=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Net P&L (costs ke baad)", f"Rs {tr.pnl.sum():,.0f}")
        c2.metric("Trades", len(tr))
        c3.metric("Win rate", f"{(tr.pnl > 0).mean() * 100:.0f}%")
        c4.metric("Max drawdown", f"Rs {(eq - eq.cummax()).min():,.0f}")
        st.line_chart(pd.Series((capital + cum).values, name="Virtual equity"))
        st.dataframe(tr.sort_values("exit_ts", ascending=False).head(50), hide_index=True)
    with st.expander("Paper account reset"):
        if st.checkbox("Haan, saare paper trades delete karne hain") and st.button("Reset"):
            run("DELETE FROM trades")
            run("DELETE FROM positions")
            st.rerun()


# ------------------------- MAIN -------------------------
def main():
    st.set_page_config(page_title="Trading AI (Paper)", layout="wide")
    init_db()
    watch = table("SELECT symbol FROM watchlist ORDER BY added_at")["symbol"].tolist()

    with st.sidebar:
        st.title("📈 Trading AI (Paper)")
        opts = list(PERIOD)
        interval = st.selectbox("Timeframe", opts, index=opts.index(get_setting("interval", "15m")))
        set_setting("interval", interval)
        n_candles = st.slider("Chart me candles", 30, 200, 70, 10)
        show_pat = st.toggle("Pattern arrows dikhao", True)
        capital = st.number_input("Virtual capital (Rs)", 10000, 10_000_000,
                                  int(float(get_setting("capital", 100000))), step=10000)
        risk_pct = st.slider("Risk per trade (%)", 0.25, 2.0, float(get_setting("risk_pct", 1.0)), 0.25)
        set_setting("capital", capital)
        set_setting("risk_pct", risk_pct)
        auto = st.toggle("Auto refresh", True)
        secs = st.select_slider("Refresh (seconds)", [30, 60, 120, 300], 60)
        st.divider()
        st.subheader("➕ Stock add karein")
        msg = st.session_state.pop("added_msg", None)
        if msg:
            st.success(msg)
        name = st.text_input("Naam likhein", placeholder="RELIANCE, TCS, BANKNIFTY, AAPL")
        if st.button("➕ Add") and name.strip():
            with st.spinner("Check ho raha hai..."):
                sym = resolve_symbol(name)
            if sym is None:
                st.error("Symbol nahi mila. NSE stock seedha likhein (RELIANCE) ya Yahoo symbol (AAPL, ^NSEBANK).")
            elif sym in watch:
                st.info(f"{sym} pehle se list me hai.")
            else:
                run("INSERT INTO watchlist VALUES(?, ?)", (sym, time.time()))
                st.session_state["added_msg"] = f"Added: {sym} ({symbol_name(sym) or 'naam nahi mila'})"
                st.rerun()
        selected = None
        if watch:
            selected = st.selectbox("Detail dekhein", watch)
            if st.button("🗑 Ye stock hatao"):
                run("DELETE FROM watchlist WHERE symbol=?", (selected,))
                st.rerun()
        st.caption(f"Data: yfinance (free, ~15 min delayed)\n\n💾 Storage use: {storage_mb():.2f} MB (./data)")

    if not watch:
        st.info("Left side me stock ka naam daalkar ➕ Add dabayein. Aapki list save rahegi.")
        return

    def dashboard():
        errors = []
        with st.spinner("Data aur AI update ho raha hai..."):
            for s in watch:
                e = update_symbol(s, interval, capital, risk_pct)
                if e:
                    errors.append(e)
        for e in errors:
            st.warning(e)
        render_price_boxes(watch, interval)
        st.subheader("Watchlist overview")
        render_overview(watch, interval)
        df = load_candles(selected, interval)
        if df.empty:
            st.info(f"{selected}: abhi data nahi hai (market band ho sakta hai).")
            return
        bundle = load_bundle(selected, interval)
        p, fc = (None, {})
        if bundle and bundle["meta"].get("version") == MODEL_VERSION:
            p, fc = predict_all(bundle, df)
        st.subheader(f"{selected} ({interval})")
        left, right = st.columns([3, 1.4])
        with left:
            st.write("**1) Abhi ka market (live candles)**")
            render_live_chart(df, selected, interval, n_candles, show_pat)
            st.write("**2) AI ka future forecast**")
            render_forecast_chart(df, fc, interval)
        with right:
            render_ai_panel(selected, interval, df, p, fc)
            if st.button("🔄 Abhi dobara seekho"):
                update_symbol(selected, interval, capital, risk_pct, force=True)
                st.rerun()
        t1, t2, t3 = st.tabs(["📊 AI report card", "🎯 Strike levels", "📒 Paper trading"])
        with t1:
            render_report(selected, interval)
        with t2:
            render_strikes(selected, df, fc)
        with t3:
            render_paper(capital)

    st.fragment(run_every=secs if auto else None)(dashboard)()


if __name__ == "__main__":
    main()
