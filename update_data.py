"""Automated market & macro data updater for the Macro Regime Diagnosis Dashboard.

Resilient, single-fetch multi-source pipeline (roll-free ETFs + official FRED):
  1. Fetches each market series ONCE (6+ months of daily closes) using a priority
     waterfall with per-candidate bounds, freshness, and anti-spike validation:
       - SPX:    FRED (SP500) [+ newer T-0 from ^GSPC/^spx] -> Yahoo v8 (^GSPC) -> yfinance -> Stooq (^spx) -> SPY
       - DXY:    Yahoo v8 (DX-Y.NYB) -> yfinance -> Yahoo/Stooq (UUP ETF) -> FRED (DTWEXBGS)
       - BCOM:   Yahoo v8 (GSG - 20y+ history) -> yfinance (GSG) -> Stooq (gsg.us) -> DBC (20y+) -> PDBC
       - Gold:   Yahoo v8 (GLD ETF) -> yfinance (GLD) -> Stooq (gld.us) -> IAU ETF
       - Copper: Yahoo v8 (CPER ETF) -> yfinance (CPER) -> Stooq (cper.us)
       - Oil:    Yahoo v8 (BNO Brent ETF) -> yfinance (BNO) -> Stooq (bno.us) -> FRED (DCOILBRENTEU) -> USO -> FRED (DCOILWTICO)
       - Rates & Credit: FRED API (DGS10, DGS2, T10Y2Y, T10YIE, DFII10, BAMLH0A0HYM2)
         with Yahoo (^TNX/10) fallback for DGS10 if FRED_API_KEY is unset.
  2. Derives BOTH the 3-month (M3/M2/M1) Market Implied scores AND the 63-trading-day
     daily chart series from the exact same verified series (guaranteed 100% consistency).
  3. Fetches the 6 slow-moving Cycle Phase indicators from FRED (CPILFESL, INDPRO,
     AMTMNO/ISM_PMI, UNRATE, SAHMREALTIME, FEDFUNDS, BAMLH0A0HYM2).
  4. Writes data/live_data.json including per-series source metadata and latest raw spots.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

OUT_PATH = Path(__file__).parent / "data" / "live_data.json"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/csv,*/*",
}


def clip_score(val: float, scale: float) -> float:
    """Map raw monthly move to [-1, +1] using a linear clip."""
    if scale <= 0 or np.isnan(val):
        return 0.0
    return float(np.round(np.clip(val / scale, -1.0, 1.0), 2))


def clean_series(s: pd.Series, name: str = "") -> pd.Series:
    """Normalize index to tz-naive midnight dates, drop NaNs, deduplicate, and sort."""
    if s is None or len(s) == 0:
        return pd.Series(dtype=float, name=name)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(pd.to_numeric(s.values, errors="coerce"), index=idx.normalize(), name=name)
    out = out[out.index.notna()].dropna()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def validate_series(
    s: pd.Series,
    min_val: float,
    max_val: float,
    max_daily_pct: float | None = None,
    min_points: int = 20,
    max_stale_days: int = 21,
) -> tuple[bool, str]:
    """Verify length, value range, freshness, and absence of corrupt single-day spikes."""
    if s is None or len(s) < min_points:
        return False, f"too few points ({0 if s is None else len(s)} < {min_points})"
    lo, hi = float(s.min()), float(s.max())
    if lo < min_val or hi > max_val:
        return False, f"out of range [{lo:.2f}, {hi:.2f}] vs [{min_val}, {max_val}]"
    last_date = s.index[-1].date()
    age_days = (dt.date.today() - last_date).days
    if age_days > max_stale_days:
        return False, f"stale last date {last_date} ({age_days}d old)"
    if max_daily_pct is not None and lo > 0:
        pct = s.pct_change().dropna().abs() * 100.0
        if len(pct) > 0 and float(pct.max()) > max_daily_pct:
            bad_dt = pct.idxmax().strftime("%Y-%m-%d")
            return False, f"suspicious spike {float(pct.max()):.1f}% on {bad_dt} (> {max_daily_pct}%)"
    return True, "ok"


def fetch_fred_series(series_id: str, api_key: str, days_back: int = 560) -> pd.Series:
    """Fetch a daily or monthly series from the official St. Louis Fed FRED API."""
    start = (dt.date.today() - dt.timedelta(days=days_back)).isoformat()
    url = (
        f"https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&api_key={api_key}&file_type=json&observation_start={start}"
    )
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
            resp.raise_for_status()
            rows = resp.json().get("observations", [])
            dates, vals = [], []
            for r in rows:
                v = r.get("value", ".")
                if v in (".", "", None):
                    continue
                dates.append(pd.Timestamp(r["date"]))
                vals.append(float(v))
            if not vals:
                raise RuntimeError(f"Empty FRED series {series_id}")
            return clean_series(pd.Series(vals, index=pd.DatetimeIndex(dates)), name=series_id)
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"FRED {series_id} failed: {last_err}")


def fetch_yahoo_v8(ticker: str, range_str: str = "6mo", use_adj: bool = False) -> pd.Series:
    """Direct Yahoo Finance v8 chart JSON fetch (avoids yfinance crumb/curl_cffi issues)."""
    encoded = requests.utils.quote(ticker, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range={range_str}&interval=1d",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range={range_str}&interval=1d",
    ]
    last_err: Exception | None = None
    for url in urls:
        for attempt in range(2):
            try:
                resp = requests.get(url, headers=HTTP_HEADERS, timeout=15)
                if resp.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                result = (data.get("chart", {}).get("result") or [None])[0]
                if not result:
                    raise RuntimeError("empty chart.result")
                timestamps = result.get("timestamp") or []
                indicators = result.get("indicators", {})
                closes = None
                if use_adj and indicators.get("adjclose"):
                    closes = indicators["adjclose"][0].get("adjclose")
                if not closes and indicators.get("quote"):
                    closes = indicators["quote"][0].get("close")
                if not timestamps or not closes:
                    raise RuntimeError("missing timestamps/closes")
                dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None)
                s = clean_series(pd.Series(closes, index=dates), name=ticker)
                if len(s) > 0:
                    return s
            except Exception as exc:
                last_err = exc
                time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"yahoo_v8 {ticker} failed: {last_err}")


def fetch_yfinance(ticker: str, period: str = "6mo", auto_adjust: bool = True) -> pd.Series:
    """Fallback fetch via yfinance library."""
    import yfinance as yf

    t = yf.Ticker(ticker)
    hist = t.history(period=period, interval="1d", auto_adjust=auto_adjust)
    if hist is None or hist.empty or "Close" not in hist.columns:
        raise RuntimeError(f"yfinance empty for {ticker}")
    return clean_series(hist["Close"], name=ticker)


def fetch_stooq(symbol: str, days_back: int = 210) -> pd.Series:
    """Fetch daily closes from Stooq CSV endpoint (free, no API key)."""
    encoded = requests.utils.quote(symbol.lower(), safe="")
    url = f"https://stooq.com/q/d/l/?s={encoded}&i=d"
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=15)
    resp.raise_for_status()
    text = resp.text.strip()
    if not text or "No data" in text or "Date,Open" not in text[:80]:
        raise RuntimeError(f"Stooq returned no data for {symbol}")
    df = pd.read_csv(io.StringIO(text))
    if "Date" not in df.columns or "Close" not in df.columns:
        raise RuntimeError(f"Stooq schema mismatch for {symbol}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    s = clean_series(pd.Series(df["Close"].values, index=df["Date"]), name=symbol)
    cutoff = pd.Timestamp(dt.date.today() - dt.timedelta(days=days_back))
    return s[s.index >= cutoff]


def fetch_resilient_market_series(
    key: str,
    candidates: list[tuple[str, str, dict[str, Any]]],
    default_bounds: tuple[float, float],
    max_daily_pct: float,
    fred_key: str,
    errors: list[str],
    supplement_candidates: list[tuple[str, str, dict[str, Any]]] | None = None,
) -> tuple[pd.Series | None, str]:
    """Try ordered data sources until one passes strict validation.

    Each candidate's `opts` may override `bounds=(lo, hi)` so ETF fallbacks (e.g., SPY
    or UUP) validate cleanly against their own price scale.
    """
    primary_s: pd.Series | None = None
    primary_src = ""
    primary_bounds = default_bounds

    def _run_candidate(provider: str, symbol: str, opts: dict[str, Any]) -> pd.Series:
        if provider == "fred":
            if not fred_key:
                raise RuntimeError("FRED_API_KEY not set")
            return fetch_fred_series(symbol, fred_key, days_back=opts.get("days_back", 240))
        if provider == "yahoo_v8":
            time.sleep(0.25)
            s = fetch_yahoo_v8(symbol, range_str=opts.get("range", "6mo"), use_adj=opts.get("use_adj", True))
            scale = opts.get("scale", 1.0)
            return s * scale if scale != 1.0 else s
        if provider == "yfinance":
            time.sleep(0.25)
            s = fetch_yfinance(symbol, period=opts.get("period", "6mo"), auto_adjust=opts.get("auto_adjust", True))
            scale = opts.get("scale", 1.0)
            return s * scale if scale != 1.0 else s
        if provider == "stooq":
            time.sleep(0.25)
            return fetch_stooq(symbol, days_back=opts.get("days_back", 210))
        raise RuntimeError(f"Unknown provider {provider}")

    attempt_notes: list[str] = []
    for provider, symbol, opts in candidates:
        lo, hi = opts.get("bounds", default_bounds)
        try:
            s = _run_candidate(provider, symbol, opts)
            ok, reason = validate_series(s, lo, hi, max_daily_pct=max_daily_pct)
            if ok:
                primary_s = s
                primary_src = f"{provider}:{symbol}"
                primary_bounds = (lo, hi)
                break
            attempt_notes.append(f"{provider}:{symbol} rejected ({reason})")
        except Exception as exc:
            attempt_notes.append(f"{provider}:{symbol} err ({exc})")

    if primary_s is None:
        errors.append(f"{key}: all sources failed — {'; '.join(attempt_notes)}")
        return None, ""

    # Optional same-scale T-0 freshness supplement (e.g., FRED SP500 + Yahoo ^GSPC if Yahoo has today's close)
    if supplement_candidates and primary_src.startswith("fred:"):
        lo, hi = primary_bounds
        for provider, symbol, opts in supplement_candidates:
            try:
                sup = _run_candidate(provider, symbol, opts)
                ok, _ = validate_series(sup, lo, hi, max_daily_pct=max_daily_pct)
                if ok and sup.index[-1] > primary_s.index[-1]:
                    newer = sup[sup.index > primary_s.index[-1]]
                    if len(newer) <= 3:
                        first_jump = abs(float(newer.iloc[0]) / float(primary_s.iloc[-1]) - 1.0) * 100.0
                        if first_jump <= max_daily_pct:
                            primary_s = clean_series(pd.concat([primary_s, newer]), name=key)
                            primary_src = f"{primary_src}+{provider}:{symbol}"
                    break
            except Exception:
                continue

    return primary_s, primary_src


def monthly_changes(s: pd.Series, mode: str = "pct") -> tuple[list[float], list[str], float]:
    """Compute last 3 monthly moves [M3, M2, M1] (oldest->newest), month labels, and latest level.

    If the latest calendar month has fewer than 5 observations (e.g., Jan 1-4),
    uses the last 3 completed calendar months so a 1-day partial month never distorts M1.
    """
    counts = s.resample("ME").count()
    m_last = s.resample("ME").last().dropna()
    if len(m_last) >= 5 and len(counts) > 0 and int(counts.iloc[-1]) < 5:
        m_last = m_last.iloc[:-1]

    if mode == "pct":
        moves = m_last.pct_change().dropna() * 100.0
    else:
        moves = m_last.diff().dropna()

    tail3 = moves.iloc[-3:]
    vals = [float(v) for v in tail3.values]
    lbls = [d.strftime("%b") for d in tail3.index]
    while len(vals) < 3:
        vals.insert(0, 0.0)
        lbls.insert(0, f"M{3 - len(lbls)}")
    return vals, lbls, float(s.iloc[-1])


def classify_cycle_phase(ind: dict[str, float]) -> dict[str, Any]:
    """Classify the slower 5-phase macro cycle using 6 structural indicators."""
    cpi = ind["core_cpi_yoy"]
    pmi = ind["pmi"]
    unrate = ind["unrate"]
    sahm = ind["sahm"]
    ff6 = ind["ff_6m_bps"]
    s2ff = ind["spread_2y_ff_bps"]
    ip = ind["indpro_yoy"]
    hy = ind["hy_oas_bps"]

    scores = {
        "Recovery": 0.0,
        "Growth": 0.0,
        "Policy Normalization": 0.0,
        "Late-Cycle Optimism": 0.0,
        "Recession": 0.0,
    }

    if cpi >= 2.8:
        scores["Policy Normalization"] += 1.6
        scores["Late-Cycle Optimism"] += 0.3
    elif 2.2 <= cpi < 2.8:
        scores["Late-Cycle Optimism"] += 1.1
        scores["Growth"] += 0.9
        scores["Policy Normalization"] += 0.4
    else:
        scores["Recovery"] += 1.3
        scores["Growth"] += 0.7
        scores["Recession"] += 0.5

    if pmi < 47.5:
        scores["Recession"] += 1.8
        scores["Recovery"] += 0.4
    elif 47.5 <= pmi < 50.2:
        scores["Policy Normalization"] += 0.8
        scores["Recovery"] += 0.9
        scores["Recession"] += 0.5
        scores["Late-Cycle Optimism"] += 0.4
    elif 50.2 <= pmi < 52.5:
        scores["Late-Cycle Optimism"] += 1.2
        scores["Policy Normalization"] += 0.7
        scores["Growth"] += 0.9
    else:
        scores["Growth"] += 1.7
        scores["Late-Cycle Optimism"] += 0.8

    if sahm >= 0.50:
        scores["Recession"] += 2.6
    elif sahm >= 0.35:
        scores["Recession"] += 1.1
        scores["Late-Cycle Optimism"] += 0.5
    else:
        if unrate >= 4.8:
            scores["Recovery"] += 1.4
        elif unrate <= 4.3:
            scores["Policy Normalization"] += 1.0
            scores["Late-Cycle Optimism"] += 1.0
            scores["Growth"] += 0.8
        else:
            scores["Growth"] += 0.7
            scores["Recovery"] += 0.5

    if ff6 >= 20 or s2ff >= 25:
        scores["Policy Normalization"] += 2.2
    elif ff6 <= -25 and (sahm >= 0.40 or hy >= 450):
        scores["Recession"] += 1.7
        scores["Recovery"] += 0.9
    elif ff6 <= -25 and hy < 400 and pmi >= 49.0:
        scores["Late-Cycle Optimism"] += 1.8
        scores["Recovery"] += 0.8
    else:
        scores["Late-Cycle Optimism"] += 1.2
        scores["Growth"] += 1.1

    if ip <= -1.0:
        scores["Recession"] += 1.4
        scores["Recovery"] += 0.4
    elif -1.0 < ip < 1.5:
        scores["Policy Normalization"] += 0.7
        scores["Late-Cycle Optimism"] += 0.7
        scores["Recovery"] += 0.5
    else:
        scores["Growth"] += 1.3
        scores["Late-Cycle Optimism"] += 0.6

    if hy >= 475:
        scores["Recession"] += 1.8
        scores["Recovery"] += 0.4
    elif 400 <= hy < 475:
        scores["Policy Normalization"] += 0.6
        scores["Recession"] += 0.7
        scores["Recovery"] += 0.6
    else:
        scores["Late-Cycle Optimism"] += 1.1
        scores["Growth"] += 1.0
        scores["Policy Normalization"] += 0.7

    temp = 1.15
    max_s = max(scores.values())
    exps = {k: math.exp((v - max_s) / temp) for k, v in scores.items()}
    total = sum(exps.values())
    probs = {k: round(v / total * 100.0, 1) for k, v in exps.items()}

    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_phase, top_prob = ranked[0]
    runner_phase, runner_prob = ranked[1]

    return {
        "suggested": top_phase,
        "confidence": top_prob,
        "runner_up": runner_phase,
        "runner_up_prob": runner_prob,
        "probabilities": probs,
        "rationale": (
            f"Core CPI {cpi:.1f}% YoY, PMI {pmi:.1f}, UNRATE {unrate:.1f}% (Sahm {sahm:.2f}), "
            f"Fed 6M {ff6:+.0f}bp (2Y-FF {s2ff:+.0f}bp), IP {ip:+.1f}% YoY, HY OAS {hy:.0f}bp."
        ),
    }


def main() -> None:
    fred_key = os.getenv("FRED_API_KEY", "").strip()
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    today_label = dt.date.today().strftime("%B %d, %Y")

    assets: dict[str, dict[str, Any]] = {}
    daily_frames: dict[str, pd.Series] = {}
    daily_sources: dict[str, str] = {}
    errors: list[str] = []

    # =========================================================================
    # 1. UNIFIED SINGLE-FETCH MARKET DATA (Roll-Free ETFs + Official FRED)
    #    Zero raw futures dependencies; every series is fetched ONCE, validated,
    #    and reused for BOTH M3/M2/M1 scores and the 63-day daily trend charts.
    # =========================================================================
    price_specs: list[dict[str, Any]] = [
        {
            "key": "spx",
            "score_scale": 4.5,
            "score_sign": 1.0,
            "bounds": (2000.0, 15000.0),
            "max_daily_pct": 15.0,
            "candidates": [
                ("fred", "SP500", {"days_back": 240}),
                ("yahoo_v8", "^GSPC", {"range": "6mo", "use_adj": False}),
                ("yfinance", "^GSPC", {"period": "6mo", "auto_adjust": False}),
                ("stooq", "^spx", {"days_back": 210}),
                ("yahoo_v8", "SPY", {"range": "6mo", "use_adj": True, "bounds": (200.0, 1500.0)}),
                ("stooq", "spy.us", {"days_back": 210, "bounds": (200.0, 1500.0)}),
            ],
            "supplement": [
                ("yahoo_v8", "^GSPC", {"range": "1mo", "use_adj": False}),
                ("stooq", "^spx", {"days_back": 30}),
            ],
        },
        {
            "key": "dxy",
            "score_scale": 2.5,
            "score_sign": 1.0,
            "bounds": (70.0, 150.0),
            "max_daily_pct": 8.0,
            "candidates": [
                ("yahoo_v8", "DX-Y.NYB", {"range": "6mo", "use_adj": False}),
                ("yfinance", "DX-Y.NYB", {"period": "6mo", "auto_adjust": False}),
                ("yahoo_v8", "UUP", {"range": "6mo", "use_adj": True, "bounds": (15.0, 60.0)}),
                ("yfinance", "UUP", {"period": "6mo", "auto_adjust": True, "bounds": (15.0, 60.0)}),
                ("stooq", "uup.us", {"days_back": 210, "bounds": (15.0, 60.0)}),
                ("fred", "DTWEXBGS", {"days_back": 240, "bounds": (80.0, 160.0)}),
            ],
        },
        {
            "key": "bcom",
            "score_scale": 5.0,
            "score_sign": 1.0,
            "bounds": (5.0, 200.0),
            "max_daily_pct": 15.0,
            "candidates": [
                ("yahoo_v8", "GSG", {"range": "6mo", "use_adj": True}),
                ("yfinance", "GSG", {"period": "6mo", "auto_adjust": True}),
                ("stooq", "gsg.us", {"days_back": 210}),
                ("yahoo_v8", "DBC", {"range": "6mo", "use_adj": True}),
                ("yfinance", "DBC", {"period": "6mo", "auto_adjust": True}),
                ("stooq", "dbc.us", {"days_back": 210}),
                ("yahoo_v8", "PDBC", {"range": "6mo", "use_adj": True}),
            ],
        },
        {
            "key": "gold",
            "score_scale": 5.0,
            "score_sign": 1.0,
            "bounds": (50.0, 2000.0),
            "max_daily_pct": 12.0,
            "candidates": [
                ("yahoo_v8", "GLD", {"range": "6mo", "use_adj": True}),
                ("yfinance", "GLD", {"period": "6mo", "auto_adjust": True}),
                ("stooq", "gld.us", {"days_back": 210}),
                ("yahoo_v8", "IAU", {"range": "6mo", "use_adj": True, "bounds": (20.0, 500.0)}),
                ("stooq", "iau.us", {"days_back": 210, "bounds": (20.0, 500.0)}),
            ],
        },
        {
            "key": "copper",
            "score_scale": 6.0,
            "score_sign": 1.0,
            "bounds": (5.0, 200.0),
            "max_daily_pct": 18.0,
            "candidates": [
                ("yahoo_v8", "CPER", {"range": "6mo", "use_adj": True}),
                ("yfinance", "CPER", {"period": "6mo", "auto_adjust": True}),
                ("stooq", "cper.us", {"days_back": 210}),
            ],
        },
        {
            "key": "oil",
            "score_scale": None,  # Chart-only (not an ASSETS slider)
            "score_sign": 1.0,
            "bounds": (5.0, 250.0),
            "max_daily_pct": 22.0,
            "candidates": [
                ("yahoo_v8", "BNO", {"range": "6mo", "use_adj": True}),
                ("yfinance", "BNO", {"period": "6mo", "auto_adjust": True}),
                ("stooq", "bno.us", {"days_back": 210}),
                ("fred", "DCOILBRENTEU", {"days_back": 240, "bounds": (20.0, 250.0)}),
                ("yahoo_v8", "USO", {"range": "6mo", "use_adj": True}),
                ("fred", "DCOILWTICO", {"days_back": 240, "bounds": (20.0, 250.0)}),
            ],
        },
    ]

    for spec in price_specs:
        key = spec["key"]
        s, src = fetch_resilient_market_series(
            key=key,
            candidates=spec["candidates"],
            default_bounds=spec["bounds"],
            max_daily_pct=spec["max_daily_pct"],
            fred_key=fred_key,
            errors=errors,
            supplement_candidates=spec.get("supplement"),
        )
        if s is not None:
            daily_frames[key] = s
            daily_sources[key] = src
            print(f"  [OK] {key:<7} <- {src:<28} ({len(s)} pts, last {s.index[-1].strftime('%Y-%m-%d')} = {s.iloc[-1]:,.2f})")
            if spec["score_scale"] is not None:
                rets, lbls, last_px = monthly_changes(s, mode="pct")
                scores = [clip_score(spec["score_sign"] * r, spec["score_scale"]) for r in rets]
                trail = f"{lbls[0]} {rets[0]:+.2f}% | {lbls[1]} {rets[1]:+.2f}% | {lbls[2]} {rets[2]:+.2f}% (Spot {last_px:,.2f})"
                assets[key] = {"m": scores, "trail": trail, "source": src}
        else:
            print(f"  [FAIL] {key:<7} — all sources failed")

    # --- 2. Rates, Breakevens, Real Yields & Credit via FRED ---
    fred_latest: dict[str, pd.Series] = {}
    if fred_key:
        fred_specs = [
            ("dur10",  "DGS10",        "dgs10",  0.35, -1.0, "bp", (-2.0, 20.0)),
            ("dur2",   "DGS2",         None,     0.35, -1.0, "bp", (-2.0, 20.0)),
            ("curve",  "T10Y2Y",       "curve",  0.25,  1.0, "bp", (-5.0, 10.0)),
            ("be10",   "T10YIE",       "be10",   0.20,  1.0, "bp", (-2.0, 10.0)),
            ("real10", "DFII10",       "real10", 0.30, -1.0, "bp", (-5.0, 10.0)),
            ("hy",     "BAMLH0A0HYM2", "hy_oas", 0.50, -1.0, "hy", (0.5,  30.0)),
        ]
        for key, sid, chart_key, scale, sign, mode, (lo, hi) in fred_specs:
            try:
                s = fetch_fred_series(sid, fred_key, days_back=240)
                ok, reason = validate_series(s, lo, hi, max_daily_pct=None, min_points=15)
                if not ok:
                    raise RuntimeError(reason)
                fred_latest[sid] = s
                if chart_key:
                    daily_frames[chart_key] = s
                    daily_sources[chart_key] = f"FRED:{sid}"
                chgs, lbls, last_val = monthly_changes(s, mode="diff")
                scores = [clip_score(sign * c, scale) for c in chgs]
                if mode == "hy":
                    bps = last_val * 100.0
                    trail = f"{bps:.0f} bps ({lbls[0]}/{lbls[1]}/{lbls[2]} Δ: {chgs[0]*100:+.0f}/{chgs[1]*100:+.0f}/{chgs[2]*100:+.0f}bp)"
                else:
                    trail = f"{last_val:.2f}% ({lbls[0]}/{lbls[1]}/{lbls[2]} Δ: {chgs[0]*100:+.0f}/{chgs[1]*100:+.0f}/{chgs[2]*100:+.0f}bp)"
                assets[key] = {"m": scores, "trail": trail, "source": f"FRED:{sid}"}
                print(f"  [OK] {key:<7} <- FRED:{sid:<23} ({len(s)} pts, last {s.index[-1].strftime('%Y-%m-%d')} = {last_val:.2f})")
            except Exception as exc:
                errors.append(f"{key} ({sid}): {exc}")
                print(f"  [FAIL] {key:<7} <- FRED:{sid} ({exc})")
    else:
        errors.append("FRED_API_KEY not set — trying Yahoo ^TNX fallback for US 10Y; other rates/cycle indicators use embedded baseline.")
        s10, src10 = fetch_resilient_market_series(
            key="dgs10",
            candidates=[
                ("yahoo_v8", "^TNX", {"range": "6mo", "use_adj": False, "scale": 0.1}),
                ("yfinance", "^TNX", {"period": "6mo", "auto_adjust": False, "scale": 0.1}),
            ],
            default_bounds=(0.1, 15.0),
            max_daily_pct=25.0,
            fred_key="",
            errors=errors,
        )
        if s10 is not None:
            daily_frames["dgs10"] = s10
            daily_sources["dgs10"] = src10

    # =========================================================================
    # 3. SLOW-MOVING CYCLE PHASE LAYER (6 Indicators via FRED)
    # =========================================================================
    cycle_indicators = {
        "core_cpi_yoy": 2.9,
        "pmi": 55.4,
        "pmi_source": "ISM Mfg PMI (Nov 2026)",
        "unrate": 4.0,
        "sahm": 0.15,
        "ff_6m_bps": 50.0,
        "spread_2y_ff_bps": 45.0,
        "indpro_yoy": 1.2,
        "hy_oas_bps": 355.0,
    }
    cycle_live_count = 0
    cpi_s = u_s = ff_s = None

    if fred_key:
        try:
            cpi_s = fetch_fred_series("CPILFESL", fred_key, days_back=560).resample("ME").last().dropna()
            if len(cpi_s) >= 13:
                cycle_indicators["core_cpi_yoy"] = round((cpi_s.iloc[-1] / cpi_s.iloc[-13] - 1.0) * 100.0, 2)
                cycle_live_count += 1
        except Exception as exc:
            errors.append(f"Cycle CPILFESL: {exc}")

        try:
            ip_s = fetch_fred_series("INDPRO", fred_key, days_back=560).resample("ME").last().dropna()
            if len(ip_s) >= 13:
                cycle_indicators["indpro_yoy"] = round((ip_s.iloc[-1] / ip_s.iloc[-13] - 1.0) * 100.0, 2)
                cycle_live_count += 1
        except Exception as exc:
            errors.append(f"Cycle INDPRO: {exc}")

        env_pmi = os.getenv("ISM_PMI", "").strip()
        if env_pmi:
            try:
                cycle_indicators["pmi"] = round(float(env_pmi), 1)
                cycle_indicators["pmi_source"] = "ISM_PMI override"
                cycle_live_count += 1
            except ValueError:
                errors.append(f"Invalid ISM_PMI override: {env_pmi}")
        else:
            try:
                no_s = fetch_fred_series("AMTMNO", fred_key, days_back=560).resample("ME").last().dropna()
                if len(no_s) >= 13:
                    no_yoy = (no_s.iloc[-1] / no_s.iloc[-13] - 1.0) * 100.0
                    pmi_proxy = float(np.clip(49.5 + 0.55 * cycle_indicators["indpro_yoy"] + 0.35 * no_yoy, 38.0, 65.0))
                    cycle_indicators["pmi"] = round(pmi_proxy, 1)
                    cycle_indicators["pmi_source"] = "FRED:INDPRO+AMTMNO Proxy"
                    cycle_live_count += 1
            except Exception as exc:
                errors.append(f"Cycle PMI proxy (AMTMNO): {exc}")

        try:
            u_s = fetch_fred_series("UNRATE", fred_key, days_back=420).resample("ME").last().dropna()
            cycle_indicators["unrate"] = round(float(u_s.iloc[-1]), 2)
            cycle_live_count += 1
        except Exception as exc:
            errors.append(f"Cycle UNRATE: {exc}")

        try:
            sahm_s = fetch_fred_series("SAHMREALTIME", fred_key, days_back=240).dropna()
            cycle_indicators["sahm"] = round(float(sahm_s.iloc[-1]), 2)
            cycle_live_count += 1
        except Exception as exc:
            errors.append(f"Cycle SAHMREALTIME: {exc}")

        try:
            ff_s = fetch_fred_series("FEDFUNDS", fred_key, days_back=400).resample("ME").last().dropna()
            ff_now = float(ff_s.iloc[-1])
            ff_6m = float(ff_s.iloc[-7]) if len(ff_s) >= 7 else float(ff_s.iloc[0])
            cycle_indicators["ff_6m_bps"] = round((ff_now - ff_6m) * 100.0, 0)
            if "DGS2" in fred_latest:
                dgs2_now = float(fred_latest["DGS2"].iloc[-1])
                cycle_indicators["spread_2y_ff_bps"] = round((dgs2_now - ff_now) * 100.0, 0)
            cycle_live_count += 1
        except Exception as exc:
            errors.append(f"Cycle FEDFUNDS: {exc}")

        if "BAMLH0A0HYM2" in fred_latest:
            cycle_indicators["hy_oas_bps"] = round(float(fred_latest["BAMLH0A0HYM2"].iloc[-1]) * 100.0, 0)
            cycle_live_count += 1

    cycle_diag = classify_cycle_phase(cycle_indicators)
    cycle_diag["indicators"] = cycle_indicators
    cycle_diag["live_sources"] = cycle_live_count

    # =========================================================================
    # 4. MACRO CYCLE (12M MONTHLY, BLANK FOR UNRELEASED) & REGIME/MARKET (DAILY)
    # =========================================================================
    # Anchor 12-month grid up to the latest completed calendar month (or current month if live data exists)
    today_ts = pd.Timestamp(dt.date.today())
    prev_month_end = (today_ts.replace(day=1) - pd.Timedelta(days=1)).normalize()
    curr_month_end = (today_ts + pd.offsets.MonthEnd(0)).normalize()
    latest_month_end = prev_month_end
    for s_chk in (cpi_s, u_s, ff_s):
        if s_chk is not None and len(s_chk) > 0:
            last_me = (s_chk.index[-1] + pd.offsets.MonthEnd(0)).normalize()
            if last_me >= curr_month_end:
                latest_month_end = curr_month_end
                break
    months_12 = pd.date_range(end=latest_month_end, periods=12, freq="ME")

    def align_12m(series: pd.Series | None, is_yoy: bool = False, decimals: int = 2) -> list[float | None]:
        if series is None or len(series) == 0:
            return [None] * 12
        m = series.resample("ME").last().dropna()
        if is_yoy:
            if len(m) < 13:
                return [None] * 12
            m = (m / m.shift(12) - 1.0) * 100.0
        # Reindex strictly onto the 12-month calendar grid WITHOUT forward-filling unreleased months
        aligned = m.reindex(months_12)
        return [None if pd.isna(v) else round(float(v), decimals) for v in aligned.values]

    # Official historical US ISM Manufacturing PMI (released prints only; unreleased latest month stays None)
    ism_pmi_official: dict[str, float] = {
        "2026-01": 52.6, "2026-02": 52.4, "2026-03": 52.7, "2026-04": 52.7,
        "2026-05": 54.0, "2026-06": 53.3, "2026-07": 55.6, "2026-08": 54.6,
        "2026-09": 54.5, "2026-10": 55.5, "2026-11": 55.4,
    }
    env_pmi_raw = os.getenv("ISM_PMI", "").strip()
    if env_pmi_raw:
        try:
            ism_pmi_official[months_12[-1].strftime("%Y-%m")] = round(float(env_pmi_raw), 1)
        except ValueError:
            pass

    trends_macro: dict[str, Any] = {
        "labels": [d.strftime("%b '%y") for d in months_12],
        "ism_pmi": [ism_pmi_official.get(d.strftime("%Y-%m"), None) for d in months_12],
    }
    if fred_key:
        if cpi_s is not None:
            trends_macro["core_cpi_yoy"] = align_12m(cpi_s, is_yoy=True, decimals=2)
        if ff_s is not None:
            trends_macro["fed_funds"] = align_12m(ff_s, is_yoy=False, decimals=2)
        if u_s is not None:
            trends_macro["unrate"] = align_12m(u_s, is_yoy=False, decimals=2)

    # Preserve existing daily regime_daily series from prior snapshot if present (CESI / Infl Surp / Fed NLP)
    existing_regime_daily: dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            prev_payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            prev_rd = prev_payload.get("trends", {}).get("regime_daily")
            if isinstance(prev_rd, dict) and isinstance(prev_rd.get("labels"), list) and len(prev_rd["labels"]) >= 10:
                existing_regime_daily = prev_rd
        except Exception:
            pass

    market_daily: dict[str, Any] = {}
    market_daily_meta: dict[str, Any] = {"sources": daily_sources, "latest": {}, "last_date": ""}
    if daily_frames:
        df_all = pd.DataFrame(daily_frames).sort_index()
        if "spx" in df_all.columns and df_all["spx"].notna().sum() >= 15:
            anchor_dates = df_all.index[df_all["spx"].notna()]
            df_all = df_all.ffill().loc[anchor_dates]
        else:
            df_all = df_all.ffill()
        df_all = df_all.tail(63).bfill()
        if len(df_all) >= 10:
            market_daily["labels"] = [d.strftime("%b %d") for d in df_all.index]
            market_daily_meta["last_date"] = df_all.index[-1].strftime("%Y-%m-%d")
            for col in df_all.columns:
                vals = [None if pd.isna(v) else round(float(v), 2) for v in df_all[col].values]
                market_daily[col] = vals
                non_null = [v for v in vals if v is not None]
                if non_null:
                    market_daily_meta["latest"][col] = non_null[-1]

    payload = {
        "updated_at": now_utc,
        "date_label": today_label,
        "assets": assets,
        "cycle_phase": cycle_diag,
        "trends": {
            "macro": trends_macro,
            "regime_daily": existing_regime_daily,
            "market_daily": market_daily,
            "market_daily_meta": market_daily_meta,
        },
        "warnings": errors,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(assets)} asset series + {len(daily_frames)} daily chart series + Cycle Phase ({cycle_diag['suggested']} {cycle_diag['confidence']}%) to {OUT_PATH}")
    if errors:
        print("Warnings:")
        for e in errors:
            print("  -", e)


if __name__ == "__main__":
    main()
