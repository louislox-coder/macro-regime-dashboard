"""Automated market & macro data updater for the Macro Regime Diagnosis Dashboard.

Fetches trailing 3-month (M3 / M2 / M1) signals and latest spot levels from:
  - FRED API (DGS10, DGS2, T10Y2Y, T10YIE, DFII10, BAMLH0A0HYM2) [requires FRED_API_KEY]
  - Yahoo Finance via yfinance (^GSPC, DX-Y.NYB, GC=F, HG=F, CL=F, DBC/PDBC proxy for BCOM)

Writes normalized scores [-1, +1] and human-readable trails to data/live_data.json.
Per-source failures degrade gracefully so a single blip never breaks deployment.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

OUT_PATH = Path(__file__).parent / "data" / "live_data.json"


def clip_score(val: float, scale: float) -> float:
    """Map raw monthly move to [-1, +1] using a tanh-like linear clip."""
    if scale <= 0 or np.isnan(val):
        return 0.0
    return float(np.round(np.clip(val / scale, -1.0, 1.0), 2))


def fetch_fred_series(series_id: str, api_key: str, days_back: int = 160) -> pd.Series:
    start = (dt.date.today() - dt.timedelta(days=days_back)).isoformat()
    url = (
        f"https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&api_key={api_key}&file_type=json&observation_start={start}"
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    rows = resp.json().get("observations", [])
    dates, vals = [], []
    for r in rows:
        v = r.get("value", ".")
        if v == ".":
            continue
        dates.append(pd.Timestamp(r["date"]))
        vals.append(float(v))
    return pd.Series(vals, index=pd.DatetimeIndex(dates), name=series_id).sort_index()


def monthly_changes_fred(s: pd.Series) -> tuple[list[float], float, float]:
    """Return last 3 monthly changes [M3, M2, M1] (oldest->newest), latest level, latest 1M chg."""
    m = s.resample("ME").last().dropna()
    diffs = m.diff().dropna()
    last3 = diffs.iloc[-3:].tolist()
    while len(last3) < 3:
        last3.insert(0, 0.0)
    return last3, float(s.iloc[-1]), float(last3[-1])


def fetch_yf_monthly_returns(ticker: str) -> tuple[list[float], float, float]:
    import yfinance as yf

    hist = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True)
    if hist.empty:
        raise RuntimeError(f"Empty yfinance data for {ticker}")
    close = hist["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    m = close.resample("ME").last().dropna()
    rets = (m.pct_change().dropna() * 100.0).iloc[-3:].tolist()
    while len(rets) < 3:
        rets.insert(0, 0.0)
    return rets, float(close.iloc[-1]), float(rets[-1])


def main() -> None:
    fred_key = os.getenv("FRED_API_KEY", "").strip()
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    today_label = dt.date.today().strftime("%B %d, %Y")

    assets: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    # --- 1. Market-Price Assets via yfinance ---
    yf_specs = [
        # (dashboard_key, ticker, label, pct_scale_per_month, sign)
        ("spx", "^GSPC", "SPX", 4.5, 1.0),
        ("dxy", "DX-Y.NYB", "DXY", 2.5, 1.0),
        ("bcom", "DBC", "BCOM proxy (DBC)", 5.0, 1.0),
        ("gold", "GC=F", "Gold", 5.0, 1.0),
        ("copper", "HG=F", "Copper", 6.0, 1.0),
    ]
    for key, ticker, label, scale, sign in yf_specs:
        try:
            rets, last_px, _ = fetch_yf_monthly_returns(ticker)
            scores = [clip_score(sign * r, scale) for r in rets]
            trail = f"M3 {rets[0]:+.2f}% | M2 {rets[1]:+.2f}% | M1 {rets[2]:+.2f}% (Spot {last_px:,.2f})"
            assets[key] = {"m": scores, "trail": trail, "source": f"yfinance:{ticker}"}
        except Exception as exc:
            errors.append(f"{key} ({ticker}): {exc}")

    # --- 2. Rates, Breakevens, Real Yields & Credit via FRED ---
    if fred_key:
        # Bond price direction = -yield change (higher yield => negative duration score)
        fred_specs = [
            # (key, series_id, scale_in_pts_or_pct, sign, fmt_suffix)
            ("dur10", "DGS10", 0.35, -1.0, "bp"),
            ("dur2", "DGS2", 0.35, -1.0, "bp"),
            ("curve", "T10Y2Y", 0.25, 1.0, "bp"),
            ("be10", "T10YIE", 0.20, 1.0, "bp"),
            ("real10", "DFII10", 0.30, -1.0, "bp"),
            ("hy", "BAMLH0A0HYM2", 0.50, -1.0, "hy"),
        ]
        for key, sid, scale, sign, mode in fred_specs:
            try:
                s = fetch_fred_series(sid, fred_key)
                chgs, last_val, _ = monthly_changes_fred(s)
                scores = [clip_score(sign * c, scale) for c in chgs]
                if mode == "hy":
                    bps = last_val * 100.0
                    trail = f"{bps:.0f} bps (3M Δ: {chgs[0]*100:+.0f}/{chgs[1]*100:+.0f}/{chgs[2]*100:+.0f}bp)"
                else:
                    trail = f"{last_val:.2f}% (Δ: {chgs[0]*100:+.0f}/{chgs[1]*100:+.0f}/{chgs[2]*100:+.0f}bp)"
                assets[key] = {"m": scores, "trail": trail, "source": f"FRED:{sid}"}
            except Exception as exc:
                errors.append(f"{key} ({sid}): {exc}")
    else:
        errors.append("FRED_API_KEY not set — rates/credit tie-breakers retained from embedded defaults.")

    payload = {
        "updated_at": now_utc,
        "date_label": today_label,
        "assets": assets,
        "warnings": errors,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(assets)} updated asset series to {OUT_PATH}")
    if errors:
        print("Warnings:")
        for e in errors:
            print("  -", e)


if __name__ == "__main__":
    main()
