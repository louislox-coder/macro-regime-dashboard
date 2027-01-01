"""Automated market & macro data updater for the Macro Regime Diagnosis Dashboard.

Fetches:
  1. Fast Market -> Macro trailing 3-month (M3 / M2 / M1) signals from:
     - Yahoo Finance via yfinance (^GSPC, DX-Y.NYB, GC=F, HG=F, DBC proxy for BCOM)
     - FRED API (DGS10, DGS2, T10Y2Y, T10YIE, DFII10, BAMLH0A0HYM2) [requires FRED_API_KEY]
  2. Slow-Moving Cycle Phase Layer (6 indicators, 6-12M horizon) from FRED:
     - Core CPI YoY % (CPILFESL)
     - PMI (optional ISM_PMI env override; otherwise FRED-calibrated proxy from INDPRO + AMTMNO)
     - Unemployment & Sahm Rule (UNRATE, SAHMREALTIME)
     - Policy Stance (FEDFUNDS 6M Δ & DGS2 - FEDFUNDS spread)
     - Industrial Production YoY % (INDPRO)
     - HY Credit Spreads (BAMLH0A0HYM2 level & 6M Δ)

Writes normalized scores, trails, and Model-Suggested Cycle Phase to data/live_data.json.
Per-source failures degrade gracefully so a single blip never breaks deployment.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

OUT_PATH = Path(__file__).parent / "data" / "live_data.json"


def clip_score(val: float, scale: float) -> float:
    """Map raw monthly move to [-1, +1] using a linear clip."""
    if scale <= 0 or np.isnan(val):
        return 0.0
    return float(np.round(np.clip(val / scale, -1.0, 1.0), 2))


def fetch_fred_series(series_id: str, api_key: str, days_back: int = 560) -> pd.Series:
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
    if not vals:
        raise RuntimeError(f"Empty FRED series {series_id}")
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


def classify_cycle_phase(ind: dict[str, float]) -> dict[str, Any]:
    """Classify the slower 5-phase macro cycle using 6 structural indicators.

    Expected keys in `ind`:
      - core_cpi_yoy (%): e.g. 2.9
      - pmi (index, 50 = neutral): e.g. 49.8
      - unrate (%): e.g. 4.0
      - sahm (pp): e.g. 0.15
      - ff_6m_bps (bps change in FEDFUNDS over 6M): e.g. +50
      - spread_2y_ff_bps (DGS2 - FEDFUNDS in bps): e.g. +45
      - indpro_yoy (%): e.g. +1.2
      - hy_oas_bps (bps): e.g. 355
    """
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

    # 1. Core CPI YoY (%)
    if cpi >= 2.8:
        scores["Policy Normalization"] += 1.6
        scores["Late-Cycle Optimism"] += 0.3
    elif 2.2 <= cpi < 2.8:
        scores["Late-Cycle Optimism"] += 1.1
        scores["Growth"] += 0.9
        scores["Policy Normalization"] += 0.4
    else:  # < 2.2%
        scores["Recovery"] += 1.3
        scores["Growth"] += 0.7
        scores["Recession"] += 0.5

    # 2. PMI (50 = expansion/contraction threshold)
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
    else:  # >= 52.5
        scores["Growth"] += 1.7
        scores["Late-Cycle Optimism"] += 0.8

    # 3. Labor Market (UNRATE & Sahm Rule)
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

    # 4. Policy Stance (FEDFUNDS 6M Δ & DGS2 - FEDFUNDS)
    if ff6 >= 20 or s2ff >= 25:
        scores["Policy Normalization"] += 2.2
    elif ff6 <= -25 and (sahm >= 0.40 or hy >= 450):
        scores["Recession"] += 1.7
        scores["Recovery"] += 0.9
    elif ff6 <= -25 and hy < 400 and pmi >= 49.0:
        scores["Late-Cycle Optimism"] += 1.8
        scores["Recovery"] += 0.8
    else:  # On hold / neutral
        scores["Late-Cycle Optimism"] += 1.2
        scores["Growth"] += 1.1

    # 5. Industrial Production YoY (%)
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

    # 6. HY Credit Spreads (BAML OAS, bps)
    if hy >= 475:
        scores["Recession"] += 1.8
        scores["Recovery"] += 0.4
    elif 400 <= hy < 475:
        scores["Policy Normalization"] += 0.6
        scores["Recession"] += 0.7
        scores["Recovery"] += 0.6
    else:  # < 400 bps (healthy / Dollar Smile gate open)
        scores["Late-Cycle Optimism"] += 1.1
        scores["Growth"] += 1.0
        scores["Policy Normalization"] += 0.7

    # Softmax into clean probabilities (temperature = 1.15 for calibrated separation)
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
    errors: list[str] = []

    # --- 1. Market-Price Assets via yfinance ---
    yf_specs = [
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
    fred_latest: dict[str, pd.Series] = {}
    if fred_key:
        fred_specs = [
            ("dur10", "DGS10", 0.35, -1.0, "bp"),
            ("dur2", "DGS2", 0.35, -1.0, "bp"),
            ("curve", "T10Y2Y", 0.25, 1.0, "bp"),
            ("be10", "T10YIE", 0.20, 1.0, "bp"),
            ("real10", "DFII10", 0.30, -1.0, "bp"),
            ("hy", "BAMLH0A0HYM2", 0.50, -1.0, "hy"),
        ]
        for key, sid, scale, sign, mode in fred_specs:
            try:
                s = fetch_fred_series(sid, fred_key, days_back=240)
                fred_latest[sid] = s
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
        errors.append("FRED_API_KEY not set — rates/credit & cycle indicators retained from embedded defaults.")

    # --- 3. Slow-Moving Cycle Phase Layer (6 Indicators) ---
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
                ip_yoy = (ip_s.iloc[-1] / ip_s.iloc[-13] - 1.0) * 100.0
                cycle_indicators["indpro_yoy"] = round(ip_yoy, 2)
                cycle_live_count += 1
        except Exception as exc:
            errors.append(f"Cycle INDPRO: {exc}")
            ip_yoy = cycle_indicators["indpro_yoy"]

        # PMI: allow explicit ISM_PMI env override; else calibrated proxy from INDPRO + AMTMNO YoY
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
                    # Calibrated mapping: 0% avg YoY ~ 49.5 PMI, +3% ~ 52.5, -4% ~ 45.5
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

    # --- 4. Macro (6M Monthly) & Market (63-Day Daily) Trend Series for Dashboard Charts ---
    def last6_vals(series: pd.Series, scale: float = 1.0, decimals: int = 2):
        m = series.resample("ME").last().dropna().tail(6)
        return [round(float(v) * scale, decimals) for v in m.values], [d.strftime("%b '%y") for d in m.index]

    def last6_yoy(series: pd.Series, decimals: int = 2):
        m = series.resample("ME").last().dropna()
        if len(m) < 13:
            return []
        yoy = (m / m.shift(12) - 1.0) * 100.0
        return [round(float(v), decimals) for v in yoy.dropna().tail(6).values]

    trends_macro = {
        "labels": ["Jul '26", "Aug '26", "Sep '26", "Oct '26", "Nov '26", "Dec '26*"],
        "ism_pmi": [55.6, 54.6, 54.5, 55.5, 55.4, cycle_indicators["pmi"]],
    }
    if fred_key:
        for mkey, local_var, is_yoy in [("core_cpi_yoy", "cpi_s", True), ("unrate", "u_s", False), ("fed_funds", "ff_s", False)]:
            s_obj = locals().get(local_var)
            if s_obj is not None:
                vals = last6_yoy(s_obj, 2) if is_yoy else last6_vals(s_obj, 1.0, 2)[0]
                if len(vals) == 6:
                    trends_macro[mkey] = vals
                    if not is_yoy:
                        _, lbls = last6_vals(s_obj, 1.0, 2)
                        trends_macro["labels"] = lbls

    # Daily market tape (last ~63 trading days) aligned across yfinance + FRED
    daily_frames = {}
    yf_daily_specs = [
        ("spx", "^GSPC"),
        ("dxy", "DX-Y.NYB"),
        ("bcom", "DJP"),
        ("gold", "GC=F"),
        ("copper", "HG=F"),
        ("oil", "BZ=F"),
    ]
    for mkey, ticker in yf_daily_specs:
        try:
            df_d = yf.download(ticker, period="4mo", interval="1d", progress=False, auto_adjust=True)
            if not df_d.empty:
                close_s = df_d["Close"].iloc[:, 0] if isinstance(df_d["Close"], pd.DataFrame) else df_d["Close"]
                close_s.index = pd.to_datetime(close_s.index).tz_localize(None)
                daily_frames[mkey] = close_s.dropna()
        except Exception as exc:
            errors.append(f"Daily {mkey} ({ticker}): {exc}")

    if fred_key:
        for mkey, sid in [("dgs10", "DGS10"), ("real10", "DFII10"), ("be10", "T10YIE"), ("curve", "T10Y2Y"), ("hy_oas", "BAMLH0A0HYM2")]:
            if sid in fred_latest:
                s_f = fred_latest[sid].copy()
                s_f.index = pd.to_datetime(s_f.index).tz_localize(None)
                daily_frames[mkey] = s_f.dropna()

    market_daily = {}
    if daily_frames:
        df_all = pd.DataFrame(daily_frames).sort_index().ffill().dropna(how="all").tail(63)
        if len(df_all) >= 10:
            market_daily["labels"] = [d.strftime("%b %d") for d in df_all.index]
            for col in df_all.columns:
                market_daily[col] = [None if pd.isna(v) else round(float(v), 2) for v in df_all[col].values]

    payload = {
        "updated_at": now_utc,
        "date_label": today_label,
        "assets": assets,
        "cycle_phase": cycle_diag,
        "trends": {
            "macro": trends_macro,
            "market_daily": market_daily,
        },
        "warnings": errors,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(assets)} asset series + Cycle Phase ({cycle_diag['suggested']} {cycle_diag['confidence']}%) to {OUT_PATH}")
    if errors:
        print("Warnings:")
        for e in errors:
            print("  -", e)


if __name__ == "__main__":
    main()
