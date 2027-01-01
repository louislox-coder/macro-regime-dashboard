# Macro & Market Regime Diagnosis Dashboard (Live)

Self-contained bidirectional regime diagnosis dashboard powered by **3-month recency-weighted** (`55% / 30% / 15%`) macro vs. market-implied scoring. Automatically refreshes every **Monday at 08:00 HKT (`00:00 UTC`)** via GitHub Actions and deploys to GitHub Pages.

## 5-Minute Setup

1. **Create a new GitHub repository** (e.g., `macro-regime-dashboard`) and push all files in this folder to `main`.
2. **Add your free FRED API key** (for `DGS10`, `DGS2`, `T10Y2Y`, `T10YIE`, `DFII10`, `BAMLH0A0HYM2`):
   - Get a free key at [fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html).
   - Go to **Repo Settings → Secrets and variables → Actions → New repository secret**.
   - Name: `FRED_API_KEY`, Value: your key.
3. **Enable GitHub Pages**:
   - Go to **Repo Settings → Pages → Source → GitHub Actions**.
4. **Trigger the first run**:
   - Go to **Actions → Refresh Macro Regime Dashboard → Run workflow**.
   - Your live URL will appear at `https://<your-username>.github.io/<repo-name>/`.

## Local Use

Open `index.html` directly in any browser—if `data/live_data.json` is unavailable (or opened via `file://`), it cleanly falls back to the embedded Dec 30, 2026 baseline.

## Data Sources

- **Yahoo Finance (`yfinance`):** `^GSPC` (SPX), `DX-Y.NYB` (DXY), `DBC` (BCOM proxy), `GC=F` (Gold), `HG=F` (Copper).
- **FRED API:** `DGS10`, `DGS2`, `T10Y2Y`, `T10YIE`, `DFII10`, `BAMLH0A0HYM2` (HY OAS).
- **Manual / Interactive:** Macro `ΔE[G] / ΔE[I] / ΔE[R]` sliders, Fed NLP checklist, and scenario presets stay interactive in the browser.


## Slow-Moving Cycle Phase Auto-Assessment (6 Indicators)
Every scheduled run of `update_data.py` also reassesses the prevailing **Active Cycle Phase** (`Recovery`, `Growth`, `Policy Normalization`, `Late-Cycle Optimism`, `Recession`) using six 6–12M structural indicators from FRED:
- **Core CPI YoY** (`CPILFESL`)
- **PMI** (FRED `INDPRO` + `AMTMNO` New Orders calibrated proxy by default, or set optional `ISM_PMI` secret/env var for direct ISM headline print)
- **Unemployment & Sahm Rule** (`UNRATE`, `SAHMREALTIME`)
- **Policy Stance** (`FEDFUNDS` 6M change & `DGS2 − FEDFUNDS` spread)
- **Industrial Production YoY** (`INDPRO`)
- **High-Yield OAS** (`BAMLH0A0HYM2`)

On page load, the dashboard auto-syncs the Active Cycle Phase dropdown to the live model suggestion while keeping full manual PM override control.

## Latest Dashboard Updates
- Renamed regime models to **Macro data** and **Market implied** and standardized active cycle phase to **Policy Normalization**.
- Added interactive **Key Macro Variables & Market Data Trend (6M Trajectory)** Chart.js panels auto-hydrated by `update_data.py` -> `data/live_data.json`.

### Trend Chart Architecture
- **Macro Data Trend (6M Monthly):** Tab 1 `Cycle Indicator` (Core CPI YoY, Fed Funds, UNRATE on left %; ISM Mfg PMI on right 35-65) and Tab 2 `Regime Indicator` (US CESI, Inflation Surprise, Fed NLP Hawkish-Dovish Score).
- **Market Data Trend (Daily Tape):** Tab 1 `Core Assets` (daily SPX, DXY, BCOM, Gold rebased=100 + US 10Y %) and Tab 2 `Supplementary` (daily Copper, Oil rebased=100 + 10Y Real, 10Y Breakeven, 2s10s, HY OAS %).
