# Australian Macroeconomic & Recession Forecasting Dashboard (1976–Present)

Automated 50-year Australian macroeconomic data warehouse, recession risk analytics engine, and standalone interactive light/dark SVG forecasting dashboard powered directly by official **RBA**, **ABS**, and **APRA** statistical releases.

**Live Dashboard (GitHub Pages):** `https://jphua-agent.github.io/australian-recession-dashboard/`

## Features

- **50 Years of Official Data (1976–Present)** pulled directly from official statistical tables (no third-party data aggregators):
  - **Reserve Bank of Australia (RBA)**:
    - `f11hist-1969-2009.xls` + `f11-data.csv` — Spliced 50-year **AUD/USD** (`FXRUSD`) and **Trade-Weighted Index** (`FXRTWI`).
    - `f1.1-data.csv` — **Cash Rate Target** (`FIRMMCRT`) spliced onto **Interbank Overnight Cash Rate** (`FIRMMCRI`), **90-day BABs/NCDs** (`FIRMMBAB90`), and BAB–Cash money market spread.
    - `d1-data.csv` — Spliced **Total Private Credit YoY** (`DGFACNF12` onto `DGFAC12`) and **Business Credit YoY** (`DGFACBNF12` onto `DGFACB12`), plus housing credit, owner-occupier, investor, personal credit, M3, and Broad Money.
    - `h1-data.csv` — Real GDP, Non-Farm GDP, GDP per Capita, Real GDI, Nominal GDP, and Terms of Trade.
    - `h3-data.csv` — Private Dwelling Approvals, Non-Residential Building Approvals, NAB Business Conditions, and Westpac–MI Consumer Sentiment.
    - `h5-data.csv` — Unemployment Rate, Employment Growth, Participation Rate, Hours Worked, Job Vacancies, and Vacancies-to-Labour-Force Ratio.
    - `i2-data.csv` — RBA Index of Commodity Prices (A$, US$, Bulk Commodities).
  - **Australian Bureau of Statistics (ABS)** *(dynamically resolved via `/latest-release` endpoints)*:
    - `62020X28.xlsx` — Underemployment rate (`A85255725J`), Underutilisation rate (`A85255726K`), and full-precision SA Unemployment rate (`A84423050A`).
    - `07_volume_measures_seasonally_adjusted_capex.xlsx` — Private New Capital Expenditure (Chain Volume SA: Total, Buildings, Equipment, Mining, Non-Mining).
    - `5682001.xlsx` — Monthly Household Spending Indicator (MHSI Total, YoY %, MoM %, Discretionary).
    - `560101.xlsx` — Lending Indicators (New Housing Loan Commitments ex-refinancing: Total, Owner-Occupier, Investor, First Home Buyers).
    - `5206001_Key_Aggregates.xlsx` — Real GDP per Capita (`A2304404C`, QoQ `A2304372W`), Real GDP, Household Saving Ratio, and Domestic Final Demand.
    - `643201.xlsx` — Mean Price of Residential Dwellings, Australia (`A83728647F`).
  - **Australian Prudential Regulation Authority (APRA)** *(dynamically resolved from APRA ADI statistics)*:
    - Quarterly ADI Property Exposures (`Tab 1b`) — **90+ days / Non-Performing Loans** (% of total residential credit outstanding), **30–89 days past due arrears** (%), combined 30+ arrears, total mortgage credit outstanding, and mortgage offset liquidity buffer (%).
  - **Manual Proprietary CSV Templates** (`data/manual/`):
    - `sp_global_pmi.csv` — S&P Global Australia Manufacturing, Services & Composite PMI
    - `ai_group_industry_index.csv` — Ai Group Australian Industry Index
    - `westpac_mi_leading_index.csv` — Westpac–MI Leading Index (6-month annualised vs trend)
    - `auction_clearance_rates.csv` — Capital City Auction Clearance Rates

- **Quantitative Analytics & 12-Month Forecasting**:
  - **Australian Sahm Rule Trigger**: 3-month moving average of the ABS seasonally adjusted unemployment rate minus its trailing 12-month minimum (`≥ +0.50 pp` recession onset threshold), plus a supplementary Underutilisation Sahm metric.
  - **8-Pillar Recession Stress Composite (0–100)**: Robust median/IQR-standardized composite combining Labour Slack, GDP & Per-Capita Growth, Credit & Policy Impulse, Housing & Approvals, Business & Consumer Sentiment, CAPEX & Household Spending, External/Commodities, and APRA Mortgage Arrears, with logistic-calibrated **12-Month Downturn Probability**.
  - **12-Month Statistical Forecasts**: Damped-trend Holt Exponential Smoothing `ETS(A,Ad,N)` blended with stationary `AR(2)` ensembles and empirically calibrated 80% & 95% confidence fan bands across 20+ key series.

- **Standalone Light/Dark Interactive SVG Dashboard (`dashboard/index.html`)**:
  - Zero external CDN dependencies — works offline or hosted on GitHub Pages.
  - Light & dark theme toggle, 5Y–50Y horizon controls, recession & per-capita contraction shading toggles, 8-pillar stress decomposition chart, interactive 12-month scenario stress-test simulator, clickable full-screen modal chart inspector with forecast tables, and searchable series catalog.

- **Storage & Exports**:
  - `data/au_macro.db` — Normalized SQLite database (`series_metadata`, `observations`, `derived_indicators`, `forecasts`, `pipeline_runs`).
  - `data/au_macro_tidy.csv` — Long-format tidy panel.
  - `data/au_macro_wide_monthly.csv` & `data/au_macro_wide_quarterly.csv` — Ready-to-model wide matrices.
  - `data/au_macro_forecasts.csv` & `data/series_catalog.csv`.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.pipeline
python -m unittest discover -s tests -v
```

Open `dashboard/index.html` directly in any browser (or serve locally with `python -m http.server 8000`).

## Weekly Automation

`.github/workflows/update-and-deploy.yml` runs every **Monday at 02:00 UTC** (and on manual `workflow_dispatch`), refreshes all RBA/ABS/APRA files, runs validation tests, commits any updated database/CSV/dashboard files, and deploys the dashboard + downloadable CSVs to GitHub Pages.
