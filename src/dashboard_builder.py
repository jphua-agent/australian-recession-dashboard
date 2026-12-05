"""Builds a standalone, zero-dependency light/dark interactive SVG forecasting dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .analytics import PILLAR_LABELS, PILLAR_WEIGHTS
from .config import AU_TECHNICAL_RECESSIONS, DASHBOARD_DIR, SERIES_CATALOG

DASHBOARD_CHARTS: List[dict] = [
    # Growth & Activity
    {
        "code": "rba_real_gdp_yoy",
        "title": "Real GDP Growth (YoY)",
        "group": "growth",
        "overview": True,
        "ref_line": 0.0,
        "ref_label": "0% Contraction",
        "decimals": 1,
    },
    {
        "code": "rba_real_gdp_per_capita_yoy",
        "title": "Real GDP per Capita Growth (YoY)",
        "group": "growth",
        "overview": True,
        "ref_line": 0.0,
        "ref_label": "0% Per-Capita Line",
        "decimals": 1,
    },
    {
        "code": "abs_gdp_per_capita_cvm",
        "title": "Real GDP per Capita Level (ABS 5206.0)",
        "group": "growth",
        "overview": False,
        "ref_line": None,
        "decimals": 0,
    },
    {
        "code": "abs_capex_total_vol",
        "title": "Private New CAPEX Volume (ABS Table 7)",
        "group": "growth",
        "overview": True,
        "ref_line": None,
        "decimals": 0,
    },
    {
        "code": "abs_mhsi_yoy_pct",
        "title": "Monthly Household Spending (MHSI YoY)",
        "group": "growth",
        "overview": True,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    {
        "code": "abs_household_saving_ratio",
        "title": "Household Saving Ratio (ABS 5206.0)",
        "group": "growth",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    # Labour Market
    {
        "code": "abs_unemployment_rate",
        "title": "Unemployment Rate (ABS 62020X28 SA)",
        "group": "labour",
        "overview": True,
        "ref_line": None,
        "decimals": 2,
    },
    {
        "code": "abs_underemployment_rate",
        "title": "Underemployment Rate (ABS 62020X28 SA)",
        "group": "labour",
        "overview": True,
        "ref_line": None,
        "decimals": 2,
    },
    {
        "code": "abs_underutilisation_rate",
        "title": "Labour Underutilisation Rate (SA)",
        "group": "labour",
        "overview": False,
        "ref_line": None,
        "decimals": 2,
    },
    {
        "code": "rba_employment_yoy",
        "title": "Employment Growth (YoY, RBA H5)",
        "group": "labour",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    {
        "code": "rba_vacancies_to_lf",
        "title": "Job Vacancies / Labour Force Ratio (RBA H5)",
        "group": "labour",
        "overview": False,
        "ref_line": None,
        "decimals": 2,
    },
    # Rates & Credit
    {
        "code": "rba_cash_rate",
        "title": "RBA Cash Rate (F1.1 50-Yr Splice)",
        "group": "rates_credit",
        "overview": True,
        "ref_line": None,
        "decimals": 2,
    },
    {
        "code": "rba_bab90_cash_spread_bps",
        "title": "90-Day BAB vs Cash Rate Spread (bps)",
        "group": "rates_credit",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0 bps",
        "decimals": 0,
    },
    {
        "code": "rba_credit_total_yoy",
        "title": "Total Private Credit YoY (D1 Spliced)",
        "group": "rates_credit",
        "overview": True,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    {
        "code": "rba_credit_business_yoy",
        "title": "Business Credit YoY (D1 Spliced)",
        "group": "rates_credit",
        "overview": True,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    {
        "code": "rba_credit_housing_yoy",
        "title": "Housing Credit YoY (RBA D1)",
        "group": "rates_credit",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    {
        "code": "rba_broad_money_yoy",
        "title": "Broad Money Growth YoY (RBA D1)",
        "group": "rates_credit",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0%",
        "decimals": 1,
    },
    # Housing & Banking
    {
        "code": "apra_arrears_90plus_pct",
        "title": "APRA 90+ Days / NPL Mortgage Arrears",
        "group": "housing",
        "overview": True,
        "ref_line": 1.0,
        "ref_label": "1.0% Watch",
        "decimals": 2,
    },
    {
        "code": "apra_arrears_30_89d_pct",
        "title": "APRA 30-89 Days Early Mortgage Arrears",
        "group": "housing",
        "overview": False,
        "ref_line": None,
        "decimals": 2,
    },
    {
        "code": "apra_offset_share_pct",
        "title": "APRA Mortgage Offset Liquidity Buffer (%)",
        "group": "housing",
        "overview": False,
        "ref_line": None,
        "decimals": 2,
    },
    {
        "code": "abs_mean_dwelling_price",
        "title": "Mean Residential Dwelling Price (ABS 6432.0)",
        "group": "housing",
        "overview": True,
        "ref_line": None,
        "decimals": 1,
    },
    {
        "code": "rba_dwelling_approvals",
        "title": "Private Dwelling Approvals (RBA H3)",
        "group": "housing",
        "overview": False,
        "ref_line": None,
        "decimals": 1,
    },
    {
        "code": "abs_lending_housing_total",
        "title": "New Housing Loan Commitments (ABS 5601.0)",
        "group": "housing",
        "overview": False,
        "ref_line": None,
        "decimals": 0,
    },
    # External & Sentiment
    {
        "code": "rba_aud_usd",
        "title": "AUD/USD Exchange Rate (F11 50-Yr Splice)",
        "group": "external",
        "overview": True,
        "ref_line": 0.70,
        "ref_label": "0.70 Long-Run",
        "decimals": 3,
    },
    {
        "code": "rba_twi",
        "title": "AUD Trade-Weighted Index (F11 50-Yr Splice)",
        "group": "external",
        "overview": False,
        "ref_line": None,
        "decimals": 1,
    },
    {
        "code": "rba_commodity_aud",
        "title": "RBA Commodity Prices Index A$ (I2)",
        "group": "external",
        "overview": False,
        "ref_line": 100.0,
        "ref_label": "2024/25=100",
        "decimals": 1,
    },
    {
        "code": "rba_terms_of_trade",
        "title": "Terms of Trade Index (RBA H1)",
        "group": "external",
        "overview": False,
        "ref_line": 100.0,
        "ref_label": "100",
        "decimals": 1,
    },
    {
        "code": "rba_business_conditions",
        "title": "NAB Business Conditions (RBA H3)",
        "group": "external",
        "overview": True,
        "ref_line": 0.0,
        "ref_label": "0 Neutral",
        "decimals": 1,
    },
    {
        "code": "rba_consumer_sentiment",
        "title": "Westpac-MI Consumer Sentiment (RBA H3)",
        "group": "external",
        "overview": False,
        "ref_line": 100.0,
        "ref_label": "100 Neutral",
        "decimals": 1,
    },
    # Manual Leading Templates
    {
        "code": "manual_sp_composite_pmi",
        "title": "S&P Global Australia Composite PMI",
        "group": "manual",
        "overview": False,
        "ref_line": 50.0,
        "ref_label": "50 Neutral",
        "decimals": 1,
        "template_file": "data/manual/sp_global_pmi.csv",
    },
    {
        "code": "manual_aigroup_industry_idx",
        "title": "Ai Group Australian Industry Index",
        "group": "manual",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0 Neutral",
        "decimals": 1,
        "template_file": "data/manual/ai_group_industry_index.csv",
    },
    {
        "code": "manual_westpac_mi_leading_6m",
        "title": "Westpac-MI Leading Index (6m vs Trend)",
        "group": "manual",
        "overview": False,
        "ref_line": 0.0,
        "ref_label": "0% Trend",
        "decimals": 2,
        "template_file": "data/manual/westpac_mi_leading_index.csv",
    },
    {
        "code": "manual_auction_clearance_capitals",
        "title": "Capital Cities Auction Clearance Rate",
        "group": "manual",
        "overview": False,
        "ref_line": 60.0,
        "ref_label": "60% Balance",
        "decimals": 1,
        "template_file": "data/manual/auction_clearance_rates.csv",
    },
]


def _series_to_pairs(s: pd.Series, decimals: int = 4) -> List[list]:
    s = s.dropna().sort_index()
    return [[dt.strftime("%Y-%m-%d"), round(float(v), decimals)] for dt, v in s.items()]


def _forecast_to_list(forecasts_df: pd.DataFrame, code: str) -> List[dict]:
    sub = forecasts_df[forecasts_df["series_code"] == code].sort_values("forecast_date")
    if sub.empty:
        return []
    return [
        {
            "d": str(r["forecast_date"]),
            "h": int(r["horizon_months"]),
            "p": round(float(r["point_forecast"]), 4),
            "l80": round(float(r["lower_80"]), 4),
            "u80": round(float(r["upper_80"]), 4),
            "l95": round(float(r["lower_95"]), 4),
            "u95": round(float(r["upper_95"]), 4),
            "m": str(r["model_name"]),
        }
        for _, r in sub.iterrows()
    ]


def build_dashboard_payload(
    series_map: Dict[str, pd.Series],
    derived_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    pc_episodes: List[dict],
    prob_diag: dict,
    stats: dict,
) -> dict:
    """Compile compact, rich JSON payload embedded directly into dashboard/index.html."""
    d_valid = derived_df.dropna(subset=["recession_stress_composite"])
    latest_row = d_valid.iloc[-1]
    prev_row = d_valid.iloc[-2] if len(d_valid) > 1 else latest_row
    latest_date = d_valid.index[-1].strftime("%Y-%m-%d")

    sahm_valid = derived_df.dropna(subset=["sahm_indicator"])
    latest_sahm_row = sahm_valid.iloc[-1]
    latest_sahm_date = sahm_valid.index[-1].strftime("%Y-%m-%d")

    # Latest Unemployment 3m MA and 12m trailing min for Sahm breakdown
    u_s = series_map.get("abs_unemployment_rate", pd.Series(dtype=float)).dropna().sort_index()
    u_ma3 = u_s.rolling(3).mean().dropna()
    u_ma3_last = round(float(u_ma3.iloc[-1]), 2) if not u_ma3.empty else None
    u_min12_last = round(float(u_ma3.iloc[-12:].min()), 2) if len(u_ma3) >= 3 else None

    # Latest 8 pillars
    pillars = []
    for p_col, weight in PILLAR_WEIGHTS.items():
        val = latest_row.get(p_col)
        z_val = round(float(val), 2) if pd.notna(val) else 0.0
        pillars.append(
            {
                "key": p_col,
                "label": PILLAR_LABELS[p_col],
                "weight": round(weight * 100, 0),
                "z": z_val,
                "contrib": round(z_val * weight, 3),
            }
        )

    # Hero derived time series (monthly 1976-present)
    hero_series = []
    for dt, r in derived_df.iterrows():
        if pd.isna(r["recession_stress_composite"]) and pd.isna(r["sahm_indicator"]):
            continue
        hero_series.append(
            {
                "d": dt.strftime("%Y-%m-%d"),
                "c": round(float(r["recession_stress_composite"]), 2)
                if pd.notna(r["recession_stress_composite"])
                else None,
                "p": round(float(r["recession_prob_12m"]), 1)
                if pd.notna(r["recession_prob_12m"])
                else None,
                "s": round(float(r["sahm_indicator"]), 3)
                if pd.notna(r["sahm_indicator"])
                else None,
                "us": round(float(r["underutil_sahm"]), 3)
                if pd.notna(r["underutil_sahm"])
                else None,
                "r": str(r["stress_regime"]),
            }
        )

    # Chart payloads
    charts_payload = []
    for cfg in DASHBOARD_CHARTS:
        code = cfg["code"]
        spec = SERIES_CATALOG[code]
        s = series_map.get(code, pd.Series(dtype=float)).dropna().sort_index()
        fc = _forecast_to_list(forecasts_df, code)
        latest_val = round(float(s.iloc[-1]), cfg["decimals"]) if not s.empty else None
        latest_dt = s.index[-1].strftime("%Y-%m-%d") if not s.empty else None
        # Compute 1-year change (12m for M, 4q for Q)
        lag = 12 if spec.frequency == "M" else 4
        yoy_delta = None
        if len(s) > lag:
            yoy_delta = round(float(s.iloc[-1] - s.iloc[-1 - lag]), cfg["decimals"])

        charts_payload.append(
            {
                "code": code,
                "title": cfg["title"],
                "name": spec.name,
                "group": cfg["group"],
                "overview": cfg["overview"],
                "source": spec.source,
                "table": spec.source_table,
                "series_id": spec.source_series_id,
                "frequency": spec.frequency,
                "units": spec.units,
                "note": spec.transform_note,
                "ref_line": cfg.get("ref_line"),
                "ref_label": cfg.get("ref_label", ""),
                "decimals": cfg["decimals"],
                "template_file": cfg.get("template_file"),
                "latest": latest_val,
                "latest_date": latest_dt,
                "yoy_delta": yoy_delta,
                "data": _series_to_pairs(s, max(cfg["decimals"], 3)),
                "forecast": fc,
            }
        )

    # Catalog summary
    catalog_rows = []
    for code, spec in SERIES_CATALOG.items():
        s = series_map.get(code, pd.Series(dtype=float)).dropna().sort_index()
        fc = _forecast_to_list(forecasts_df, code)
        catalog_rows.append(
            {
                "code": code,
                "name": spec.name,
                "source": spec.source,
                "table": spec.source_table,
                "series_id": spec.source_series_id,
                "category": spec.category,
                "freq": spec.frequency,
                "units": spec.units,
                "start": s.index.min().strftime("%Y-%m-%d") if not s.empty else "—",
                "end": s.index.max().strftime("%Y-%m-%d") if not s.empty else "—",
                "n": int(len(s)),
                "latest": round(float(s.iloc[-1]), 3) if not s.empty else None,
                "fc12": round(fc[-1]["p"], 2) if fc else None,
                "note": spec.transform_note,
            }
        )

    # Quick snapshot KPIs
    def _latest(code: str, dec: int = 2):
        s = series_map.get(code, pd.Series(dtype=float)).dropna()
        if s.empty:
            return None, None
        return round(float(s.iloc[-1]), dec), s.index[-1].strftime("%Y-%m-%d")

    cash_v, cash_d = _latest("rba_cash_rate", 2)
    gdp_yoy_v, gdp_yoy_d = _latest("rba_real_gdp_yoy", 1)
    gdppc_qoq_v, gdppc_qoq_d = _latest("abs_gdp_per_capita_qoq_pct", 1)
    gdppc_yoy_v, _ = _latest("rba_real_gdp_per_capita_yoy", 1)
    arr90_v, arr90_d = _latest("apra_arrears_90plus_pct", 2)
    arr30_v, _ = _latest("apra_arrears_30_89d_pct", 2)
    bus_v, bus_d = _latest("rba_business_conditions", 1)
    sent_v, sent_d = _latest("rba_consumer_sentiment", 1)
    u_v, u_d = _latest("abs_unemployment_rate", 2)
    ue_v, _ = _latest("abs_underemployment_rate", 2)

    comp_fc = _forecast_to_list(forecasts_df, "recession_stress_composite")
    sahm_fc = _forecast_to_list(forecasts_df, "sahm_indicator")

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "stats": stats,
        "summary": {
            "as_of": latest_date,
            "composite": round(float(latest_row["recession_stress_composite"]), 1),
            "composite_mom": round(
                float(latest_row["recession_stress_composite"] - prev_row["recession_stress_composite"]),
                1,
            ),
            "composite_fc12": round(comp_fc[-1]["p"], 1) if comp_fc else None,
            "composite_fc12_lo": round(comp_fc[-1]["l80"], 1) if comp_fc else None,
            "composite_fc12_hi": round(comp_fc[-1]["u80"], 1) if comp_fc else None,
            "regime": str(latest_row["stress_regime"]),
            "prob_12m": round(float(latest_row["recession_prob_12m"]), 1),
            "prob_diag": prob_diag,
            "sahm": round(float(latest_sahm_row["sahm_indicator"]), 2),
            "sahm_date": latest_sahm_date,
            "sahm_triggered": bool(latest_sahm_row["sahm_triggered"] == 1),
            "underutil_sahm": round(float(latest_sahm_row["underutil_sahm"]), 2)
            if pd.notna(latest_sahm_row["underutil_sahm"])
            else None,
            "u_ma3": u_ma3_last,
            "u_min12": u_min12_last,
            "unemployment": u_v,
            "unemployment_date": u_d,
            "underemployment": ue_v,
            "cash_rate": cash_v,
            "cash_rate_date": cash_d,
            "gdp_yoy": gdp_yoy_v,
            "gdp_date": gdp_yoy_d,
            "gdppc_qoq": gdppc_qoq_v,
            "gdppc_yoy": gdppc_yoy_v,
            "arrears_90plus": arr90_v,
            "arrears_30_89": arr30_v,
            "arrears_date": arr90_d,
            "business_conditions": bus_v,
            "business_date": bus_d,
            "consumer_sentiment": sent_v,
            "sentiment_date": sent_d,
        },
        "pillars": pillars,
        "recessions": AU_TECHNICAL_RECESSIONS,
        "per_capita_recessions": pc_episodes,
        "hero": hero_series,
        "hero_forecast": comp_fc,
        "sahm_forecast": sahm_fc,
        "charts": charts_payload,
        "catalog": catalog_rows,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Australian Macro &amp; Recession Forecasting Dashboard (1976–Present)</title>
<meta name="description" content="50-year official Australian macroeconomic and recession forecasting dashboard powered directly by RBA, ABS, and APRA statistical releases, featuring an 8-pillar Recession Stress Composite, Sahm Rule trigger, and 12-month statistical fan forecasts." />
<style>
  :root {
    --bg: #F6F5F0;
    --bg-subtle: #ECEAE2;
    --surface: #FFFFFF;
    --surface-hover: #FAF9F5;
    --border: #E0DDD4;
    --border-strong: #C9C4B8;
    --ink: #151B23;
    --ink-muted: #566270;
    --ink-faint: #84909D;
    --cobalt: #1A4E80;
    --cobalt-soft: rgba(26, 78, 128, 0.13);
    --teal: #127B63;
    --teal-soft: rgba(18, 123, 99, 0.14);
    --amber: #C27B16;
    --amber-soft: rgba(194, 123, 22, 0.15);
    --crimson: #C43B2B;
    --crimson-soft: rgba(196, 59, 43, 0.14);
    --recession-fill: rgba(196, 59, 43, 0.10);
    --pc-fill: rgba(194, 123, 22, 0.085);
    --fan-95: rgba(26, 78, 128, 0.11);
    --fan-80: rgba(26, 78, 128, 0.22);
    --grid-line: rgba(21, 27, 35, 0.08);
    --shadow-sm: 0 1px 2px rgba(21, 27, 35, 0.04), 0 1px 4px rgba(21, 27, 35, 0.03);
    --shadow-md: 0 6px 20px rgba(21, 27, 35, 0.08);
    --radius: 10px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --font-serif: "Georgia", "Iowan Old Style", "Times New Roman", serif;
    --font-mono: ui-monospace, "SFMono-Regular", "JetBrains Mono", Menlo, Consolas, monospace;
  }

  [data-theme="dark"] {
    --bg: #0D1218;
    --bg-subtle: #121922;
    --surface: #151D27;
    --surface-hover: #1A2431;
    --border: #243040;
    --border-strong: #34445A;
    --ink: #EDF2F7;
    --ink-muted: #93A3B6;
    --ink-faint: #67778A;
    --cobalt: #5BA4E6;
    --cobalt-soft: rgba(91, 164, 230, 0.16);
    --teal: #30C4A0;
    --teal-soft: rgba(48, 196, 160, 0.15);
    --amber: #E8AB42;
    --amber-soft: rgba(232, 171, 66, 0.16);
    --crimson: #F06553;
    --crimson-soft: rgba(240, 101, 83, 0.16);
    --recession-fill: rgba(240, 101, 83, 0.14);
    --pc-fill: rgba(232, 171, 66, 0.10);
    --fan-95: rgba(91, 164, 230, 0.13);
    --fan-80: rgba(91, 164, 230, 0.25);
    --grid-line: rgba(237, 242, 247, 0.075);
    --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.28);
    --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.45);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  html { scroll-behavior: smooth; }
  body {
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    transition: background-color 0.2s ease, color 0.2s ease;
  }

  .num { font-variant-numeric: tabular-nums; }
  .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

  /* Header & Controls */
  header.topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: color-mix(in srgb, var(--bg) 88%, transparent);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1380px;
    margin: 0 auto;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand h1 {
    font-family: var(--font-serif);
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink);
  }
  .brand-meta {
    font-size: 12px;
    color: var(--ink-muted);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .brand-sep { opacity: 0.4; }

  .controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .seg-group {
    display: inline-flex;
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 2px;
  }
  .seg-btn {
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-size: 12px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 5px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.active {
    background: var(--surface);
    color: var(--ink);
    box-shadow: var(--shadow-sm);
  }

  .toggle-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 10px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-muted);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    user-select: none;
    transition: all 0.15s ease;
  }
  .toggle-chip:hover { border-color: var(--border-strong); color: var(--ink); }
  .toggle-chip.active {
    background: var(--cobalt-soft);
    border-color: var(--cobalt);
    color: var(--cobalt);
    font-weight: 600;
  }
  .chip-swatch {
    width: 8px; height: 8px; border-radius: 2px; display: inline-block;
  }

  .theme-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 11px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .theme-btn:hover { background: var(--surface-hover); border-color: var(--border-strong); }

  /* Layout */
  main {
    max-width: 1380px;
    margin: 0 auto;
    padding: 22px 24px 64px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    padding: 18px 20px;
    transition: border-color 0.15s ease, background-color 0.2s ease;
  }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 1080px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 600px) { .kpi-grid { grid-template-columns: 1fr; } }

  .kpi-card {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
  }
  .kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .kpi-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
  }
  .badge {
    display: inline-flex;
    align-items: center;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 4px;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }
  .badge-low { background: var(--teal-soft); color: var(--teal); }
  .badge-mod { background: var(--cobalt-soft); color: var(--cobalt); }
  .badge-elev { background: var(--amber-soft); color: var(--amber); }
  .badge-high { background: var(--crimson-soft); color: var(--crimson); }
  .badge-neutral { background: var(--bg-subtle); color: var(--ink-muted); }

  .kpi-main {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }
  .kpi-val {
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.1;
  }
  .kpi-sub {
    font-size: 12px;
    color: var(--ink-muted);
  }
  .kpi-foot {
    font-size: 12px;
    color: var(--ink-muted);
    padding-top: 8px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }

  .gauge-wrap {
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .mini-stat-list {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 14px;
  }
  .mini-stat-item {
    display: flex;
    flex-direction: column;
  }
  .mini-stat-k { font-size: 11px; color: var(--ink-muted); }
  .mini-stat-v { font-size: 15px; font-weight: 700; }

  /* Section Titles */
  .section-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }
  .section-title {
    font-family: var(--font-serif);
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .section-subtitle {
    font-size: 12px;
    color: var(--ink-muted);
    margin-top: 2px;
  }
  .legend-row {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 11.5px;
    color: var(--ink-muted);
    flex-wrap: wrap;
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .legend-line {
    width: 14px; height: 2.5px; border-radius: 2px; display: inline-block;
  }
  .legend-dash {
    width: 14px; height: 0; border-top: 2px dashed var(--cobalt); display: inline-block;
  }
  .legend-box {
    width: 11px; height: 9px; border-radius: 2px; display: inline-block;
  }

  /* Two-Column Diagnostic Row */
  .diag-grid {
    display: grid;
    grid-template-columns: 1.05fr 1.35fr;
    gap: 16px;
  }
  @media (max-width: 960px) { .diag-grid { grid-template-columns: 1fr; } }

  /* Stress Test Simulator */
  .sim-grid {
    display: grid;
    grid-template-columns: 2fr 1fr;
    gap: 20px;
    align-items: center;
  }
  @media (max-width: 900px) { .sim-grid { grid-template-columns: 1fr; } }
  .sliders-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px 22px;
  }
  @media (max-width: 600px) { .sliders-grid { grid-template-columns: 1fr; } }
  .slider-row label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 5px;
  }
  .slider-row input[type="range"] {
    width: 100%;
    accent-color: var(--cobalt);
    cursor: pointer;
  }
  .sim-output {
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .sim-out-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12.5px;
  }

  /* Tabs & Indicator Grid */
  .tabs-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
    margin-bottom: 16px;
  }
  .tab-list {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .tab-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--ink-muted);
    font-size: 12.5px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { background: var(--bg-subtle); color: var(--ink); }
  .tab-btn.active {
    background: var(--ink);
    color: var(--bg);
  }

  .chart-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 1120px) { .chart-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 680px) { .chart-grid { grid-template-columns: 1fr; } }

  .chart-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 15px 16px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    cursor: pointer;
    transition: transform 0.14s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .chart-card:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
  }
  .chart-card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
  }
  .chart-card-title {
    font-size: 13.5px;
    font-weight: 700;
    line-height: 1.25;
  }
  .chart-card-meta {
    font-size: 11px;
    color: var(--ink-muted);
    margin-top: 2px;
  }
  .chart-card-valbox {
    text-align: right;
    flex-shrink: 0;
  }
  .chart-card-val {
    font-size: 18px;
    font-weight: 700;
    line-height: 1.15;
  }
  .chart-card-sub {
    font-size: 11px;
    color: var(--ink-muted);
  }
  .chart-card-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: var(--ink-muted);
    padding-top: 6px;
    border-top: 1px solid var(--border);
  }

  .template-box {
    background: var(--bg-subtle);
    border: 1px dashed var(--border-strong);
    border-radius: 7px;
    padding: 18px 14px;
    font-size: 12px;
    color: var(--ink-muted);
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-height: 145px;
    justify-content: center;
  }
  .template-box code {
    font-family: var(--font-mono);
    font-size: 11px;
    background: var(--surface);
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid var(--border);
    color: var(--ink);
  }

  /* SVG styling */
  .svg-wrap {
    position: relative;
    width: 100%;
  }
  svg.chart-svg {
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
  }
  .axis-text {
    font-size: 10.5px;
    fill: var(--ink-faint);
    font-family: var(--font-sans);
    font-variant-numeric: tabular-nums;
  }
  .ref-label {
    font-size: 10px;
    fill: var(--ink-muted);
    font-weight: 600;
  }

  /* Floating Tooltip */
  #tooltip {
    position: fixed;
    pointer-events: none;
    z-index: 100;
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    box-shadow: var(--shadow-md);
    padding: 9px 12px;
    font-size: 12px;
    min-width: 185px;
    max-width: 280px;
    display: none;
  }
  .tt-date {
    font-weight: 700;
    font-size: 11.5px;
    color: var(--ink-muted);
    margin-bottom: 4px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 3px;
  }
  .tt-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    margin-top: 2px;
  }
  .tt-k { color: var(--ink-muted); }
  .tt-v { font-weight: 700; }

  /* Modal Inspector */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(10, 15, 22, 0.62);
    backdrop-filter: blur(4px);
    z-index: 80;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-panel {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    box-shadow: var(--shadow-md);
    width: 100%;
    max-width: 980px;
    max-height: 90vh;
    overflow-y: auto;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .modal-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }
  .close-btn {
    border: 1px solid var(--border);
    background: var(--bg-subtle);
    color: var(--ink);
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .close-btn:hover { background: var(--surface-hover); }

  /* Tables */
  .table-controls {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }
  .search-input {
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 12.5px;
    min-width: 260px;
  }
  .search-input:focus { outline: 2px solid var(--cobalt); border-color: transparent; }

  .table-scroll {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  table.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  table.data-table th {
    text-align: left;
    padding: 9px 11px;
    background: var(--bg-subtle);
    color: var(--ink-muted);
    font-weight: 700;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  table.data-table td {
    padding: 8px 11px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  table.data-table tr:last-child td { border-bottom: none; }
  table.data-table tbody tr:hover { background: var(--surface-hover); }

  footer.page-foot {
    border-top: 1px solid var(--border);
    padding-top: 18px;
    font-size: 12px;
    color: var(--ink-muted);
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 20px;
  }
  @media (max-width: 820px) { footer.page-foot { grid-template-columns: 1fr; } }
  .method-list {
    margin-top: 6px;
    padding-left: 18px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .dl-links {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
  }
  .dl-pill {
    display: inline-flex;
    align-items: center;
    padding: 5px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--cobalt);
    text-decoration: none;
    font-size: 11.5px;
    font-weight: 600;
  }
  .dl-pill:hover { border-color: var(--cobalt); background: var(--cobalt-soft); }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <h1>Australian Macro &amp; Recession Monitor</h1>
      <div class="brand-meta">
        <span>RBA &middot; ABS &middot; APRA</span>
        <span class="brand-sep">|</span>
        <span id="meta-span">1976&ndash;Present</span>
        <span class="brand-sep">|</span>
        <span id="meta-updated">Updated —</span>
      </div>
    </div>
    <div class="controls">
      <div class="seg-group" id="horizon-group" role="group" aria-label="Time horizon">
        <button class="seg-btn" data-years="5">5Y</button>
        <button class="seg-btn" data-years="10">10Y</button>
        <button class="seg-btn" data-years="20">20Y</button>
        <button class="seg-btn" data-years="35">35Y</button>
        <button class="seg-btn active" data-years="55">50Y</button>
      </div>
      <button class="toggle-chip active" id="btn-forecast" type="button">
        <span class="chip-swatch" style="background:var(--cobalt)"></span>12M Forecast
      </button>
      <button class="toggle-chip active" id="btn-recessions" type="button">
        <span class="chip-swatch" style="background:var(--crimson)"></span>Recessions
      </button>
      <button class="toggle-chip" id="btn-percapita" type="button">
        <span class="chip-swatch" style="background:var(--amber)"></span>Per-Capita
      </button>
      <button class="theme-btn" id="btn-theme" type="button" aria-label="Toggle light or dark mode">
        <span id="theme-icon">&#9790;</span><span id="theme-label">Dark</span>
      </button>
    </div>
  </div>
</header>

<main>
  <!-- 1. Executive Risk KPI Strip -->
  <section class="kpi-grid" aria-label="Headline macro risk indicators">
    <article class="card kpi-card" id="kpi-composite"></article>
    <article class="card kpi-card" id="kpi-sahm"></article>
    <article class="card kpi-card" id="kpi-prob"></article>
    <article class="card kpi-card" id="kpi-pulse"></article>
  </section>

  <!-- 2. Main Hero Interactive SVG Chart -->
  <section class="card">
    <div class="section-head">
      <div>
        <h2 class="section-title">Recession Stress Composite &amp; 12-Month Statistical Forecast</h2>
        <p class="section-subtitle">8-pillar robust z-score composite (0–100) spanning 50 years of official RBA, ABS &amp; APRA data with ETS/AR(2) ensemble fan intervals</p>
      </div>
      <div class="legend-row">
        <span class="legend-item"><span class="legend-line" style="background:var(--ink)"></span>Composite (0–100)</span>
        <span class="legend-item"><span class="legend-dash"></span>12M Forecast</span>
        <span class="legend-item"><span class="legend-box" style="background:var(--fan-80)"></span>80% / 95% Fan</span>
        <span class="legend-item"><span class="legend-box" style="background:var(--recession-fill);border:1px solid var(--crimson)"></span>Official Recession</span>
      </div>
    </div>
    <div class="svg-wrap" id="hero-chart"></div>
  </section>

  <!-- 3. Diagnostic Row: Pillar Breakdown + Sahm Rule Panel -->
  <section class="diag-grid">
    <article class="card">
      <div class="section-head">
        <div>
          <h2 class="section-title">8-Pillar Stress Decomposition</h2>
          <p class="section-subtitle">Current standardized z-scores (&sigma;): positive = recessionary stress, negative = resilience buffer</p>
        </div>
      </div>
      <div class="svg-wrap" id="pillars-chart"></div>
    </article>

    <article class="card">
      <div class="section-head">
        <div>
          <h2 class="section-title" id="sahm-panel-title">Australian Sahm Rule Recession Trigger</h2>
          <p class="section-subtitle" id="sahm-panel-sub">3-month MA unemployment rate minus trailing 12-month low (&ge; +0.50 pp signals recession onset)</p>
        </div>
        <div class="seg-group" id="sahm-mode-group">
          <button class="seg-btn active" data-mode="sahm">Sahm Trigger</button>
          <button class="seg-btn" data-mode="slack">U-Rate &amp; Underemp</button>
        </div>
      </div>
      <div class="svg-wrap" id="sahm-chart"></div>
    </article>
  </section>

  <!-- 4. Interactive Macro Scenario Stress-Test -->
  <section class="card">
    <div class="section-head">
      <div>
        <h2 class="section-title">Interactive 12-Month Macro Scenario Stress Test</h2>
        <p class="section-subtitle">Apply live shocks relative to current readings to simulate shifts in the Recession Stress Composite &amp; 12-month downturn probability</p>
      </div>
      <button class="close-btn" id="btn-sim-reset" type="button">Reset Baseline</button>
    </div>
    <div class="sim-grid">
      <div class="sliders-grid">
        <div class="slider-row">
          <label for="sim-cash"><span>RBA Cash Rate Shock</span><span class="mono" id="sim-cash-val">0 bps</span></label>
          <input id="sim-cash" type="range" min="-150" max="150" step="25" value="0" />
        </div>
        <div class="slider-row">
          <label for="sim-unemp"><span>Unemployment Rate Shock</span><span class="mono" id="sim-unemp-val">0.00 pp</span></label>
          <input id="sim-unemp" type="range" min="-1.0" max="2.0" step="0.1" value="0" />
        </div>
        <div class="slider-row">
          <label for="sim-comm"><span>RBA Commodity Prices Shock</span><span class="mono" id="sim-comm-val">0%</span></label>
          <input id="sim-comm" type="range" min="-30" max="30" step="5" value="0" />
        </div>
        <div class="slider-row">
          <label for="sim-dwell"><span>Dwelling Approvals Shock</span><span class="mono" id="sim-dwell-val">0%</span></label>
          <input id="sim-dwell" type="range" min="-30" max="30" step="5" value="0" />
        </div>
      </div>
      <div class="sim-output" id="sim-output"></div>
    </div>
  </section>

  <!-- 5. Categorized Interactive SVG Macro Charts -->
  <section>
    <div class="tabs-bar">
      <div class="tab-list" id="cat-tabs" role="tablist">
        <button class="tab-btn active" data-cat="overview">Key Overview</button>
        <button class="tab-btn" data-cat="growth">Growth &amp; Activity</button>
        <button class="tab-btn" data-cat="labour">Labour Market</button>
        <button class="tab-btn" data-cat="rates_credit">Rates &amp; Credit</button>
        <button class="tab-btn" data-cat="housing">Housing &amp; APRA Arrears</button>
        <button class="tab-btn" data-cat="external">External &amp; Sentiment</button>
        <button class="tab-btn" data-cat="manual">Manual Leading Templates</button>
      </div>
      <span class="section-subtitle">Click any chart for full-screen inspector &amp; 12-month forecast table</span>
    </div>
    <div class="chart-grid" id="chart-grid"></div>
  </section>

  <!-- 6. Searchable Data Catalog -->
  <section class="card">
    <div class="table-controls">
      <div>
        <h2 class="section-title">Official Series Catalog &amp; 12-Month Forecasts</h2>
        <p class="section-subtitle" id="catalog-summary">All ingested RBA, ABS, APRA &amp; manual template series stored in data/au_macro.db</p>
      </div>
      <input type="search" id="catalog-search" class="search-input" placeholder="Filter by agency, table, series ID, or name..." />
    </div>
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Series</th>
            <th>Agency &amp; Table</th>
            <th>Series ID</th>
            <th>Freq</th>
            <th>Span</th>
            <th>Obs</th>
            <th>Latest</th>
            <th>12M Forecast</th>
          </tr>
        </thead>
        <tbody id="catalog-tbody"></tbody>
      </table>
    </div>
  </section>

  <!-- Footer & Methodology -->
  <footer class="page-foot">
    <div>
      <strong>Methodology &amp; Official Data Splices</strong>
      <ul class="method-list">
        <li><strong>RBA F11 FX Splice (1976–present):</strong> Historical <code>f11hist-1969-2009.xls</code> spliced seamlessly onto current <code>f11-data.csv</code> (2010–present) on <code>FXRUSD</code> &amp; <code>FXRTWI</code>.</li>
        <li><strong>RBA D1 Credit Splice (1977–present):</strong> <code>DGFACNF12</code> &amp; <code>DGFACBNF12</code> (ex-financial businesses, Apr 2004–present) spliced onto legacy <code>DGFAC12</code> &amp; <code>DGFACB12</code> (1977–2004) to eliminate the Jul 2019 reporting break.</li>
        <li><strong>APRA Tab 1b Mortgage Arrears:</strong> Non-performing loans (90+ days &amp; impaired) and 30–89 day arrears normalized by total residential credit outstanding (Level 2 ADIs).</li>
        <li><strong>Forecasting Engine:</strong> Damped-trend Holt Exponential Smoothing <code>ETS(A,Ad,N)</code> blended with stationary <code>AR(2)</code> ensembles and empirically calibrated multi-step 80%/95% fan bands.</li>
      </ul>
    </div>
    <div>
      <strong>Data Artifacts &amp; Automation</strong>
      <p style="margin-top:6px">Auto-updated weekly via GitHub Actions directly from official RBA, ABS, and APRA endpoints and published to GitHub Pages. Manual leading indicator templates live in <code>data/manual/</code>.</p>
      <div class="dl-links">
        <a class="dl-pill" href="data/au_macro_tidy.csv" download>Tidy CSV</a>
        <a class="dl-pill" href="data/au_macro_wide_monthly.csv" download>Wide Monthly CSV</a>
        <a class="dl-pill" href="data/au_macro_wide_quarterly.csv" download>Wide Quarterly CSV</a>
        <a class="dl-pill" href="data/au_macro_forecasts.csv" download>Forecasts CSV</a>
        <a class="dl-pill" href="data/series_catalog.csv" download>Series Catalog CSV</a>
      </div>
    </div>
  </footer>
</main>

<!-- Floating Tooltip -->
<div id="tooltip" role="tooltip"></div>

<!-- Full-Screen Chart Inspector Modal -->
<div class="modal-backdrop" id="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="modal-title">
  <div class="modal-panel">
    <div class="modal-head">
      <div>
        <h2 class="section-title" id="modal-title">Series Inspector</h2>
        <p class="section-subtitle" id="modal-sub"></p>
      </div>
      <button class="close-btn" id="modal-close" type="button">Close &times;</button>
    </div>
    <div class="svg-wrap" id="modal-chart"></div>
    <div id="modal-meta" class="section-subtitle"></div>
    <div id="modal-fc-wrap"></div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

const STATE = {
  years: 55,
  showForecast: true,
  showRecessions: true,
  showPerCapita: false,
  sahmMode: 'sahm',
  category: 'overview',
  theme: 'light',
  modalCode: null,
};

// --- Theme Management ---
function applyTheme(t) {
  STATE.theme = t;
  document.documentElement.setAttribute('data-theme', t);
  document.getElementById('theme-icon').innerHTML = t === 'dark' ? '&#9728;' : '&#9790;';
  document.getElementById('theme-label').textContent = t === 'dark' ? 'Light' : 'Dark';
  try { localStorage.setItem('au_macro_theme', t); } catch (e) {}
}

(function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem('au_macro_theme'); } catch (e) {}
  if (saved === 'dark' || saved === 'light') {
    applyTheme(saved);
  } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    applyTheme('dark');
  } else {
    applyTheme('light');
  }
})();

// --- Formatting & Date Helpers ---
function parseDate(s) {
  const [y, m, d] = s.split('-').map(Number);
  return Date.UTC(y, m - 1, d || 1);
}
function fmtDateShort(s) {
  if (!s) return '—';
  const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const [y, m] = s.split('-').map(Number);
  return `${months[(m || 1) - 1]} ${y}`;
}
function fmtNum(v, dec = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return Number(v).toLocaleString('en-AU', { minimumFractionDigits: dec, maximumFractionDigits: dec });
}
function regimeBadgeClass(score) {
  if (score >= 70) return 'badge-high';
  if (score >= 52) return 'badge-elev';
  if (score >= 35) return 'badge-mod';
  return 'badge-low';
}
function regimeColorVar(score) {
  if (score >= 70) return 'var(--crimson)';
  if (score >= 52) return 'var(--amber)';
  if (score >= 35) return 'var(--cobalt)';
  return 'var(--teal)';
}
function cutoffTimestamp() {
  const maxT = parseDate(DATA.summary.as_of);
  if (STATE.years >= 50) return parseDate('1976-01-01');
  const d = new Date(maxT);
  d.setUTCFullYear(d.getUTCFullYear() - STATE.years);
  return d.getTime();
}

// --- Tooltip ---
const tooltipEl = document.getElementById('tooltip');
function showTooltip(evt, html) {
  tooltipEl.innerHTML = html;
  tooltipEl.style.display = 'block';
  const pad = 14;
  const w = tooltipEl.offsetWidth || 200;
  const h = tooltipEl.offsetHeight || 90;
  let x = evt.clientX + pad;
  let y = evt.clientY - h / 2;
  if (x + w > window.innerWidth - 10) x = evt.clientX - w - pad;
  if (y < 10) y = 10;
  if (y + h > window.innerHeight - 10) y = window.innerHeight - h - 10;
  tooltipEl.style.left = x + 'px';
  tooltipEl.style.top = y + 'px';
}
function hideTooltip() {
  tooltipEl.style.display = 'none';
}

// --- KPI Command Strip ---
function renderKPIs() {
  const s = DATA.summary;
  document.getElementById('meta-updated').textContent = `Updated ${DATA.generated_at}`;
  document.getElementById('meta-span').textContent = `1976–${s.as_of.slice(0,4)} (${DATA.stats.observation_count.toLocaleString()} obs)`;

  // 1. Composite Gauge Card
  const score = s.composite;
  const angle = -90 + (score / 100) * 180;
  const rad = (deg) => (deg - 90) * Math.PI / 180;
  const arcPath = (startPct, endPct) => {
    const a1 = -90 + startPct * 1.8, a2 = -90 + endPct * 1.8;
    const r = 42, cx = 54, cy = 50;
    const x1 = cx + r * Math.cos(rad(a1)), y1 = cy + r * Math.sin(rad(a1));
    const x2 = cx + r * Math.cos(rad(a2)), y2 = cy + r * Math.sin(rad(a2));
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  };
  const nx = 54 + 34 * Math.cos(rad(angle)), ny = 50 + 34 * Math.sin(rad(angle));
  const momSign = s.composite_mom >= 0 ? '+' : '';

  document.getElementById('kpi-composite').innerHTML = `
    <div class="kpi-head">
      <span class="kpi-label">Recession Stress Composite</span>
      <span class="badge ${regimeBadgeClass(score)}">${s.regime}</span>
    </div>
    <div class="gauge-wrap">
      <svg width="108" height="62" viewBox="0 0 108 62" aria-label="Stress gauge ${score} of 100">
        <path d="${arcPath(0, 35)}" fill="none" stroke="var(--teal)" stroke-width="8" stroke-linecap="butt" opacity="0.85"/>
        <path d="${arcPath(35, 52)}" fill="none" stroke="var(--cobalt)" stroke-width="8" opacity="0.85"/>
        <path d="${arcPath(52, 70)}" fill="none" stroke="var(--amber)" stroke-width="8" opacity="0.9"/>
        <path d="${arcPath(70, 100)}" fill="none" stroke="var(--crimson)" stroke-width="8" opacity="0.9"/>
        <line x1="54" y1="50" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" stroke="var(--ink)" stroke-width="2.4" stroke-linecap="round"/>
        <circle cx="54" cy="50" r="4" fill="var(--ink)"/>
      </svg>
      <div>
        <div class="kpi-val num" style="color:${regimeColorVar(score)}">${fmtNum(score, 1)}<span style="font-size:15px;color:var(--ink-muted);font-weight:500"> / 100</span></div>
        <div class="kpi-sub num">${momSign}${fmtNum(s.composite_mom, 1)} MoM &middot; ${fmtDateShort(s.as_of)}</div>
      </div>
    </div>
    <div class="kpi-foot num">
      <span>12M Forecast: <strong>${fmtNum(s.composite_fc12, 1)}</strong></span>
      <span>80% CI: [${fmtNum(s.composite_fc12_lo, 1)}, ${fmtNum(s.composite_fc12_hi, 1)}]</span>
    </div>
  `;

  // 2. Sahm Rule Trigger Card
  const sahmPct = Math.min(100, Math.max(0, (s.sahm / 1.0) * 100));
  const sahmBadge = s.sahm_triggered
    ? '<span class="badge badge-high">TRIGGERED &ge; 0.50 pp</span>'
    : (s.sahm >= 0.35 ? '<span class="badge badge-elev">WATCH &ge; 0.35 pp</span>' : '<span class="badge badge-low">BELOW TRIGGER</span>');
  const sahmColor = s.sahm_triggered ? 'var(--crimson)' : (s.sahm >= 0.35 ? 'var(--amber)' : 'var(--teal)');

  document.getElementById('kpi-sahm').innerHTML = `
    <div class="kpi-head">
      <span class="kpi-label">Sahm Rule Trigger (AU)</span>
      ${sahmBadge}
    </div>
    <div>
      <div class="kpi-main">
        <span class="kpi-val num" style="color:${sahmColor}">+${fmtNum(s.sahm, 2)}<span style="font-size:16px"> pp</span></span>
        <span class="kpi-sub">${fmtDateShort(s.sahm_date)}</span>
      </div>
      <svg width="100%" height="26" viewBox="0 0 240 26" style="margin-top:6px">
        <rect x="0" y="9" width="240" height="8" rx="4" fill="var(--bg-subtle)"/>
        <rect x="0" y="9" width="${(sahmPct * 2.4).toFixed(1)}" height="8" rx="4" fill="${sahmColor}"/>
        <line x1="120" y1="3" x2="120" y2="23" stroke="var(--crimson)" stroke-width="1.8" stroke-dasharray="3,2"/>
        <text x="124" y="25" class="axis-text" style="fill:var(--crimson);font-weight:700;font-size:9.5px">0.50pp trigger</text>
      </svg>
    </div>
    <div class="kpi-foot num">
      <span>3m MA: <strong>${fmtNum(s.u_ma3, 2)}%</strong> vs 12m low ${fmtNum(s.u_min12, 2)}%</span>
      <span>Underutil Sahm: <strong>+${fmtNum(s.underutil_sahm, 2)}</strong></span>
    </div>
  `;

  // 3. 12-Month Recession Probability & GDP
  const pColor = s.prob_12m >= 50 ? 'var(--crimson)' : (s.prob_12m >= 35 ? 'var(--amber)' : 'var(--teal)');
  const pBadge = s.prob_12m >= 50 ? 'badge-high' : (s.prob_12m >= 35 ? 'badge-elev' : 'badge-low');
  document.getElementById('kpi-prob').innerHTML = `
    <div class="kpi-head">
      <span class="kpi-label">12M Downturn Probability</span>
      <span class="badge ${pBadge}">AUC ${s.prob_diag.roc_auc}</span>
    </div>
    <div>
      <div class="kpi-main">
        <span class="kpi-val num" style="color:${pColor}">${fmtNum(s.prob_12m, 1)}%</span>
        <span class="kpi-sub">Tech. or Per-Capita</span>
      </div>
      <div class="kpi-sub" style="margin-top:5px">
        Real GDP YoY: <strong class="num">${fmtNum(s.gdp_yoy, 1)}%</strong> &middot; Per-Capita QoQ: <strong class="num">${fmtNum(s.gdppc_qoq, 1)}%</strong> (${fmtDateShort(s.gdp_date)})
      </div>
    </div>
    <div class="kpi-foot num">
      <span>Per-Capita YoY: <strong>${fmtNum(s.gdppc_yoy, 1)}%</strong></span>
      <span>Brier: ${s.prob_diag.brier_score}</span>
    </div>
  `;

  // 4. Live Macro & Banking Stress Snapshot
  document.getElementById('kpi-pulse').innerHTML = `
    <div class="kpi-head">
      <span class="kpi-label">Monetary &amp; Credit Pulse</span>
      <span class="badge badge-neutral">Official Latest</span>
    </div>
    <div class="mini-stat-list num">
      <div class="mini-stat-item">
        <span class="mini-stat-k">RBA Cash Rate (${fmtDateShort(s.cash_rate_date)})</span>
        <span class="mini-stat-v">${fmtNum(s.cash_rate, 2)}%</span>
      </div>
      <div class="mini-stat-item">
        <span class="mini-stat-k">Unemployment (${fmtDateShort(s.unemployment_date)})</span>
        <span class="mini-stat-v">${fmtNum(s.unemployment, 2)}%</span>
      </div>
      <div class="mini-stat-item">
        <span class="mini-stat-k">APRA 90+ / 30–89d (${fmtDateShort(s.arrears_date)})</span>
        <span class="mini-stat-v">${fmtNum(s.arrears_90plus, 2)}% <span style="font-size:11px;font-weight:500;color:var(--ink-muted)">/ ${fmtNum(s.arrears_30_89, 2)}%</span></span>
      </div>
      <div class="mini-stat-item">
        <span class="mini-stat-k">NAB Cond. / Sentiment</span>
        <span class="mini-stat-v" style="color:${s.business_conditions < 0 ? 'var(--crimson)' : 'var(--ink)'}">${fmtNum(s.business_conditions, 0)} <span style="font-size:11px;font-weight:500;color:var(--ink-muted)">/ ${fmtNum(s.consumer_sentiment, 1)}</span></span>
      </div>
    </div>
    <div class="kpi-foot">
      <span>${DATA.stats.series_populated} live series</span>
      <span>+ 4 manual templates</span>
    </div>
  `;
}

// --- Generic Interactive SVG Line + Fan Chart Engine ---
function renderSVGLineChart(container, opts) {
  const W = opts.width || 420;
  const H = opts.height || 190;
  const pad = opts.pad || { top: 14, right: 16, bottom: 26, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const cut = cutoffTimestamp();
  const seriesList = opts.series.map(s => ({
    ...s,
    pts: s.data
      .map(p => ({ d: p[0], t: parseDate(p[0]), v: p[1], extra: p[2] }))
      .filter(p => p.v !== null && p.v !== undefined && p.t >= cut)
  }));

  const fc = (STATE.showForecast && opts.forecast && opts.forecast.length) ? opts.forecast.map(f => ({
    ...f,
    t: parseDate(f.d)
  })) : [];

  const allPts = seriesList.flatMap(s => s.pts);
  if (!allPts.length) {
    container.innerHTML = `<div class="template-box">No observations in selected window.</div>`;
    return;
  }

  let minT = Math.min(...allPts.map(p => p.t));
  let maxT = Math.max(...allPts.map(p => p.t), ...(fc.length ? fc.map(f => f.t) : [0]));
  if (maxT <= minT) maxT = minT + 86400000 * 365;

  let yVals = allPts.map(p => p.v);
  if (fc.length) {
    fc.forEach(f => { yVals.push(f.l95, f.u95, f.p); });
  }
  if (opts.refLine !== null && opts.refLine !== undefined) yVals.push(opts.refLine);
  if (opts.yMin !== undefined) yVals.push(opts.yMin);
  if (opts.yMax !== undefined) yVals.push(opts.yMax);

  let minY = opts.yMin !== undefined ? opts.yMin : Math.min(...yVals);
  let maxY = opts.yMax !== undefined ? opts.yMax : Math.max(...yVals);
  if (maxY === minY) { minY -= 1; maxY += 1; }
  const yPad = (opts.yMin !== undefined && opts.yMax !== undefined) ? 0 : (maxY - minY) * 0.08;
  minY -= yPad;
  maxY += yPad;

  const xScale = t => pad.left + ((t - minT) / (maxT - minT)) * plotW;
  const yScale = v => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

  let svgParts = [];

  // Recession & Per-Capita Bands
  const drawBands = (bands, fill, labelTop) => {
    bands.forEach(b => {
      const sT = Math.max(minT, parseDate(b.start));
      const eT = Math.min(maxT, parseDate(b.end));
      if (eT <= sT) return;
      const x1 = xScale(sT), x2 = Math.max(x1 + 2.5, xScale(eT));
      svgParts.push(`<rect x="${x1.toFixed(1)}" y="${pad.top}" width="${(x2 - x1).toFixed(1)}" height="${plotH}" fill="${fill}"/>`);
      if (labelTop && (x2 - x1) > 10) {
        const yr = b.start.slice(2, 4) + (b.start.slice(0,4) !== b.end.slice(0,4) ? '–' + b.end.slice(2,4) : '');
        svgParts.push(`<text x="${((x1 + x2)/2).toFixed(1)}" y="${pad.top + 10}" text-anchor="middle" class="axis-text" style="font-size:9px;fill:var(--crimson);opacity:0.85">${yr}</text>`);
      }
    });
  };
  if (STATE.showPerCapita) drawBands(DATA.per_capita_recessions, 'var(--pc-fill)', false);
  if (STATE.showRecessions) drawBands(DATA.recessions, 'var(--recession-fill)', !!opts.labelRecessions);

  // Horizontal Gridlines & Y Ticks
  const yTicks = opts.yTicks || 4;
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + (i / yTicks) * (maxY - minY);
    const y = yScale(val);
    svgParts.push(`<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="var(--grid-line)" stroke-width="1"/>`);
    const dec = opts.axisDecimals !== undefined ? opts.axisDecimals : (Math.abs(maxY - minY) < 3 ? 1 : 0);
    svgParts.push(`<text x="${pad.left - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="axis-text">${fmtNum(val, dec)}</text>`);
  }

  // Regime Threshold Bands (for Hero Composite)
  if (opts.hLines) {
    opts.hLines.forEach(hl => {
      if (hl.v >= minY && hl.v <= maxY) {
        const y = yScale(hl.v);
        svgParts.push(`<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${hl.color}" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.7"/>`);
        if (hl.label) {
          svgParts.push(`<text x="${W - pad.right - 3}" y="${(y - 3).toFixed(1)}" text-anchor="end" class="ref-label" style="fill:${hl.color}">${hl.label}</text>`);
        }
      }
    });
  }

  // Single Reference Line
  if (opts.refLine !== null && opts.refLine !== undefined && opts.refLine >= minY && opts.refLine <= maxY) {
    const ry = yScale(opts.refLine);
    svgParts.push(`<line x1="${pad.left}" y1="${ry.toFixed(1)}" x2="${W - pad.right}" y2="${ry.toFixed(1)}" stroke="${opts.refColor || 'var(--ink-faint)'}" stroke-width="1.15" stroke-dasharray="4,3"/>`);
    if (opts.refLabel) {
      svgParts.push(`<text x="${W - pad.right - 2}" y="${(ry - 3.5).toFixed(1)}" text-anchor="end" class="ref-label" style="fill:${opts.refColor || 'var(--ink-muted)'}">${opts.refLabel}</text>`);
    }
  }

  // X Axis Year Ticks
  const minYr = new Date(minT).getUTCFullYear();
  const maxYr = new Date(maxT).getUTCFullYear();
  const yrSpan = Math.max(1, maxYr - minYr);
  const stepYr = yrSpan > 35 ? 10 : (yrSpan > 16 ? 5 : (yrSpan > 8 ? 2 : 1));
  const firstTickYr = Math.ceil(minYr / stepYr) * stepYr;
  for (let yr = firstTickYr; yr <= maxYr; yr += stepYr) {
    const t = Date.UTC(yr, 0, 1);
    if (t < minT || t > maxT) continue;
    const x = xScale(t);
    svgParts.push(`<line x1="${x.toFixed(1)}" y1="${pad.top + plotH}" x2="${x.toFixed(1)}" y2="${pad.top + plotH + 4}" stroke="var(--border-strong)" stroke-width="1"/>`);
    svgParts.push(`<text x="${x.toFixed(1)}" y="${H - 7}" text-anchor="middle" class="axis-text">${yr}</text>`);
  }

  // Forecast Fan Polygons & Dashed Line
  const primaryPts = seriesList[0].pts;
  if (fc.length && primaryPts.length) {
    const anchor = primaryPts[primaryPts.length - 1];
    const fanPts = [{ t: anchor.t, p: anchor.v, l80: anchor.v, u80: anchor.v, l95: anchor.v, u95: anchor.v }, ...fc];

    const poly = (loKey, hiKey) => {
      const top = fanPts.map(f => `${xScale(f.t).toFixed(1)},${yScale(f[hiKey]).toFixed(1)}`);
      const bot = [...fanPts].reverse().map(f => `${xScale(f.t).toFixed(1)},${yScale(f[loKey]).toFixed(1)}`);
      return top.concat(bot).join(' ');
    };
    svgParts.push(`<polygon points="${poly('l95', 'u95')}" fill="var(--fan-95)"/>`);
    svgParts.push(`<polygon points="${poly('l80', 'u80')}" fill="var(--fan-80)"/>`);

    const fcPath = fanPts.map((f, i) => `${i === 0 ? 'M' : 'L'}${xScale(f.t).toFixed(1)},${yScale(f.p).toFixed(1)}`).join(' ');
    svgParts.push(`<path d="${fcPath}" fill="none" stroke="var(--cobalt)" stroke-width="${opts.strokeWidth || 2}" stroke-dasharray="4,3" stroke-linecap="round"/>`);

    // Forecast start divider
    const ax = xScale(anchor.t);
    svgParts.push(`<line x1="${ax.toFixed(1)}" y1="${pad.top}" x2="${ax.toFixed(1)}" y2="${pad.top + plotH}" stroke="var(--cobalt)" stroke-width="1" stroke-dasharray="2,3" opacity="0.5"/>`);
  }

  // Optional Area under Primary Series
  if (opts.fillArea && primaryPts.length > 1) {
    const baseY = yScale(Math.max(minY, opts.areaBase !== undefined ? opts.areaBase : minY));
    const lineD = primaryPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xScale(p.t).toFixed(1)},${yScale(p.v).toFixed(1)}`).join(' ');
    const areaD = `${lineD} L${xScale(primaryPts[primaryPts.length - 1].t).toFixed(1)},${baseY.toFixed(1)} L${xScale(primaryPts[0].t).toFixed(1)},${baseY.toFixed(1)} Z`;
    svgParts.push(`<path d="${areaD}" fill="${opts.fillArea}" opacity="0.14"/>`);
  }

  // Data Lines
  seriesList.forEach((s, idx) => {
    if (!s.pts.length) return;
    const dStr = s.pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xScale(p.t).toFixed(1)},${yScale(p.v).toFixed(1)}`).join(' ');
    svgParts.push(`<path d="${dStr}" fill="none" stroke="${s.color}" stroke-width="${s.width || opts.strokeWidth || 1.9}" stroke-linejoin="round" stroke-linecap="round"/>`);
    const last = s.pts[s.pts.length - 1];
    svgParts.push(`<circle cx="${xScale(last.t).toFixed(1)}" cy="${yScale(last.v).toFixed(1)}" r="3.2" fill="${s.color}" stroke="var(--surface)" stroke-width="1.2"/>`);
  });

  // Interactive Hover Elements
  const uid = 'ch_' + Math.random().toString(36).slice(2, 9);
  svgParts.push(`<line id="${uid}_vl" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH}" stroke="var(--ink-muted)" stroke-width="1" stroke-dasharray="3,2" style="display:none"/>`);
  svgParts.push(`<circle id="${uid}_dot" cx="0" cy="0" r="4.2" fill="var(--cobalt)" stroke="var(--surface)" stroke-width="1.6" style="display:none"/>`);
  svgParts.push(`<rect id="${uid}_hit" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>`);

  container.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${svgParts.join('')}</svg>`;

  // Combined hover points (historical + forecast)
  const hoverTimeline = [
    ...primaryPts.map(p => ({ t: p.t, d: p.d, v: p.v, extra: p.extra, isFc: false })),
    ...fc.map(f => ({ t: f.t, d: f.d, v: f.p, fc: f, isFc: true })),
  ];
  const hit = document.getElementById(`${uid}_hit`);
  const vl = document.getElementById(`${uid}_vl`);
  const dot = document.getElementById(`${uid}_dot`);

  const onMove = (evt) => {
    const rect = hit.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
    const targetT = minT + frac * (maxT - minT);
    // Binary search nearest point
    let lo = 0, hi = hoverTimeline.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (hoverTimeline[mid].t < targetT) lo = mid + 1; else hi = mid;
    }
    let idx = lo;
    if (idx > 0 && Math.abs(hoverTimeline[idx - 1].t - targetT) < Math.abs(hoverTimeline[idx].t - targetT)) {
      idx--;
    }
    const pt = hoverTimeline[idx];
    if (!pt) return;
    const cx = xScale(pt.t), cy = yScale(pt.v);
    vl.setAttribute('x1', cx.toFixed(1));
    vl.setAttribute('x2', cx.toFixed(1));
    vl.style.display = 'block';
    dot.setAttribute('cx', cx.toFixed(1));
    dot.setAttribute('cy', cy.toFixed(1));
    dot.setAttribute('fill', pt.isFc ? 'var(--cobalt)' : seriesList[0].color);
    dot.style.display = 'block';

    const dec = opts.decimals !== undefined ? opts.decimals : 2;
    let html = `<div class="tt-date">${fmtDateShort(pt.d)}${pt.isFc ? ' &middot; Forecast (+' + pt.fc.h + 'm)' : ''}</div>`;
    if (opts.tooltipBuilder) {
      html += opts.tooltipBuilder(pt, seriesList);
    } else if (pt.isFc) {
      html += `<div class="tt-row"><span class="tt-k">Point Forecast</span><span class="tt-v num">${fmtNum(pt.fc.p, dec)} ${opts.units || ''}</span></div>`;
      html += `<div class="tt-row"><span class="tt-k">80% Interval</span><span class="tt-v num">[${fmtNum(pt.fc.l80, dec)}, ${fmtNum(pt.fc.u80, dec)}]</span></div>`;
      html += `<div class="tt-row"><span class="tt-k">95% Interval</span><span class="tt-v num">[${fmtNum(pt.fc.l95, dec)}, ${fmtNum(pt.fc.u95, dec)}]</span></div>`;
    } else {
      html += `<div class="tt-row"><span class="tt-k">${seriesList[0].label || 'Value'}</span><span class="tt-v num">${fmtNum(pt.v, dec)} ${opts.units || ''}</span></div>`;
      // Secondary series at same date
      for (let sIdx = 1; sIdx < seriesList.length; sIdx++) {
        const s2 = seriesList[sIdx];
        const m = s2.pts.find(q => q.d === pt.d);
        if (m) {
          html += `<div class="tt-row"><span class="tt-k">${s2.label}</span><span class="tt-v num">${fmtNum(m.v, dec)} ${opts.units || ''}</span></div>`;
        }
      }
    }
    showTooltip(evt, html);
  };

  hit.addEventListener('mousemove', onMove);
  hit.addEventListener('mouseleave', () => {
    vl.style.display = 'none';
    dot.style.display = 'none';
    hideTooltip();
  });
}

// --- Render Hero Composite Chart ---
function renderHeroChart() {
  const pts = DATA.hero.filter(h => h.c !== null).map(h => [h.d, h.c, h]);
  renderSVGLineChart(document.getElementById('hero-chart'), {
    width: 1120,
    height: 310,
    pad: { top: 20, right: 20, bottom: 28, left: 42 },
    yMin: 0,
    yMax: 100,
    yTicks: 5,
    axisDecimals: 0,
    decimals: 1,
    strokeWidth: 2.2,
    labelRecessions: true,
    fillArea: 'var(--cobalt)',
    areaBase: 0,
    hLines: [
      { v: 70, color: 'var(--crimson)', label: '70 Recessionary Stress' },
      { v: 52, color: 'var(--amber)', label: '52 Elevated Watch' },
      { v: 35, color: 'var(--teal)', label: '35 Expansion Ceiling' },
    ],
    series: [{ label: 'Stress Composite', color: 'var(--ink)', data: pts }],
    forecast: DATA.hero_forecast,
    tooltipBuilder: (pt) => {
      if (pt.isFc) {
        return `
          <div class="tt-row"><span class="tt-k">Projected Composite</span><span class="tt-v num">${fmtNum(pt.fc.p, 1)} / 100</span></div>
          <div class="tt-row"><span class="tt-k">80% Band</span><span class="tt-v num">[${fmtNum(pt.fc.l80, 1)}, ${fmtNum(pt.fc.u80, 1)}]</span></div>
          <div class="tt-row"><span class="tt-k">95% Band</span><span class="tt-v num">[${fmtNum(pt.fc.l95, 1)}, ${fmtNum(pt.fc.u95, 1)}]</span></div>
          <div class="tt-row"><span class="tt-k">Model</span><span class="tt-v">${pt.fc.m}</span></div>
        `;
      }
      const h = pt.extra;
      return `
        <div class="tt-row"><span class="tt-k">Stress Composite</span><span class="tt-v num">${fmtNum(h.c, 1)} / 100</span></div>
        <div class="tt-row"><span class="tt-k">Regime</span><span class="tt-v">${h.r}</span></div>
        <div class="tt-row"><span class="tt-k">12M Downturn Prob</span><span class="tt-v num">${h.p !== null ? fmtNum(h.p, 1) + '%' : '—'}</span></div>
        <div class="tt-row"><span class="tt-k">Sahm Indicator</span><span class="tt-v num">${h.s !== null ? '+' + fmtNum(h.s, 2) + ' pp' : '—'}</span></div>
      `;
    }
  });
}

// --- Render 8-Pillar Diverging Horizontal SVG Bar Chart ---
function renderPillarsChart() {
  const pillars = [...DATA.pillars].sort((a, b) => b.z - a.z);
  const W = 500, rowH = 32, pad = { top: 10, right: 56, bottom: 24, left: 178 };
  const H = pad.top + pad.bottom + pillars.length * rowH;
  const plotW = W - pad.left - pad.right;
  const maxAbs = 3.0;
  const xScale = z => pad.left + ((z + maxAbs) / (2 * maxAbs)) * plotW;
  const x0 = xScale(0);

  let parts = [];
  [-3, -2, -1, 0, 1, 2, 3].forEach(tick => {
    const x = xScale(tick);
    parts.push(`<line x1="${x.toFixed(1)}" y1="${pad.top}" x2="${x.toFixed(1)}" y2="${H - pad.bottom}" stroke="${tick === 0 ? 'var(--border-strong)' : 'var(--grid-line)'}" stroke-width="${tick === 0 ? 1.5 : 1}"/>`);
    parts.push(`<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" class="axis-text">${tick > 0 ? '+' + tick : tick}&sigma;</text>`);
  });

  pillars.forEach((p, i) => {
    const y = pad.top + i * rowH + 6;
    const barH = 18;
    const zClamped = Math.max(-maxAbs, Math.min(maxAbs, p.z));
    const xVal = xScale(zClamped);
    const bx = Math.min(x0, xVal);
    const bw = Math.max(2, Math.abs(xVal - x0));
    const color = p.z >= 1.0 ? 'var(--crimson)' : (p.z >= 0.25 ? 'var(--amber)' : (p.z <= -0.25 ? 'var(--teal)' : 'var(--cobalt)'));

    parts.push(`<text x="${pad.left - 8}" y="${(y + 13).toFixed(1)}" text-anchor="end" style="font-size:11.5px;fill:var(--ink);font-weight:500">${p.label} <tspan style="fill:var(--ink-faint);font-size:10px">(${p.weight}%)</tspan></text>`);
    parts.push(`<rect x="${bx.toFixed(1)}" y="${y}" width="${bw.toFixed(1)}" height="${barH}" rx="3" fill="${color}" opacity="0.88"/>`);
    const lblX = W - pad.right + 8;
    const sign = p.z >= 0 ? '+' : '';
    parts.push(`<text x="${lblX}" y="${(y + 13).toFixed(1)}" text-anchor="start" class="axis-text" style="fill:${color};font-weight:700;font-size:11.5px">${sign}${fmtNum(p.z, 2)}&sigma;</text>`);
  });

  document.getElementById('pillars-chart').innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${parts.join('')}</svg>`;
}

// --- Render Sahm Rule & Labour Slack Panel ---
function renderSahmChart() {
  const el = document.getElementById('sahm-chart');
  if (STATE.sahmMode === 'sahm') {
    document.getElementById('sahm-panel-title').textContent = 'Australian Sahm Rule Recession Trigger';
    document.getElementById('sahm-panel-sub').textContent = '3-month MA unemployment rate minus trailing 12-month low (≥ +0.50 pp triggers recession warning)';
    const pts = DATA.hero.filter(h => h.s !== null).map(h => [h.d, h.s, h]);
    renderSVGLineChart(el, {
      width: 620,
      height: 260,
      pad: { top: 18, right: 18, bottom: 26, left: 42 },
      yMin: 0,
      decimals: 2,
      units: 'pp',
      refLine: 0.50,
      refLabel: '0.50 pp Sahm Trigger',
      refColor: 'var(--crimson)',
      fillArea: 'var(--crimson)',
      areaBase: 0,
      labelRecessions: true,
      series: [{ label: 'Sahm Indicator', color: 'var(--crimson)', data: pts }],
      forecast: DATA.sahm_forecast,
    });
  } else {
    document.getElementById('sahm-panel-title').textContent = 'Unemployment vs Underemployment Rate (%)';
    document.getElementById('sahm-panel-sub').textContent = 'ABS 62020X28 seasonally adjusted persons unemployment (cobalt + 12M fan) & underemployment (amber)';
    const uChart = DATA.charts.find(c => c.code === 'abs_unemployment_rate');
    const ueChart = DATA.charts.find(c => c.code === 'abs_underemployment_rate');
    renderSVGLineChart(el, {
      width: 620,
      height: 260,
      pad: { top: 18, right: 18, bottom: 26, left: 42 },
      decimals: 2,
      units: '%',
      labelRecessions: true,
      series: [
        { label: 'Unemployment Rate', color: 'var(--cobalt)', data: uChart ? uChart.data : [] },
        { label: 'Underemployment Rate', color: 'var(--amber)', data: ueChart ? ueChart.data : [], width: 1.5 },
      ],
      forecast: uChart ? uChart.forecast : [],
    });
  }
}

// --- Render Interactive Scenario Stress-Test Simulator ---
function updateSimulator() {
  const dCash = Number(document.getElementById('sim-cash').value);   // bps
  const dUnemp = Number(document.getElementById('sim-unemp').value); // pp
  const dComm = Number(document.getElementById('sim-comm').value);   // %
  const dDwell = Number(document.getElementById('sim-dwell').value); // %

  document.getElementById('sim-cash-val').textContent = `${dCash >= 0 ? '+' : ''}${dCash} bps`;
  document.getElementById('sim-unemp-val').textContent = `${dUnemp >= 0 ? '+' : ''}${dUnemp.toFixed(1)} pp`;
  document.getElementById('sim-comm-val').textContent = `${dComm >= 0 ? '+' : ''}${dComm}%`;
  document.getElementById('sim-dwell-val').textContent = `${dDwell >= 0 ? '+' : ''}${dDwell}%`;

  const s = DATA.summary;
  // Calibrated linear sensitivities in composite points
  const deltaComp =
    (dCash / 100) * 4.2 +
    dUnemp * 11.5 -
    (dComm / 10) * 1.9 -
    (dDwell / 10) * 2.6;

  const simComp = Math.max(1, Math.min(99, s.composite + deltaComp));
  const simSahm = Math.max(0, s.sahm + Math.max(-s.sahm, dUnemp * 0.72));
  const reg = simComp >= 70 ? 'High / Recessionary Stress' : (simComp >= 52 ? 'Elevated / Watch' : (simComp >= 35 ? 'Moderate / Late-Cycle' : 'Low / Expansion'));

  // Logistic recalculation using calibrated model coefficients
  const coef = s.prob_diag.coefficients;
  const baseLogit = Math.log((s.prob_12m / 100) / Math.max(1e-4, 1 - s.prob_12m / 100));
  const simLogit = baseLogit + (simComp - s.composite) * 0.055 + (simSahm - s.sahm) * 1.15;
  const simProb = Math.max(1, Math.min(98, 100 / (1 + Math.exp(-simLogit))));

  const compDiff = simComp - s.composite;
  document.getElementById('sim-output').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center">
      <span class="kpi-label">Simulated Stress Regime</span>
      <span class="badge ${regimeBadgeClass(simComp)}">${reg}</span>
    </div>
    <div class="sim-out-row num">
      <span>Adjusted Stress Composite</span>
      <strong style="font-size:19px;color:${regimeColorVar(simComp)}">${fmtNum(simComp, 1)} <span style="font-size:12px;color:var(--ink-muted)">(${compDiff >= 0 ? '+' : ''}${fmtNum(compDiff, 1)})</span></strong>
    </div>
    <div class="sim-out-row num">
      <span>Implied Sahm Trigger</span>
      <strong style="color:${simSahm >= 0.5 ? 'var(--crimson)' : 'var(--teal)'}">+${fmtNum(simSahm, 2)} pp ${simSahm >= 0.5 ? '(TRIGGERED)' : '(Clear)'}</strong>
    </div>
    <div class="sim-out-row num">
      <span>Simulated 12M Downturn Prob</span>
      <strong>${fmtNum(simProb, 1)}%</strong>
    </div>
  `;
}

// --- Render Categorized Macro Chart Grid ---
function renderChartGrid() {
  const grid = document.getElementById('chart-grid');
  const list = DATA.charts.filter(c => STATE.category === 'overview' ? c.overview : c.group === STATE.category);
  grid.innerHTML = '';

  list.forEach(c => {
    const card = document.createElement('article');
    card.className = 'chart-card';

    const hasData = c.data && c.data.length > 0;
    const fcLast = (c.forecast && c.forecast.length) ? c.forecast[c.forecast.length - 1] : null;
    const yoyStr = c.yoy_delta !== null ? `${c.yoy_delta >= 0 ? '+' : ''}${fmtNum(c.yoy_delta, c.decimals)} YoY` : '';

    card.innerHTML = `
      <div class="chart-card-top">
        <div>
          <div class="chart-card-title">${c.title}</div>
          <div class="chart-card-meta">${c.source} &middot; ${c.table} &middot; <span class="mono">${c.series_id}</span></div>
        </div>
        <div class="chart-card-valbox">
          <div class="chart-card-val num">${hasData ? fmtNum(c.latest, c.decimals) : 'Template'}</div>
          <div class="chart-card-sub">${hasData ? c.units : 'Manual CSV'}</div>
        </div>
      </div>
      <div class="svg-wrap" id="card_svg_${c.code}"></div>
      <div class="chart-card-foot num">
        <span>${hasData ? fmtDateShort(c.latest_date) + (yoyStr ? ' &middot; ' + yoyStr : '') : 'Awaiting user CSV rows'}</span>
        <span>${fcLast ? '12M Fcst: <strong>' + fmtNum(fcLast.p, c.decimals) + '</strong>' : (hasData ? c.frequency === 'Q' ? 'Quarterly' : 'Monthly' : c.template_file || '')}</span>
      </div>
    `;

    grid.appendChild(card);

    const svgHolder = document.getElementById(`card_svg_${c.code}`);
    if (hasData) {
      const colorMap = {
        growth: 'var(--cobalt)',
        labour: 'var(--crimson)',
        rates_credit: 'var(--amber)',
        housing: 'var(--teal)',
        external: 'var(--cobalt)',
        manual: 'var(--teal)',
      };
      renderSVGLineChart(svgHolder, {
        width: 390,
        height: 155,
        pad: { top: 12, right: 12, bottom: 22, left: 40 },
        decimals: c.decimals,
        units: c.units,
        refLine: c.ref_line,
        refLabel: c.ref_label,
        series: [{ label: c.title, color: colorMap[c.group] || 'var(--cobalt)', data: c.data }],
        forecast: c.forecast,
      });
      card.addEventListener('click', () => openModal(c.code));
    } else {
      svgHolder.innerHTML = `
        <div class="template-box">
          <div><strong>Manual Template Ready</strong></div>
          <div>Populate <code>${c.template_file}</code> and re-run <code>python src/pipeline.py</code> or push to GitHub to auto-plot this series.</div>
          <div>Reference threshold: <strong>${c.ref_label || c.ref_line}</strong> (${c.units})</div>
        </div>
      `;
    }
  });
}

// --- Modal Inspector ---
function openModal(code) {
  const c = DATA.charts.find(x => x.code === code);
  if (!c) return;
  STATE.modalCode = code;
  document.getElementById('modal-title').textContent = c.name;
  document.getElementById('modal-sub').textContent = `${c.source} · ${c.table} · Series ID: ${c.series_id} · Units: ${c.units} · Latest: ${fmtNum(c.latest, c.decimals)} (${fmtDateShort(c.latest_date)})`;
  document.getElementById('modal-meta').textContent = c.note ? `Notes: ${c.note}` : '';

  renderSVGLineChart(document.getElementById('modal-chart'), {
    width: 900,
    height: 310,
    pad: { top: 20, right: 20, bottom: 28, left: 50 },
    decimals: c.decimals,
    units: c.units,
    refLine: c.ref_line,
    refLabel: c.ref_label,
    labelRecessions: true,
    strokeWidth: 2.2,
    series: [{ label: c.title, color: 'var(--cobalt)', data: c.data }],
    forecast: c.forecast,
  });

  const fcWrap = document.getElementById('modal-fc-wrap');
  if (c.forecast && c.forecast.length) {
    const rows = c.forecast.map(f => `
      <tr>
        <td class="mono">${f.d}</td>
        <td class="num">+${f.h}m</td>
        <td class="num"><strong>${fmtNum(f.p, c.decimals)}</strong></td>
        <td class="num">${fmtNum(f.l80, c.decimals)} &ndash; ${fmtNum(f.u80, c.decimals)}</td>
        <td class="num">${fmtNum(f.l95, c.decimals)} &ndash; ${fmtNum(f.u95, c.decimals)}</td>
        <td>${f.m}</td>
      </tr>
    `).join('');
    fcWrap.innerHTML = `
      <div class="table-scroll">
        <table class="data-table">
          <thead><tr><th>Forecast Date</th><th>Horizon</th><th>Point</th><th>80% Interval</th><th>95% Interval</th><th>Model</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
  } else {
    fcWrap.innerHTML = `<p class="section-subtitle">Historical official series (no forecast table attached).</p>`;
  }

  document.getElementById('modal-backdrop').classList.add('open');
}

function closeModal() {
  STATE.modalCode = null;
  document.getElementById('modal-backdrop').classList.remove('open');
}

// --- Searchable Data Catalog Table ---
function renderCatalog(filterText = '') {
  const q = filterText.trim().toLowerCase();
  const rows = DATA.catalog.filter(r =>
    !q ||
    r.name.toLowerCase().includes(q) ||
    r.code.toLowerCase().includes(q) ||
    r.source.toLowerCase().includes(q) ||
    r.table.toLowerCase().includes(q) ||
    r.series_id.toLowerCase().includes(q) ||
    r.category.toLowerCase().includes(q)
  );
  document.getElementById('catalog-summary').textContent =
    `Showing ${rows.length} of ${DATA.catalog.length} series (${DATA.stats.series_populated} populated official series · ${DATA.stats.observation_count.toLocaleString()} observations in data/au_macro.db)`;

  document.getElementById('catalog-tbody').innerHTML = rows.map(r => `
    <tr>
      <td><strong>${r.name}</strong><div class="mono" style="font-size:10.5px;color:var(--ink-faint)">${r.code}${r.note ? ' · ' + r.note : ''}</div></td>
      <td><span class="badge badge-neutral">${r.source}</span><div style="font-size:11px;color:var(--ink-muted);margin-top:2px">${r.table}</div></td>
      <td class="mono">${r.series_id}</td>
      <td>${r.freq === 'M' ? 'Monthly' : 'Quarterly'}</td>
      <td class="mono" style="white-space:nowrap">${r.start === '—' ? 'Template' : r.start.slice(0,7) + ' → ' + r.end.slice(0,7)}</td>
      <td class="num">${r.n.toLocaleString()}</td>
      <td class="num">${r.latest !== null ? fmtNum(r.latest, 2) + ' <span style="font-size:10.5px;color:var(--ink-faint)">' + r.units + '</span>' : '—'}</td>
      <td class="num">${r.fc12 !== null ? '<strong>' + fmtNum(r.fc12, 2) + '</strong>' : '—'}</td>
    </tr>
  `).join('');
}

// --- Master Render ---
function renderAllCharts() {
  renderHeroChart();
  renderPillarsChart();
  renderSahmChart();
  renderChartGrid();
  if (STATE.modalCode) openModal(STATE.modalCode);
}

// --- Event Listeners ---
document.getElementById('horizon-group').addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  document.querySelectorAll('#horizon-group .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.years = Number(btn.dataset.years);
  renderAllCharts();
});

document.getElementById('btn-forecast').addEventListener('click', (e) => {
  STATE.showForecast = !STATE.showForecast;
  e.currentTarget.classList.toggle('active', STATE.showForecast);
  renderAllCharts();
});

document.getElementById('btn-recessions').addEventListener('click', (e) => {
  STATE.showRecessions = !STATE.showRecessions;
  e.currentTarget.classList.toggle('active', STATE.showRecessions);
  renderAllCharts();
});

document.getElementById('btn-percapita').addEventListener('click', (e) => {
  STATE.showPerCapita = !STATE.showPerCapita;
  e.currentTarget.classList.toggle('active', STATE.showPerCapita);
  renderAllCharts();
});

document.getElementById('btn-theme').addEventListener('click', () => {
  applyTheme(STATE.theme === 'dark' ? 'light' : 'dark');
});

document.getElementById('sahm-mode-group').addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  document.querySelectorAll('#sahm-mode-group .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.sahmMode = btn.dataset.mode;
  renderSahmChart();
});

document.getElementById('cat-tabs').addEventListener('click', (e) => {
  const btn = e.target.closest('.tab-btn');
  if (!btn) return;
  document.querySelectorAll('#cat-tabs .tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  STATE.category = btn.dataset.cat;
  renderChartGrid();
});

['sim-cash', 'sim-unemp', 'sim-comm', 'sim-dwell'].forEach(id => {
  document.getElementById(id).addEventListener('input', updateSimulator);
});
document.getElementById('btn-sim-reset').addEventListener('click', () => {
  ['sim-cash', 'sim-unemp', 'sim-comm', 'sim-dwell'].forEach(id => {
    document.getElementById(id).value = 0;
  });
  updateSimulator();
});

document.getElementById('catalog-search').addEventListener('input', (e) => {
  renderCatalog(e.target.value);
});

document.getElementById('modal-close').addEventListener('click', closeModal);
document.getElementById('modal-backdrop').addEventListener('click', (e) => {
  if (e.target === e.currentTarget) closeModal();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && STATE.modalCode) closeModal();
});

// Initial Boot
renderKPIs();
renderAllCharts();
updateSimulator();
renderCatalog();
</script>
</body>
</html>
"""


def write_dashboard_html(
    series_map: Dict[str, pd.Series],
    derived_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    pc_episodes: List[dict],
    prob_diag: dict,
    stats: dict,
    out_dir: Path = DASHBOARD_DIR,
) -> Path:
    """Compile and save standalone interactive SVG dashboard to dashboard/index.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_dashboard_payload(
        series_map=series_map,
        derived_df=derived_df,
        forecasts_df=forecasts_df,
        pc_episodes=pc_episodes,
        prob_diag=prob_diag,
        stats=stats,
    )
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    out_path = out_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    return out_path
