"""Validation tests for the Australian Macro & Recession Dashboard pipeline outputs."""

from __future__ import annotations

import json
import re
import sqlite3
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "au_macro.db"
DASH_PATH = ROOT / "dashboard" / "index.html"


class TestAustralianMacroPipeline(unittest.TestCase):
    def test_required_files_exist(self):
        required = [
            DB_PATH,
            DATA_DIR / "au_macro_tidy.csv",
            DATA_DIR / "au_macro_wide_monthly.csv",
            DATA_DIR / "au_macro_wide_quarterly.csv",
            DATA_DIR / "au_macro_forecasts.csv",
            DATA_DIR / "series_catalog.csv",
            DATA_DIR / "manual" / "sp_global_pmi.csv",
            DATA_DIR / "manual" / "ai_group_industry_index.csv",
            DATA_DIR / "manual" / "westpac_mi_leading_index.csv",
            DATA_DIR / "manual" / "auction_clearance_rates.csv",
            DASH_PATH,
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing required output: {p}")
            self.assertGreater(p.stat().st_size, 0, f"Empty output file: {p}")

    def test_sqlite_coverage_and_splices(self):
        conn = sqlite3.connect(str(DB_PATH))
        try:
            meta = pd.read_sql_query("SELECT * FROM series_metadata", conn).set_index("series_code")
            # Core official series from RBA, ABS, and APRA
            must_have = [
                # RBA F11 splice
                "rba_aud_usd",
                "rba_twi",
                # RBA F1.1
                "rba_cash_rate",
                "rba_bab_90d",
                # RBA D1 splices
                "rba_credit_total_yoy",
                "rba_credit_business_yoy",
                "rba_dgfac12_raw",
                "rba_dgfacnf12_raw",
                "rba_dgfacb12_raw",
                "rba_dgfacbnf12_raw",
                # RBA H1, H3, H5, I2
                "rba_real_gdp_yoy",
                "rba_dwelling_approvals",
                "rba_business_conditions",
                "rba_consumer_sentiment",
                "rba_unemployment_rate",
                "rba_commodity_aud",
                # ABS 62020X28, CAPEX, MHSI, Lending, National Accounts, Dwellings
                "abs_underemployment_rate",
                "abs_capex_total_vol",
                "abs_mhsi_total",
                "abs_lending_housing_total",
                "abs_gdp_per_capita_cvm",
                "abs_mean_dwelling_price",
                # APRA Tab 1b
                "apra_arrears_90plus_pct",
                "apra_arrears_30_89d_pct",
            ]
            for code in must_have:
                self.assertIn(code, meta.index, f"Missing metadata for {code}")
                self.assertGreater(meta.loc[code, "obs_count"], 20, f"Too few obs for {code}")

            # Verify 50-year coverage (1976-present) on F11 and National Accounts
            self.assertTrue(meta.loc["rba_aud_usd", "start_date"].startswith("1976-"))
            self.assertTrue(meta.loc["abs_gdp_per_capita_cvm", "start_date"].startswith("1976-"))

            # Verify D1 splices span 1977 through 2025+ seamlessly
            self.assertTrue(meta.loc["rba_credit_total_yoy", "start_date"].startswith("1977-"))
            self.assertGreaterEqual(meta.loc["rba_credit_total_yoy", "end_date"], "2025-01-01")
            self.assertTrue(meta.loc["rba_credit_business_yoy", "start_date"].startswith("1977-"))
            self.assertGreaterEqual(meta.loc["rba_credit_business_yoy", "end_date"], "2025-01-01")

            # Verify APRA arrears percentages are realistic (0.1% - 5.0%)
            arr90 = meta.loc["apra_arrears_90plus_pct", "latest_value"]
            arr30 = meta.loc["apra_arrears_30_89d_pct", "latest_value"]
            self.assertTrue(0.1 <= arr90 <= 5.0, f"Unexpected APRA 90+ arrears: {arr90}")
            self.assertTrue(0.1 <= arr30 <= 5.0, f"Unexpected APRA 30-89d arrears: {arr30}")
        finally:
            conn.close()

    def test_derived_indicators_and_forecasts(self):
        conn = sqlite3.connect(str(DB_PATH))
        try:
            derived = pd.read_sql_query("SELECT * FROM derived_indicators", conn)
            forecasts = pd.read_sql_query("SELECT * FROM forecasts", conn)
        finally:
            conn.close()

        self.assertGreater(len(derived), 550)
        comp = derived["recession_stress_composite"].dropna()
        self.assertTrue((comp >= 0).all() and (comp <= 100).all())
        sahm = derived["sahm_indicator"].dropna()
        self.assertTrue((sahm >= 0).all())

        # Forecasts ordering & completeness
        self.assertGreater(len(forecasts), 100)
        self.assertIn("recession_stress_composite", set(forecasts["series_code"]))
        self.assertIn("sahm_indicator", set(forecasts["series_code"]))
        self.assertTrue((forecasts["lower_95"] <= forecasts["lower_80"] + 1e-6).all())
        self.assertTrue((forecasts["lower_80"] <= forecasts["point_forecast"] + 1e-6).all())
        self.assertTrue((forecasts["point_forecast"] <= forecasts["upper_80"] + 1e-6).all())
        self.assertTrue((forecasts["upper_80"] <= forecasts["upper_95"] + 1e-6).all())

    def test_dashboard_html_standalone_and_valid_json(self):
        html = DASH_PATH.read_text(encoding="utf-8")
        self.assertIn("Australian Macro &amp; Recession Monitor", html)
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertNotIn("unpkg.com", html)
        m = re.search(r"const DATA = (\{.*\});\n\nconst STATE =", html, flags=re.DOTALL)
        self.assertIsNotNone(m, "Embedded JSON payload not found in dashboard/index.html")
        payload = json.loads(m.group(1))
        self.assertIn("summary", payload)
        self.assertIn("pillars", payload)
        self.assertEqual(len(payload["pillars"]), 8)
        self.assertGreater(len(payload["hero"]), 500)
        self.assertGreater(len(payload["charts"]), 25)


if __name__ == "__main__":
    unittest.main()
