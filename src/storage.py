"""SQLite database storage and tidy/wide CSV exporters."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd

from .config import DATA_DIR, DB_PATH, SERIES_CATALOG

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS series_metadata (
    series_code TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    source_table TEXT NOT NULL,
    source_series_id TEXT NOT NULL,
    category TEXT NOT NULL,
    frequency TEXT NOT NULL,
    units TEXT NOT NULL,
    seasonal_adjustment TEXT NOT NULL,
    transform_note TEXT,
    start_date TEXT,
    end_date TEXT,
    obs_count INTEGER DEFAULT 0,
    latest_value REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    series_code TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    value REAL NOT NULL,
    is_spliced INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (series_code, obs_date),
    FOREIGN KEY (series_code) REFERENCES series_metadata(series_code)
);

CREATE INDEX IF NOT EXISTS idx_obs_date ON observations(obs_date);
CREATE INDEX IF NOT EXISTS idx_obs_series ON observations(series_code);

CREATE TABLE IF NOT EXISTS derived_indicators (
    obs_date TEXT PRIMARY KEY,
    sahm_indicator REAL,
    sahm_triggered INTEGER,
    underutil_sahm REAL,
    recession_stress_composite REAL,
    recession_prob_12m REAL,
    stress_regime TEXT,
    technical_recession_flag INTEGER,
    per_capita_recession_flag INTEGER,
    pillar_labour REAL,
    pillar_growth REAL,
    pillar_credit_rates REAL,
    pillar_housing REAL,
    pillar_sentiment REAL,
    pillar_capex_spend REAL,
    pillar_external REAL,
    pillar_arrears REAL
);

CREATE TABLE IF NOT EXISTS forecasts (
    series_code TEXT NOT NULL,
    forecast_date TEXT NOT NULL,
    horizon_months INTEGER NOT NULL,
    point_forecast REAL NOT NULL,
    lower_80 REAL NOT NULL,
    upper_80 REAL NOT NULL,
    lower_95 REAL NOT NULL,
    upper_95 REAL NOT NULL,
    model_name TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    PRIMARY KEY (series_code, forecast_date)
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp TEXT NOT NULL,
    series_count INTEGER NOT NULL,
    observation_count INTEGER NOT NULL,
    forecast_count INTEGER NOT NULL,
    resolved_urls_json TEXT
);
"""


def write_sqlite_and_csvs(
    series_map: Dict[str, pd.Series],
    splice_flags: Dict[str, pd.Series],
    derived_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    resolved_urls: Dict[str, str],
    db_path: Path = DB_PATH,
    data_dir: Path = DATA_DIR,
) -> dict:
    """Persist all raw series, derived analytics, and forecasts to SQLite and CSVs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA_SQL)

        meta_rows = []
        obs_rows = []
        tidy_records = []

        for code, spec in SERIES_CATALOG.items():
            s = series_map.get(code, pd.Series(dtype=float)).dropna().sort_index()
            fl = splice_flags.get(code, pd.Series(False, index=s.index))
            start_dt = s.index.min().strftime("%Y-%m-%d") if not s.empty else None
            end_dt = s.index.max().strftime("%Y-%m-%d") if not s.empty else None
            latest_val = float(s.iloc[-1]) if not s.empty else None

            meta_rows.append(
                (
                    code,
                    spec.name,
                    spec.source,
                    spec.source_table,
                    spec.source_series_id,
                    spec.category,
                    spec.frequency,
                    spec.units,
                    spec.seasonal_adjustment,
                    spec.transform_note,
                    start_dt,
                    end_dt,
                    int(len(s)),
                    latest_val,
                    now_iso,
                )
            )

            for dt, val in s.items():
                dt_str = dt.strftime("%Y-%m-%d")
                is_sp = int(bool(fl.get(dt, False))) if len(fl) else 0
                obs_rows.append((code, dt_str, float(val), is_sp))
                tidy_records.append(
                    {
                        "obs_date": dt_str,
                        "series_code": code,
                        "value": round(float(val), 6),
                        "is_spliced": is_sp,
                        "frequency": spec.frequency,
                        "source": spec.source,
                        "category": spec.category,
                        "units": spec.units,
                    }
                )

        conn.executemany(
            """
            INSERT INTO series_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            meta_rows,
        )
        conn.executemany(
            "INSERT INTO observations VALUES (?, ?, ?, ?)",
            obs_rows,
        )

        # Derived indicators
        derived_cols = [
            "sahm_indicator",
            "sahm_triggered",
            "underutil_sahm",
            "recession_stress_composite",
            "recession_prob_12m",
            "stress_regime",
            "technical_recession_flag",
            "per_capita_recession_flag",
            "pillar_labour",
            "pillar_growth",
            "pillar_credit_rates",
            "pillar_housing",
            "pillar_sentiment",
            "pillar_capex_spend",
            "pillar_external",
            "pillar_arrears",
        ]
        derived_rows = []
        for dt, row in derived_df.iterrows():
            vals = [dt.strftime("%Y-%m-%d")]
            for c in derived_cols:
                v = row.get(c)
                if pd.isna(v):
                    vals.append(None)
                elif c in ("sahm_triggered", "technical_recession_flag", "per_capita_recession_flag"):
                    vals.append(int(v))
                elif c == "stress_regime":
                    vals.append(str(v))
                else:
                    vals.append(float(v))
            derived_rows.append(tuple(vals))

        conn.executemany(
            f"INSERT INTO derived_indicators VALUES ({','.join(['?'] * (len(derived_cols) + 1))})",
            derived_rows,
        )

        # Forecasts
        fc_rows = []
        for _, r in forecasts_df.iterrows():
            fc_rows.append(
                (
                    str(r["series_code"]),
                    str(r["forecast_date"]),
                    int(r["horizon_months"]),
                    float(r["point_forecast"]),
                    float(r["lower_80"]),
                    float(r["upper_80"]),
                    float(r["lower_95"]),
                    float(r["upper_95"]),
                    str(r["model_name"]),
                    now_iso,
                )
            )
        conn.executemany(
            "INSERT INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            fc_rows,
        )

        conn.execute(
            """
            INSERT INTO pipeline_runs
            (run_timestamp, series_count, observation_count, forecast_count, resolved_urls_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                sum(1 for s in series_map.values() if not s.empty),
                len(obs_rows),
                len(fc_rows),
                json.dumps(resolved_urls, sort_keys=True),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # --- Export CSVs ---
    # 1. Series catalog
    catalog_df = pd.DataFrame(
        meta_rows,
        columns=[
            "series_code",
            "name",
            "source",
            "source_table",
            "source_series_id",
            "category",
            "frequency",
            "units",
            "seasonal_adjustment",
            "transform_note",
            "start_date",
            "end_date",
            "obs_count",
            "latest_value",
            "updated_at",
        ],
    )
    catalog_df.to_csv(data_dir / "series_catalog.csv", index=False)

    # 2. Tidy CSV
    tidy_df = pd.DataFrame(tidy_records).sort_values(["series_code", "obs_date"])
    tidy_df.to_csv(data_dir / "au_macro_tidy.csv", index=False)

    # 3. Wide Monthly CSV (all monthly series + quarterly series aligned to quarter-end + derived)
    wide_frames = {}
    for code, s in series_map.items():
        if not s.empty:
            wide_frames[code] = s
    wide_all = pd.DataFrame(wide_frames).sort_index()
    # Join derived columns onto monthly index
    wide_monthly = wide_all.join(derived_df, how="outer").sort_index()
    wide_monthly.index.name = "obs_date"
    wide_monthly.to_csv(data_dir / "au_macro_wide_monthly.csv", date_format="%Y-%m-%d")

    # 4. Wide Quarterly CSV (quarterly series + monthly series resampled to quarter-end mean)
    q_cols = {}
    for code, s in series_map.items():
        if s.empty:
            continue
        spec = SERIES_CATALOG.get(code)
        if spec and spec.frequency == "Q":
            q_cols[code] = s.resample("QE").last()
        else:
            q_cols[code] = s.resample("QE").mean()
    q_derived = derived_df[
        [
            "sahm_indicator",
            "sahm_triggered",
            "recession_stress_composite",
            "recession_prob_12m",
            "technical_recession_flag",
            "per_capita_recession_flag",
        ]
    ].resample("QE").last()
    wide_quarterly = pd.DataFrame(q_cols).join(q_derived, how="outer").sort_index()
    wide_quarterly.index.name = "obs_date"
    wide_quarterly.to_csv(data_dir / "au_macro_wide_quarterly.csv", date_format="%Y-%m-%d")

    # 5. Forecasts CSV
    forecasts_df.to_csv(data_dir / "au_macro_forecasts.csv", index=False)

    return {
        "db_path": str(db_path),
        "series_populated": sum(1 for s in series_map.values() if not s.empty),
        "series_catalog_total": len(SERIES_CATALOG),
        "observation_count": len(obs_rows),
        "derived_months": len(derived_df),
        "forecast_rows": len(fc_rows),
        "updated_at": now_iso,
    }
