"""End-to-end Australian macroeconomic data ingestion, forecasting, and dashboard build pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .analytics import compute_derived_indicators, generate_forecasts
from .dashboard_builder import write_dashboard_html
from .fetchers import MacroFetcher
from .storage import write_sqlite_and_csvs


def run_pipeline(use_cache: bool = False) -> dict:
    """Execute full data fetch -> analytics -> SQLite/CSV export -> SVG dashboard compilation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("au_macro_pipeline")

    logger.info("Step 1/4: Pulling 50 years (1976-present) of official RBA, ABS, APRA & manual data...")
    fetcher = MacroFetcher(use_cache=use_cache)
    series_map, splice_flags = fetcher.fetch_all()
    logger.info("Ingested %d populated series.", sum(1 for s in series_map.values() if not s.empty))

    logger.info("Step 2/4: Computing Sahm Rule, 8-pillar Recession Stress Composite & 12-month forecasts...")
    derived_df, pc_episodes, prob_diag = compute_derived_indicators(series_map)
    forecasts_df = generate_forecasts(series_map, derived_df)

    logger.info("Step 3/4: Writing SQLite database (data/au_macro.db) and tidy/wide/forecast CSVs...")
    stats = write_sqlite_and_csvs(
        series_map=series_map,
        splice_flags=splice_flags,
        derived_df=derived_df,
        forecasts_df=forecasts_df,
        resolved_urls=fetcher.resolved_urls,
    )

    logger.info("Step 4/4: Compiling standalone light/dark interactive SVG dashboard (dashboard/index.html)...")
    dash_path = write_dashboard_html(
        series_map=series_map,
        derived_df=derived_df,
        forecasts_df=forecasts_df,
        pc_episodes=pc_episodes,
        prob_diag=prob_diag,
        stats=stats,
    )
    stats["dashboard_path"] = str(dash_path)
    stats["dashboard_size_kb"] = round(Path(dash_path).stat().st_size / 1024.0, 1)

    latest = derived_df.dropna(subset=["recession_stress_composite"]).iloc[-1]
    sahm_last = derived_df.dropna(subset=["sahm_indicator"]).iloc[-1]
    logger.info(
        "DONE! Stress Composite=%.1f (%s) | Sahm=+%.2f pp (%s) | 12M Prob=%.1f%% | Dashboard=%.1f KB",
        latest["recession_stress_composite"],
        latest["stress_regime"],
        sahm_last["sahm_indicator"],
        "TRIGGERED" if sahm_last["sahm_triggered"] == 1 else "Clear",
        latest["recession_prob_12m"],
        stats["dashboard_size_kb"],
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pull official Australian macro data (RBA, ABS, APRA) and build the SVG forecasting dashboard."
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse previously downloaded raw files in data/raw/ instead of re-fetching.",
    )
    args = parser.parse_args(argv)
    run_pipeline(use_cache=args.use_cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
