# Manual Proprietary / Paywalled Leading Indicator Templates

These four indicators are published by private providers (S&P Global, Ai Group, Westpac–Melbourne Institute, and CoreLogic/Domain) without an open unauthenticated bulk download endpoint.

Populate rows in any of these CSVs and re-run `python src/pipeline.py` (or commit and push to trigger GitHub Actions). All non-comment rows are automatically validated, ingested into `data/au_macro.db`, exported into `data/au_macro_tidy.csv` and wide CSVs, and rendered on the dashboard.

## Files & Schemas

| File | Frequency | Key Columns | Neutral / Watch Threshold |
|---|---|---|---|
| `sp_global_pmi.csv` | Monthly | `date, manufacturing_pmi, services_pmi, composite_pmi` | `50.0` (`<50` = contraction) |
| `ai_group_industry_index.csv` | Monthly | `date, industry_index, employment, new_orders, input_prices` | `0.0` (`<0` = contraction) |
| `westpac_mi_leading_index.csv` | Monthly | `date, leading_index_6m_ann_pct, leading_index_level` | `0.0%` (`<0%` = below trend) |
| `auction_clearance_rates.csv` | Weekly / Monthly | `date, combined_capitals_pct, sydney_pct, melbourne_pct, brisbane_pct, adelaide_pct, total_auctions` | `60%` (`<60%` = buyer's market / softening) |

## Formatting Rules
- Dates must be ISO `YYYY-MM-DD` (week-end or month-end; weekly auction rates are automatically averaged to month-end).
- Lines starting with `#` are treated as comments and ignored.
- Leave unavailable optional columns blank (do not write `N/A` or `-`).
