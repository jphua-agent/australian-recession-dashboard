"""Direct fetchers and parsers for official RBA, ABS, APRA, and manual CSV macro data."""

from __future__ import annotations

import csv
import io
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import numpy as np
import openpyxl
import pandas as pd
import requests
import xlrd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import (
    ABS_SOURCES,
    APRA_PAGE_URL,
    HTTP_HEADERS,
    MANUAL_DIR,
    RAW_DIR,
    RBA_URLS,
    START_DATE,
)

logger = logging.getLogger(__name__)


def _build_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HTTP_HEADERS)
    return session


def to_month_end(dt: pd.Timestamp | datetime | str) -> pd.Timestamp:
    ts = pd.Timestamp(dt)
    return (ts + pd.offsets.MonthEnd(0)).normalize()


def _parse_float(val) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float, np.number)):
        if np.isnan(val):
            return None
        return float(val)
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("na", "n/a", "nan", "..", "-", "*", "np"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_rba_date(s: str) -> Optional[pd.Timestamp]:
    s = s.strip()
    if not s:
        return None
    for fmt in ("%d-%b-%Y", "%d/%m/%Y", "%b-%Y", "%Y-%m-%d"):
        try:
            return to_month_end(datetime.strptime(s, fmt))
        except ValueError:
            continue
    try:
        parsed = pd.to_datetime(s, dayfirst=True, errors="coerce")
        if pd.notna(parsed):
            return to_month_end(parsed)
    except Exception:
        pass
    return None


class MacroFetcher:
    """Downloads and parses RBA, ABS, APRA, and manual macro series."""

    def __init__(self, use_cache: bool = False, raw_dir: Path = RAW_DIR) -> None:
        self.use_cache = use_cache
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.session = _build_session()
        self.resolved_urls: Dict[str, str] = {}

    def _download(self, url: str, cache_name: str) -> Path:
        dest = self.raw_dir / cache_name
        if self.use_cache and dest.exists() and dest.stat().st_size > 0:
            logger.info("Using cached %s", dest.name)
            return dest
        logger.info("Fetching %s -> %s", url, dest.name)
        resp = self.session.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return dest

    def _fetch_text(self, url: str) -> str:
        resp = self.session.get(url, timeout=45)
        resp.raise_for_status()
        return resp.text

    # ------------------------------------------------------------------
    # RBA Parsers
    # ------------------------------------------------------------------
    def _parse_rba_csv(self, path: Path) -> Dict[str, pd.Series]:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        sid_row_idx = None
        for idx, row in enumerate(rows[:20]):
            if row and row[0].strip().lower() == "series id":
                sid_row_idx = idx
                break
        if sid_row_idx is None:
            raise ValueError(f"Could not find 'Series ID' header in {path}")

        series_ids = [c.strip() for c in rows[sid_row_idx]]
        buckets: Dict[str, List[Tuple[pd.Timestamp, float]]] = {
            sid: [] for sid in series_ids[1:] if sid
        }
        for row in rows[sid_row_idx + 1 :]:
            if not row or not row[0].strip():
                continue
            dt = _parse_rba_date(row[0])
            if dt is None:
                continue
            for col_idx in range(1, min(len(row), len(series_ids))):
                sid = series_ids[col_idx]
                if not sid:
                    continue
                val = _parse_float(row[col_idx])
                if val is not None:
                    buckets[sid].append((dt, val))

        out: Dict[str, pd.Series] = {}
        for sid, pairs in buckets.items():
            if not pairs:
                continue
            s = pd.Series(
                [v for _, v in pairs],
                index=pd.DatetimeIndex([d for d, _ in pairs]),
                dtype=float,
            )
            s = s[~s.index.duplicated(keep="last")].sort_index()
            out[sid] = s
        return out

    def _parse_rba_f11_hist_xls(self, path: Path) -> Dict[str, pd.Series]:
        wb = xlrd.open_workbook(str(path))
        sh = wb.sheet_by_name("Data")
        sid_row_idx = None
        for r in range(min(20, sh.nrows)):
            if str(sh.cell_value(r, 0)).strip().lower() == "series id":
                sid_row_idx = r
                break
        if sid_row_idx is None:
            raise ValueError("Could not find 'Series ID' row in f11hist XLS")

        series_ids = [str(sh.cell_value(sid_row_idx, c)).strip() for c in range(sh.ncols)]
        buckets: Dict[str, List[Tuple[pd.Timestamp, float]]] = {
            sid: [] for sid in series_ids[1:] if sid
        }
        for r in range(sid_row_idx + 1, sh.nrows):
            cell = sh.cell(r, 0)
            dt = None
            if cell.ctype == xlrd.XL_CELL_DATE or (
                cell.ctype == xlrd.XL_CELL_NUMBER and cell.value > 20000
            ):
                try:
                    dt = to_month_end(xlrd.xldate_as_datetime(cell.value, wb.datemode))
                except Exception:
                    dt = None
            elif cell.ctype == xlrd.XL_CELL_TEXT:
                dt = _parse_rba_date(cell.value)
            if dt is None:
                continue
            for c in range(1, sh.ncols):
                sid = series_ids[c]
                if not sid:
                    continue
                val = _parse_float(sh.cell_value(r, c))
                if val is not None:
                    buckets[sid].append((dt, val))

        out: Dict[str, pd.Series] = {}
        for sid, pairs in buckets.items():
            if pairs:
                s = pd.Series(
                    [v for _, v in pairs],
                    index=pd.DatetimeIndex([d for d, _ in pairs]),
                    dtype=float,
                )
                out[sid] = s[~s.index.duplicated(keep="last")].sort_index()
        return out

    @staticmethod
    def _splice(modern: pd.Series, historical: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Splice modern series onto historical series (modern takes precedence where available)."""
        modern = modern.dropna()
        historical = historical.dropna()
        if modern.empty:
            return historical.copy(), pd.Series(False, index=historical.index)
        cutoff = modern.index.min()
        hist_part = historical[historical.index < cutoff]
        combined = pd.concat([hist_part, modern]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        spliced_flag = pd.Series(combined.index < cutoff, index=combined.index)
        return combined, spliced_flag

    def fetch_rba(self) -> Tuple[Dict[str, pd.Series], Dict[str, pd.Series]]:
        """Fetch and splice all requested RBA tables."""
        series_map: Dict[str, pd.Series] = {}
        splice_flags: Dict[str, pd.Series] = {}

        # 1. F11 historical (1969-2009) + F11 current (2010-present)
        f11_hist_path = self._download(RBA_URLS["f11hist"], "rba_f11hist_1969_2009.xls")
        f11_curr_path = self._download(RBA_URLS["f11"], "rba_f11_data.csv")
        self.resolved_urls["rba_f11hist"] = RBA_URLS["f11hist"]
        self.resolved_urls["rba_f11"] = RBA_URLS["f11"]

        f11_hist = self._parse_rba_f11_hist_xls(f11_hist_path)
        f11_curr = self._parse_rba_csv(f11_curr_path)

        for code, sid in [("rba_aud_usd", "FXRUSD"), ("rba_twi", "FXRTWI")]:
            spliced, flags = self._splice(f11_curr[sid], f11_hist[sid])
            series_map[code] = spliced
            splice_flags[code] = flags

        # 2. F1.1 Money Market Rates
        f11m_path = self._download(RBA_URLS["f1.1"], "rba_f1_1_data.csv")
        self.resolved_urls["rba_f1.1"] = RBA_URLS["f1.1"]
        f11m = self._parse_rba_csv(f11m_path)

        cash_spliced, cash_flags = self._splice(f11m["FIRMMCRT"], f11m["FIRMMCRI"])
        series_map["rba_cash_rate"] = cash_spliced
        splice_flags["rba_cash_rate"] = cash_flags
        series_map["rba_cash_rate_target"] = f11m["FIRMMCRT"]
        series_map["rba_interbank_cash_rate"] = f11m["FIRMMCRI"]
        series_map["rba_bab_90d"] = f11m["FIRMMBAB90"]
        spread_df = pd.concat(
            {"bab": f11m["FIRMMBAB90"], "cash": cash_spliced}, axis=1
        ).dropna()
        series_map["rba_bab90_cash_spread_bps"] = (spread_df["bab"] - spread_df["cash"]) * 100.0

        # 3. D1 Financial Aggregates — explicit splice of DGFACNF12/DGFACBNF12 onto DGFAC12/DGFACB12
        d1_path = self._download(RBA_URLS["d1"], "rba_d1_data.csv")
        self.resolved_urls["rba_d1"] = RBA_URLS["d1"]
        d1 = self._parse_rba_csv(d1_path)

        tot_cred, tot_flags = self._splice(d1["DGFACNF12"], d1["DGFAC12"])
        bus_cred, bus_flags = self._splice(d1["DGFACBNF12"], d1["DGFACB12"])
        series_map["rba_credit_total_yoy"] = tot_cred
        splice_flags["rba_credit_total_yoy"] = tot_flags
        series_map["rba_credit_business_yoy"] = bus_cred
        splice_flags["rba_credit_business_yoy"] = bus_flags

        d1_direct = {
            "rba_credit_housing_yoy": "DGFACH12",
            "rba_credit_owner_occ_yoy": "DGFACOH12",
            "rba_credit_investor_yoy": "DGFACIH12",
            "rba_credit_personal_yoy": "DGFACOP12",
            "rba_broad_money_yoy": "DGFABM12",
            "rba_m3_yoy": "DGFAM312",
            "rba_dgfac12_raw": "DGFAC12",
            "rba_dgfacnf12_raw": "DGFACNF12",
            "rba_dgfacb12_raw": "DGFACB12",
            "rba_dgfacbnf12_raw": "DGFACBNF12",
        }
        for code, sid in d1_direct.items():
            if sid in d1:
                series_map[code] = d1[sid]

        # 4. H1 GDP & Income
        h1_path = self._download(RBA_URLS["h1"], "rba_h1_data.csv")
        self.resolved_urls["rba_h1"] = RBA_URLS["h1"]
        h1 = self._parse_rba_csv(h1_path)
        for code, sid in {
            "rba_real_gdp_yoy": "GGDPCVGDPY",
            "rba_real_nonfarm_gdp_yoy": "GGDPCVGDPNFY",
            "rba_real_gdp_per_capita_yoy": "GGDPCVGDPFY",
            "rba_real_gdi_yoy": "GGDPCVRGDIY",
            "rba_nominal_gdp_yoy": "GGDPECCPGDPY",
            "rba_terms_of_trade": "GOPITT",
        }.items():
            if sid in h1:
                series_map[code] = h1[sid]

        # 5. H3 Monthly Activity Indicators
        h3_path = self._download(RBA_URLS["h3"], "rba_h3_data.csv")
        self.resolved_urls["rba_h3"] = RBA_URLS["h3"]
        h3 = self._parse_rba_csv(h3_path)
        for code, sid in {
            "rba_dwelling_approvals": "GISPSDA",
            "rba_nonres_building_approvals": "GISPSNBA",
            "rba_consumer_sentiment": "GICWMICS",
            "rba_business_conditions": "GICNBC",
        }.items():
            if sid in h3:
                series_map[code] = h3[sid]

        # 6. H5 Labour Force
        h5_path = self._download(RBA_URLS["h5"], "rba_h5_data.csv")
        self.resolved_urls["rba_h5"] = RBA_URLS["h5"]
        h5 = self._parse_rba_csv(h5_path)
        for code, sid in {
            "rba_unemployment_rate": "GLFSURSA",
            "rba_employment_yoy": "GLFSEPTSYP",
            "rba_participation_rate": "GLFSPRSA",
            "rba_emp_to_pop": "GLFSEPTPOP",
            "rba_hours_worked_yoy": "GLFMHWTRYP",
            "rba_job_vacancies": "GLFOSVT",
            "rba_vacancies_to_lf": "GLFOSVTLF",
        }.items():
            if sid in h5:
                series_map[code] = h5[sid]

        # 7. I2 Commodity Prices
        i2_path = self._download(RBA_URLS["i2"], "rba_i2_data.csv")
        self.resolved_urls["rba_i2"] = RBA_URLS["i2"]
        i2 = self._parse_rba_csv(i2_path)
        for code, sid in {
            "rba_commodity_aud": "GRCPAIAD",
            "rba_commodity_usd": "GRCPAIUSD",
            "rba_bulk_commodities_aud": "GRCPBCAD",
        }.items():
            if sid in i2:
                series_map[code] = i2[sid]

        return series_map, splice_flags

    # ------------------------------------------------------------------
    # ABS Parsers (Dynamic Latest-Release Discovery)
    # ------------------------------------------------------------------
    def _discover_abs_xlsx(self, page_url: str, filename_pattern: str) -> str:
        html = self._fetch_text(page_url)
        hrefs = re.findall(r'href="([^"]+\.xlsx)"', html, flags=re.IGNORECASE)
        regex = re.compile(filename_pattern, flags=re.IGNORECASE)
        matches = [h for h in hrefs if regex.search(h)]
        if not matches:
            raise RuntimeError(
                f"Could not locate workbook matching '{filename_pattern}' on {page_url}"
            )
        return urljoin("https://www.abs.gov.au", matches[0])

    def _parse_abs_xlsx(
        self, path: Path, target_series: Dict[str, str]
    ) -> Dict[str, pd.Series]:
        """Extract specific ABS Series IDs across all Data* sheets."""
        wanted_by_sid = {sid: code for code, sid in target_series.items()}
        found: Dict[str, pd.Series] = {}

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        try:
            for sh_name in wb.sheetnames:
                if not sh_name.lower().startswith("data"):
                    continue
                sh = wb[sh_name]
                rows_iter = sh.iter_rows(values_only=True)
                header_rows = []
                sid_row_idx = None
                for idx in range(15):
                    try:
                        r = next(rows_iter)
                    except StopIteration:
                        break
                    header_rows.append(r)
                    if r and r[0] is not None and str(r[0]).strip().lower() == "series id":
                        sid_row_idx = idx
                        break
                if sid_row_idx is None:
                    continue

                sid_row = header_rows[sid_row_idx]
                col_map: Dict[int, str] = {}
                for c, cell_val in enumerate(sid_row):
                    if c == 0 or cell_val is None:
                        continue
                    sid = str(cell_val).strip()
                    if sid in wanted_by_sid:
                        col_map[c] = wanted_by_sid[sid]
                if not col_map:
                    continue

                buckets: Dict[str, List[Tuple[pd.Timestamp, float]]] = {
                    code: [] for code in col_map.values()
                }
                for r in rows_iter:
                    if not r or r[0] is None:
                        continue
                    dt_raw = r[0]
                    if isinstance(dt_raw, datetime):
                        dt = to_month_end(dt_raw)
                    else:
                        dt = _parse_rba_date(str(dt_raw))
                    if dt is None:
                        continue
                    for c, code in col_map.items():
                        if c < len(r):
                            val = _parse_float(r[c])
                            if val is not None:
                                buckets[code].append((dt, val))

                for code, pairs in buckets.items():
                    if pairs:
                        s = pd.Series(
                            [v for _, v in pairs],
                            index=pd.DatetimeIndex([d for d, _ in pairs]),
                            dtype=float,
                        )
                        found[code] = s[~s.index.duplicated(keep="last")].sort_index()
        finally:
            wb.close()

        missing = set(target_series.keys()) - set(found.keys())
        if missing:
            logger.warning("Missing expected series in %s: %s", path.name, sorted(missing))
        return found

    def fetch_abs(self) -> Dict[str, pd.Series]:
        """Dynamically discover latest-release ABS workbooks and extract all target series."""
        series_map: Dict[str, pd.Series] = {}

        abs_targets: Dict[str, Tuple[str, Dict[str, str]]] = {
            "labour_force": (
                "abs_62020X28.xlsx",
                {
                    "abs_underemployment_rate": "A85255725J",
                    "abs_underutilisation_rate": "A85255726K",
                    "abs_unemployment_rate": "A84423050A",
                },
            ),
            "capex": (
                "abs_07_volume_sa_capex.xlsx",
                {
                    "abs_capex_total_vol": "A124797537K",
                    "abs_capex_buildings_vol": "A124797535F",
                    "abs_capex_equipment_vol": "A124797536J",
                    "abs_capex_mining_vol": "A3515959C",
                    "abs_capex_nonmining_vol": "A124798317A",
                },
            ),
            "mhsi": (
                "abs_5682001_mhsi.xlsx",
                {
                    "abs_mhsi_total": "A130200584T",
                    "abs_mhsi_mom_pct": "A130200586W",
                    "abs_mhsi_yoy_pct": "A130200588A",
                    "abs_mhsi_discretionary": "A130200740J",
                },
            ),
            "lending": (
                "abs_560101_lending.xlsx",
                {
                    "abs_lending_housing_total": "A130268891F",
                    "abs_lending_owner_occ": "A130268885K",
                    "abs_lending_investor": "A130268494A",
                    "abs_lending_fhb": "A130268483V",
                },
            ),
            "nat_accounts": (
                "abs_5206001_key_aggregates.xlsx",
                {
                    "abs_gdp_per_capita_cvm": "A2304404C",
                    "abs_gdp_per_capita_qoq_pct": "A2304372W",
                    "abs_gdp_cvm": "A2304402X",
                    "abs_gdp_qoq_pct": "A2304370T",
                    "abs_household_saving_ratio": "A2323382F",
                    "abs_domestic_final_demand_idx": "A2304198A",
                },
            ),
            "dwellings": (
                "abs_643201_dwellings.xlsx",
                {
                    "abs_mean_dwelling_price": "A83728647F",
                },
            ),
        }

        for key, (cache_name, target_series) in abs_targets.items():
            cfg = ABS_SOURCES[key]
            cache_path = self.raw_dir / cache_name
            if self.use_cache and cache_path.exists() and cache_path.stat().st_size > 0:
                path = cache_path
                self.resolved_urls[f"abs_{key}"] = cfg["page"]
            else:
                url = self._discover_abs_xlsx(cfg["page"], cfg["filename_pattern"])
                self.resolved_urls[f"abs_{key}"] = url
                path = self._download(url, cache_name)
            extracted = self._parse_abs_xlsx(path, target_series)
            series_map.update(extracted)

        return series_map

    # ------------------------------------------------------------------
    # APRA Parser (Tab 1b Property Exposures)
    # ------------------------------------------------------------------
    def _discover_apra_property_xlsx(self) -> str:
        html = self._fetch_text(APRA_PAGE_URL)
        hrefs = re.findall(r'href="([^"]+\.xlsx)"', html, flags=re.IGNORECASE)
        candidates = [
            h
            for h in hrefs
            if "property" in h.lower()
            and "exposure" in h.lower()
            and "historical" not in h.lower()
        ]
        if not candidates:
            raise RuntimeError(
                f"Could not find APRA Property Exposures workbook on {APRA_PAGE_URL}"
            )
        # Prefer the latest /system/files/YYYY-MM/... link
        def sort_key(link: str) -> str:
            m = re.search(r"/(\d{4}-\d{2})/", link)
            return m.group(1) if m else ""

        candidates.sort(key=sort_key, reverse=True)
        return urljoin("https://www.apra.gov.au", candidates[0])

    def fetch_apra(self) -> Dict[str, pd.Series]:
        """Download latest APRA ADI Property Exposures and parse Tab 1b arrears."""
        cache_name = "apra_property_exposures.xlsx"
        cache_path = self.raw_dir / cache_name
        if self.use_cache and cache_path.exists() and cache_path.stat().st_size > 0:
            path = cache_path
            self.resolved_urls["apra_property_exposures"] = APRA_PAGE_URL
        else:
            url = self._discover_apra_property_xlsx()
            self.resolved_urls["apra_property_exposures"] = url
            path = self._download(url, cache_name)

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        try:
            tab_name = next(
                (s for s in wb.sheetnames if s.strip().lower() == "tab 1b"), None
            )
            if tab_name is None:
                tab_name = next((s for s in wb.sheetnames if "1b" in s.lower()), None)
            if tab_name is None:
                raise RuntimeError(f"Tab 1b not found in APRA workbook: {wb.sheetnames}")

            sh = wb[tab_name]
            rows = list(sh.iter_rows(values_only=True))
        finally:
            wb.close()

        # Find date header row (row containing datetime quarter-end dates)
        date_row_idx = None
        col_dates: Dict[int, pd.Timestamp] = {}
        for r_idx, r in enumerate(rows[:15]):
            dates_found = {}
            for c_idx, val in enumerate(r):
                if isinstance(val, datetime):
                    dates_found[c_idx] = to_month_end(val)
                elif isinstance(val, str) and re.match(r"^\d{4}-\d{2}-\d{2}", val.strip()):
                    dates_found[c_idx] = to_month_end(val.strip()[:10])
            if len(dates_found) >= 5:
                date_row_idx = r_idx
                col_dates = dates_found
                break

        if date_row_idx is None:
            raise RuntimeError("Could not locate quarter-end date header in APRA Tab 1b")

        def extract_row(pattern: str) -> pd.Series:
            regex = re.compile(pattern, flags=re.IGNORECASE)
            for r in rows[date_row_idx + 1 :]:
                label = str(r[0] or "").strip()
                if regex.search(label):
                    pairs = []
                    for c_idx, dt in col_dates.items():
                        if c_idx < len(r):
                            v = _parse_float(r[c_idx])
                            if v is not None:
                                pairs.append((dt, v))
                    if pairs:
                        return pd.Series(
                            [v for _, v in pairs],
                            index=pd.DatetimeIndex([d for d, _ in pairs]),
                            dtype=float,
                        ).sort_index()
            raise RuntimeError(f"Could not find row matching '{pattern}' in APRA Tab 1b")

        # Note: APRA spells "Total credit oustanding" without the second 't' in Tab 1b
        total_outstanding = extract_row(r"^total credit ou[t]?standing$")
        loans_30_89 = extract_row(r"loans\s*30\s*[-–]\s*89\s*days\s*past\s*due")
        npl_90plus = extract_row(r"^non-performing loans$|^past due 90")
        offset_bal = extract_row(r"^balances in offset accounts$")

        df = pd.DataFrame(
            {
                "total": total_outstanding,
                "arr_30_89": loans_30_89,
                "npl_90": npl_90plus,
                "offset": offset_bal,
            }
        ).dropna(subset=["total"])

        return {
            "apra_mortgage_outstanding_m": df["total"].dropna(),
            "apra_arrears_90plus_pct": (df["npl_90"] / df["total"] * 100.0).dropna(),
            "apra_arrears_30_89d_pct": (df["arr_30_89"] / df["total"] * 100.0).dropna(),
            "apra_arrears_total_30plus_pct": (
                (df["npl_90"] + df["arr_30_89"]) / df["total"] * 100.0
            ).dropna(),
            "apra_offset_share_pct": (df["offset"] / df["total"] * 100.0).dropna(),
        }

    # ------------------------------------------------------------------
    # Manual CSV Templates Parser
    # ------------------------------------------------------------------
    def fetch_manual(self) -> Dict[str, pd.Series]:
        """Load any user-populated rows from data/manual/*.csv templates."""
        series_map: Dict[str, pd.Series] = {}

        specs = [
            (
                "sp_global_pmi.csv",
                {
                    "composite_pmi": "manual_sp_composite_pmi",
                    "manufacturing_pmi": "manual_sp_manufacturing_pmi",
                    "services_pmi": "manual_sp_services_pmi",
                },
                False,
            ),
            (
                "ai_group_industry_index.csv",
                {"industry_index": "manual_aigroup_industry_idx"},
                False,
            ),
            (
                "westpac_mi_leading_index.csv",
                {"leading_index_6m_ann_pct": "manual_westpac_mi_leading_6m"},
                False,
            ),
            (
                "auction_clearance_rates.csv",
                {"combined_capitals_pct": "manual_auction_clearance_capitals"},
                True,  # aggregate weekly observations to monthly average
            ),
        ]

        for filename, col_mapping, resample_monthly in specs:
            path = MANUAL_DIR / filename
            if not path.exists():
                continue
            lines = [
                ln
                for ln in path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
            if len(lines) <= 1:
                # Header only — template not yet populated
                continue
            df = pd.read_csv(io.StringIO("\n".join(lines)))
            if "date" not in df.columns or df.empty:
                continue
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            if df.empty:
                continue
            for col, code in col_mapping.items():
                if col not in df.columns:
                    continue
                vals = pd.to_numeric(df[col], errors="coerce")
                sub = pd.Series(vals.values, index=pd.DatetimeIndex(df["date"])).dropna()
                if sub.empty:
                    continue
                if resample_monthly:
                    sub = sub.resample("ME").mean().dropna()
                else:
                    sub.index = pd.DatetimeIndex([to_month_end(d) for d in sub.index])
                    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
                series_map[code] = sub

        return series_map

    # ------------------------------------------------------------------
    # Unified Fetch Entrypoint
    # ------------------------------------------------------------------
    def fetch_all(self) -> Tuple[Dict[str, pd.Series], Dict[str, pd.Series]]:
        """Pull all RBA, ABS, APRA, and manual series clipped to 1976-present."""
        all_series: Dict[str, pd.Series] = {}
        all_splices: Dict[str, pd.Series] = {}

        rba_series, rba_splices = self.fetch_rba()
        all_series.update(rba_series)
        all_splices.update(rba_splices)

        all_series.update(self.fetch_abs())
        all_series.update(self.fetch_apra())
        all_series.update(self.fetch_manual())

        start_ts = pd.Timestamp(START_DATE)
        clipped_series: Dict[str, pd.Series] = {}
        clipped_splices: Dict[str, pd.Series] = {}
        for code, s in all_series.items():
            s_clean = s.dropna()
            s_clean = s_clean[s_clean.index >= start_ts].sort_index()
            clipped_series[code] = s_clean
            if code in all_splices:
                fl = all_splices[code].reindex(s_clean.index).fillna(False).astype(bool)
                clipped_splices[code] = fl

        return clipped_series, clipped_splices
