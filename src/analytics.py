"""Quantitative macro analytics: Sahm Rule, 8-pillar Recession Stress Composite, and 12-month forecasts."""

from __future__ import annotations

import logging
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .config import AU_TECHNICAL_RECESSIONS, SERIES_CATALOG, START_DATE

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

PILLAR_WEIGHTS: Dict[str, float] = {
    "pillar_labour": 0.22,
    "pillar_growth": 0.18,
    "pillar_credit_rates": 0.15,
    "pillar_housing": 0.14,
    "pillar_sentiment": 0.11,
    "pillar_capex_spend": 0.08,
    "pillar_external": 0.07,
    "pillar_arrears": 0.05,
}

PILLAR_LABELS: Dict[str, str] = {
    "pillar_labour": "Labour Slack & Sahm",
    "pillar_growth": "GDP & Per-Capita Growth",
    "pillar_credit_rates": "Credit & Policy Impulse",
    "pillar_housing": "Housing & Approvals",
    "pillar_sentiment": "Business & Consumer Sentiment",
    "pillar_capex_spend": "CAPEX & Household Spend",
    "pillar_external": "Commodities, ToT & AUD",
    "pillar_arrears": "APRA Mortgage Arrears",
}

FORECAST_SERIES: List[str] = [
    "recession_stress_composite",
    "abs_unemployment_rate",
    "abs_underemployment_rate",
    "rba_cash_rate",
    "rba_credit_total_yoy",
    "rba_credit_business_yoy",
    "rba_credit_housing_yoy",
    "rba_real_gdp_yoy",
    "rba_real_gdp_per_capita_yoy",
    "abs_gdp_per_capita_cvm",
    "abs_capex_total_vol",
    "abs_mhsi_yoy_pct",
    "rba_dwelling_approvals",
    "abs_lending_housing_total",
    "abs_mean_dwelling_price",
    "apra_arrears_90plus_pct",
    "apra_arrears_30_89d_pct",
    "rba_consumer_sentiment",
    "rba_business_conditions",
    "rba_commodity_aud",
    "rba_aud_usd",
]


def _robust_z(series: pd.Series, clip: float = 3.0) -> pd.Series:
    """Compute robust z-score using median and MAD/IQR fallback to avoid COVID outlier distortion."""
    s = series.dropna()
    if len(s) < 12:
        return pd.Series(np.nan, index=series.index)
    med = float(s.median())
    q75, q25 = float(s.quantile(0.75)), float(s.quantile(0.25))
    iqr_std = (q75 - q25) / 1.349
    mad_std = float((s - med).abs().median()) * 1.4826
    scale = max(iqr_std, mad_std, float(s.std()) * 0.5, 1e-6)
    z = (series - med) / scale
    return z.clip(-clip, clip)


def _to_monthly_ffill(s: pd.Series | None, idx: pd.DatetimeIndex, limit: int = 4) -> pd.Series:
    if s is None or s.empty:
        return pd.Series(np.nan, index=idx)
    aligned = s.reindex(idx.union(s.index)).sort_index().ffill(limit=limit)
    return aligned.reindex(idx)


def _yoy_pct(s: pd.Series | None, periods: int) -> pd.Series:
    if s is None or s.empty:
        return pd.Series(dtype=float)
    return (s / s.shift(periods) - 1.0) * 100.0


def _detect_per_capita_recessions(qoq_pc: pd.Series | None) -> List[dict]:
    """Identify episodes of 2+ consecutive negative quarters of Real GDP per capita QoQ%."""
    if qoq_pc is None or qoq_pc.dropna().empty:
        return []
    s = qoq_pc.dropna().sort_index()
    episodes: List[dict] = []
    run: List[pd.Timestamp] = []
    for dt, val in s.items():
        if val < 0:
            run.append(dt)
        else:
            if len(run) >= 2:
                episodes.append(
                    {
                        "name": f"Per-Capita Contraction ({run[0].year}-{run[-1].year})"
                        if run[0].year != run[-1].year
                        else f"Per-Capita Contraction ({run[0].year})",
                        "start": run[0].strftime("%Y-%m-%d"),
                        "end": run[-1].strftime("%Y-%m-%d"),
                        "quarters": len(run),
                    }
                )
            run = []
    if len(run) >= 2:
        episodes.append(
            {
                "name": f"Per-Capita Contraction ({run[0].year}-{run[-1].year})"
                if run[0].year != run[-1].year
                else f"Per-Capita Contraction ({run[0].year})",
                "start": run[0].strftime("%Y-%m-%d"),
                "end": run[-1].strftime("%Y-%m-%d"),
                "quarters": len(run),
            }
        )
    return episodes


def _classify_regime(score: float) -> str:
    if pd.isna(score):
        return "Insufficient Data"
    if score >= 70.0:
        return "High / Recessionary Stress"
    if score >= 52.0:
        return "Elevated / Watch"
    if score >= 35.0:
        return "Moderate / Late-Cycle"
    return "Low / Expansion"


def _calibrate_recession_probability(
    df: pd.DataFrame,
) -> Tuple[pd.Series, dict]:
    """Calibrate 12-month recession/downturn probability via regularized logistic regression."""
    # Binary event: official technical recession OR per-capita recession within next 12 months
    in_stress_event = (
        (df["technical_recession_flag"] == 1) | (df["per_capita_recession_flag"] == 1)
    ).astype(int)
    # Forward 12-month window
    y_fwd = (
        in_stress_event.iloc[::-1]
        .rolling(12, min_periods=1)
        .max()
        .iloc[::-1]
        .shift(-1)
    )

    feats = pd.DataFrame(
        {
            "comp": (df["recession_stress_composite"] - 40.0) / 15.0,
            "sahm": df["sahm_indicator"].fillna(0.0),
            "comp_chg6": (df["recession_stress_composite"] - df["recession_stress_composite"].shift(6)).fillna(0.0) / 15.0,
        },
        index=df.index,
    )
    train_mask = y_fwd.notna() & feats["comp"].notna()
    X_train = feats.loc[train_mask].values
    y_train = y_fwd.loc[train_mask].values

    # Fit L2-regularized logistic regression with positive sign prior on stress
    X_aug = np.column_stack([np.ones(len(X_train)), X_train])

    def loss(beta: np.ndarray) -> float:
        logits = np.clip(X_aug @ beta, -20, 20)
        p = 1.0 / (1.0 + np.exp(-logits))
        bce = -np.mean(y_train * np.log(p + 1e-9) + (1 - y_train) * np.log(1 - p + 1e-9))
        reg = 0.02 * np.sum(beta[1:] ** 2)
        return float(bce + reg)

    res = minimize(
        loss,
        x0=np.array([-1.6, 1.2, 1.5, 0.2]),
        bounds=[(-6.0, 2.0), (0.2, 4.0), (0.0, 5.0), (0.0, 2.0)],
        method="L-BFGS-B",
    )
    beta = res.x

    # Predict across full sample
    X_all = np.column_stack([np.ones(len(feats)), feats.fillna(0.0).values])
    probs = 100.0 / (1.0 + np.exp(-np.clip(X_all @ beta, -20, 20)))
    prob_series = pd.Series(probs, index=df.index)
    prob_series[df["recession_stress_composite"].isna()] = np.nan

    # Compute ROC-AUC and Brier score on training window
    p_train = prob_series.loc[train_mask].values / 100.0
    brier = float(np.mean((p_train - y_train) ** 2))
    pos = p_train[y_train == 1]
    neg = p_train[y_train == 0]
    if len(pos) > 0 and len(neg) > 0:
        auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    else:
        auc = float("nan")

    diag = {
        "roc_auc": round(auc, 3),
        "brier_score": round(brier, 4),
        "event_base_rate_pct": round(float(y_train.mean() * 100.0), 1),
        "coefficients": {
            "intercept": round(float(beta[0]), 3),
            "composite": round(float(beta[1]), 3),
            "sahm": round(float(beta[2]), 3),
            "momentum_6m": round(float(beta[3]), 3),
        },
    }
    return prob_series, diag


def compute_derived_indicators(
    series_map: Dict[str, pd.Series],
) -> Tuple[pd.DataFrame, List[dict], dict]:
    """Compute Sahm Rule, 8-pillar Recession Stress Composite, and 12m recession probability."""
    all_dates = [s.index.max() for s in series_map.values() if not s.empty]
    max_dt = max(all_dates)
    monthly_idx = pd.date_range(start=pd.Timestamp(START_DATE), end=max_dt, freq="ME")

    # 1. Sahm Rule (full-precision ABS unemployment rate, backfilled with RBA H5 if needed)
    u_abs = series_map.get("abs_unemployment_rate", pd.Series(dtype=float))
    u_rba = series_map.get("rba_unemployment_rate", pd.Series(dtype=float))
    u_rate = u_abs.combine_first(u_rba).reindex(monthly_idx)
    u_ma3 = u_rate.rolling(3, min_periods=3).mean()
    u_min12 = u_ma3.rolling(12, min_periods=3).min()
    sahm_indicator = (u_ma3 - u_min12).round(4)
    sahm_triggered = (sahm_indicator >= 0.50).astype(float)
    sahm_triggered[sahm_indicator.isna()] = np.nan

    # Supplementary Underutilisation Sahm
    uu_rate = series_map.get("abs_underutilisation_rate", pd.Series(dtype=float)).reindex(monthly_idx)
    uu_ma3 = uu_rate.rolling(3, min_periods=3).mean()
    underutil_sahm = (uu_ma3 - uu_ma3.rolling(12, min_periods=3).min()).round(4)

    # 2. Technical & Per-Capita Recession Flags
    tech_flag = pd.Series(0, index=monthly_idx, dtype=int)
    for ep in AU_TECHNICAL_RECESSIONS:
        tech_flag.loc[pd.Timestamp(ep["start"]) : pd.Timestamp(ep["end"])] = 1

    pc_episodes = _detect_per_capita_recessions(series_map.get("abs_gdp_per_capita_qoq_pct"))
    pc_flag = pd.Series(0, index=monthly_idx, dtype=int)
    for ep in pc_episodes:
        # Cover full quarter range (start quarter - 2 months to end quarter)
        s_dt = pd.Timestamp(ep["start"]) - pd.offsets.MonthEnd(2)
        e_dt = pd.Timestamp(ep["end"])
        pc_flag.loc[s_dt:e_dt] = 1

    # 3. Build 8 Orthogonal Macro Stress Pillars (higher z = higher stress)
    # Pillar 1: Labour Slack & Sahm
    underemp = series_map.get("abs_underemployment_rate", pd.Series(dtype=float)).reindex(monthly_idx)
    emp_yoy = series_map.get("rba_employment_yoy", pd.Series(dtype=float)).reindex(monthly_idx)
    vac_lf = _to_monthly_ffill(series_map.get("rba_vacancies_to_lf"), monthly_idx, limit=4)
    p_labour = pd.concat(
        [
            _robust_z(sahm_indicator) * 1.3,
            _robust_z(underemp.diff(12)),
            _robust_z(-emp_yoy),
            _robust_z(-vac_lf.diff(12)),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 2: GDP & Per-Capita Growth
    gdp_yoy = _to_monthly_ffill(series_map.get("rba_real_gdp_yoy"), monthly_idx, limit=4)
    gdp_pc_yoy = _to_monthly_ffill(series_map.get("rba_real_gdp_per_capita_yoy"), monthly_idx, limit=4)
    hrs_yoy = series_map.get("rba_hours_worked_yoy", pd.Series(dtype=float)).reindex(monthly_idx)
    p_growth = pd.concat(
        [
            _robust_z(-gdp_yoy),
            _robust_z(-gdp_pc_yoy) * 1.2,
            _robust_z(-hrs_yoy),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 3: Credit Impulse & Monetary Tightening
    cash_rate = series_map.get("rba_cash_rate", pd.Series(dtype=float)).reindex(monthly_idx)
    cred_tot = series_map.get("rba_credit_total_yoy", pd.Series(dtype=float)).reindex(monthly_idx)
    cred_bus = series_map.get("rba_credit_business_yoy", pd.Series(dtype=float)).reindex(monthly_idx)
    bab_spread = series_map.get("rba_bab90_cash_spread_bps", pd.Series(dtype=float)).reindex(monthly_idx)
    p_credit_rates = pd.concat(
        [
            _robust_z(cash_rate.diff(12).shift(6)),  # 6m lagged monetary tightening impulse
            _robust_z(-cred_tot),
            _robust_z(-cred_tot.diff(12)),
            _robust_z(-cred_bus),
            _robust_z(bab_spread),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 4: Housing & Construction Cycle
    dwell_app = series_map.get("rba_dwelling_approvals", pd.Series(dtype=float)).reindex(monthly_idx)
    dwell_app_yoy = _yoy_pct(dwell_app.rolling(3).mean(), 12)
    lending_tot = series_map.get("abs_lending_housing_total")
    lending_yoy = _to_monthly_ffill(_yoy_pct(lending_tot, 4), monthly_idx, limit=4)
    dwell_px = series_map.get("abs_mean_dwelling_price")
    dwell_px_yoy = _to_monthly_ffill(_yoy_pct(dwell_px, 4), monthly_idx, limit=4)
    p_housing = pd.concat(
        [
            _robust_z(-dwell_app_yoy),
            _robust_z(-lending_yoy),
            _robust_z(-dwell_px_yoy),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 5: Business & Consumer Sentiment
    bus_cond = series_map.get("rba_business_conditions", pd.Series(dtype=float)).reindex(monthly_idx)
    cons_sent = series_map.get("rba_consumer_sentiment", pd.Series(dtype=float)).reindex(monthly_idx)
    p_sentiment = pd.concat(
        [
            _robust_z(-bus_cond),
            _robust_z(-cons_sent),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 6: Investment (CAPEX) & Household Spending (MHSI)
    capex_vol = series_map.get("abs_capex_total_vol")
    capex_yoy = _to_monthly_ffill(_yoy_pct(capex_vol, 4), monthly_idx, limit=4)
    mhsi_yoy = series_map.get("abs_mhsi_yoy_pct", pd.Series(dtype=float)).reindex(monthly_idx)
    p_capex_spend = pd.concat(
        [
            _robust_z(-capex_yoy),
            _robust_z(-mhsi_yoy),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 7: External & Commodities
    comm_aud = series_map.get("rba_commodity_aud", pd.Series(dtype=float)).reindex(monthly_idx)
    comm_yoy = _yoy_pct(comm_aud, 12)
    tot_q = series_map.get("rba_terms_of_trade")
    tot_yoy = _to_monthly_ffill(_yoy_pct(tot_q, 4), monthly_idx, limit=4)
    aud_usd = series_map.get("rba_aud_usd", pd.Series(dtype=float)).reindex(monthly_idx)
    aud_yoy = _yoy_pct(aud_usd, 12)
    p_external = pd.concat(
        [
            _robust_z(-comm_yoy),
            _robust_z(-tot_yoy),
            _robust_z(-aud_yoy),
        ],
        axis=1,
    ).mean(axis=1)

    # Pillar 8: APRA Mortgage Arrears Stress (2019-present)
    arr_90 = _to_monthly_ffill(series_map.get("apra_arrears_90plus_pct"), monthly_idx, limit=6)
    arr_30_89 = _to_monthly_ffill(series_map.get("apra_arrears_30_89d_pct"), monthly_idx, limit=6)
    arr_tot = _to_monthly_ffill(series_map.get("apra_arrears_total_30plus_pct"), monthly_idx, limit=6)
    p_arrears = pd.concat(
        [
            _robust_z(arr_90),
            _robust_z(arr_30_89),
            _robust_z(arr_tot.diff(12)),
        ],
        axis=1,
    ).mean(axis=1)

    pillars_df = pd.DataFrame(
        {
            "pillar_labour": p_labour,
            "pillar_growth": p_growth,
            "pillar_credit_rates": p_credit_rates,
            "pillar_housing": p_housing,
            "pillar_sentiment": p_sentiment,
            "pillar_capex_spend": p_capex_spend,
            "pillar_external": p_external,
            "pillar_arrears": p_arrears,
        },
        index=monthly_idx,
    )

    # Carry forward up to 1 month at the ragged reporting edge (e.g., RBA Nov data published ahead of ABS Nov data)
    pillars_df = pillars_df.ffill(limit=1)

    # Dynamic weight renormalization across available pillars at each month
    w_vec = pd.Series(PILLAR_WEIGHTS)
    weighted_sum = pd.Series(0.0, index=monthly_idx)
    active_w_sum = pd.Series(0.0, index=monthly_idx)
    for col, w in w_vec.items():
        valid = pillars_df[col].notna()
        weighted_sum = weighted_sum + pillars_df[col].fillna(0.0) * w
        active_w_sum = active_w_sum + valid.astype(float) * w

    raw_z_comp = weighted_sum / active_w_sum.replace(0.0, np.nan)
    # Require at least 35% of pillar weight available
    raw_z_comp[active_w_sum < 0.35] = np.nan
    smooth_z = raw_z_comp.ewm(span=3, min_periods=1).mean()

    # Map z-score to 0-100 Stress Composite (expansion median ~30-35, elevated >52, recessionary >70)
    composite_0_100 = 100.0 / (1.0 + np.exp(-1.55 * (smooth_z - 0.38)))
    composite_0_100 = composite_0_100.clip(1.0, 99.0).round(2)

    derived = pd.DataFrame(
        {
            "sahm_indicator": sahm_indicator,
            "sahm_triggered": sahm_triggered,
            "underutil_sahm": underutil_sahm,
            "recession_stress_composite": composite_0_100,
            "technical_recession_flag": tech_flag,
            "per_capita_recession_flag": pc_flag,
        },
        index=monthly_idx,
    ).join(pillars_df.round(3))

    derived["stress_regime"] = derived["recession_stress_composite"].apply(_classify_regime)
    prob_series, prob_diag = _calibrate_recession_probability(derived)
    derived["recession_prob_12m"] = prob_series.round(2)

    return derived, pc_episodes, prob_diag


# ------------------------------------------------------------------
# 12-Month Statistical Forecasting Engine
# ------------------------------------------------------------------
SERIES_BOUNDS: Dict[str, Tuple[float | None, float | None]] = {
    "recession_stress_composite": (1.0, 99.0),
    "abs_unemployment_rate": (1.5, 18.0),
    "abs_underemployment_rate": (1.5, 20.0),
    "rba_cash_rate": (0.10, 22.0),
    "apra_arrears_90plus_pct": (0.10, 10.0),
    "apra_arrears_30_89d_pct": (0.10, 10.0),
    "rba_dwelling_approvals": (4.0, 35.0),
    "rba_aud_usd": (0.35, 1.35),
    "rba_commodity_aud": (15.0, 250.0),
    "rba_consumer_sentiment": (45.0, 145.0),
    "abs_mean_dwelling_price": (200.0, 2500.0),
    "abs_capex_total_vol": (10000.0, 120000.0),
    "abs_lending_housing_total": (15000.0, 200000.0),
    "abs_gdp_per_capita_cvm": (10000.0, 50000.0),
}


def _forecast_single_series(
    code: str,
    s: pd.Series,
    frequency: str,
) -> pd.DataFrame:
    """Fit damped-trend ETS / AR(2) ensemble and produce 12-month forecast with calibrated 80/95% fans."""
    clean = s.dropna().sort_index()
    if len(clean) < 12:
        return pd.DataFrame()

    # Use recent regime window (up to 20 years for monthly, 25 years for quarterly) for modern dynamics
    max_obs = 240 if frequency == "M" else 100
    train = clean.iloc[-max_obs:].copy()

    steps = 12 if frequency == "M" else 4
    step_months = 1 if frequency == "M" else 3
    freq_str = "ME" if frequency == "M" else "QE"

    # Reindex to strictly regular frequency for statsmodels
    reg_idx = pd.date_range(train.index.min(), train.index.max(), freq=freq_str)
    y = train.reindex(reg_idx).interpolate(limit=2).dropna()
    if len(y) < 12:
        return pd.DataFrame()

    lo_b, hi_b = SERIES_BOUNDS.get(code, (None, None))

    # Candidate 1: Damped Holt Exponential Smoothing (robust for macro levels & rates)
    point = None
    resid_std = None
    model_name = "ETS(A,Ad,N)"
    damp_phi = 0.72 if code in {"rba_cash_rate", "recession_stress_composite"} else 0.80

    try:
        ets = ExponentialSmoothing(
            y.values,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True, damping_trend=damp_phi)
        fc_ets = np.asarray(ets.forecast(steps), dtype=float)
        resid_ets = np.asarray(ets.resid, dtype=float)
        q95 = np.nanpercentile(np.abs(resid_ets), 95)
        trimmed = resid_ets[np.abs(resid_ets) <= q95]
        sigma_ets = float(np.nanstd(trimmed)) if len(trimmed) > 6 else float(np.nanstd(resid_ets))
        point = fc_ets
        resid_std = max(sigma_ets, float(np.nanstd(y.values)) * 0.04, 1e-4)
    except Exception:
        point = None

    # Candidate 2: SARIMAX(2,0,0) mean-reverting blend for stationary/bounded rates & composites
    stationary_like = code in {
        "recession_stress_composite",
        "rba_real_gdp_yoy",
        "rba_real_gdp_per_capita_yoy",
        "rba_credit_total_yoy",
        "rba_credit_business_yoy",
        "rba_credit_housing_yoy",
        "rba_consumer_sentiment",
        "rba_business_conditions",
        "abs_mhsi_yoy_pct",
    }
    if stationary_like or point is None:
        try:
            ar_mod = SARIMAX(
                y.values,
                order=(2, 0, 0),
                trend="c",
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False, maxiter=80)
            fc_ar = np.asarray(ar_mod.forecast(steps), dtype=float)
            resid_ar = np.asarray(ar_mod.resid[2:], dtype=float)
            q95 = np.nanpercentile(np.abs(resid_ar), 95)
            trimmed = resid_ar[np.abs(resid_ar) <= q95]
            sigma_ar = float(np.nanstd(trimmed)) if len(trimmed) > 6 else float(np.nanstd(resid_ar))

            if point is not None and stationary_like:
                point = 0.45 * point + 0.55 * fc_ar
                resid_std = 0.45 * resid_std + 0.55 * max(sigma_ar, 1e-4)
                model_name = "Ensemble(ETS-Damped + AR2)"
            else:
                point = fc_ar
                resid_std = max(sigma_ar, 1e-4)
                model_name = "AR(2)"
        except Exception:
            if point is None:
                last_v = float(y.iloc[-1])
                point = np.full(steps, last_v)
                resid_std = max(float(y.diff().dropna().std()), 1e-4)
                model_name = "Naive-RW"

    # Build empirically calibrated expanding fan intervals using historical h-step change dispersion
    last_date = y.index[-1]
    fc_dates = pd.date_range(
        last_date + pd.offsets.MonthEnd(step_months),
        periods=steps,
        freq=freq_str,
    )

    records = []
    for i, dt in enumerate(fc_dates):
        h_steps = i + 1
        h_months = h_steps * step_months
        # Empirical h-step trimmed volatility prevents artificially narrow fans on smoothed composites
        h_diffs = y.diff(h_steps).dropna().values
        if len(h_diffs) >= 12:
            dq95 = np.nanpercentile(np.abs(h_diffs), 95)
            emp_h_std = float(np.nanstd(h_diffs[np.abs(h_diffs) <= dq95]))
        else:
            emp_h_std = resid_std * np.sqrt(h_steps)
        model_h_std = resid_std * np.sqrt(h_steps)
        se = max(0.55 * model_h_std + 0.45 * emp_h_std, model_h_std * 0.8, 1e-4)

        pt = float(point[i])
        l80, u80 = pt - 1.2816 * se, pt + 1.2816 * se
        l95, u95 = pt - 1.9600 * se, pt + 1.9600 * se

        if lo_b is not None:
            pt = max(lo_b, pt)
            l80 = max(lo_b, l80)
            l95 = max(lo_b, l95)
        if hi_b is not None:
            pt = min(hi_b, pt)
            u80 = min(hi_b, u80)
            u95 = min(hi_b, u95)

        records.append(
            {
                "series_code": code,
                "forecast_date": dt.strftime("%Y-%m-%d"),
                "horizon_months": h_months,
                "point_forecast": round(pt, 4),
                "lower_80": round(l80, 4),
                "upper_80": round(u80, 4),
                "lower_95": round(l95, 4),
                "upper_95": round(u95, 4),
                "model_name": model_name,
            }
        )

    return pd.DataFrame(records)


def generate_forecasts(
    series_map: Dict[str, pd.Series],
    derived_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate 12-month forecasts for key macro indicators, stress composite, and Sahm Rule."""
    frames: List[pd.DataFrame] = []

    for code in FORECAST_SERIES:
        if code == "recession_stress_composite":
            s = derived_df["recession_stress_composite"]
            freq = "M"
        else:
            s = series_map.get(code)
            spec = SERIES_CATALOG.get(code)
            freq = spec.frequency if spec else "M"
        if s is None or s.dropna().empty:
            continue
        fc = _forecast_single_series(code, s, freq)
        if not fc.empty:
            frames.append(fc)

    # Derive coherent 12-month Sahm Rule projection from forecasted Unemployment Rate
    u_hist = series_map.get("abs_unemployment_rate", pd.Series(dtype=float)).dropna().sort_index()
    u_fc_df = next((f for f in frames if not f.empty and f["series_code"].iloc[0] == "abs_unemployment_rate"), None)
    if not u_hist.empty and u_fc_df is not None:
        sahm_rows = []
        for col_name, key in [
            ("point_forecast", "pt"),
            ("lower_80", "l80"),
            ("upper_80", "u80"),
            ("lower_95", "l95"),
            ("upper_95", "u95"),
        ]:
            fc_s = pd.Series(
                u_fc_df[col_name].values,
                index=pd.DatetimeIndex(pd.to_datetime(u_fc_df["forecast_date"])),
            )
            combined = pd.concat([u_hist.iloc[-24:], fc_s])
            ma3 = combined.rolling(3).mean()
            sahm_path = (ma3 - ma3.rolling(12).min()).loc[fc_s.index]
            sahm_rows.append((key, sahm_path))

        s_dict = dict(sahm_rows)
        sahm_fc = pd.DataFrame(
            {
                "series_code": "sahm_indicator",
                "forecast_date": u_fc_df["forecast_date"].values,
                "horizon_months": u_fc_df["horizon_months"].values,
                "point_forecast": np.round(s_dict["pt"].values, 4),
                "lower_80": np.round(np.minimum(s_dict["l80"].values, s_dict["pt"].values), 4),
                "upper_80": np.round(np.maximum(s_dict["u80"].values, s_dict["pt"].values), 4),
                "lower_95": np.round(np.minimum(s_dict["l95"].values, s_dict["pt"].values), 4),
                "upper_95": np.round(np.maximum(s_dict["u95"].values, s_dict["pt"].values), 4),
                "model_name": "Derived from Unemployment Forecast",
            }
        )
        frames.append(sahm_fc)

    if not frames:
        return pd.DataFrame(
            columns=[
                "series_code",
                "forecast_date",
                "horizon_months",
                "point_forecast",
                "lower_80",
                "upper_80",
                "lower_95",
                "upper_95",
                "model_name",
            ]
        )

    return pd.concat(frames, ignore_index=True)
