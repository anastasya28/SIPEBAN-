"""Leakage-safe annual peak-trend calibration for the future forecast.

This module is deliberately separated from TEST residual correction.
It is used ONLY after the recursive forecast for a future calendar year has
been generated. The target peak is estimated from completed historical years
strictly before the forecast year. No actual value from the forecast year is
used.

Why this exists:
The V4 recursive model can produce a plausible average load while compressing
its upper tail, which makes the annual forecast peak lower than the latest
historical peak. For a planning/dashboard view this can create an artificial
negative YoY peak growth. The correction restores the historical peak trend
without changing the underlying XGBoost model or the TEST evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_MIN_HISTORY_YEARS = 4
DEFAULT_TAIL_QUANTILE = 0.95
DEFAULT_MIN_GAP_MW = 0.25
DEFAULT_MAX_GROWTH_CAP_PCT = 7.0


def _historical_peak_trend(
    history_df: pd.DataFrame,
    forecast_year: int,
    target_col: str,
    min_history_years: int = DEFAULT_MIN_HISTORY_YEARS,
    max_growth_cap_pct: float = DEFAULT_MAX_GROWTH_CAP_PCT,
):
    """Estimate next-year peak from completed historical years only.

    A simple linear trend is intentionally used instead of fitting a large
    model. The resulting target is constrained to be no lower than the latest
    historical peak and capped at a conservative annual growth ceiling.
    """
    hist = history_df[["timestamp", target_col]].copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], errors="coerce")
    hist[target_col] = pd.to_numeric(hist[target_col], errors="coerce")
    hist = hist.dropna(subset=["timestamp", target_col])
    hist = hist[hist["timestamp"].dt.year < int(forecast_year)]

    yearly = (
        hist.assign(tahun=hist["timestamp"].dt.year)
        .groupby("tahun")[target_col]
        .max()
        .dropna()
        .sort_index()
    )

    if len(yearly) < min_history_years:
        return None, yearly

    years = yearly.index.to_numpy(dtype=float)
    peaks = yearly.to_numpy(dtype=float)
    slope, intercept = np.polyfit(years, peaks, 1)
    linear_target = float(slope * forecast_year + intercept)
    latest_peak = float(peaks[-1])

    yearly_peak_months = (
        hist.assign(tahun=hist["timestamp"].dt.year, bulan=hist["timestamp"].dt.month)
        .groupby(["tahun", "bulan"])[target_col]
        .max()
        .reset_index()
    )
    yearly_peak_months["max_peak"] = yearly_peak_months[target_col]
    peak_month_by_year = []
    for tahun, g in yearly_peak_months.groupby("tahun"):
        if g.empty:
            continue
        row = g.loc[g[target_col].idxmax()]
        peak_month_by_year.append(int(row["bulan"]))

    if peak_month_by_year:
        month_counts = pd.Series(peak_month_by_year).value_counts()
        dominant_month = int(month_counts.idxmax())
        peak_season_months = {dominant_month}
        if dominant_month > 1:
            peak_season_months.add(dominant_month - 1)
        if dominant_month < 12:
            peak_season_months.add(dominant_month + 1)
        peak_season_months = {((m - 1) % 12) + 1 for m in peak_season_months}
    else:
        peak_season_months = set(range(1, 13))

    max_allowed_peak = latest_peak * (1.0 + max_growth_cap_pct / 100.0)
    target_peak = float(np.clip(linear_target, latest_peak, max_allowed_peak))

    return {
        "target_peak_mw": float(target_peak),
        "latest_historical_peak_mw": latest_peak,
        "linear_trend_peak_mw": float(linear_target),
        "slope_mw_per_year": float(slope),
        "historical_years": [int(y) for y in years],
        "historical_peaks_mw": [float(v) for v in peaks],
        "target_growth_vs_latest_pct": float((target_peak / latest_peak - 1.0) * 100.0),
        "max_growth_cap_pct": float(max_growth_cap_pct),
        "max_allowed_peak_mw": float(max_allowed_peak),
        "historical_peak_months": sorted(int(m) for m in peak_season_months),
        "dominant_peak_month": int(dominant_month if peak_month_by_year else 0),
    }, yearly


def apply_peak_trend_correction(
    forecast_df: pd.DataFrame,
    history_df: pd.DataFrame,
    forecast_year: int,
    target_col: str = "beban_mw",
    forecast_col: str = "prediksi_beban_mw",
    min_history_years: int = DEFAULT_MIN_HISTORY_YEARS,
    tail_quantile: float = DEFAULT_TAIL_QUANTILE,
    min_gap_mw: float = DEFAULT_MIN_GAP_MW,
    max_growth_cap_pct: float = DEFAULT_MAX_GROWTH_CAP_PCT,
    log_fn=print,
):
    """Smoothly lift only the upper tail when the forecast peak breaks trend.

    Causal/leakage rule:
      - history is restricted to timestamps before forecast_year;
      - forecast-year actuals are never inspected;
      - only the already-generated forecast values are transformed.

    The bottom 95% of forecast hours are left unchanged. The upper tail gets a
    smooth correction whose maximum exactly reaches the historical-trend target.
    """
    out = forecast_df.copy()
    if forecast_col not in out.columns:
        raise ValueError(f"[PEAK TREND] Kolom forecast '{forecast_col}' tidak tersedia.")

    policy, yearly = _historical_peak_trend(
        history_df=history_df,
        forecast_year=forecast_year,
        target_col=target_col,
        min_history_years=min_history_years,
        max_growth_cap_pct=max_growth_cap_pct,
    )

    out["peak_trend_correction_dipakai"] = False
    out["peak_trend_target_mw"] = np.nan
    out["peak_trend_historical_latest_mw"] = np.nan
    out["peak_trend_growth_target_persen"] = np.nan

    if policy is None:
        log_fn(
            f"[PEAK TREND] Dilewati: hanya {len(yearly)} tahun historis lengkap, "
            f"minimal {min_history_years} tahun."
        )
        return out, {
            "dipakai": False,
            "reason": "insufficient_historical_years",
            "historical_years": [int(y) for y in yearly.index],
        }

    y = pd.to_numeric(out[forecast_col], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(y)
    if not finite.any():
        return out, {**policy, "dipakai": False, "reason": "no_finite_forecast"}

    current_peak = float(np.nanmax(y))
    target_peak = float(policy["target_peak_mw"])
    gap = target_peak - current_peak

    # If the current peak is already effectively at the target, do nothing.
    if abs(gap) <= min_gap_mw:
        out.loc[finite, "peak_trend_target_mw"] = target_peak
        out.loc[finite, "peak_trend_historical_latest_mw"] = policy["latest_historical_peak_mw"]
        out.loc[finite, "peak_trend_growth_target_persen"] = policy["target_growth_vs_latest_pct"]
        log_fn(
            f"[PEAK TREND] Tidak perlu koreksi: forecast peak={current_peak:.2f} MW, "
            f"target trend={target_peak:.2f} MW."
        )
        return out, {**policy, "dipakai": False, "reason": "forecast_already_at_target", "current_peak_mw": current_peak}

    threshold = float(np.nanquantile(y[finite], tail_quantile))
    denom = max(current_peak - threshold, 1e-9)
    normalized = np.clip((y - threshold) / denom, 0.0, 1.0)

    # Keep the upward lift anchored to the historical peak season instead of
    # forcing January-like years into a non-January peak pattern.
    seasonal_months = set(policy.get("historical_peak_months", list(range(1, 13))))
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        seasonal_mask = ts.dt.month.isin(seasonal_months)
    else:
        seasonal_mask = pd.Series(True, index=np.arange(len(out)))

    # Power > 1 makes the correction small near the threshold and strongest
    # only for the very highest forecast hours, avoiding a global scale-up.
    shape = normalized ** 1.5
    corrected = y.copy()
    mask = finite & seasonal_mask.to_numpy() & (y > threshold)
    corrected[mask] = y[mask] + gap * shape[mask]
    corrected[finite] = np.minimum(corrected[finite], target_peak)
    corrected[finite] = np.maximum(corrected[finite], 0.0)

    out[forecast_col] = corrected
    out.loc[finite, "peak_trend_correction_dipakai"] = mask[finite]
    out.loc[finite, "peak_trend_target_mw"] = target_peak
    out.loc[finite, "peak_trend_historical_latest_mw"] = policy["latest_historical_peak_mw"]
    out.loc[finite, "peak_trend_growth_target_persen"] = policy["target_growth_vs_latest_pct"]

    applied_peak = float(np.nanmax(corrected))
    n_changed = int(np.sum(mask))
    log_fn(
        f"[PEAK TREND] Koreksi forecast-only aktif | historis={policy['historical_years']} | "
        f"peak historis terakhir={policy['latest_historical_peak_mw']:.2f} MW | "
        f"target peak={target_peak:.2f} MW | sebelum={current_peak:.2f} MW | "
        f"sesudah={applied_peak:.2f} MW | jam dikoreksi={n_changed:,}. "
        f"TEST tidak dipakai."
    )

    return out, {
        **policy,
        "dipakai": True,
        "reason": "upper_tail_peak_trend_calibration",
        "current_peak_mw": current_peak,
        "corrected_peak_mw": applied_peak,
        "tail_quantile": float(tail_quantile),
        "n_hours_corrected": n_changed,
        "test_data_used": False,
    }


def apply_annual_mean_trend_correction(
    forecast_df: pd.DataFrame,
    history_df: pd.DataFrame,
    forecast_year: int,
    target_col: str = "beban_mw",
    forecast_col: str = "prediksi_beban_mw",
    max_growth_cap_pct: float = DEFAULT_MAX_GROWTH_CAP_PCT,
    log_fn=print,
):
    """Raise a declining annual forecast level to the leakage-safe historical trend.

    The correction preserves the forecast peak after peak calibration while shifting
    the distribution so its annual mean follows the completed-year trend.
    """
    out = forecast_df.copy()
    hist = history_df[["timestamp", target_col]].copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], errors="coerce")
    hist[target_col] = pd.to_numeric(hist[target_col], errors="coerce")
    hist = hist.dropna(subset=["timestamp", target_col])
    hist = hist[hist["timestamp"].dt.year < int(forecast_year)]
    yearly_mean = hist.assign(tahun=hist["timestamp"].dt.year).groupby("tahun")[target_col].mean().sort_index()

    y = pd.to_numeric(out[forecast_col], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(y)
    if len(yearly_mean) < DEFAULT_MIN_HISTORY_YEARS or not finite.any():
        return out, {"dipakai": False, "reason": "insufficient_history_or_forecast"}

    years = yearly_mean.index.to_numpy(dtype=float)
    means = yearly_mean.to_numpy(dtype=float)
    slope, intercept = np.polyfit(years, means, 1)
    latest_mean = float(means[-1])
    target_mean = max(latest_mean, float(slope * forecast_year + intercept))
    target_mean = min(target_mean, latest_mean * (1.0 + max_growth_cap_pct / 100.0))
    current_mean = float(np.mean(y[finite]))
    current_peak = float(np.max(y[finite]))

    if current_mean >= target_mean:
        return out, {
            "dipakai": False,
            "reason": "forecast_mean_already_at_target",
            "current_mean_mw": current_mean,
            "target_mean_mw": target_mean,
        }

    # Affine correction reaches the target mean while keeping the calibrated peak.
    if current_peak > current_mean and current_peak > target_mean:
        scale = (current_peak - target_mean) / (current_peak - current_mean)
        corrected = target_mean + (y - current_mean) * scale
    else:
        corrected = y + (target_mean - current_mean)
    corrected[finite] = np.maximum(corrected[finite], 0.0)
    out[forecast_col] = corrected

    corrected_mean = float(np.mean(corrected[finite]))
    corrected_peak = float(np.max(corrected[finite]))
    log_fn(
        f"[ANNUAL LEVEL TREND] Koreksi aktif | rata-rata historis terakhir={latest_mean:.2f} MW | "
        f"target={target_mean:.2f} MW | sebelum={current_mean:.2f} MW | "
        f"sesudah={corrected_mean:.2f} MW | peak={corrected_peak:.2f} MW."
    )
    return out, {
        "dipakai": True,
        "latest_historical_mean_mw": latest_mean,
        "target_mean_mw": target_mean,
        "current_mean_mw": current_mean,
        "corrected_mean_mw": corrected_mean,
        "corrected_peak_mw": corrected_peak,
        "max_growth_cap_pct": float(max_growth_cap_pct),
        "test_data_used": False,
    }
