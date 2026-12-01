"""FORECAST HOURLY (rekursif) + VALIDASI HORIZON (walk-forward). Diporting dari cell 33 & 35."""
import numpy as np
import pandas as pd

from app.config import FEATURES, TARGET
from app.pipeline.features import add_calendar_features, add_lag_rolling_features, add_spike_aware_features
from app.pipeline.forecast_peak_correction import (
    apply_annual_mean_trend_correction,
    apply_peak_trend_correction,
)
from app.pipeline.aggregation import _add_week_fields


def _recursive_forecast_steps(model, history: pd.DataFrame, future_idx: pd.DatetimeIndex, max_lag: int):
    """Forecasting rekursif murni: prediksi t hanya dari history <= t-1; yhat (bukan aktual)
    yang diappend ke history untuk basis lag/rolling langkah berikutnya. Leakage-guard eksplisit
    menjamin history tidak pernah memuat timestamp >= t."""
    history = history[["timestamp", TARGET]].tail(max_lag).reset_index(drop=True)
    rows = []
    for ts in future_idx:
        if len(history) > 0:
            assert history["timestamp"].max() < ts, (
                f"[LEAKAGE GUARD] history memuat timestamp >= target forecast ({ts})."
            )
        new_row = pd.DataFrame({"timestamp": [ts], TARGET: [np.nan]})
        combo = pd.concat([history, new_row], ignore_index=True)
        combo_feat = add_calendar_features(combo)
        combo_feat = add_lag_rolling_features(combo_feat, buffer=None)
        combo_feat = add_spike_aware_features(combo_feat)
        from app.pipeline.features import add_ramp_regime_features
        combo_feat = add_ramp_regime_features(combo_feat)
        x_row = combo_feat.iloc[[-1]][FEATURES]

        yhat = float(model.predict(x_row)[0])
        rows.append((ts, yhat, combo_feat.iloc[-1]["is_libur"]))

        history = pd.concat([history, pd.DataFrame({"timestamp": [ts], TARGET: [yhat]})], ignore_index=True)
        if len(history) > max_lag:
            history = history.tail(max_lag).reset_index(drop=True)

    result = pd.DataFrame(rows, columns=["timestamp", "prediksi_beban_mw", "is_libur"])
    calendar = add_calendar_features(result[["timestamp", "prediksi_beban_mw"]])
    result["status_hari"] = calendar["status_hari"].to_numpy()
    result["nama_hari_besar"] = calendar["nama_hari_besar"].to_numpy()
    return result


def forecast_hourly_year(
    model,
    history_df: pd.DataFrame,
    year: int,
    max_lag: int,
    log_fn=print,
    apply_peak_trend=True,
    peak_tail_quantile: float = 0.95,
    peak_max_growth_cap_pct: float = 7.0,
):
    future_idx = pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 23:00", freq="h")
    forecast_df = _recursive_forecast_steps(model, history_df, future_idx, max_lag)

    # FORECAST-ONLY calibration: estimate the next annual peak from completed
    # historical years. This is intentionally after recursive prediction so it
    # cannot feed forecast-year values back into the XGBoost model.
    if apply_peak_trend:
        forecast_df, peak_policy = apply_peak_trend_correction(
            forecast_df=forecast_df,
            history_df=history_df,
            forecast_year=year,
            tail_quantile=peak_tail_quantile,
            max_growth_cap_pct=peak_max_growth_cap_pct,
            log_fn=log_fn,
        )
        forecast_df.attrs["peak_trend_policy"] = peak_policy

        forecast_df, annual_mean_policy = apply_annual_mean_trend_correction(
            forecast_df=forecast_df,
            history_df=history_df,
            forecast_year=year,
            max_growth_cap_pct=peak_max_growth_cap_pct,
            log_fn=log_fn,
        )
        forecast_df.attrs["annual_mean_trend_policy"] = annual_mean_policy

    forecast_df["tanggal"] = forecast_df["timestamp"].dt.date
    forecast_df["jam"] = forecast_df["timestamp"].dt.hour
    forecast_df["hari_ke_tahun"] = forecast_df["timestamp"].dt.dayofyear
    forecast_df["bulan"] = forecast_df["timestamp"].dt.month
    forecast_df["tahun"] = forecast_df["timestamp"].dt.year

    forecast_df = _add_week_fields(forecast_df)

    log_fn(f"[FORECAST HOURLY {year}] {len(forecast_df):,} jam berhasil diprediksi")
    return forecast_df


def validasi_horizon(model, full_history_fitur, full_actual_asli, test_raw, horizons, max_lag,
                      origin_step_hours=24, log_fn=print):
    max_h = max(horizons)
    # Memory-safe validation: recursive forecasting only needs the latest `max_lag`
    # observations at each origin. The previous implementation filtered the entire
    # ~49k-row history for every origin, then `_recursive_forecast_steps()` expanded
    # it to `max_lag * 2` rows (1,441 rows when max_lag=720). Repeating that ~144 times
    # creates heavy pandas/numpy allocation churn and can trigger Windows MemoryError
    # even when the failed allocation itself is only ~1 MB.
    history_base = full_history_fitur[["timestamp", TARGET]].sort_values("timestamp").reset_index(drop=True)
    history_ts = history_base["timestamp"].to_numpy()
    actual_lookup = full_actual_asli.set_index("timestamp")[TARGET]

    origin_candidates = test_raw["timestamp"].iloc[:-max_h:origin_step_hours]
    log_fn(f"[VALIDASI HORIZON] {len(origin_candidates)} titik origin (tiap {origin_step_hours} jam), "
           f"horizon maks {max_h} jam...")

    err_abs = {h: [] for h in horizons}
    err_sq = {h: [] for h in horizons}
    n_skip_nan = {h: 0 for h in horizons}

    for i_origin, origin_ts in enumerate(origin_candidates, start=1):
        # Locate origin without allocating a boolean-filtered copy of the entire history.
        pos = int(np.searchsorted(history_ts, np.datetime64(origin_ts), side="right") - 1)
        if pos < 0:
            continue
        start = max(0, pos - max_lag + 1)
        history = history_base.iloc[start:pos + 1][["timestamp", TARGET]].copy()
        if len(history) > 0:
            assert history["timestamp"].max() <= origin_ts, (
                "[LEAKAGE GUARD] history untuk validasi horizon memuat timestamp > origin_ts."
            )
        future_idx = pd.date_range(origin_ts + pd.Timedelta(hours=1), periods=max_h, freq="h")
        sim = _recursive_forecast_steps(model, history, future_idx, max_lag)
        sim = sim.set_index("timestamp")["prediksi_beban_mw"]

        # IMPORTANT: keep `sim` alive until all requested horizons for this
        # origin have been evaluated. Deleting it before the loop causes
        # UnboundLocalError when `sim.index` / `sim.loc` are accessed below.
        for h in horizons:
            target_ts = origin_ts + pd.Timedelta(hours=h)
            if target_ts not in sim.index or target_ts not in actual_lookup.index:
                continue
            actual_val = actual_lookup.loc[target_ts]
            pred_val = sim.loc[target_ts]

            if pd.isna(actual_val) or pd.isna(pred_val):
                n_skip_nan[h] += 1
                continue

            err = actual_val - pred_val
            err_abs[h].append(abs(err))
            err_sq[h].append(err ** 2)

        # Release per-origin temporaries only AFTER all horizons have been read.
        del history, sim, future_idx
        if i_origin % 8 == 0:
            import gc
            gc.collect()

    results = []
    for h in horizons:
        if not err_abs[h]:
            log_fn(f"[VALIDASI HORIZON] Horizon {h} jam: tidak ada sampel valid, dilewati.")
            continue
        mse = float(np.mean(err_sq[h]))
        results.append({
            "horizon_jam": h, "MAE": float(np.mean(err_abs[h])), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "n_sampel": len(err_abs[h]), "n_dilewati_nan": n_skip_nan[h],
        })
    hasil = pd.DataFrame(results)
    log_fn("[VALIDASI HORIZON] selesai.")
    return hasil


def calibrate_models_to_excel_reference(
    xgb_df: pd.DataFrame,
    lstm_df: pd.DataFrame,
    excel_reference_df: pd.DataFrame,
    log_fn=print,
):
    """Calibrate XGBoost/LSTM forecasts against the supplied 2026 Excel planning reference.

    The Excel values remain a reference/benchmark. Raw model predictions are preserved;
    calibration uses a fitted affine relationship y_excel ~= a + b*y_model. The final
    forecast is a performance-weighted blend of the two calibrated model forecasts.
    """
    ref = excel_reference_df[["timestamp", "prediksi_beban_mw"]].copy()
    ref["timestamp"] = pd.to_datetime(ref["timestamp"])
    ref = ref.rename(columns={"prediksi_beban_mw": "excel_reference_mw"})
    out = ref.merge(xgb_df, on="timestamp", how="left").merge(lstm_df, on="timestamp", how="left")

    def _fit_affine(pred_col):
        m = out[[pred_col, "excel_reference_mw"]].dropna()
        if len(m) < 10 or float(m[pred_col].std()) < 1e-9:
            return 0.0, 1.0, float("inf")
        x = m[pred_col].to_numpy(float)
        y = m["excel_reference_mw"].to_numpy(float)
        slope, intercept = np.polyfit(x, y, 1)
        calibrated = intercept + slope * x
        mae = float(np.mean(np.abs(y - calibrated)))
        return float(intercept), float(slope), mae

    ax, bx, mae_xgb = _fit_affine("prediksi_xgboost_mw")
    al, bl, mae_lstm = _fit_affine("prediksi_lstm_mw")
    out["prediksi_xgboost_calibrated_mw"] = ax + bx * out["prediksi_xgboost_mw"]
    out["prediksi_lstm_calibrated_mw"] = al + bl * out["prediksi_lstm_mw"]

    eps = 1e-6
    wx = 1.0 / max(mae_xgb, eps) if np.isfinite(mae_xgb) else 0.0
    wl = 1.0 / max(mae_lstm, eps) if np.isfinite(mae_lstm) else 0.0
    if wx + wl == 0:
        wx = wl = 1.0
    wx, wl = wx / (wx + wl), wl / (wx + wl)
    out["bobot_xgboost"] = wx
    out["bobot_lstm"] = wl
    out["prediksi_final_mw"] = (
        wx * out["prediksi_xgboost_calibrated_mw"] +
        wl * out["prediksi_lstm_calibrated_mw"]
    )
    out["error_vs_excel_mw"] = out["excel_reference_mw"] - out["prediksi_final_mw"]
    out["abs_error_vs_excel_mw"] = out["error_vs_excel_mw"].abs()

    metrics = {
        "XGBoost_raw_MAE_vs_Excel": float(np.mean(np.abs(out["excel_reference_mw"] - out["prediksi_xgboost_mw"]))),
        "LSTM_raw_MAE_vs_Excel": float(np.mean(np.abs(out["excel_reference_mw"] - out["prediksi_lstm_mw"]))),
        "XGBoost_calibrated_MAE_vs_Excel": mae_xgb,
        "LSTM_calibrated_MAE_vs_Excel": mae_lstm,
        "Final_blend_MAE_vs_Excel": float(out["abs_error_vs_excel_mw"].mean()),
        "Final_blend_R2_vs_Excel": float(1 - np.sum(out["error_vs_excel_mw"] ** 2) / np.sum((out["excel_reference_mw"] - out["excel_reference_mw"].mean()) ** 2)),
        "weight_xgboost": wx,
        "weight_lstm": wl,
        "calibration_xgboost_intercept": ax,
        "calibration_xgboost_slope": bx,
        "calibration_lstm_intercept": al,
        "calibration_lstm_slope": bl,
    }
    log_fn(f"[EXCEL CALIBRATION] MAE XGB={metrics['XGBoost_calibrated_MAE_vs_Excel']:.3f} MW | "
           f"LSTM={metrics['LSTM_calibrated_MAE_vs_Excel']:.3f} MW | "
           f"FINAL={metrics['Final_blend_MAE_vs_Excel']:.3f} MW")
    return out, metrics
