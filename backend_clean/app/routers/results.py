import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.config import OUTPUT_DIR, MODEL_PATH

router = APIRouter(prefix="/api/results", tags=["results"])

EXCEL_FORECAST_DIR = Path(__file__).resolve().parent.parent / "data"
EXCEL_FORECAST_FILES = {
    "hourly": EXCEL_FORECAST_DIR / "forecast_2026_excel_hourly.csv",
    "30min": EXCEL_FORECAST_DIR / "forecast_2026_excel_30min.csv",
    "daily": EXCEL_FORECAST_DIR / "forecast_2026_excel_daily.csv",
    "weekly": EXCEL_FORECAST_DIR / "forecast_2026_excel_weekly.csv",
    "monthly": EXCEL_FORECAST_DIR / "forecast_2026_excel_monthly.csv",
    "yearly": EXCEL_FORECAST_DIR / "forecast_2026_excel_yearly.csv",
    "pattern": EXCEL_FORECAST_DIR / "forecast_2026_excel_pattern.csv",
}

logger = logging.getLogger("app.results")
logging.basicConfig(level=logging.INFO)


def _read_csv_or_404(filename: str, date_cols: list[str] = None) -> pd.DataFrame:
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, f"'{filename}' belum tersedia. Jalankan training lewat POST /api/train dulu.")
    df = pd.read_csv(path)
    if date_cols:
        for c in date_cols:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _read_excel_forecast(kind: str, date_cols: list[str] = None) -> pd.DataFrame:
    """Read the 2026 forecast embedded from the supplied Excel planning sheet.

    This is the production forecast source for 2026. It is deliberately separate
    from model-generated forecast_hourly.csv so rerunning ML training cannot silently
    replace the Excel planning forecast shown by the dashboard.
    """
    path = EXCEL_FORECAST_FILES[kind]
    if not path.exists():
        raise HTTPException(404, f"Sumber forecast Excel 2026 untuk '{kind}' tidak tersedia.")
    df = pd.read_csv(path)
    if date_cols:
        for c in date_cols:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _read_production_aggregate(kind: str, sort_columns: list[str]) -> pd.DataFrame:
    excel_forecast = _read_excel_forecast(kind)
    forecast_year = int(pd.to_numeric(excel_forecast["tahun"], errors="coerce").max())
    historical_path = OUTPUT_DIR / f"forecast_{kind}.csv"
    if historical_path.exists():
        historical = pd.read_csv(historical_path)
        historical["tahun"] = pd.to_numeric(historical["tahun"], errors="coerce")
        historical = historical[historical["tahun"] < forecast_year]
        excel_forecast = pd.concat([historical, excel_forecast], ignore_index=True, sort=False)

    return excel_forecast.sort_values(sort_columns).reset_index(drop=True)


def _read_production_yearly_forecast() -> pd.DataFrame:
    excel_forecast = _read_production_aggregate("yearly", ["tahun"])
    peaks = pd.to_numeric(excel_forecast["beban_maks"], errors="coerce")
    excel_forecast["growth_beban_maks_persen"] = (peaks.pct_change() * 100).round(2)
    return excel_forecast


def _records(df: pd.DataFrame) -> list[dict]:
    """Konversi DataFrame -> list[dict] yang JSON-safe (NaN -> None, Timestamp -> ISO string)."""
    df = df.replace({np.nan: None})
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
            df[c] = df[c].apply(lambda v: v.isoformat() if v is not None else None)
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _filter_daterange(df: pd.DataFrame, col: str, start: str | None, end: str | None) -> pd.DataFrame:
    if start:
        df = df[df[col] >= pd.to_datetime(start)]
    if end:
        df = df[df[col] <= pd.to_datetime(end)]
    return df


def _ensure_day_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing day labels and refresh known national-holiday metadata."""
    date_column = "timestamp" if "timestamp" in df.columns else "tanggal" if "tanggal" in df.columns else None
    if date_column is None:
        return df
    from app.pipeline.features import add_calendar_features

    calendar = add_calendar_features(df[[date_column]].rename(columns={date_column: "timestamp"}))
    official_holiday = calendar["nama_hari_besar"].fillna("").astype(str).str.strip().ne("")
    for column in ["status_hari", "nama_hari_besar"]:
        if column not in df.columns:
            df[column] = calendar[column].to_numpy()
        else:
            missing = df[column].isna() | df[column].astype(str).str.strip().eq("")
            df.loc[missing, column] = calendar.loc[missing, column]
            df.loc[official_holiday, column] = calendar.loc[official_holiday, column]
    return df


@router.get("/evaluation")
def get_evaluation():
    df = _read_csv_or_404("evaluasi_model.csv")
    return {"metrics": dict(zip(df["Metrik"], df["Nilai"]))}


@router.get("/baseline-comparison")
def get_baseline_comparison():
    df = _read_csv_or_404("baseline_comparison.csv")
    return {"comparison": _records(df)}


def _autogluon_comparison_with_best():
    """Baca file perbandingan model dan pilih model dengan R2 tertinggi.

    Untuk dashboard, multi-model comparison mencakup XGBoost+koreksi, AutoGluon, ensemble,
    dan LSTM bila sudah di-generate oleh runner.py. Bila hanya AutoGluon yang tersedia,
    perilaku lama tetap terjaga.
    """
    comparison_frames = []

    autogluon_path = OUTPUT_DIR / "autogluon_comparison.csv"
    if autogluon_path.exists():
        df_ag = pd.read_csv(autogluon_path)
        if not df_ag.empty and "MAE" in df_ag.columns:
            comparison_frames.append(df_ag)

    lstm_path = OUTPUT_DIR / "lstm_comparison.csv"
    if lstm_path.exists():
        df_lstm = pd.read_csv(lstm_path)
        if not df_lstm.empty and "MAE" in df_lstm.columns:
            comparison_frames.append(df_lstm)

    if not comparison_frames:
        return None

    df = pd.concat(comparison_frames, ignore_index=True)
    # Beberapa tahap pembanding dapat menulis metrik berbeda untuk model yang sama.
    # Pertahankan hasil dengan R2 tertinggi sebelum memilih model terbaik global.
    df["R2"] = pd.to_numeric(df["R2"], errors="coerce")
    df = (
        df.sort_values("R2", ascending=False, na_position="last")
        .drop_duplicates(subset=["Model"], keep="first")
        .reset_index(drop=True)
    )
    records = _records(df)
    # LSTM hanya model pembanding; tidak boleh menjadi sumber KPI, badge,
    # forecast utama, atau model terbaik dashboard.
    df_primary = df[df["Model"].ne("LSTM")]
    if df_primary.empty:
        return {
            "comparison": records,
            "model_terbaik": None,
            "metrics_terbaik": {},
            "autogluon_dipakai": False,
            "leaderboard_top5": [],
        }
    idx_terbaik = int(df_primary["R2"].astype(float).idxmax())
    baris_terbaik = records[df.index.get_loc(idx_terbaik)]

    leaderboard = []
    lb_path = OUTPUT_DIR / "autogluon_leaderboard.csv"
    if lb_path.exists():
        leaderboard = _records(pd.read_csv(lb_path).head(5))

    return {
        "comparison": records,
        "model_terbaik": baris_terbaik.get("Model"),
        "metrics_terbaik": baris_terbaik,
        "autogluon_dipakai": baris_terbaik.get("Model") != "XGBoost + Koreksi",
        "leaderboard_top5": leaderboard,
    }


@router.get("/autogluon-comparison")
def get_autogluon_comparison():
    """Perbandingan head-to-head XGBoost+Koreksi vs AutoGluon vs Ensemble (MAE/RMSE/MAPE/R2),
    plus model mana yang R2 test-nya paling tinggi (dipakai frontend untuk badge 'Model Terbaik')."""
    result = _autogluon_comparison_with_best()
    if result is None:
        raise HTTPException(
            404,
            "'autogluon_comparison.csv' belum tersedia. Jalankan training lewat POST /api/train "
            "dengan autogluon_enabled=True (default) terlebih dahulu.",
        )
    return result


@router.get("/feature-importance")
def get_feature_importance():
    df = _read_csv_or_404("feature_importance.csv")
    return {"feature_importance": _records(df)}


@router.get("/test-predictions")
def get_test_predictions(
    start: str | None = Query(None, description="filter timestamp mulai (ISO)"),
    end: str | None = Query(None, description="filter timestamp akhir (ISO)"),
    limit: int = Query(2000, le=20000),
):
    df_raw = _read_csv_or_404("hasil_prediksi_test_set.csv", date_cols=["timestamp"])
    if "prediksi_lstm" not in df_raw.columns:
        lstm_path = OUTPUT_DIR / "hasil_prediksi_test_set_dengan_lstm.csv"
        if lstm_path.exists():
            df_lstm = pd.read_csv(lstm_path, usecols=["timestamp", "prediksi_lstm"])
            df_lstm["timestamp"] = pd.to_datetime(df_lstm["timestamp"], errors="coerce")
            df_raw = df_raw.merge(df_lstm, on="timestamp", how="left")
    logger.info(f"[test-predictions] query start={start!r} end={end!r} limit={limit} "
                f"| record dari CSV (sebelum filter tanggal): {len(df_raw)}")
    df = _filter_daterange(df_raw, "timestamp", start, end)
    logger.info(f"[test-predictions] record setelah filter tanggal: {len(df)}")
    df_out = df.head(limit)
    if len(df_out) > 0:
        ts_list = df_out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        preview = ts_list if len(ts_list) <= 10 else ts_list[:5] + ["..."] + ts_list[-5:]
        logger.info(f"[test-predictions] {len(df_out)} record dikirim ke client. Timestamp: {preview}")
    else:
        logger.warning("[test-predictions] 0 record dikirim ke client setelah filter+limit.")
    return {"total": len(df), "data": _records(df_out)}


@router.get("/validation-horizon")
def get_validation_horizon():
    df = _read_csv_or_404("validasi_horizon.csv")
    return {"validation_horizon": _records(df)}


@router.get("/forecast/model-vs-excel")
def get_model_vs_excel_forecast(
    start: str | None = Query(None, description="filter timestamp mulai (ISO)"),
    end: str | None = Query(None, description="filter timestamp akhir (ISO)"),
    limit: int = Query(2000, le=20000),
):
    """Compare raw/calibrated XGBoost + LSTM against the 2026 Excel reference."""
    df = _read_csv_or_404("forecast_model_vs_excel_2026.csv", date_cols=["timestamp"])
    df = _filter_daterange(df, "timestamp", start, end)
    return {"total": len(df), "data": _records(df.head(limit))}


DL_MODEL_COLUMNS = {
    "deepar": "DeepAR",
    "dlinear": "DLinear",
    "patchtst": "PatchTST",
    "simplefeedforward": "SimpleFeedForward",
    "tft": "Temporal Fusion Transformer",
    "tide": "TiDE",
    "wavenet": "WaveNet",
}


def _read_dl_forecast() -> pd.DataFrame:
    df = _read_csv_or_404("forecast_dl_models_2026.csv", date_cols=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


@router.get("/forecast/dl-models")
def get_forecast_dl_models(
    start: str | None = Query(None, description="filter timestamp mulai (ISO), mis. 2026-01-01"),
    end: str | None = Query(None, description="filter timestamp akhir (ISO)"),
    resolution: str = Query("hourly", pattern="^(hourly|daily|monthly)$",
                            description="hourly = per jam; daily/monthly = rata-rata beban per model"),
    include_excel: bool = Query(True, description="sertakan kolom excel_reference_mw sebagai pembanding"),
    limit: int = Query(2000, le=20000),
):
    """TABEL PREDIKSI 7 MODEL DEEP LEARNING AUTOGLUON (DeepAR, DLinear, PatchTST,
    SimpleFeedForward, TFT, TiDE, WaveNet) -- satu kolom per model."""
    df = _read_dl_forecast()
    model_cols = [c for c in DL_MODEL_COLUMNS if c in df.columns]

    if include_excel and EXCEL_FORECAST_FILES["hourly"].exists():
        ex = pd.read_csv(EXCEL_FORECAST_FILES["hourly"], usecols=["timestamp", "prediksi_beban_mw"],
                         parse_dates=["timestamp"]).rename(columns={"prediksi_beban_mw": "excel_reference_mw"})
        df = df.merge(ex, on="timestamp", how="left")

    df = _filter_daterange(df, "timestamp", start, end)
    value_cols = model_cols + ["prediksi_beban_mw"] + (
        ["excel_reference_mw"] if "excel_reference_mw" in df.columns else [])

    if resolution == "daily":
        df = df.assign(tanggal=df["timestamp"].dt.normalize()).groupby("tanggal")[value_cols].mean().reset_index()
    elif resolution == "monthly":
        df = df.assign(tahun=df["timestamp"].dt.year, bulan=df["timestamp"].dt.month) \
               .groupby(["tahun", "bulan"])[value_cols].mean().reset_index()

    df[value_cols] = df[value_cols].round(3)
    return {
        "resolution": resolution,
        "models": [{"key": k, "label": v} for k, v in DL_MODEL_COLUMNS.items() if k in model_cols],
        "total": len(df),
        "data": _records(df.head(limit)),
    }


@router.get("/forecast/dl-models/summary")
def get_forecast_dl_models_summary():
    """Ringkasan per model: rata-rata, beban puncak, beban dasar, dan energi tahunan."""
    df = _read_dl_forecast()
    rows = []
    for key, label in DL_MODEL_COLUMNS.items():
        if key not in df.columns:
            continue
        s = pd.to_numeric(df[key], errors="coerce")
        idx_peak = s.idxmax() if s.notna().any() else None
        rows.append({
            "model": label,
            "key": key,
            "beban_rata2": float(s.mean()),
            "beban_maks": float(s.max()),
            "waktu_beban_maks": df.loc[idx_peak, "timestamp"].isoformat() if idx_peak is not None else None,
            "beban_min": float(s.min()),
            "energi_mwh": float(s.sum()),
        })
    return {"data": _records(pd.DataFrame(rows))}


@router.get("/dl-backtest-metrics")
def get_dl_backtest_metrics():
    """MAE/RMSE/MAPE/R2 tiap model deep learning pada backtest (diurutkan MAE terkecil)."""
    df = _read_csv_or_404("dl_backtest_metrics.csv")
    return {"model_terbaik": df.iloc[0]["Model"] if len(df) else None, "data": _records(df)}


@router.get("/dl-backtest-predictions")
def get_dl_backtest_predictions(
    start: str | None = Query(None), end: str | None = Query(None),
    limit: int = Query(2000, le=20000),
):
    """Tabel aktual vs prediksi 7 model pada periode backtest."""
    df = _read_csv_or_404("dl_backtest_predictions.csv", date_cols=["timestamp"])
    df = _filter_daterange(df, "timestamp", start, end)
    return {"total": len(df), "data": _records(df.head(limit))}


@router.get("/forecast/reference-excel")
def get_forecast_reference_excel():
    """Return the original Excel 2026 reference separately from model forecast."""
    df = _read_excel_forecast("hourly", date_cols=["timestamp"])
    return {"source": "Load Forecat Riau.xlsx / REN BP HARIAN", "data": _records(df)}


@router.get("/forecast/hourly")
def get_forecast_hourly(
    start: str | None = Query(None, description="filter tanggal mulai (ISO), mis. 2026-01-01"),
    end: str | None = Query(None, description="filter tanggal akhir (ISO)"),
    limit: int = Query(2000, le=20000),
):
    df_raw = _read_excel_forecast("hourly", date_cols=["timestamp"])
    df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)
    logger.info(f"[forecast/hourly] query start={start!r} end={end!r} limit={limit} "
                f"| record dari referensi Excel (sebelum filter tanggal): {len(df_raw)}")
    if start and end:
        try:
            same_day = pd.to_datetime(start).normalize() == pd.to_datetime(end).normalize()
            if same_day:
                logger.warning(
                    f"[forecast/hourly] start ({start}) dan end ({end}) jatuh pada tanggal yang "
                    f"SAMA -> hanya baris tepat jam 00:00 pada tanggal itu yang akan lolos filter "
                    f"'<= end'. Jika caller bermaksud mengambil 1 hari penuh, 'end' seharusnya "
                    f"hari berikutnya."
                )
        except Exception:
            pass
    df = _filter_daterange(df_raw, "timestamp", start, end)
    logger.info(f"[forecast/hourly] record setelah filter tanggal: {len(df)}")
    df_out = df.head(limit)
    if len(df_out) > 0:
        ts_list = df_out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        preview = ts_list if len(ts_list) <= 26 else ts_list[:5] + ["..."] + ts_list[-5:]
        logger.info(f"[forecast/hourly] {len(df_out)} record dikirim ke client. Timestamp: {preview}")
    else:
        logger.warning("[forecast/hourly] 0 record dikirim ke client setelah filter+limit.")
    return {"total": len(df), "data": _records(df_out)}


@router.get("/forecast/30min")
def get_forecast_30min(
    start: str | None = Query(None, description="filter tanggal mulai (ISO), mis. 2026-01-01"),
    end: str | None = Query(None, description="filter tanggal akhir (ISO)"),
    limit: int = Query(4000, le=40000),
):
    """Return historical hourly actuals or the Excel 30-minute forecast by date."""
    forecast_year = int(pd.to_numeric(_read_excel_forecast("yearly")["tahun"], errors="coerce").max())
    if start and pd.to_datetime(start).year < forecast_year:
        historical = _read_csv_or_404("data_bersih.csv", date_cols=["timestamp"])
        historical["beban_mw"] = pd.to_numeric(historical["beban_mw"], errors="coerce")
        historical = _filter_daterange(historical, "timestamp", start, end)
        historical = historical[
            historical["timestamp"].dt.year.lt(forecast_year)
        ].dropna(subset=["timestamp", "beban_mw"])
        historical = historical.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        historical = historical.set_index("timestamp")
        half_hour_index = pd.date_range(
            historical.index.min(), historical.index.max(), freq="30min",
        )
        historical = historical.reindex(half_hour_index)
        inserted = historical["beban_mw"].isna()
        historical["beban_mw"] = historical["beban_mw"].interpolate(method="time")
        historical.index.name = "timestamp"
        historical = historical.reset_index()
        historical["prediksi_beban_mw"] = historical["beban_mw"]
        historical["is_interpolated"] = inserted.to_numpy()

        from app.pipeline.features import add_calendar_features
        calendar = add_calendar_features(historical[["timestamp"]])
        for column in ["is_libur", "status_hari", "nama_hari_besar", "jam"]:
            historical[column] = calendar[column].to_numpy()
        historical["menit"] = historical["timestamp"].dt.minute
        historical["sumber"] = np.where(inserted.to_numpy(), "Estimasi sela dari aktual per jam", "Aktual")
        historical["source"] = historical["sumber"]
        historical["sumber_data"] = historical["sumber"]
        historical = historical.sort_values("timestamp").reset_index(drop=True)
        return {"total": len(historical), "data": _records(historical.head(limit))}

    df_raw = _read_excel_forecast("30min", date_cols=["timestamp"])
    df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)
    df_raw["source"] = "Excel 2026"
    df_raw = df_raw.set_index("timestamp").asfreq("30min")
    inserted = df_raw["prediksi_beban_mw"].isna()
    df_raw["prediksi_beban_mw"] = df_raw["prediksi_beban_mw"].interpolate(method="time")
    for column in ["is_libur", "status_hari", "nama_hari_besar", "sumber", "source"]:
        if column in df_raw.columns:
            df_raw[column] = df_raw[column].ffill()
    df_raw.loc[inserted, "sumber"] = "Estimasi sela (Excel 2026)"
    df_raw.loc[inserted, "source"] = "Estimasi sela (Excel 2026)"
    df_raw = df_raw.reset_index()

    logger.info(f"[forecast/30min] query start={start!r} end={end!r} limit={limit} "
                f"| record sebelum filter tanggal: {len(df_raw)}")
    df = _filter_daterange(df_raw, "timestamp", start, end)
    logger.info(f"[forecast/30min] record setelah filter tanggal: {len(df)}")
    df_out = df.head(limit)
    return {"total": len(df), "data": _records(df_out)}


@router.get("/forecast/daily")
def get_forecast_daily():
    df = _read_excel_forecast("daily", date_cols=["tanggal"])
    df["tipe"] = "Forecast"

    actual_path = OUTPUT_DIR / "data_bersih.csv"
    if actual_path.exists():
        actual = pd.read_csv(actual_path)
        actual["timestamp"] = pd.to_datetime(actual["timestamp"], errors="coerce")
        actual = actual.dropna(subset=["timestamp", "beban_mw"])
        forecast_year = int(df["tanggal"].dt.year.max())
        actual = actual[actual["timestamp"].dt.year < forecast_year]
        actual["tanggal"] = actual["timestamp"].dt.normalize()
        actual_daily = actual.groupby("tanggal")["beban_mw"].agg(
            beban_rata2="mean",
            beban_maks="max",
            beban_min="min",
            energi_mwh="sum",
        ).reset_index()
        actual_daily["load_factor_persen"] = np.where(
            actual_daily["beban_maks"] != 0,
            (actual_daily["beban_rata2"] / actual_daily["beban_maks"]) * 100,
            np.nan,
        ).round(2)
        actual_daily["tipe"] = "Aktual"
        df = pd.concat([actual_daily, df], ignore_index=True, sort=False)
        df = df.sort_values("tanggal").reset_index(drop=True)
    df = _ensure_day_metadata(df)
    return {"data": _records(df)}


@router.get("/forecast/weekly")
def get_forecast_weekly():
    historical = _read_csv_or_404("forecast_weekly.csv", date_cols=["tanggal_mulai", "tanggal_akhir"])
    historical = historical[pd.to_numeric(historical["tahun_iso"], errors="coerce") < 2026]
    excel_forecast = _read_excel_forecast("weekly", date_cols=["tanggal_mulai", "tanggal_akhir"])
    df = pd.concat([historical, excel_forecast], ignore_index=True, sort=False)
    df = df.sort_values(["tahun_iso", "minggu_ke_iso"]).reset_index(drop=True)
    return {"data": _records(df)}


@router.get("/forecast/monthly")
def get_forecast_monthly():
    df = _read_production_aggregate("monthly", ["tahun", "bulan"])
    return {"data": _records(df)}


@router.get("/forecast/yearly")
def get_forecast_yearly():
    df = _read_production_yearly_forecast()
    return {"data": _records(df)}


@router.get("/forecast/holiday")
def get_forecast_holiday():
    df = _read_csv_or_404("forecast_hari_libur.csv")
    return {"data": _records(df)}


@router.get("/forecast/hourly-pattern")
def get_forecast_hourly_pattern():
    df = _read_excel_forecast("pattern")
    return {"data": _records(df)}


@router.get("/forecast/source")
def get_forecast_source():
    """Metadata proving that the 2026 forecast endpoints use the supplied Excel plan."""
    meta_path = EXCEL_FORECAST_DIR / "forecast_2026_excel_meta.json"
    if not meta_path.exists():
        raise HTTPException(404, "Metadata forecast Excel 2026 belum tersedia.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


@router.get("/config")
def get_run_config():
    path = OUTPUT_DIR / "run_config.json"
    if not path.exists():
        raise HTTPException(404, "Belum ada konfigurasi run tersimpan.")
    with open(path) as f:
        return json.load(f)


@router.get("/dashboard")
def get_dashboard_summary():
    """Ringkasan gabungan untuk halaman dashboard PLN: metrik evaluasi, perbandingan baseline,
    agregasi yearly/monthly, dan beberapa titik terbaru forecast hourly."""
    out = {}
    if (OUTPUT_DIR / "evaluasi_model.csv").exists():
        df = pd.read_csv(OUTPUT_DIR / "evaluasi_model.csv")
        out["metrics"] = dict(zip(df["Metrik"], df["Nilai"]))
    if (OUTPUT_DIR / "baseline_comparison.csv").exists():
        out["baseline_comparison"] = _records(pd.read_csv(OUTPUT_DIR / "baseline_comparison.csv"))
    if EXCEL_FORECAST_FILES["yearly"].exists():
        out["yearly"] = _records(_read_production_yearly_forecast())
    if EXCEL_FORECAST_FILES["monthly"].exists():
        out["monthly"] = _records(_read_production_aggregate("monthly", ["tahun", "bulan"]))
    historical_test_path = OUTPUT_DIR / "hasil_prediksi_test_set.csv"
    if historical_test_path.exists():
        historical = pd.read_csv(historical_test_path)
        historical["timestamp"] = pd.to_datetime(historical["timestamp"], errors="coerce")
        forecast_column = "prediksi_akhir" if "prediksi_akhir" in historical.columns else "prediksi"
        historical["tahun"] = historical["timestamp"].dt.year
        historical["bulan"] = historical["timestamp"].dt.month
        historical_summary = historical.groupby(["tahun", "bulan"]).agg(
            aktual_rata2=("aktual", "mean"),
            forecast_rata2=(forecast_column, "mean"),
            aktual_maks=("aktual", "max"),
            forecast_maks=(forecast_column, "max"),
            n_sampel=("aktual", "count"),
        ).reset_index()
        historical_summary["tipe"] = "Backtest historis"
        out["historical_forecast"] = _records(historical_summary)
    if (OUTPUT_DIR / "forecast_hari_libur.csv").exists():
        out["holiday"] = _records(pd.read_csv(OUTPUT_DIR / "forecast_hari_libur.csv"))
    if (OUTPUT_DIR / "validasi_horizon.csv").exists():
        out["validation_horizon"] = _records(pd.read_csv(OUTPUT_DIR / "validasi_horizon.csv"))
    ag = _autogluon_comparison_with_best()
    if ag is not None:
        out["autogluon_comparison"] = ag["comparison"]
        out["lstm_comparison"] = ag["comparison"] if (OUTPUT_DIR / "lstm_comparison.csv").exists() else []
        out["model_terbaik"] = ag["model_terbaik"]
        out["autogluon_dipakai"] = ag["autogluon_dipakai"]
        # KPI utama di dashboard (4 kartu MAE/RMSE/MAPE/R2 paling atas) HARUS mencerminkan
        # model yang benar-benar dipakai (bisa AutoGluon/Ensemble/LSTM kalau R2-nya lebih tinggi),
        # bukan selalu metrik XGBoost+Koreksi. evaluasi_model.csv sengaja TIDAK diubah di sini
        # (tetap murni metrik XGBoost, tetap dipakai apa adanya oleh endpoint lama
        # /api/results/evaluation) -- override hanya dilakukan pada response dashboard ini,
        # supaya "Model Terbaik" & KPI teratas selalu konsisten satu sama lain.
        metrics_xgb_saja = out.get("metrics")
        metrik_model_terbaik = {k: v for k, v in ag["metrics_terbaik"].items() if k != "Model"}
        if metrik_model_terbaik:
            out["metrics"] = metrik_model_terbaik
            out["metrics_xgboost_koreksi"] = metrics_xgb_saja
    if not out:
        raise HTTPException(404, "Belum ada hasil. Jalankan training lewat POST /api/train dulu.")
    return out


@router.get("/download/{filename}")
def download_output_file(filename: str):
    """Unduh file mentah hasil pipeline (CSV) atau model (.pkl). Contoh filename:
    'forecast_hourly.csv', 'model_xgboost_beban_listrik.pkl'."""
    if filename == MODEL_PATH.name:
        path = MODEL_PATH
    else:
        path = OUTPUT_DIR / filename
    safe_dir = OUTPUT_DIR.resolve()
    if not str(path.resolve()).startswith(str(safe_dir)) or not path.exists():
        raise HTTPException(404, "File tidak ditemukan.")
    return FileResponse(path, filename=filename)
